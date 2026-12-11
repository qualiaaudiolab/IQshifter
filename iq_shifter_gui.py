"""
IQ Shifter -- SDRuno IQ WAV frequency correction bench
Batch-applies a complex frequency shift to 16-bit stereo (I/Q) WAV files
exported from SDRuno, preserving the original header/aux chunks.
"""

import json
import os
import struct
import sys
import threading
import queue
import shutil
from pathlib import Path

import numpy as np
import wave
from scipy.signal import decimate as scipy_decimate

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ----------------------------------------------------------------------
# Palette (matches the Speed/Pitch Bench reference)
# ----------------------------------------------------------------------
BG = "#0d0f12"
PANEL = "#15181c"
PANEL_RAISED = "#191d22"
PANEL_SUNK = "#111317"
BORDER = "#262b31"
BORDER_SOFT = "#1e2226"
TEXT = "#d7dade"
TEXT_DIM = "#7c848d"
TEXT_FAINT = "#4d545c"
AMBER = "#f0a830"
AMBER_HOVER = "#f5b649"
AMBER_DIM = "#8a6323"
GREEN = "#6fbf8b"
RED = "#e2453c"

MONO_FONT = ("Consolas", 11)
MONO_FONT_SM = ("Consolas", 9)
MONO_FONT_LG = ("Consolas", 15, "bold")
SANS_FONT = ("Segoe UI", 10)
SANS_FONT_BOLD = ("Segoe UI", 10, "bold")
SANS_FONT_SM = ("Segoe UI", 9)
TITLE_FONT = ("Segoe UI", 11, "bold")

__version__ = "1.0.0"

CONFIG_FILE = Path.home() / ".iq_shifter_config.json"


def resource_path(rel):
    """Path to a bundled resource, both from source and from a PyInstaller exe."""
    base = getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)
    return Path(base) / rel


# ----------------------------------------------------------------------
# Config persistence
# ----------------------------------------------------------------------
def load_config():
    defaults = {
        "input_folder": "",
        "output_folder": "",
        "frequency_shift_hz": "0.000",
        "reference_freq_hz": "",
    }
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                defaults.update(json.load(f))
        except Exception:
            pass
    return defaults


def save_config(input_folder, output_folder, shift_hz_str, reference_freq_str=""):
    try:
        data = {
            "input_folder": str(input_folder),
            "output_folder": str(output_folder),
            "frequency_shift_hz": str(shift_hz_str),
            "reference_freq_hz": str(reference_freq_str),
        }
        with open(CONFIG_FILE, "w") as f:
            json.dump(data, f, indent=4)
    except Exception:
        pass


# ----------------------------------------------------------------------
# WAV 'auxi' chunk (SDRuno/SpectraVue-lineage metadata: start/stop time +
# tuned center frequency). Format confirmed against a real SDRuno capture:
# 16-byte SYSTEMTIME StartTime, 16-byte SYSTEMTIME StopTime, then a
# little-endian uint32 CenterFreq in Hz. Remaining bytes (gains, an
# embedded original file path, reserved padding) are not needed here.
# ----------------------------------------------------------------------
def read_auxi_center_freq(file_path):
    """Return the tuned center frequency (Hz) from a WAV file's 'auxi'
    chunk if present and plausible, else None. Never raises -- any
    parsing problem or an implausible value (outside 1 kHz-6 GHz) is
    treated the same as "not found", since a wrong guess here would be
    worse than none: the caller always leaves the field editable."""
    try:
        with open(file_path, "rb") as f:
            riff_id = f.read(4)
            if riff_id != b"RIFF":
                return None
            f.read(4)
            if f.read(4) != b"WAVE":
                return None
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    return None
                chunk_id, chunk_size = struct.unpack("<4sI", hdr)
                if chunk_id == b"auxi":
                    data = f.read(chunk_size)
                    if len(data) < 36:
                        return None
                    center_freq = struct.unpack("<I", data[32:36])[0]
                    if 1_000 <= center_freq <= 6_000_000_000:
                        return float(center_freq)
                    return None
                f.seek(chunk_size + (chunk_size % 2), 1)
    except Exception:
        return None


# ----------------------------------------------------------------------
# Zoom-FFT carrier preview: mixes the target frequency down to 0 Hz,
# decimates in cascaded stages down to a rate just wide enough for the
# requested span, then FFTs the result to find the actual residual
# offset with sub-0.01 Hz precision from only a slice of the file.
# ----------------------------------------------------------------------
class PreviewCancelled(Exception):
    pass


def build_carrier_preview(file_path, center_freq, target_freq, span_hz,
                           resolution_hz, progress_cb=None, cancel_event=None):
    """Returns dict(freqs, mag_db, peak_freq, suggested_shift_hz,
    actual_resolution_hz, decimated_rate, analyzed_seconds)."""

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise PreviewCancelled()

    def report(frac, msg):
        if progress_cb is not None:
            progress_cb(frac, msg)

    report(0.0, "Reading samples...")
    with wave.open(str(file_path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fr = wf.getframerate()
        nframes = wf.getnframes()
        if nchannels != 2 or sampwidth != 2:
            raise ValueError("File is not 16-bit 2-channel PCM (raw I/Q)")

        duration_needed = 1.0 / resolution_hz
        frames_needed = min(int(duration_needed * fr), nframes)
        if frames_needed < 16:
            raise ValueError("File too short to analyze")
        actual_resolution = 1.0 / (frames_needed / fr)
        raw = wf.readframes(frames_needed)

    check_cancel()
    report(0.15, "Mixing to baseband...")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    i = samples[0::2]
    q = samples[1::2]
    iq = (i + 1j * q).astype(np.complex64)
    n = len(iq)
    del samples

    offset_from_center = target_freq - center_freq
    t = np.arange(n, dtype=np.float64) / fr
    mixer = np.exp(-1j * 2 * np.pi * offset_from_center * t).astype(np.complex64)
    sig = iq * mixer
    del iq, mixer

    check_cancel()
    report(0.3, "Decimating...")
    target_rate = max(20.0, span_hz * 8)
    current_rate = float(fr)
    stage = 0
    n_stages_est = max(1, int(np.ceil(np.log(current_rate / target_rate) / np.log(10))))
    while current_rate / target_rate > 1.5:
        check_cancel()
        factor = min(10, int(current_rate // target_rate))
        if factor < 2:
            break
        sig = scipy_decimate(sig, factor, ftype="iir", zero_phase=True)
        current_rate = current_rate / factor
        stage += 1
        report(0.3 + 0.5 * min(1.0, stage / n_stages_est), f"Decimating... ({current_rate:,.0f} Hz)")

    check_cancel()
    report(0.85, "Computing spectrum...")
    window = np.blackman(len(sig)) if len(sig) > 1 else np.ones(len(sig))
    windowed = sig * window
    pad_factor = 4
    nfft = max(len(windowed), 1) * pad_factor
    spec = np.fft.fftshift(np.fft.fft(windowed, n=nfft))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / current_rate))
    mag_db = 20 * np.log10(np.abs(spec) + 1e-9)

    mask = (freqs >= -span_hz) & (freqs <= span_hz)
    freqs_span = freqs[mask]
    mag_db_span = mag_db[mask]
    if len(freqs_span) == 0:
        raise ValueError("Span too narrow for the achieved resolution")
    peak_idx = int(np.argmax(mag_db_span))
    peak_freq = float(freqs_span[peak_idx])
    suggested_shift = -peak_freq

    report(1.0, "Done")
    return {
        "freqs": freqs_span,
        "mag_db": mag_db_span,
        "peak_freq": peak_freq,
        "suggested_shift_hz": suggested_shift,
        "actual_resolution_hz": actual_resolution,
        "decimated_rate": current_rate,
        "analyzed_seconds": n / fr,
    }


# ----------------------------------------------------------------------
# Processing core (unchanged DSP, wrapped for progress reporting)
# ----------------------------------------------------------------------
class Cancelled(Exception):
    pass


def find_data_chunk(file_path):
    """Walk the RIFF chunk list and return (data_offset, data_size) of the
    'data' chunk's payload, or None if absent."""
    with open(file_path, "rb") as f:
        if f.read(4) != b"RIFF":
            return None
        f.read(4)
        if f.read(4) != b"WAVE":
            return None
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                return None
            chunk_id, chunk_size = struct.unpack("<4sI", hdr)
            if chunk_id == b"data":
                return f.tell(), chunk_size
            f.seek(chunk_size + (chunk_size % 2), 1)


def process_file(file_p: Path, out_file_p: Path, shift_hz: float,
                  chunk_sec: float, log, cancel_event):
    """Shift one WAV file's I/Q payload by shift_hz (generator yielding
    progress 0..1). The output is built as '<name>.part' and only renamed
    to its final name on success, so an interrupted or failed run never
    leaves a truncated file that a re-run would skip as 'already exists'.
    The copy is streamed, so file size is not limited by RAM."""

    loc = find_data_chunk(file_p)
    if loc is None:
        log("  [skip] no 'data' chunk found in header", "warn")
        return False
    data_start, _data_size = loc

    with wave.open(str(file_p), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()

        if nchannels != 2 or sampwidth != 2:
            log(f"  [skip] not 16-bit 2-channel PCM "
                f"({nchannels}ch / {sampwidth * 8}-bit)", "warn")
            return False

        part_p = out_file_p.with_name(out_file_p.name + ".part")
        try:
            # Copy original (headers, auxi chunk, everything) in 4 MB blocks
            with open(file_p, "rb") as f_in, open(part_p, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out, 4 * 1024 * 1024)

            chunk_frames = max(1, int(framerate * chunk_sec))
            processed_frames = 0

            with open(part_p, "r+b") as f_out:
                f_out.seek(data_start)

                while processed_frames < nframes:
                    if cancel_event.is_set():
                        raise Cancelled()

                    frames_to_read = min(chunk_frames, nframes - processed_frames)
                    raw_bytes = wf.readframes(frames_to_read)
                    if not raw_bytes:
                        break
                    frames_to_read = len(raw_bytes) // 4

                    data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
                    i = data[0::2]
                    q = data[1::2]
                    iq_complex = i + 1j * q

                    frame_indices = np.arange(
                        processed_frames, processed_frames + frames_to_read,
                        dtype=np.float64,
                    )
                    t = frame_indices / float(framerate)
                    rotator = np.exp(1j * 2 * np.pi * shift_hz * t).astype(np.complex64)
                    shifted_complex = iq_complex * rotator

                    shifted_pcm = np.empty((frames_to_read * 2,), dtype=np.int16)
                    shifted_pcm[0::2] = np.clip(np.real(shifted_complex), -32768, 32767).astype(np.int16)
                    shifted_pcm[1::2] = np.clip(np.imag(shifted_complex), -32768, 32767).astype(np.int16)

                    f_out.write(shifted_pcm.tobytes())
                    processed_frames += frames_to_read

                    yield processed_frames / nframes

            os.replace(part_p, out_file_p)
        except BaseException:
            try:
                part_p.unlink()
            except OSError:
                pass
            raise

    return True


# ----------------------------------------------------------------------
# Styled widgets helpers
# ----------------------------------------------------------------------
def styled_button(parent, text, command, primary=False, small=False):
    btn = tk.Button(
        parent, text=text, command=command,
        font=SANS_FONT_SM if small else SANS_FONT,
        relief="flat", bd=0, cursor="hand2",
        padx=13, pady=6 if not small else 4,
        activebackground=AMBER_HOVER if primary else "#1f242a",
        activeforeground="#1a1305" if primary else TEXT,
    )
    if primary:
        btn.configure(bg=AMBER, fg="#1a1305")
    else:
        btn.configure(bg=PANEL_RAISED, fg=TEXT,
                       highlightbackground=BORDER, highlightthickness=1)

    def set_disabled(disabled):
        if disabled:
            btn.configure(state="disabled",
                          bg=AMBER_DIM if primary else PANEL_RAISED,
                          fg="#4a3a17" if primary else TEXT_FAINT)
        else:
            btn.configure(state="normal",
                          bg=AMBER if primary else PANEL_RAISED,
                          fg="#1a1305" if primary else TEXT)

    btn.set_disabled = set_disabled
    return btn


def panel_title(parent, text):
    return tk.Label(parent, text=text, font=("Segoe UI", 9, "bold"),
                     fg=TEXT_DIM, bg=parent["bg"], anchor="w")


# ----------------------------------------------------------------------
# Readme content
# ----------------------------------------------------------------------
README_TEXT = """IQ SHIFTER — WHAT IT DOES AND WHY

WHAT THIS IS FOR
-----------------
SDRuno can record a raw I/Q baseband stream to a 16-bit stereo WAV file
(left channel = I, right channel = Q). That stream represents everything
the SDR received in a band around its tuned center frequency, still in
complex form — nothing has been demodulated yet.

If the SDR's local oscillator (LO) is off by even a fraction of a Hertz
(clock drift, PPM error, a deliberately offset tuning to dodge a
carrier, etc.), every signal in that recording sits at the wrong
frequency by that same fixed amount. This tool corrects that: it shifts
the *entire* complex baseband recording up or down by a constant
frequency offset, in bulk, across a folder of WAV files, without
touching anything else in the file (bit depth, headers, aux chunks,
sample rate all stay identical).

It does not change playback speed, do FM/AM demodulation, resample, or
alter magnitude/loudness. It performs exactly one operation: a
frequency translation of the complex signal.


THE MATH
--------
Each stereo frame in the file is one complex baseband sample:

    z[n] = I[n] + j*Q[n]

To shift a complex signal in frequency by a fixed amount f0 (in Hz),
you multiply every sample by a unit-magnitude complex exponential
(a "phasor") rotating at that rate:

    z_shifted[n] = z[n] * exp(j * 2*pi * f0 * t[n])

where t[n] = n / fs (fs = sample rate, n = absolute sample index since
the start of the file — not since the start of the current chunk).

This is the complex/quadrature equivalent of an SSB mixer: multiplying
by a pure rotating phasor moves every frequency component of z[n] by
exactly f0, with no image and no distortion, because the phasor itself
has energy at only one frequency (f0) instead of two (+f0 and -f0, as
a real cosine would produce). That's the whole reason the recording
needs to be complex (I/Q) rather than a single real channel — this
trick only works cleanly on quadrature data.

Positive f0 shifts everything up in frequency; negative f0 shifts
everything down.


THE CARRIER CALCULATOR
-----------------------
In practice you rarely know f0 directly — what you actually know is
a carrier that should be sitting at an exact, known frequency (a
time standard, a broadcast pilot, a reference tone you injected) and
where it's actually showing up in your capture instead. The Carrier
Calculator panel does that subtraction for you:

    f0 = target_frequency - observed_frequency

e.g. a carrier that should be exactly 909,000 Hz but is showing at
909,000.126 Hz needs f0 = -0.126 Hz.

Note this Hz figure is the total residual offset at that specific
tuned frequency in that specific capture. It isn't necessarily a
fixed "ppm of the receiver's clock" you can carry over to other
frequencies or sessions — RSP-series receivers in particular add a
tuning-dependent Fractional-N synthesizer resolution error on top of
the reference clock's own ppm, so the same nominal setup can show a
different Hz offset at a different tuned frequency, or even on a
different day. Treat each computed shift as specific to the file(s)
it was measured against.


WHY PHASE STAYS CONTINUOUS ACROSS CHUNKS
-----------------------------------------
The file is processed in ~5 second chunks to keep memory use low on
long recordings, but t[n] is always computed from the *absolute*
sample index in the whole file, not reset to zero at the start of each
chunk. If it were reset per chunk, the phasor's phase would jump at
every chunk boundary and you'd hear/see a click or discontinuity every
5 seconds. Using the absolute index keeps the rotation perfectly
continuous, as if the whole file were processed in one pass.


STEP BY STEP, PER FILE
-----------------------
1. The original file is copied byte-for-byte to the output folder
   first. This preserves the WAV header and any non-audio chunks
   SDRuno writes (e.g. auxi/metadata chunks with timestamp/frequency
   info) exactly as they were.
2. The tool locates the 'data' sub-chunk (the actual sample payload)
   inside that copy.
3. It re-opens the source file for reading with Python's wave module,
   reads it in chunks, and for each chunk:
     - splits interleaved int16 samples into I and Q
     - builds the complex signal z = I + jQ
     - multiplies by the rotating phasor exp(j*2*pi*f0*t)
     - splits the rotated complex result back into I/Q
     - clips to the int16 range (-32768..32767) as a safety net —
       in practice a pure rotation doesn't change magnitude, so this
       almost never triggers, but it guards against any edge-case
       overflow from rounding
   and writes the result directly over the corresponding bytes in the
   output file's data chunk.
4. Files already present in the output folder are skipped, so you can
   re-run a batch after adding new recordings without redoing old
   ones.


THE PREVIEW WINDOW (FINDING THE SHIFT YOURSELF)
-------------------------------------------------
Selecting a file from the FILES list and clicking Preview opens a
window that finds your residual offset directly from the recording,
without needing a second reference tool.

A raw I/Q WAV has no absolute frequency reference on its own -- 0 Hz
in the file is just wherever the SDR was tuned during capture. To
work with real frequencies, the tool needs to know that tuned center
frequency. Many SDRuno-format WAV files store it automatically in a
hidden 'auxi' metadata chunk (the same one Carrier Sleuth and
WavViewDX read); when present, it's auto-filled and marked "detected
from file". It's always editable -- if a file doesn't have it, or the
detected value looks wrong, just type the correct one in.

Given a target carrier frequency, a span, and a resolution:
1. The tool computes how far that carrier should be from the file's
   center frequency, and how many seconds of audio are needed to hit
   the requested resolution (resolution = 1 / seconds analyzed).
2. It reads that many seconds from the start of the file, digitally
   mixes the signal so the *expected* carrier position lands exactly
   on 0 Hz, then decimates (filters and downsamples) it down to a
   rate just wide enough for the requested span. This is a "zoom
   FFT": getting sub-0.1 Hz resolution directly from a multi-MHz-wide
   recording would need an FFT with hundreds of millions of points;
   decimating first makes the same resolution achievable from a
   short FFT on a much slower, narrowband copy of the signal.
3. The resulting narrowband spectrum is plotted across the requested
   span. Where the actual carrier's peak lands relative to 0 Hz *is*
   the residual offset -- read directly off the plot, or use "Send
   to Shift field" to copy the exact correction into the main window.

A peak sitting outside the plotted span means the real offset is
larger than what you asked to look at -- widen the span and rebuild.


REQUIREMENTS AND LIMITS
------------------------
- Input must be 16-bit, 2-channel (stereo) PCM WAV — exactly the
  format SDRuno writes for raw I/Q capture. Anything else (mono,
  24/32-bit, non-PCM) is skipped with a note in the log.
- The shift value is a single constant offset applied uniformly across
  the whole file — it corrects a fixed LO/PPM-type error, not a
  drifting one.
- Typical correction values are small (well under 1 Hz), but the
  slider allows up to +/-5 Hz for larger deliberate offsets; type a
  larger value directly into the field if you ever need more.
"""


# ----------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------
class IQShifterApp:
    MIN_SHIFT, MAX_SHIFT = -5.0, 5.0

    def __init__(self, root):
        self.root = root
        self.cfg = load_config()
        self.cancel_event = threading.Event()
        self.worker = None
        self.msg_queue = queue.Queue()
        self.processing = False

        self.input_dir = tk.StringVar(value=self.cfg["input_folder"])
        self.output_dir = tk.StringVar(value=self.cfg["output_folder"])
        self.shift_str = tk.StringVar(value=self.cfg["frequency_shift_hz"])
        self.reference_freq_str = tk.StringVar(value=self.cfg.get("reference_freq_hz", ""))
        self.observed_freq_str = tk.StringVar(value="")

        self._build_ui()
        self._refresh_info_strip()
        self.root.after(80, self._poll_queue)

    # ---------------- UI construction ----------------
    def _build_ui(self):
        self.root.title("IQ Shifter \u2014 Receiver offset correction")
        self.root.configure(bg=BG)
        self.root.geometry("1020x850")
        self.root.minsize(880, 760)

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Amber.Horizontal.TProgressbar",
                         troughcolor=PANEL_SUNK, background=AMBER,
                         bordercolor=PANEL_SUNK, lightcolor=AMBER, darkcolor=AMBER)
        style.configure("Bench.Horizontal.TScale", background=PANEL_SUNK)

        app = tk.Frame(self.root, bg=BG)
        app.pack(fill="both", expand=True)

        # ---- Header ----
        header = tk.Frame(app, bg=PANEL, bd=0, highlightthickness=1,
                           highlightbackground=BORDER)
        header.pack(fill="x")
        inner = tk.Frame(header, bg=PANEL)
        inner.pack(fill="x", padx=16, pady=10)

        tk.Label(inner, text="IQ SHIFTER", font=TITLE_FONT, fg=TEXT, bg=PANEL
                 ).pack(side="left")
        tk.Label(inner, text="  \u2014 Receiver offset correction",
                 font=("Segoe UI", 10), fg=TEXT_FAINT, bg=PANEL).pack(side="left")

        self.start_btn = styled_button(inner, "Run", self._start_clicked, primary=True)
        self.start_btn.pack(side="right")
        self.cancel_btn = styled_button(inner, "Cancel", self._cancel_clicked, small=False)
        self.cancel_btn.pack(side="right", padx=(0, 8))
        self.cancel_btn.set_disabled(True)
        styled_button(inner, "Readme", self._open_readme).pack(side="right", padx=(0, 8))

        # ---- Info strip ----
        self.info_strip = tk.Label(app, text="", font=MONO_FONT_SM, fg=TEXT_DIM,
                                    bg=PANEL_SUNK, anchor="w", justify="left",
                                    padx=16, pady=7)
        self.info_strip.pack(fill="x")
        tk.Frame(app, bg=BORDER_SOFT, height=1).pack(fill="x")

        # ---- Folder panel ----
        folder_panel = tk.Frame(app, bg=BG, padx=16, pady=12)
        folder_panel.pack(fill="x")

        self._folder_row(folder_panel, "INPUT FOLDER", self.input_dir, self._pick_input)
        self._folder_row(folder_panel, "OUTPUT FOLDER", self.output_dir, self._pick_output,
                          top_pad=10)

        # ---- Log console + file list (side by side) ----
        mid_wrap = tk.Frame(app, bg=BG, padx=16)
        mid_wrap.pack(fill="both", expand=True)

        console_wrap = tk.Frame(mid_wrap, bg=BG)
        console_wrap.pack(side="left", fill="both", expand=True)
        panel_title(console_wrap, "LOG").pack(anchor="w", pady=(4, 4))

        console_frame = tk.Frame(console_wrap, bg="#0a0c0e", highlightthickness=1,
                                  highlightbackground=BORDER_SOFT)
        console_frame.pack(fill="both", expand=True)

        self.log_text = tk.Text(console_frame, bg="#0a0c0e", fg=TEXT_DIM,
                                 font=MONO_FONT_SM, relief="flat", wrap="none",
                                 height=8, padx=10, pady=8, insertbackground=TEXT)
        self.log_text.pack(side="left", fill="both", expand=True)
        scrollbar = tk.Scrollbar(console_frame, command=self.log_text.yview,
                                  bg=PANEL, troughcolor=PANEL_SUNK)
        scrollbar.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=scrollbar.set, state="disabled")
        self.log_text.tag_configure("info", foreground=TEXT_DIM)
        self.log_text.tag_configure("amber", foreground=AMBER)
        self.log_text.tag_configure("green", foreground=GREEN)
        self.log_text.tag_configure("warn", foreground="#d9a441")
        self.log_text.tag_configure("err", foreground=RED)

        # -- file list panel --
        files_wrap = tk.Frame(mid_wrap, bg=BG)
        files_wrap.pack(side="left", fill="y", padx=(12, 0))
        files_header = tk.Frame(files_wrap, bg=BG)
        files_header.pack(fill="x", pady=(4, 4))
        panel_title(files_header, "FILES").pack(side="left")
        self.preview_btn = styled_button(files_header, "Preview", self._open_preview_window, small=True)
        self.preview_btn.pack(side="right")

        files_frame = tk.Frame(files_wrap, bg="#0a0c0e", highlightthickness=1,
                                highlightbackground=BORDER_SOFT, width=260)
        files_frame.pack(fill="both", expand=True)
        files_frame.pack_propagate(False)

        self.file_listbox = tk.Listbox(
            files_frame, bg="#0a0c0e", fg=TEXT_DIM, font=MONO_FONT_SM,
            relief="flat", selectmode="browse", activestyle="none",
            selectbackground=AMBER_DIM, selectforeground=TEXT,
            highlightthickness=0, bd=0)
        self.file_listbox.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=6)
        files_sb = tk.Scrollbar(files_frame, command=self.file_listbox.yview,
                                 bg=PANEL, troughcolor=PANEL_SUNK)
        files_sb.pack(side="right", fill="y")
        self.file_listbox.configure(yscrollcommand=files_sb.set)

        # ---- Progress bar ----
        prog_wrap = tk.Frame(app, bg=BG, padx=16)
        prog_wrap.pack(fill="x", pady=(8, 4))
        self.progress = ttk.Progressbar(prog_wrap, style="Amber.Horizontal.TProgressbar",
                                         maximum=1000)
        self.progress.pack(fill="x")
        self.status_label = tk.Label(prog_wrap, text="Idle", font=MONO_FONT_SM,
                                      fg=TEXT_FAINT, bg=BG, anchor="w")
        self.status_label.pack(fill="x", pady=(4, 0))

        # ---- Shift panel ----
        shift_panel = tk.Frame(app, bg=PANEL_SUNK, highlightthickness=1,
                                highlightbackground=BORDER, padx=16, pady=12)
        shift_panel.pack(fill="x")

        top_row = tk.Frame(shift_panel, bg=PANEL_SUNK)
        top_row.pack(fill="x")
        panel_title(top_row, "FREQUENCY SHIFT").pack(side="left")

        readout_group = tk.Frame(top_row, bg=PANEL_SUNK)
        readout_group.pack(side="right")
        hz_row = tk.Frame(readout_group, bg=PANEL_SUNK)
        hz_row.pack(anchor="e")
        tk.Label(hz_row, text="shift", font=("Segoe UI", 9), fg=TEXT_FAINT,
                 bg=PANEL_SUNK).pack(side="left", padx=(0, 6))
        self.shift_readout = tk.Label(hz_row, text="", font=MONO_FONT_LG,
                                       fg=AMBER, bg=PANEL_SUNK)
        self.shift_readout.pack(side="left")
        tk.Label(hz_row, text="Hz", font=("Segoe UI", 10), fg=TEXT_DIM,
                 bg=PANEL_SUNK).pack(side="left", padx=(4, 0))

        slider_row = tk.Frame(shift_panel, bg=PANEL_SUNK)
        slider_row.pack(fill="x", pady=(10, 0))

        self.shift_entry = tk.Entry(slider_row, textvariable=self.shift_str,
                                     font=MONO_FONT, width=9, bg=PANEL_RAISED, fg=TEXT,
                                     insertbackground=TEXT, relief="flat",
                                     highlightthickness=1, highlightbackground=BORDER,
                                     justify="right")
        self.shift_entry.pack(side="left", ipady=4, padx=(0, 12))
        self.shift_entry.bind("<Return>", lambda e: self._on_entry_commit())
        self.shift_entry.bind("<FocusOut>", lambda e: self._on_entry_commit())

        self.slider_var = tk.DoubleVar(value=self._safe_float(self.shift_str.get(), 0.0))
        self.slider = tk.Scale(
            slider_row, from_=self.MIN_SHIFT, to=self.MAX_SHIFT,
            orient="horizontal", variable=self.slider_var,
            resolution=0.001, showvalue=False, bg=PANEL_SUNK, fg=TEXT,
            troughcolor=BORDER, highlightthickness=0, bd=0,
            activebackground=AMBER, sliderrelief="flat", sliderlength=16,
            command=self._on_slider_move,
        )
        self.slider.pack(side="left", fill="x", expand=True)

        tick_row = tk.Frame(shift_panel, bg=PANEL_SUNK)
        tick_row.pack(fill="x")
        for v in (self.MIN_SHIFT, self.MIN_SHIFT / 2, 0, self.MAX_SHIFT / 2, self.MAX_SHIFT):
            tk.Label(tick_row, text=f"{v:g}", font=MONO_FONT_SM, fg=TEXT_FAINT,
                     bg=PANEL_SUNK).pack(side="left", expand=True)

        nudge_row = tk.Frame(shift_panel, bg=PANEL_SUNK)
        nudge_row.pack(fill="x", pady=(10, 0))
        for label, delta in [("-1", -1), ("-0.1", -0.1), ("-0.01", -0.01), ("-0.001", -0.001),
                              ("+0.001", 0.001), ("+0.01", 0.01), ("+0.1", 0.1), ("+1", 1)]:
            b = styled_button(nudge_row, label, lambda d=delta: self._nudge(d), small=True)
            b.pack(side="left", padx=(0, 6))
        styled_button(nudge_row, "Reset", lambda: self._set_shift(0.0), small=True).pack(side="left", padx=(6, 0))

        hint = ("Positive shift moves the signal up in frequency, negative moves it "
                "down. Files already present in the output folder are skipped.")
        tk.Label(shift_panel, text=hint, font=("Segoe UI", 8), fg=TEXT_FAINT,
                 bg=PANEL_SUNK, wraplength=700, justify="left").pack(
            fill="x", pady=(10, 0))

        # ---- Carrier calculator panel ----
        calc_panel = tk.Frame(app, bg=PANEL, highlightthickness=1,
                               highlightbackground=BORDER, padx=16, pady=12)
        calc_panel.pack(fill="x")
        panel_title(calc_panel, "CARRIER CALCULATOR").pack(anchor="w")

        calc_hint = ("Know the true carrier frequency and what it's showing as in your "
                     "capture? Fill both in and compute the exact shift needed instead "
                     "of dialing it in by hand. Accepts plain (909000.180) or grouped "
                     "notation (909.000.180 / 909.000,180 / 909,000.180).")
        tk.Label(calc_panel, text=calc_hint, font=("Segoe UI", 8), fg=TEXT_FAINT,
                 bg=PANEL, wraplength=700, justify="left").pack(fill="x", pady=(4, 8))

        calc_row = tk.Frame(calc_panel, bg=PANEL)
        calc_row.pack(fill="x")

        target_col = tk.Frame(calc_row, bg=PANEL)
        target_col.pack(side="left", padx=(0, 12))
        tk.Label(target_col, text="Target / true carrier (Hz)", font=("Segoe UI", 8),
                 fg=TEXT_FAINT, bg=PANEL, anchor="w").pack(anchor="w")
        target_entry = tk.Entry(target_col, textvariable=self.reference_freq_str,
                                 font=MONO_FONT, width=14, bg=PANEL_RAISED, fg=TEXT,
                                 insertbackground=TEXT, relief="flat",
                                 highlightthickness=1, highlightbackground=BORDER)
        target_entry.pack(ipady=4, pady=(2, 0))

        observed_col = tk.Frame(calc_row, bg=PANEL)
        observed_col.pack(side="left", padx=(0, 12))
        tk.Label(observed_col, text="Observed in capture (Hz)", font=("Segoe UI", 8),
                 fg=TEXT_FAINT, bg=PANEL, anchor="w").pack(anchor="w")
        observed_entry = tk.Entry(observed_col, textvariable=self.observed_freq_str,
                                   font=MONO_FONT, width=14, bg=PANEL_RAISED, fg=TEXT,
                                   insertbackground=TEXT, relief="flat",
                                   highlightthickness=1, highlightbackground=BORDER)
        observed_entry.pack(ipady=4, pady=(2, 0))
        observed_entry.bind("<Return>", lambda e: self._compute_shift_from_carrier())

        btn_col = tk.Frame(calc_row, bg=PANEL)
        btn_col.pack(side="left")
        tk.Label(btn_col, text="", font=("Segoe UI", 8), bg=PANEL).pack(anchor="w")
        styled_button(btn_col, "Compute Shift \u2192", self._compute_shift_from_carrier
                      ).pack(pady=(2, 0))

        self._refresh_shift_readout()
        self._log("Ready. Select input/output folders and a shift, then Run.", "info")

    def _open_readme(self):
        win = tk.Toplevel(self.root)
        win.title("IQ Shifter — Readme")
        win.configure(bg=BG)
        win.geometry("680x600")
        win.minsize(480, 400)

        header = tk.Frame(win, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        header.pack(fill="x")
        tk.Label(header, text="README — how the shift works", font=TITLE_FONT,
                 fg=TEXT, bg=PANEL, anchor="w", padx=14, pady=10).pack(fill="x")

        body = tk.Frame(win, bg=BG, padx=14, pady=12)
        body.pack(fill="both", expand=True)

        text_frame = tk.Frame(body, bg="#0a0c0e", highlightthickness=1,
                               highlightbackground=BORDER_SOFT)
        text_frame.pack(fill="both", expand=True)

        txt = tk.Text(text_frame, bg="#0a0c0e", fg=TEXT, font=MONO_FONT_SM,
                       relief="flat", wrap="word", padx=14, pady=12,
                       insertbackground=TEXT)
        txt.pack(side="left", fill="both", expand=True)
        sb = tk.Scrollbar(text_frame, command=txt.yview, bg=PANEL, troughcolor=PANEL_SUNK)
        sb.pack(side="right", fill="y")
        txt.configure(yscrollcommand=sb.set)

        txt.tag_configure("heading", foreground=AMBER, font=("Consolas", 10, "bold"))
        for line in README_TEXT.split("\n"):
            if line and (set(line) <= {"-"} or line.isupper()):
                txt.insert("end", line + "\n", "heading")
            else:
                txt.insert("end", line + "\n")
        txt.configure(state="disabled")

        styled_button(body, "Close", win.destroy).pack(anchor="e", pady=(10, 0))

    # ---------------- carrier preview window ----------------
    def _open_preview_window(self):
        sel = self.file_listbox.curselection()
        if not sel or not getattr(self, "_current_files", None):
            messagebox.showinfo("Preview", "Select a file from the list first.")
            return
        file_path = self._current_files[sel[0]]

        win = tk.Toplevel(self.root)
        win.title(f"Preview \u2014 {file_path.name}")
        win.configure(bg=BG)
        win.geometry("720x680")
        win.minsize(600, 560)

        state = {
            "cancel_event": threading.Event(),
            "queue": queue.Queue(),
            "result": None,
            "running": False,
        }

        header = tk.Frame(win, bg=PANEL, highlightthickness=1, highlightbackground=BORDER)
        header.pack(fill="x")
        tk.Label(header, text=file_path.name, font=TITLE_FONT, fg=TEXT, bg=PANEL,
                 anchor="w", padx=14, pady=10).pack(fill="x")

        body = tk.Frame(win, bg=BG, padx=14, pady=12)
        body.pack(fill="both", expand=True)

        # -- controls row --
        controls = tk.Frame(body, bg=PANEL_SUNK, highlightthickness=1,
                             highlightbackground=BORDER, padx=12, pady=10)
        controls.pack(fill="x")

        detected_center = read_auxi_center_freq(file_path)
        center_var = tk.StringVar(value=f"{detected_center:.3f}" if detected_center else "")
        target_var = tk.StringVar(value="")
        span_var = tk.StringVar(value="2.5")
        res_var = tk.StringVar(value="0.05")

        def labeled_entry(parent, label, var, width=12):
            col = tk.Frame(parent, bg=PANEL_SUNK)
            col.pack(side="left", padx=(0, 14))
            tk.Label(col, text=label, font=("Segoe UI", 8), fg=TEXT_FAINT,
                     bg=PANEL_SUNK, anchor="w").pack(anchor="w")
            e = tk.Entry(col, textvariable=var, font=MONO_FONT, width=width,
                         bg=PANEL_RAISED, fg=TEXT, insertbackground=TEXT,
                         relief="flat", highlightthickness=1, highlightbackground=BORDER)
            e.pack(ipady=4, pady=(2, 0))
            return e

        row1 = tk.Frame(controls, bg=PANEL_SUNK)
        row1.pack(fill="x")
        center_entry = labeled_entry(row1, "Recording center freq (Hz)", center_var, width=14)
        target_entry = labeled_entry(row1, "Carrier to inspect (Hz)", target_var, width=14)

        detect_label = tk.Label(
            row1,
            text=("detected from file" if detected_center else "not detected \u2014 enter manually"),
            font=("Segoe UI", 8), fg=(GREEN if detected_center else "#d9a441"), bg=PANEL_SUNK)
        detect_label.pack(side="left", anchor="s", pady=(0, 6))

        row2 = tk.Frame(controls, bg=PANEL_SUNK)
        row2.pack(fill="x", pady=(10, 0))
        labeled_entry(row2, "Span (\u00b1 Hz)", span_var, width=8)
        labeled_entry(row2, "Resolution (Hz/bin)", res_var, width=8)

        duration_label = tk.Label(row2, text="", font=("Segoe UI", 8), fg=TEXT_FAINT,
                                   bg=PANEL_SUNK, anchor="w")
        duration_label.pack(side="left", anchor="s", pady=(0, 6), padx=(6, 0))

        def refresh_duration_estimate(*_args):
            res = self._safe_float(res_var.get(), None)
            if res and res > 0:
                secs = 1.0 / res
                duration_label.configure(text=f"needs ~{secs:,.1f} s of the file")
            else:
                duration_label.configure(text="")

        res_var.trace_add("write", refresh_duration_estimate)
        refresh_duration_estimate()

        build_row = tk.Frame(controls, bg=PANEL_SUNK)
        build_row.pack(fill="x", pady=(10, 0))
        build_btn = styled_button(build_row, "Build Preview", lambda: start_build(), primary=True)
        build_btn.pack(side="left")
        status_label = tk.Label(build_row, text="Idle", font=MONO_FONT_SM, fg=TEXT_FAINT,
                                 bg=PANEL_SUNK, anchor="w")
        status_label.pack(side="left", padx=(12, 0))

        progress = ttk.Progressbar(controls, style="Amber.Horizontal.TProgressbar", maximum=1000)
        progress.pack(fill="x", pady=(8, 0))

        # -- plot area --
        plot_wrap = tk.Frame(body, bg=BG)
        plot_wrap.pack(fill="both", expand=True, pady=(12, 0))
        canvas = tk.Canvas(plot_wrap, bg="#0a0c0e", highlightthickness=1,
                            highlightbackground=BORDER_SOFT)
        canvas.pack(fill="both", expand=True)

        # -- result row --
        result_row = tk.Frame(body, bg=BG)
        result_row.pack(fill="x", pady=(10, 0))
        result_label = tk.Label(result_row, text="No preview built yet.", font=MONO_FONT,
                                 fg=TEXT_DIM, bg=BG, anchor="w")
        result_label.pack(side="left")
        send_btn = styled_button(result_row, "Send to Shift field \u2192",
                                  lambda: send_to_shift(), primary=True)
        send_btn.pack(side="right")
        send_btn.set_disabled(True)

        def draw_plot(res):
            canvas.delete("all")
            w = canvas.winfo_width() or 640
            h = canvas.winfo_height() or 300
            pad_l, pad_r, pad_t, pad_b = 55, 15, 15, 25
            plot_w = max(10, w - pad_l - pad_r)
            plot_h = max(10, h - pad_t - pad_b)

            freqs = res["freqs"]
            mags = res["mag_db"]
            span_hz = self._safe_float(span_var.get(), 2.5)
            fmin, fmax = -span_hz, span_hz
            mmin, mmax = float(np.min(mags)), float(np.max(mags))
            if mmax - mmin < 1e-6:
                mmax = mmin + 1.0

            def xf(freq):
                return pad_l + (freq - fmin) / (fmax - fmin) * plot_w

            def yf(mag):
                return pad_t + (1 - (mag - mmin) / (mmax - mmin)) * plot_h

            # gridlines + axis labels
            for frac in (0, 0.25, 0.5, 0.75, 1.0):
                fx = fmin + frac * (fmax - fmin)
                x = xf(fx)
                canvas.create_line(x, pad_t, x, pad_t + plot_h, fill=BORDER_SOFT)
                canvas.create_text(x, pad_t + plot_h + 12, text=f"{fx:+.2f}",
                                    fill=TEXT_FAINT, font=MONO_FONT_SM)
            canvas.create_text(pad_l + plot_w / 2, h - 4, text="Hz from target",
                                fill=TEXT_FAINT, font=("Segoe UI", 8))

            # zero line (expected position)
            x0 = xf(0.0)
            canvas.create_line(x0, pad_t, x0, pad_t + plot_h, fill=TEXT_DIM, dash=(3, 3))

            # trace
            points = []
            for f, m in zip(freqs, mags):
                points.append(xf(f))
                points.append(yf(m))
            if len(points) >= 4:
                canvas.create_line(*points, fill=AMBER, width=1.5, smooth=False)

            # peak marker
            peak_x = xf(res["peak_freq"])
            peak_y = yf(float(np.max(mags)))
            canvas.create_oval(peak_x - 4, peak_y - 4, peak_x + 4, peak_y + 4,
                                outline=GREEN, width=2)

        def poll():
            try:
                while True:
                    kind, payload = state["queue"].get_nowait()
                    if kind == "progress":
                        frac, msg = payload
                        progress["value"] = max(0, min(1000, frac * 1000))
                        status_label.configure(text=msg)
                    elif kind == "done":
                        state["running"] = False
                        state["result"] = payload
                        build_btn.set_disabled(False)
                        status_label.configure(text="Done")
                        send_btn.set_disabled(False)
                        peak = payload["peak_freq"]
                        suggested = payload["suggested_shift_hz"]
                        result_label.configure(
                            text=(f"Peak at {peak:+.4f} Hz from target  \u2192  "
                                  f"suggested shift: {suggested:+.4f} Hz   "
                                  f"(resolution {payload['actual_resolution_hz']:.4f} Hz, "
                                  f"{payload['analyzed_seconds']:.1f}s analyzed)"))
                        draw_plot(payload)
                    elif kind == "error":
                        state["running"] = False
                        build_btn.set_disabled(False)
                        status_label.configure(text="Error")
                        messagebox.showerror("Preview", str(payload))
            except queue.Empty:
                pass
            if win.winfo_exists():
                win.after(80, poll)

        def start_build():
            if state["running"]:
                return
            center = self._parse_carrier_freq(center_var.get())
            target = self._parse_carrier_freq(target_var.get())
            span_hz = self._safe_float(span_var.get(), None)
            res_hz = self._safe_float(res_var.get(), None)
            if center is None:
                messagebox.showerror("Preview", "Enter the recording's center frequency.")
                return
            if target is None:
                messagebox.showerror("Preview", "Enter the carrier frequency to inspect.")
                return
            if not span_hz or span_hz <= 0:
                messagebox.showerror("Preview", "Span must be a positive number of Hz.")
                return
            if not res_hz or res_hz <= 0:
                messagebox.showerror("Preview", "Resolution must be a positive number of Hz.")
                return

            state["running"] = True
            state["cancel_event"].clear()
            build_btn.set_disabled(True)
            send_btn.set_disabled(True)
            status_label.configure(text="Starting...")
            progress["value"] = 0

            def worker():
                try:
                    result = build_carrier_preview(
                        file_path, center, target, span_hz, res_hz,
                        progress_cb=lambda frac, msg: state["queue"].put(("progress", (frac, msg))),
                        cancel_event=state["cancel_event"],
                    )
                    state["queue"].put(("done", result))
                except PreviewCancelled:
                    state["queue"].put(("error", "Cancelled."))
                except Exception as e:
                    state["queue"].put(("error", str(e)))

            threading.Thread(target=worker, daemon=True).start()

        def send_to_shift():
            if state["result"] is None:
                return
            self._set_shift(state["result"]["suggested_shift_hz"])
            win.lift()

        def on_close():
            state["cancel_event"].set()
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", on_close)
        poll()

    def _folder_row(self, parent, label, var, command, top_pad=0):
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=(top_pad, 0))
        panel_title(row, label).pack(anchor="w")
        sub = tk.Frame(row, bg=BG)
        sub.pack(fill="x", pady=(4, 0))
        path_label = tk.Label(sub, textvariable=var, font=MONO_FONT_SM, fg=TEXT,
                               bg=PANEL_RAISED, anchor="w", padx=8, pady=6,
                               highlightthickness=1, highlightbackground=BORDER)
        path_label.pack(side="left", fill="x", expand=True)
        styled_button(sub, "Browse\u2026", command, small=True).pack(side="left", padx=(8, 0))

    # ---------------- helpers ----------------
    @staticmethod
    def _safe_float(s, default):
        try:
            return float(s)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _parse_carrier_freq(s):
        """Parse an absolute carrier/target frequency, tolerant of both plain
        notation (909000.180) and grouped notation using either convention:
        European (909.000,180 or 909.000.180 -- period=thousands,
        comma/last-period=decimal) or US-grouped (909,000.180). A bare
        single separator with a 1-3 digit integer part and exactly 3 digits
        after it (e.g. "909.000") is ambiguous between "909.0" and "909000";
        since carrier frequencies in this tool are always well above 1000 Hz,
        that case is resolved in favor of the grouped (x1000) reading."""
        if s is None:
            return None
        s = s.strip()
        if not s:
            return None
        neg = s.startswith("-")
        if neg or s.startswith("+"):
            s = s[1:]
        if not s:
            return None
        try:
            if "." in s and "," in s:
                if s.rfind(",") > s.rfind("."):
                    s2 = s.replace(".", "").replace(",", ".")
                else:
                    s2 = s.replace(",", "")
                val = float(s2)
            elif s.count(".") > 1:
                parts = s.split(".")
                val = float("".join(parts[:-1]) + "." + parts[-1])
            elif s.count(",") > 1:
                parts = s.split(",")
                val = float("".join(parts[:-1]) + "." + parts[-1])
            elif "." in s or "," in s:
                sep = "." if "." in s else ","
                int_part, frac_part = s.split(sep)
                if 1 <= len(int_part) <= 3 and len(frac_part) == 3:
                    grouped = float(int_part + frac_part)
                    decimal = float(int_part + "." + frac_part)
                    val = grouped if grouped >= 1000 else decimal
                else:
                    val = float(int_part + "." + frac_part)
            else:
                val = float(s)
        except ValueError:
            return None
        return -val if neg else val

    def _log(self, text, tag="info"):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text + "\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _refresh_info_strip(self):
        in_dir = self.input_dir.get() or "(not set)"
        out_dir = self.output_dir.get() or "(not set)"
        count = ""
        self._current_files = []
        if self.input_dir.get() and os.path.isdir(self.input_dir.get()):
            self._current_files = sorted(Path(self.input_dir.get()).glob("*.wav"))
            count = f"   |   {len(self._current_files)} WAV file(s) found"
        self.info_strip.configure(text=f"IN: {in_dir}    OUT: {out_dir}{count}")
        self.file_listbox.delete(0, "end")
        for p in self._current_files:
            self.file_listbox.insert("end", p.name)

    def _refresh_shift_readout(self):
        val = self._safe_float(self.shift_str.get(), 0.0)
        self.shift_readout.configure(text=f"{val:+.3f}")

    def _compute_shift_from_carrier(self):
        target = self._parse_carrier_freq(self.reference_freq_str.get())
        observed = self._parse_carrier_freq(self.observed_freq_str.get())
        if target is None or observed is None:
            messagebox.showerror(
                "Carrier Calculator",
                "Enter both the target/true carrier frequency and the observed "
                "frequency (in Hz) first.")
            return
        self._set_shift(target - observed)

    def _set_shift(self, val):
        val = max(self.MIN_SHIFT, min(self.MAX_SHIFT, val))
        self.shift_str.set(f"{val:.3f}")
        self.slider_var.set(val)
        self._refresh_shift_readout()

    def _on_slider_move(self, _evt=None):
        self.shift_str.set(f"{self.slider_var.get():.3f}")
        self._refresh_shift_readout()

    def _on_entry_commit(self):
        val = self._safe_float(self.shift_str.get(), self.slider_var.get())
        self._set_shift(val)

    def _nudge(self, delta):
        self._set_shift(self._safe_float(self.shift_str.get(), 0.0) + delta)

    # ---------------- folder pickers ----------------
    def _pick_input(self):
        initial = self.input_dir.get() if os.path.isdir(self.input_dir.get()) else str(Path.home())
        d = filedialog.askdirectory(title="Select INPUT folder with raw WAV files",
                                     initialdir=initial)
        if d:
            self.input_dir.set(d)
            self._refresh_info_strip()

    def _pick_output(self):
        initial = self.output_dir.get() if os.path.isdir(self.output_dir.get()) else self.input_dir.get()
        d = filedialog.askdirectory(title="Select OUTPUT folder for corrected WAV files",
                                     initialdir=initial or str(Path.home()))
        if d:
            self.output_dir.set(d)
            self._refresh_info_strip()

    # ---------------- run / cancel ----------------
    def _start_clicked(self):
        if self.processing:
            return

        in_dir = self.input_dir.get().strip()
        out_dir = self.output_dir.get().strip()
        shift_str = self.shift_str.get().strip()

        if not in_dir or not os.path.isdir(in_dir):
            messagebox.showerror("IQ Shifter", "Select a valid input folder first.")
            return
        if not out_dir:
            messagebox.showerror("IQ Shifter", "Select an output folder first.")
            return
        try:
            shift_hz = float(shift_str)
        except ValueError:
            messagebox.showerror("IQ Shifter", f"'{shift_str}' is not a valid number.")
            return

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        wav_files = sorted(Path(in_dir).glob("*.wav"))
        if not wav_files:
            messagebox.showwarning("IQ Shifter", f"No WAV files found in:\n{in_dir}")
            return

        save_config(in_dir, out_dir, shift_str, self.reference_freq_str.get().strip())

        self.processing = True
        self.cancel_event.clear()
        self.start_btn.set_disabled(True)
        self.cancel_btn.set_disabled(False)
        self.progress["value"] = 0
        self._log(f"\nFound {len(wav_files)} file(s). Shift = {shift_hz:+.3f} Hz. "
                   f"Starting...", "amber")

        self.worker = threading.Thread(
            target=self._run_batch,
            args=(wav_files, Path(out_dir), shift_hz),
            daemon=True,
        )
        self.worker.start()

    def _cancel_clicked(self):
        if self.processing:
            self.cancel_event.set()
            self.cancel_btn.set_disabled(True)
            self.msg_queue.put(("status", "Cancelling..."))

    def _run_batch(self, wav_files, output_path, shift_hz):
        chunk_sec = 5.0
        total = len(wav_files)
        processed_count = 0

        for idx, file_p in enumerate(wav_files, start=1):
            if self.cancel_event.is_set():
                self.msg_queue.put(("log", (f"Cancelled by user after {processed_count} file(s).", "warn")))
                break

            out_file_p = output_path / file_p.name
            base_progress = (idx - 1) / total

            if out_file_p.exists():
                self.msg_queue.put(("log", (f"[{idx}/{total}] {file_p.name}: skipped (already exists)", "info")))
                self.msg_queue.put(("progress", idx / total))
                continue

            self.msg_queue.put(("log", (f"[{idx}/{total}] {file_p.name}: processing...", "amber")))
            self.msg_queue.put(("status", f"Processing {file_p.name} ({idx}/{total})"))

            try:
                gen = process_file(file_p, out_file_p, shift_hz, chunk_sec,
                                    lambda t, tag="info": self.msg_queue.put(("log", (t, tag))),
                                    self.cancel_event)
                for frac in gen:
                    self.msg_queue.put(("progress", base_progress + frac / total))
            except Cancelled:
                self.msg_queue.put(("log", (f"  cancelled mid-file, removing partial output", "warn")))
                out_file_p.unlink(missing_ok=True)
                self.msg_queue.put(("log", (f"Cancelled by user after {processed_count} file(s).", "warn")))
                break
            except Exception as e:
                self.msg_queue.put(("log", (f"  [error] {e}", "err")))
                continue

            if out_file_p.exists():
                processed_count += 1
                self.msg_queue.put(("log", (f"  done -> {out_file_p.name}", "green")))
            self.msg_queue.put(("progress", idx / total))

        self.msg_queue.put(("finished", processed_count))

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    text, tag = payload
                    self._log(text, tag)
                elif kind == "progress":
                    self.progress["value"] = max(0, min(1000, payload * 1000))
                elif kind == "status":
                    self.status_label.configure(text=payload)
                elif kind == "finished":
                    self.processing = False
                    self.start_btn.set_disabled(False)
                    self.cancel_btn.set_disabled(True)
                    self.status_label.configure(text="Idle")
                    self._log(f"\nBatch complete. {payload} file(s) written.\n", "green")
                    messagebox.showinfo("IQ Shifter", f"Processing complete!\nProcessed {payload} new file(s).")
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)


def run_selftest(result_path):
    """Headless check used by the release workflow on the built exe: exercises
    the WAV chunk parsing, the shifter and the zoom-FFT (scipy) code paths on a
    synthetic recording. Writes OK or the traceback to result_path."""
    import tempfile
    import threading
    import traceback
    try:
        fs, center, target = 48000, 10_000.0, 20_000.0
        n = fs * 4
        t = np.arange(n) / fs
        z = 0.4 * 32767 * np.exp(1j * 2 * np.pi * ((target - center) + 1.0) * t)
        pcm = np.empty(n * 2, dtype=np.int16)
        pcm[0::2] = z.real.astype(np.int16)
        pcm[1::2] = z.imag.astype(np.int16)
        tmp = Path(tempfile.mkdtemp())
        src, out = tmp / "synthetic.wav", tmp / "shifted.wav"
        with wave.open(str(src), "wb") as wf:
            wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(fs)
            wf.writeframes(pcm.tobytes())

        res = build_carrier_preview(src, center, target, 2.5, 0.25)
        assert abs(res["peak_freq"] - 1.0) < 0.3, res["peak_freq"]

        for _ in process_file(src, out, -1.0, 1.0, lambda *a: None, threading.Event()):
            pass
        res2 = build_carrier_preview(out, center, target, 2.5, 0.25)
        assert abs(res2["peak_freq"]) < 0.3, res2["peak_freq"]
        Path(result_path).write_text(f"OK {__version__}")
        return 0
    except BaseException:
        Path(result_path).write_text("FAIL\n" + traceback.format_exc())
        return 1


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        sys.exit(run_selftest(sys.argv[2]))
    root = tk.Tk()
    try:
        root.iconbitmap(str(resource_path("assets/iqshifter.ico")))
    except Exception:
        pass  # icon is cosmetic (e.g. non-Windows Tk has no .ico support)
    app = IQShifterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
