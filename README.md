# IQ Shifter — Receiver offset correction

Applies a fixed frequency shift (sub-Hz precision) to raw I/Q WAV recordings from SDRuno, to correct
the small tuning offset that fractional-N receivers such as the RSPduo introduce even when externally clocked.
Includes a preview window that measures the residual offset of a known carrier directly from the recording.

![icon](assets/iqshifter.png)

## Download

Get **IQShifter-vX.Y.Z-windows.zip** from the [Releases page](../../releases/latest), unzip it and run
`IQShifter.exe`. No installation or Python needed. (Windows SmartScreen may warn on first run because the
exe is unsigned: *More info → Run anyway*.)

## What it does

- Batch-shifts every 16-bit stereo (I/Q) `.wav` in an input folder by a constant offset in Hz and writes the
  result to an output folder. Headers and the SDRuno `auxi` metadata chunk are preserved byte-for-byte; only
  the sample payload changes.
- Phase is continuous across the whole file (the rotator uses the absolute sample index), so there are no
  discontinuities at processing-chunk boundaries.
- Files are streamed, so recording size is not limited by RAM. Output is written to `name.wav.part` and renamed
  on success, so an interrupted run never leaves a truncated file behind.
- Existing files in the output folder are skipped.

### Carrier calculator

Enter the true carrier frequency and where it appears in your capture; the shift is `target − observed`.
Accepts plain (`909000.180`) and grouped notation (`909.000.180`, `909.000,180`, `909,000.180`).

### Preview (zoom FFT)

Select a file in the FILES list → **Preview**. The recording's tuned centre frequency is read automatically
from the file's `auxi` chunk (editable). Enter the carrier frequency, span (default ±2.5 Hz) and resolution;
the tool mixes that carrier to 0 Hz, decimates, and plots a narrow high-resolution spectrum. The peak's
position is the residual offset, and **Send to Shift field** copies the correction into the main window.

The in-app **Readme** button explains the maths in more detail.

## Run from source

```
pip install -r requirements.txt
python iq_shifter_gui.py
```

Requires Python 3.10+ with Tkinter (included in the standard Windows installer).

## Releasing a new version

1. Change `__version__` in `iq_shifter_gui.py`.
2. Commit, then tag and push: `git tag v1.0.1 && git push origin v1.0.1`.
3. GitHub Actions builds the exe on Windows, self-tests it, and publishes the Release with the zip.

To regenerate the icon: `pip install pillow && python tools/make_icon.py`.
