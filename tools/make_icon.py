"""Generates assets/iqshifter.ico and assets/iqshifter.png (run: python tools/make_icon.py)."""
import math
from pathlib import Path
from PIL import Image, ImageDraw

S = 1024
BG, TILE_EDGE, GRID = (13, 15, 18), (38, 43, 49), (30, 34, 38)
AMBER, AMBER_DIM, TEXT_DIM = (240, 168, 48), (138, 99, 35), (124, 132, 141)

img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# rounded tile
d.rounded_rectangle((24, 24, S - 24, S - 24), radius=190, fill=BG, outline=TILE_EDGE, width=14)

# faint baseline grid
for y in (300, 512, 724):
    d.line((110, y, S - 110, y), fill=GRID, width=6)

# dashed target line at centre (where the carrier SHOULD be)
cx = S // 2
y0, y1 = 150, 874
y = y0
while y < y1:
    d.line((cx, y, cx, min(y + 34, y1)), fill=TEXT_DIM, width=9)
    y += 58

# spectrum trace: noise floor with a narrow carrier peak offset to the right
base_y, peak_x, peak_h = 800, cx + 190, 560
pts = []
for x in range(130, S - 130, 4):
    g = peak_h * math.exp(-((x - peak_x) / 26.0) ** 2)
    g += 38 * math.exp(-((x - peak_x) / 95.0) ** 2)
    ripple = 7 * math.sin(x * 0.19) + 5 * math.sin(x * 0.53 + 1.3)
    pts.append((x, base_y - g - ripple))
d.line(pts, fill=AMBER, width=22, joint="curve")

# peak marker dot
d.ellipse((peak_x - 26, base_y - peak_h - 26 - 6, peak_x + 26, base_y - peak_h + 26 - 6), fill=AMBER)

# shift arrow from the peak back toward the target line
ay = 250
d.line((peak_x - 40, ay, cx + 78, ay), fill=AMBER_DIM, width=22)
d.polygon([(cx + 30, ay), (cx + 100, ay - 52), (cx + 100, ay + 52)], fill=AMBER_DIM)

out = Path(__file__).resolve().parent.parent / "assets"
out.mkdir(exist_ok=True)
img.resize((512, 512), Image.LANCZOS).save(out / "iqshifter.png")
sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)]
img.save(out / "iqshifter.ico", sizes=sizes)
print("wrote", out / "iqshifter.ico")
