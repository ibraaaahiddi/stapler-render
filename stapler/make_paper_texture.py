"""Generate a printed-letterhead paper colour map (CC0 / original, procedural) for the stapler film.

Run with system Python (Pillow):  python make_paper_texture.py
Writes assets/tex/paper_printed.png (1536 x 1024, aspect 1.5 = 0.200 m x 0.135 m sheet).
"""
import os
import random

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets", "tex", "paper_printed.png")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

W, H = 1536, 1024
random.seed(7)
# warm off-white paper base with gentle fibre mottling
base = Image.new("RGB", (W, H), (242, 236, 224))
px = base.load()
for y in range(H):
    for x in range(W):
        n = random.randint(-5, 5)
        # low-frequency shading (inkjet / paper roll variation)
        m = int(3 * ((x // 96 + y // 96) % 3 - 1))
        px[x, y] = (max(0, min(255, 242 + n + m)), max(0, min(255, 236 + n + m)), max(0, min(255, 224 + n + m)))

d = ImageDraw.Draw(base, "RGBA")
ink = (52, 58, 66)
soft = (70, 78, 88)
# Layout: a document printed in landscape on the sheet (sheet x = left-right, y = top-bottom)
M = 96
# top margin rule + title block
d.rectangle([M, M - 8, M + 190, M + 8], fill=(214, 92, 40, 230))  # warm accent bar (generic, no brand)
d.rectangle([M + 215, M - 18, M + 760, M - 5], fill=ink + (235,))
d.rectangle([M + 215, M + 3, M + 560, M + 11], fill=soft + (150,))
d.line([M, M + 48, W - M, M + 48], fill=soft + (120,), width=2)


# two-column body text (random grey bars look like printed prose at macro distance)
def text_lines(x0, y0, x1, y1, seed, line_h=19, gap=10, alpha=150):
    rnd = random.Random(seed)
    y = y0
    while y < y1:
        if rnd.random() < 0.14:
            y += line_h + gap + 12  # paragraph gap
            continue
        n = rnd.randint(2, 4)
        x = x0
        for k in range(n):
            w = rnd.randint(64, 230) if k < n - 1 else rnd.randint(40, 180)
            if x + w > x1:
                w = max(24, x1 - x)
            d.rounded_rectangle([x, y, x + w, y + 8], radius=3, fill=ink + (alpha + rnd.randint(-20, 20),))
            x += w + rnd.randint(10, 20)
            if x >= x1 - 16:
                break
        y += line_h + gap


# left column
text_lines(M, M + 88, M + 600, 760, 1)
# right column: a small ruled table + a stamped line chart (reads as a report figure)
rx0, rx1 = W // 2 + 40, W - M
d.rectangle([rx0, M + 86, rx1, M + 96], fill=ink + (220,))
for i in range(10):
    yy = M + 124 + i * 29
    d.line([rx0, yy + 16, rx1, yy + 16], fill=soft + (100,), width=1)
    d.rounded_rectangle([rx0 + 6, yy, rx0 + 130, yy + 8], radius=3, fill=ink + (140,))
    d.rounded_rectangle([rx0 + 220, yy, rx0 + 340, yy + 8], radius=3, fill=ink + (120,))
    d.rounded_rectangle([rx0 + 420, yy, rx1 - 6, yy + 8], radius=3, fill=ink + (120,))

# simple line chart box lower-right (photocopied-report feel)
bx0, by0, bx1, by1 = rx0, 560, rx1, 780
d.rectangle([bx0, by0, bx1, by1], outline=soft + (150,), width=2)
pts = []
for i in range(10):
    xx = bx0 + 28 + i * ((bx1 - bx0 - 56) / 9)
    yy = by1 - 30 - (0.25 + 0.6 * random.random()) * (by1 - by0 - 60)
    pts.append((xx, yy))
pts.sort()
d.line(pts, fill=(180, 86, 40, 200), width=3)
# shaded footer line
d.line([M, H - 92, W - M, H - 92], fill=soft + (100,), width=1)
d.rounded_rectangle([M, H - 72, M + 540, H - 64], radius=3, fill=ink + (110,))
d.rounded_rectangle([W - M - 100, H - 72, W - M, H - 64], radius=3, fill=ink + (110,))

# fold line / light horizontal paper crease
d.line([0, H // 2 + 2, W, H // 2 + 2], fill=(206, 198, 184, 90), width=2)
d.line([0, H // 2 + 4, W, H // 2 + 4], fill=(255, 252, 244, 80), width=1)

base = base.filter(ImageFilter.GaussianBlur(0.35))
base.save(OUT, optimize=True)
print("wrote", OUT, base.size, os.path.getsize(OUT))
