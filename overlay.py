"""Draw the counter's overlay on a frame: a box and a label for each tracked vehicle, and the totals.

The redesign (October 2026), replacing OpenCV's default drawing:
- one colour (#d4ff3a) for every box, thin and slightly rounded, so the boxes read as one layer;
- the vehicle's type and track ID in a small rounded label, placed above its box, inside the box when
  there's no room above, and left out when it would cover another label (the box always stays);
- the totals in a dark panel at the top left, in a proper typeface, large enough to read.

Fonts: Inter (SIL Open Font License) if installed, otherwise DejaVu Sans, otherwise Pillow's default.
Set OVERLAY_FONT_DIR to a folder with Inter-SemiBold.otf and InterDisplay-Bold.otf to choose them.
"""

import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIGNAL = (212, 255, 58)
INK = (0, 0, 0)
PANEL = (0, 0, 0, 150)
GREY = (200, 200, 205)
NAMES = {"car": "Car", "bus": "Bus", "truck": "Truck"}
TOTAL_NAMES = [("car", "Cars"), ("bus", "Buses"), ("truck", "Trucks")]

FONT_DIRS = [os.environ.get("OVERLAY_FONT_DIR", ""), "/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/inter"]


@lru_cache(maxsize=None)
def font(kind, size):
    names = {"label": ["Inter-SemiBold.otf", "Inter-SemiBold.ttf"], "number": ["InterDisplay-Bold.otf", "Inter-Bold.otf"], "caption": ["Inter-Medium.otf", "Inter-Regular.otf"]}[kind]
    for d in FONT_DIRS:
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p):
                return ImageFont.truetype(p, size)
    for fallback in ["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(fallback, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _overlaps(a, b, gap=2):
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def draw(frame_bgr, tracks, counts):
    """Return a new BGR frame with the overlay drawn on it."""
    h, w = frame_bgr.shape[:2]
    s = h / 1080  # sizes are designed at 1080p
    image = Image.fromarray(frame_bgr[:, :, ::-1]).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    line = max(2, round(3 * s))
    radius = max(3, round(8 * s))
    lf = font("label", max(12, round(22 * s)))
    pad_x, pad_y = round(10 * s), round(5 * s)

    # Larger (nearer) vehicles first, so their labels win where labels would collide.
    order = sorted(tracks, key=lambda t: -(t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]))
    boxes = []
    for t in order:
        x1, y1, x2, y2 = t["box"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        boxes.append((t, x1, y1, x2, y2))
    # Every box first, then the labels on top, so no box is drawn across a label.
    for t, x1, y1, x2, y2 in boxes:
        d.rounded_rectangle([x1, y1, x2, y2], radius=radius, outline=SIGNAL + (255,), width=line)
    placed = []
    for t, x1, y1, x2, y2 in boxes:
        text = f"{NAMES.get(t['cls'], t['cls'])} {t['id']}"
        tw = d.textlength(text, font=lf)
        th = lf.size
        lw, lh = tw + 2 * pad_x, th + 2 * pad_y
        above = [x1, y1 - lh - round(4 * s), x1 + lw, y1 - round(4 * s)]
        inside = [x1 + line + 2, y1 + line + 2, x1 + line + 2 + lw, y1 + line + 2 + lh]
        for rect in (above, inside):
            if rect[1] < 0 or rect[2] > w:
                continue
            if any(_overlaps(rect, p) for p in placed):
                continue
            d.rounded_rectangle(rect, radius=lh / 2, fill=SIGNAL + (255,))
            d.text((rect[0] + pad_x, rect[1] + pad_y - round(2 * s)), text, font=lf, fill=INK + (255,))
            placed.append(rect)
            break

    # The totals panel.
    nf = font("number", max(18, round(56 * s)))
    cf = font("caption", max(11, round(20 * s)))
    gap = round(36 * s)
    margin = round(28 * s)
    inner = round(22 * s)
    cols = []
    for key, name in TOTAL_NAMES:
        num = str(counts.get(key, 0))
        cols.append((num, name, max(d.textlength(num, font=nf), d.textlength(name, font=cf))))
    pw = sum(c[2] for c in cols) + gap * (len(cols) - 1) + 2 * inner
    ph = nf.size + cf.size + round(10 * s) + 2 * inner
    d.rounded_rectangle([margin, margin, margin + pw, margin + ph], radius=round(18 * s), fill=PANEL)
    x = margin + inner
    for num, name, cw in cols:
        d.text((x, margin + inner - round(8 * s)), num, font=nf, fill=(255, 255, 255, 255))
        d.text((x, margin + inner + nf.size + round(4 * s)), name, font=cf, fill=GREY + (255,))
        x += cw + gap

    out = Image.alpha_composite(image, layer).convert("RGB")
    return np.asarray(out)[:, :, ::-1].copy()
