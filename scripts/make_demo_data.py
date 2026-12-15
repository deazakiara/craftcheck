"""Generate SYNTHETIC candle images for testing the pipeline.

These are drawings, not real photos. Use them only to check that upload,
training and inspection work end to end. The real dataset must come from
photographs of real handmade candles (see the proposal, section 2.1).

Usage:  python scripts/make_demo_data.py demo_data --per-class 40
Creates demo_data/acceptable/*.jpg and demo_data/defective/*.jpg
"""
import argparse
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

WAX = [(245, 238, 222), (236, 214, 190), (222, 196, 214), (205, 226, 214),
       (240, 225, 170), (214, 222, 238)]
BG = [(120, 110, 100), (190, 185, 178), (70, 78, 90), (160, 140, 120), (215, 210, 200)]


def candle(rng: random.Random, defect: str | None, size=320) -> Image.Image:
    bg = tuple(c + rng.randint(-12, 12) for c in rng.choice(BG))
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    wax = tuple(min(255, c + rng.randint(-10, 10)) for c in rng.choice(WAX))
    w = rng.randint(120, 170)
    h = rng.randint(150, 200)
    cx = size // 2 + rng.randint(-20, 20)
    top = size - h - rng.randint(30, 50)
    left, right, bottom = cx - w // 2, cx + w // 2, top + h
    shade = tuple(int(c * 0.85) for c in wax)
    d.rectangle([left, top, right, bottom], fill=wax)
    d.rectangle([right - w // 6, top, right, bottom], fill=shade)
    d.ellipse([left, bottom - 14, right, bottom + 14], fill=shade)
    d.ellipse([left, top - 16, right, top + 16], fill=tuple(min(255, c + 8) for c in wax))
    # wick
    tilt = rng.randint(18, 30) * rng.choice([-1, 1]) if defect == "wick" else rng.randint(-2, 2)
    d.line([cx, top, cx + tilt, top - 26], fill=(40, 35, 30), width=4)

    if defect == "crack":
        for _ in range(rng.randint(1, 3)):
            x, y = rng.randint(left + 15, right - 25), rng.randint(top + 20, bottom - 40)
            pts = [(x, y)]
            for _ in range(rng.randint(4, 8)):
                x += rng.randint(-10, 10)
                y += rng.randint(6, 16)
                pts.append((x, min(y, bottom - 5)))
            d.line(pts, fill=tuple(int(c * 0.45) for c in wax), width=rng.randint(2, 3))
    elif defect == "bubbles":
        for _ in range(rng.randint(6, 14)):
            x, y = rng.randint(left + 8, right - 8), rng.randint(top + 12, bottom - 10)
            r = rng.randint(3, 7)
            d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c * 0.7) for c in wax),
                      outline=tuple(int(c * 0.55) for c in wax))
    elif defect == "chip":
        side = rng.choice([left, right])
        y = rng.randint(top + 10, bottom - 40)
        k = 1 if side == left else -1
        pts = [(side, y), (side + k * rng.randint(18, 30), y + rng.randint(10, 20)),
               (side, y + rng.randint(30, 45))]
        d.polygon(pts, fill=bg)
    elif defect == "sinkhole":
        r = w // 3
        d.ellipse([cx - r, top - 9, cx + r, top + 9], fill=tuple(int(c * 0.6) for c in wax))

    img = img.rotate(rng.uniform(-6, 6), resample=Image.BILINEAR, fillcolor=bg)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.8)))
    light = rng.uniform(0.85, 1.15)
    return img.point(lambda v: max(0, min(255, int(v * light))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for label in ("acceptable", "defective"):
        (a.out / label).mkdir(parents=True, exist_ok=True)
    for i in range(a.per_class):
        candle(rng, None).save(a.out / "acceptable" / f"ok_{i:03d}.jpg", quality=92)
        kind = ["crack", "bubbles", "chip", "sinkhole", "wick"][i % 5]
        candle(rng, kind).save(a.out / "defective" / f"{kind}_{i:03d}.jpg", quality=92)
    print(f"Wrote {2 * a.per_class} synthetic images to {a.out}")


if __name__ == "__main__":
    main()
