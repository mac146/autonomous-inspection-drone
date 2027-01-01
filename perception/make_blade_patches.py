"""Cut real damage, and real healthy surface, out of blade photos to put on simulated blades.

    python3 perception/make_blade_patches.py        (needs the photos in ~/data/wtbd)

Only photos the saved detector never saw in training (test part of split 0) are used. They
were chosen by eye for having enough blade around the damage to paste, before the detector
was run on them, so the choice does not favour it. Each patch is recoloured to the
simulated blade's paint and fades into it at the edge.

Photos: CC BY 4.0, doi 10.6084/m9.figshare.30210175. See simulation/assets/blade_photos/README.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception import train_blade_detector as t
from perception.evaluate_clean_areas import clean_square

OUT = ROOT / "simulation" / "assets" / "blade_photos"
PAINT = (205, 204, 200)          # BGR of the simulated blade
SIDE = 512
NAMES = {"craze": "crack", "hide_craze": "hairline crack", "surface_injure": "surface damage",
         "thunderstrike": "lightning strike", "corrosion": "corrosion", "crack": "break"}
# photo: square side as a multiple of the longest side of the damage box
DAMAGE = {158: 1.3, 565: 1.35, 725: 1.2, 693: 1.1, 689: 1.5, 149: 1.5, 222: 1.5, 641: 1.0,
          688: 1.15, 437: 1.1, 268: 1.5, 556: 1.3, 49: 1.5, 827: 1.35, 681: 1.3, 462: 1.5,
          463: 1.5, 109: 1.1, 612: 1.05, 626: 1.05, 698: 1.0, 492: 1.5}
# photo: (left, top, side) of the part to use, as shares of its largest damage-free square
HEALTHY = {725: (0, 0, 1), 149: (0, 0, 1), 689: (0, 0, 1), 247: (0, 0, 1), 827: (0, 0, 1),
           268: (0.3, 0, 0.45), 109: (0.3, 0, 0.7), 49: (0, 0, 0.6), 138: (0, 0.1, 0.6),
           723: (0.3, 0, 0.7)}


def blend(crop):
    """Same paint as the blade, fading out at the edges."""
    c = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ring = np.ones((SIDE, SIDE), bool)
    k = SIDE // 8
    ring[k:-k, k:-k] = False
    c *= np.array(PAINT, np.float32) / np.maximum(np.median(c[ring], axis=0), 20)
    edge = np.minimum(np.arange(SIDE), np.arange(SIDE)[::-1]) / (0.11 * SIDE)
    a = np.clip(np.minimum.outer(edge, edge), 0, 1)
    a = (a * a * (3 - 2 * a))[..., None]
    return np.clip(c * a + np.array(PAINT, np.float32) * (1 - a), 0, 255).astype(np.uint8)


def main():
    names = sorted((p.stem for p in (t.DATA / "JPEGImages").glob("*.jpg")), key=int)
    names = [n for n in names if t.load_boxes(n)]
    unseen = set(t.split_groups(names, t.group_copies(names), 0)["test"])
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for n, grow in DAMAGE.items():
        assert str(n) in unseen, n
        image = cv2.cvtColor(t.read_rgb(str(n)), cv2.COLOR_RGB2BGR)
        size = image.shape[0]
        x0, y0, x1, y1, kind = max(t.load_boxes(str(n)),
                                   key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        s = min(max(x1 - x0, y1 - y0) * size * grow, size)
        x = min(max((x0 + x1) / 2 * size - s / 2, 0), size - s)
        y = min(max((y0 + y1) / 2 * size - s / 2, 0), size - s)
        crop = image[int(y):int(y + s), int(x):int(x + s)]
        cv2.imwrite(str(OUT / f"damage_{n}.jpg"), blend(crop), [cv2.IMWRITE_JPEG_QUALITY, 88])
        index[f"damage_{n}"] = {"kind": NAMES[kind], "photo": n}
    for n, (left, top, part) in HEALTHY.items():
        assert str(n) in unseen, n
        side, x, y = clean_square(t.load_boxes(str(n)))
        x, y, side = x + left * side, y + top * side, part * side
        image = cv2.cvtColor(t.read_rgb(str(n)), cv2.COLOR_RGB2BGR)
        size = image.shape[0]
        crop = image[int(y * size):int((y + side) * size), int(x * size):int((x + side) * size)]
        cv2.imwrite(str(OUT / f"healthy_{n}.jpg"), blend(crop), [cv2.IMWRITE_JPEG_QUALITY, 88])
        index[f"healthy_{n}"] = {"kind": None, "photo": n}
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(len(index), "patches in", OUT)


if __name__ == "__main__":
    main()
