"""False alarms on undamaged parts of real, held-out photos.

The training photos nearly all show damage, so there are no healthy photos to test on.
Instead this cuts the largest damage-free square out of each held-out photo. It is an
approximation: an unlabelled defect would count as a false alarm.

    python3 perception/evaluate_clean_areas.py       (after train_blade_detector.py --save)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception import train_blade_detector as t
from perception.blade_detector import HEAD, BladeDetector

CELLS = 16
MIN_SIDE = 0.4                   # of the photo
_detector = None


def clean_square(boxes):
    """(side, x, y) of the largest square touching no box, as fractions of the photo."""
    free = np.ones((CELLS, CELLS), int)
    for x0, y0, x1, y1, _ in boxes:
        free[max(0, int(y0 * CELLS - 0.3)):int(np.ceil(y1 * CELLS + 0.3)),
             max(0, int(x0 * CELLS - 0.3)):int(np.ceil(x1 * CELLS + 0.3))] = 0
    size = free.copy()
    for i in range(1, CELLS):
        for j in range(1, CELLS):
            if free[i, j]:
                size[i, j] = 1 + min(size[i - 1, j], size[i, j - 1], size[i - 1, j - 1])
    side = size.max()
    i, j = np.unravel_index(size.argmax(), size.shape)
    return side / CELLS, (j - side + 1) / CELLS, (i - side + 1) / CELLS


def check(name):
    """(raised an alarm, has visible texture), or None without a big enough area."""
    global _detector
    if _detector is None:
        cv2.setNumThreads(2)
        _detector = BladeDetector()
    side, x, y = clean_square(t.load_boxes(name))
    if side < MIN_SIDE:
        return None
    image = t.read_rgb(name)
    s = image.shape[0]
    crop = image[int(y * s):int((y + side) * s), int(x * s):int((x + side) * s)]
    return bool(_detector(crop)), bool(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).std() > 12)


def main():
    names = [n for n in sorted((p.stem for p in (t.DATA / "JPEGImages").glob("*.jpg")), key=int)
             if t.load_boxes(n)]
    test = t.split_groups(names, t.group_copies(names), 0)["test"]
    with mp.get_context("spawn").Pool(4) as pool:
        rows = [r for r in pool.map(check, test, 4) if r]
    textured = [a for a, busy in rows if busy]
    result = {"areas": len(rows), "false_alarm_rate": round(np.mean([a for a, _ in rows]), 3),
              "textured_areas": len(textured),
              "false_alarm_rate_textured": round(np.mean(textured), 3)}
    path = HEAD.with_suffix(".json")
    data = json.loads(path.read_text())
    data["clean_areas_of_split_0"] = result
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
