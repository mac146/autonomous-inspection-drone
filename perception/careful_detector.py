"""A slower, much better damage detector for checking photos after the flight.

It looks through DINOv2 small (Apache 2.0), a network far stronger than the one the drone uses in
the air, and learnt from 4,760 blade photos of two collections (train_many_turbines.py). On photos
of a turbine it never saw it found 76% of the marked damage with alarms on 13% of the squares
without marks; the detector used in the air found 20% with alarms on 21%. Large photos are
checked in squares at full detail, about a second each.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from perception.blade_detector import MEAN, STD, cells_to_boxes, score_cells
from perception.camera_detector import Detection

NETWORK = Path(os.environ.get("CAREFUL_NETWORK", Path.home() / "data" / "dinov2_small.onnx"))
HEAD = Path(__file__).parent / "models" / "careful_head.npz"
SIDE = 560                       # network input; the grid is 40 x 40
SQUARE = 640                     # pixels of a large photo per look
# Training chose 0.95 for the fewest mistakes of both kinds. A person looks at every alarm here,
# so a miss costs more than a false alarm: one step more sensitive.
THRESHOLD = 0.9


def squares(width, height, side):
    """Top left corners of squares that cover the photo, the last ones moved inwards."""
    def along(length):
        return sorted({min(k, max(0, length - side)) for k in range(0, length, side)})
    return [(x, y) for y in along(height) for x in along(width)]


def merge(boxes):
    """Join boxes (x, y, w, h, confidence) that touch: damage cut by the edge of a square."""
    boxes = [tuple(b) for b in boxes]
    joined = True
    while joined:
        joined = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if all(a[k] <= b[k] + b[k + 2] and b[k] <= a[k] + a[k + 2] for k in (0, 1)):
                    x, y = min(a[0], b[0]), min(a[1], b[1])
                    boxes[i] = (x, y, max(a[0] + a[2], b[0] + b[2]) - x,
                                max(a[1] + a[3], b[1] + b[3]) - y, max(a[4], b[4]))
                    del boxes[j]
                    joined = True
                    break
            if joined:
                break
    return sorted(boxes, key=lambda b: -b[4])


class CarefulDetector:
    def __init__(self, network=NETWORK, threshold=THRESHOLD):
        import onnxruntime
        self.head, self.threshold = dict(np.load(HEAD)), threshold
        self.session = onnxruntime.InferenceSession(str(network), providers=["CPUExecutionProvider"])
        self.picture = self.session.get_inputs()[0].name

    def scores(self, rgb):
        """Damage score of each of 40 x 40 cells of one square picture."""
        x = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        return score_cells(self.session.run(["cells"], {self.picture: x})[0], self.head)

    def __call__(self, rgb, hfov=1.2):
        h, w = rgb.shape[:2]
        if max(h, w) <= 1.6 * SQUARE:            # small: in one look, as in training
            looks = [(0, 0, w, h)]
        else:
            looks = [(x, y, min(SQUARE, w), min(SQUARE, h)) for x, y in squares(w, h, SQUARE)]
        found = []
        for x, y, width, height in looks:
            for b in cells_to_boxes(self.scores(rgb[y:y + height, x:x + width]), self.threshold,
                                    width, height):
                found.append((b[0] + x, b[1] + y, *b[2:]))
        return [Detection(b[:4], round(b[4], 2), (w, h), hfov) for b in merge(found)]
