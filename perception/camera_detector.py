"""Corrosion detector that works on real camera pixels (OpenCV, no training).

Finds rust-coloured patches: brown/orange hue, enough saturation, darker than paint.
Red safety bands, yellow labels and grey dirt are the look-alikes it must reject.
It is a transparent baseline: measured accuracy on simulated images comes from
simulation/cockpit/evaluate_perception.py and does not carry over to real photos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

HUE = (6, 17)                 # OpenCV hue, 0..179
MIN_SAT, MIN_VAL, MAX_VAL = 52, 25, 215
MIN_AREA_FRAC = 0.0006        # of the image


@dataclass
class Detection:
    box: tuple                # x, y, w, h in pixels
    confidence: float
    image_size: tuple         # w, h
    hfov: float
    pitch: float = 0.0        # camera tilt when taken, radians, up is positive
    kind: str | None = None   # type of damage, if the detector can tell

    def locate(self, camera_z: float, distance: float):
        """(height, offset to the left) in metres for a surface `distance` ahead."""
        w, h = self.image_size
        focal = (w / 2) / math.tan(self.hfov / 2)
        cx, cy = self.box[0] + self.box[2] / 2, self.box[1] + self.box[3] / 2
        up = math.atan((h / 2 - cy) / focal) + self.pitch
        return (camera_z + math.tan(up) * distance,
                -(cx - w / 2) / focal * distance)


def detect_corrosion(rgb: np.ndarray, hfov: float = 1.2) -> list:
    """Return Detections, most confident first."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (HUE[0], MIN_SAT, MIN_VAL), (HUE[1], 255, MAX_VAL))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = []
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < MIN_AREA_FRAC * w * h:
            continue
        sat = float(hsv[:, :, 1][labels == i].mean())
        size_score = min(1.0, area / (0.01 * w * h))
        colour_score = min(1.0, max(0.0, (sat - MIN_SAT) / 110.0))
        conf = 0.40 + 0.25 * size_score + 0.30 * colour_score
        found.append(Detection((x, y, bw, bh), round(conf, 2), (w, h), hfov))
    return sorted(found, key=lambda d: -d.confidence)
