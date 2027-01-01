"""Judge zoom-camera photos with the detector trained on real blade damage.

The gimbal points the camera anywhere, so each detection remembers where the camera was and
where it looked when the photo was taken. The drone has moved on by the time it is judged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

VIEW_M = 1.4                     # blade shown to the detector, whatever the distance


def aim(camera, point, heading):
    """(yaw, pitch up) that points a camera at `camera`, on a drone facing `heading`, at a point."""
    dx, dy, dz = (p - c for p, c in zip(point, camera))
    return math.remainder(math.atan2(dy, dx) - heading, 2 * math.pi), math.atan2(
        dz, math.hypot(dx, dy))


def crop(rgb, hfov, distance):
    """The middle of the photo, VIEW_M wide at the blade."""
    side = rgb.shape[0]
    size = int(min(side, VIEW_M / max(distance, 0.5) * side / 2 / math.tan(hfov / 2)))
    edge = (side - size) // 2
    return rgb[edge:edge + size, edge:edge + size]


def blade_offset(rgb, hfov, distance, angle, width, mirrored):
    """(left, up) metres from the middle of the photo to the middle of the blade, or None.

    Position and map are some decimetres off, enough to miss a narrow blade. `angle` is the
    blade's direction from straight up; `mirrored` when it is seen from behind. Painted
    blades are colourless, sky and ground are not.
    """
    small = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    plain = ((hsv[:, :, 1] < 42) & (hsv[:, :, 2] > 60)).astype(np.float32)
    per_m = 80 / math.tan(hfov / 2) / distance
    across = np.arange(-1.0, 1.01, 0.05)
    along = np.arange(-0.6, 0.61, 0.06)
    # Across the blade, as seen in the photo: +left, +up.
    sign = -1 if mirrored else 1
    left, up = sign * math.cos(angle), math.sin(angle)
    ahead = (-sign * math.sin(angle), math.cos(angle))
    col = 80 - (left * across[:, None] + ahead[0] * along) * per_m
    row = 80 - (up * across[:, None] + ahead[1] * along) * per_m
    inside = (col >= 0) & (col < 160) & (row >= 0) & (row < 160)
    values = plain[row.clip(0, 159).astype(int), col.clip(0, 159).astype(int)]
    counts = inside.sum(1)
    line = np.where(counts > 4, (values * inside).sum(1) / np.maximum(counts, 1), 0.0)
    best = None
    for middle in np.arange(-0.8, 0.81, 0.05):
        near = np.abs(across - middle)
        on = line[near < width / 2]
        off = line[(near > width / 2 + 0.05) & (near < width / 2 + 0.25)]
        if len(on) and len(off):
            value = on.mean() - off.mean() - 0.15 * abs(middle)
            if best is None or value > best[0]:
                best = value, middle
    if best is None or best[0] < 0.35:
        return None                  # the tower or another blade is in the way
    return left * best[1], up * best[1]


@dataclass
class ZoomDetection:
    confidence: float
    right: float                 # where in the photo, as tangents of the angle from its middle
    up: float
    yaw: float                   # camera aim relative to the heading, left is positive
    pitch: float
    taken_from: tuple            # drone position when the photo was taken

    def locate(self, camera_z, distance):
        """(height, offset to the left) in metres on a surface straight ahead."""
        forward = math.cos(self.pitch) - self.up * math.sin(self.pitch)
        rise = math.sin(self.pitch) + self.up * math.cos(self.pitch)
        ahead = math.cos(self.yaw) * forward + math.sin(self.yaw) * self.right
        left = math.sin(self.yaw) * forward - math.cos(self.yaw) * self.right
        if ahead < 0.2:
            return camera_z, 1e9
        return camera_z + rise / ahead * distance, left / ahead * distance


def on_blade(box, crop_side, photo_side, hfov, distance, angle, width, mirrored, offset):
    """Is the middle of a box on the blade? `offset` is from blade_offset, None if unknown."""
    if offset is None:
        return True
    metres = distance * math.tan(hfov / 2) * 2 / photo_side
    left = (crop_side / 2 - box[0] - box[2] / 2) * metres
    up = (crop_side / 2 - box[1] - box[3] / 2) * metres
    across = (-math.cos(angle) if mirrored else math.cos(angle)), math.sin(angle)
    return abs((left - offset[0]) * across[0] + (up - offset[1]) * across[1]) < width / 2 + 0.1


def fade_background(rgb, view, hfov, distance, angle, width, mirrored):
    """`view` with everything but the blade faded to the blade's own colour.

    `rgb` is the same picture before its brightness was changed, `hfov` its field of view.
    """
    side, k = rgb.shape[0], 400
    left, up = blade_offset(rgb, hfov, distance, angle, width, mirrored) or (0.0, 0.0)
    hsv = cv2.cvtColor(cv2.resize(rgb, (k, k), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    plain = ((hsv[:, :, 1] < 42) & (hsv[:, :, 2] > 60)).astype(np.uint8)
    metres = 2 * distance * math.tan(hfov / 2) / k
    row, col = np.mgrid[0:k, 0:k]
    across = (((k / 2 - col) * metres - left) * (-1 if mirrored else 1) * math.cos(angle)
              + ((k / 2 - row) * metres - up) * math.sin(angle))
    band = (np.abs(across) < width / 2 + 0.12).astype(np.uint8)
    # Damage is not blade-coloured either: close the holes it leaves.
    closed = cv2.morphologyEx(plain & band, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)),
                              borderType=cv2.BORDER_REPLICATE)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed & band)
    if count < 2:
        return view
    blade = (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    blade = cv2.resize(blade, (side, side), interpolation=cv2.INTER_NEAREST)
    colour = np.median(view[blade > 0][::50], axis=0)
    keep = cv2.GaussianBlur(cv2.erode(blade, np.ones((25, 25), np.uint8)).astype(np.float32),
                            (0, 0), 9)[..., None]
    return (view * keep + colour * (1 - keep)).astype(np.uint8)


def touch(a, b):
    """Do two (x, y, w, h) boxes overlap?"""
    return all(a[i] < b[i] + b[i + 2] and b[i] < a[i] + a[i + 2] for i in (0, 1))


def judge(detector, rgb, hfov, distance, angle, width, mirrored, expose):
    """(the picture judged, damage found on the blade).

    A blade tip against the hills can look like damage. So whatever is found must be found
    again, at the same spot, with the background faded out. Costs time only on a sighting.
    """
    near = crop(rgb, hfov, distance)
    view, blade = expose(near), (distance, angle, width, mirrored)
    boxes = detector(view)
    if boxes:                        # trees and towers behind the blade do not count
        offset = blade_offset(rgb, hfov, *blade)
        boxes = [d for d in boxes
                 if on_blade(d.box, near.shape[0], rgb.shape[0], hfov, *blade, offset)]
    if boxes:
        near_fov = 2 * math.atan(math.tan(hfov / 2) * near.shape[0] / rgb.shape[0])
        again = detector(fade_background(near, view, near_fov, *blade))
        boxes = [d for d in boxes if any(touch(d.box, e.box) for e in again)]
    return view, boxes


def from_boxes(found, crop_side, photo_side, hfov, yaw, pitch, pos):
    """Turn boxes in a cropped photo into ZoomDetections."""
    focal = photo_side / 2 / math.tan(hfov / 2)
    out = []
    for d in found:
        x, y, w, h = d.box
        out.append(ZoomDetection(d.confidence, (x + w / 2 - crop_side / 2) / focal,
                                 (crop_side / 2 - y - h / 2) / focal, yaw, pitch, tuple(pos)))
    return out
