"""Find where a turbine really is (LiDAR) and where its blades stopped (camera).

Maps are metres off and a turbine can stop at any angle, so neither can be assumed.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def find_tower(ranges, first_angle, step, radius, max_range=15.0):
    """Centre of the nearest tower as (forward, left) metres, or None. Level LiDAR scan."""
    r = np.asarray(ranges, float)
    angles = first_angle + step * np.arange(len(r))
    ok = np.isfinite(r) & (r > 0.3) & (r < max_range)
    if not ok.any():
        return None
    near = np.where(ok, r, np.inf).argmin()
    points = np.stack([r * np.cos(angles), r * np.sin(angles)], 1)
    hit = ok.copy()
    hit[ok] = np.hypot(*(points[ok] - points[near]).T) < 1.5 * radius
    if hit.sum() < 4:
        return None
    # Circle of known radius: its centre is that far behind the surface. A few steps of
    # least squares, starting behind the middle of the visible arc.
    p = points[hit]
    middle = p.mean(0)
    centre = middle * (1 + 0.8 * radius / np.linalg.norm(middle))
    for _ in range(15):
        away = centre - p
        d = np.linalg.norm(away, axis=1)
        move, *_ = np.linalg.lstsq(away / d[:, None], radius - d, rcond=None)
        centre = centre + move
    error = np.abs(np.linalg.norm(centre - p, axis=1) - radius).mean()
    return (float(centre[0]), float(centre[1])) if error < 0.15 else None


def find_blade_angle(rgb, hfov, distance, left, up, length):
    """Angle of the first blade from straight up, 0 to 120 degrees, or None.

    The hub should be `distance` ahead and about (left, up) metres off centre. Blades are
    bright and colourless; three arms 120 degrees apart must all be there, which is what
    tells them from the tower below the hub.
    """
    h, w = rgb.shape[:2]
    scale = (w / 2) / math.tan(hfov / 2) / distance             # pixels per metre
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 90)).astype(np.float32)
    reach = np.linspace(0.35, 0.93, 14) * length
    turn = np.radians(np.arange(120))[:, None, None] + np.radians([0, 120, 240])[None, :, None]
    dx, dy = -np.sin(turn) * reach, np.cos(turn) * reach        # left, up
    best = (0.0, None)
    for off_left in np.arange(-1.5, 1.51, 0.25):
        for off_up in np.arange(-1.5, 1.51, 0.25):
            # dx is towards +left for the drone's view: world y = -sin(angle) * r
            col = np.rint(w / 2 - (left + off_left + dx) * scale).astype(int)
            row = np.rint(h / 2 - (up + off_up + dy) * scale).astype(int)
            inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
            seen = np.where(inside, white[row.clip(0, h - 1), col.clip(0, w - 1)], 0.0)
            arms = seen.mean(2).min(1)                          # the weakest of the three
            value = arms.max() - 0.02 * math.hypot(off_left, off_up)
            if value > best[0]:
                best = (value, arms)
    if best[1] is None or best[0] < 0.75:
        return None
    good = np.radians(np.nonzero(best[1] >= best[1].max() - 0.05)[0] * 3.0)
    mean = math.atan2(np.sin(good).mean(), np.cos(good).mean()) / 3.0
    return math.degrees(mean) % 120.0
