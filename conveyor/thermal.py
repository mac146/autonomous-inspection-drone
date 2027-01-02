"""Read roller temperatures from a thermal picture taken from beside the conveyor.

The camera looks straight across the belt, tilted down at the line of roller ends on its side.
Only the map and the drone's own position estimate are used. Both can be off by half a metre, so
the regular spacing of the rollers in the picture tells how far along the belt it really is.
"""
from __future__ import annotations

import math

import numpy as np

from conveyor.render import HEIGHT, HFOV, WIDTH
from conveyor.site import SPACING_M

FOCAL = WIDTH / 2 / math.tan(HFOV / 2)
WARM_K = 0.8                         # the belt is at least this much warmer than the ground
STRIPE_M, GAP_M, EDGE_M = 0.5, 0.15, 0.21    # its least width, gaps in it, rollers to lower edge
BAND_M, REACH_M = 0.6, 0.55          # how far from the expected place to search: up/down, along


def along(side):
    """+1 if the right of the picture is further along the belt (seen from side 0)."""
    return 1 if side == 0 else -1


def belt_low(kelvin, distance):
    """How far the rollers lie below the middle of the picture, in metres, or None.

    The drone's height estimate drifts by more than half a metre, which puts the rollers outside
    a fixed band. But the belt is a warm stripe across the picture, and its lower edge runs a
    fixed distance below the line of roller ends. At the belt's ends it fills part of the width.
    """
    high = np.percentile(kelvin, 88, axis=1) - np.percentile(kelvin, 20)
    warm = np.r_[False, high > WARM_K, False]
    for k in range(1, max(2, int(GAP_M / distance * FOCAL))):       # a dark line runs along the belt
        gap = warm[:-k - 1] & warm[k + 1:]
        for j in range(1, k + 1):
            warm[j:len(warm) - k - 1 + j] |= gap
    starts, ends = np.flatnonzero(warm[1:] & ~warm[:-1]), np.flatnonzero(~warm[1:] & warm[:-1])
    if not len(starts):
        return None
    k = int(np.argmax(ends - starts))
    if (ends[k] - starts[k]) * distance / FOCAL < STRIPE_M or ends[k] >= len(high):
        return None                                # too thin, or cut off by the picture's edge
    return (ends[k] - len(high) / 2) * distance / FOCAL - EDGE_M


def warmest(kelvin, distance, low=0.0):
    """Per picture column: hottest 2x2 spot near the rollers' row (see belt_low), above the typical background."""
    high = max(4, int(BAND_M / distance * FOCAL))
    middle = min(max(HEIGHT // 2 + int(round(low / distance * FOCAL)), high), HEIGHT - 1 - high)
    band = kelvin[max(0, middle - high):middle + high + 1]
    spots = (band[:-1, :-1] + band[1:, :-1] + band[:-1, 1:] + band[1:, 1:]) / 4
    return spots.max(0) - np.median(band)


def places(camera_x, distance, side):
    """Where each column of `warmest` lies along the belt, in metres."""
    return camera_x + along(side) * (np.arange(WIDTH - 1) + 1 - WIDTH / 2) * distance / FOCAL


def slip(profile, x, first_x):
    """How far the rollers seen lie from where the map puts them, in (-0.75, 0.75] m.

    Warmth above the coolest columns is clipped, so one hot roller does not outvote the others.
    Returns (metres, clearness 0 to 1).
    """
    weight = np.clip(profile - np.percentile(profile, 20), 0, 3.0)
    total = weight.sum()
    if total <= 0:
        return 0.0, 0.0
    turn = (weight * np.exp(2j * math.pi * (x - first_x) / SPACING_M)).sum() / total
    return float(np.angle(turn) / (2 * math.pi) * SPACING_M), float(abs(turn))


def belt_start(profile, x):
    """Where the belt begins, or None if its beginning is not in view.

    The rollers all look alike, so their spacing cannot tell one from the next; this can. Beyond
    the end there is only ground, and everything on the belt is at least a little warmer.
    """
    order = np.argsort(x)
    profile, x = profile[order], x[order]
    warm = profile > np.percentile(profile, 5) + 1.0
    step, run = x[1] - x[0], 0.5                      # metres of ground, then of belt, to be sure
    n = max(2, int(run / step))
    for k in range(n, len(x) - n):
        if not warm[k - n:k].any() and warm[k:k + n].mean() > 0.9:
            return float(x[k])
    return None


def read(profile, x, roller_x):
    """Temperature at the roller expected at roller_x, or None if it is not fully in view."""
    if not x.min() <= roller_x - REACH_M or not roller_x + REACH_M <= x.max():
        return None
    return float(profile[np.abs(x - roller_x) <= REACH_M].max())
