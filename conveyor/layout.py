"""Where the simulated conveyor stands, and what must be kept clear of it. Metres.

World frame as in the cockpit: x forward, y left, z up, the pad at the origin. The belt runs
along x. Side 0 is the side nearer the pad, side 1 the far side.
"""
from __future__ import annotations

import math

from conveyor.site import SPACING_M

START_X, BELT_Y = 8.0, 11.0          # first roller frame, middle of the belt
LENGTH_M = 90.0
ROLLERS = int(LENGTH_M / SPACING_M)
BEARING_Y, BEARING_Z = 0.69, 1.20    # the roller end a thermal camera sees, from the belt's middle
BELT_BEFORE = 0.9                    # the belt starts this far before the first roller
KEEP_OUT = 1.5                       # from any part to the middle of the drone, 0.5 m in radius


def roller_x(i):
    return START_X + i * SPACING_M


def boxes(x0=START_X, y0=BELT_Y):
    """Boxes (low corner, high corner) around the belt line and around the drive at its end."""
    end = x0 + LENGTH_M
    return [((x0 - 2.5, y0 - 0.85, 0.0), (end + 1.0, y0 + 0.85, 1.75)),
            ((end, y0 - 1.3, 0.0), (end + 3.5, y0 + 1.3, 2.5))]


def nearest(pos, solid):
    """(distance, unit vector away from it) to the nearest box; (0, up) when inside one."""
    best = (math.inf, (0.0, 0.0, 1.0))
    for low, high in solid:
        away = [p - min(max(p, a), b) for p, a, b in zip(pos, low, high)]
        gap = math.hypot(*away)
        if gap < best[0]:
            best = gap, tuple(v / gap for v in away) if gap > 1e-6 else (0.0, 0.0, 1.0)
    return best
