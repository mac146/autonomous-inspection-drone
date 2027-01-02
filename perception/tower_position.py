"""Where the drone is, from the towers around it: keeps its place when GPS drifts or is lost.

The all-round LiDAR sees turbine towers up to 40 m away. Each one is remembered where it was first
seen, near the pad, while GPS is good. Later, seeing it somewhere else means the drone's own position
is wrong by that much. Two towers also show how wrong the compass is, often by a few degrees, which
moves a tower 20 m away by a metre. After that one tower is enough.
"""
from __future__ import annotations

import math

import numpy as np

from simulation.cockpit.layout import (
    AROUND_LAYERS, AROUND_MIN_M, AROUND_RAYS, AROUND_UP, TOWER_RADIUS)

SEE_M = 38.0
SAME_M = 3.0                  # towers stand much further apart than this
LAYERS_AGREE = 3              # a tower is upright: several layers put it in the same place
LEARN_SCANS = 15              # then its place is fixed
STEP_M = 0.8                  # between neighbouring rays: more is another thing
GAIN = 0.35                   # of each fix, against noise
TURN_GAIN = 0.15              # the same for the heading, which wanders slowly
FRESH_S = 1.0                 # without a fix for this long, towers do not help

STEP = 2 * math.pi / AROUND_RAYS
COS_UP = np.cos(np.linspace(-AROUND_UP, AROUND_UP, AROUND_LAYERS))


def find_towers(ranges):
    """Centres of all upright round towers of the known radius: (n, 2) metres forward, left."""
    r = np.asarray(ranges, float).reshape(AROUND_LAYERS, AROUND_RAYS) * COS_UP[:, None]
    r = np.where(np.isfinite(r) & (r > AROUND_MIN_M) & (r < SEE_M), r, 1e9)
    seen = []
    for layer in r:
        cuts = np.flatnonzero(np.abs(layer - np.roll(layer, 1)) > STEP_M)
        for a, b in zip(cuts, np.r_[cuts[1:], cuts[:1] + AROUND_RAYS]):
            rays = layer[np.arange(a, b) % AROUND_RAYS]
            if rays[0] > SEE_M or b - a < 2:
                continue
            third = (b - a) // 3
            d = float(np.mean(rays[third:b - a - third])) + 0.96 * TOWER_RADIUS
            wide = 2 * math.asin(min(1.0, TOWER_RADIUS / d))
            if abs((b - a) * STEP - wide) < 1.3 * STEP + 0.06 * wide:
                way = -math.pi + STEP * (a + b - 1) / 2
                seen.append((d * math.cos(way), d * math.sin(way)))
    seen, out = np.array(seen).reshape(-1, 2), []
    while len(seen) >= LAYERS_AGREE:
        near = np.linalg.norm(seen - seen[0], axis=1) < 0.6
        if near.sum() >= LAYERS_AGREE:
            out.append(np.median(seen[near], axis=0))
        seen = seen[~near]
    return np.array(out).reshape(-1, 2)


def _turned(angle):
    """Rows times this are turned left by `angle`."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s], [-s, c]])


class TowerPosition:
    """Call `add_scan` with each LiDAR scan and `step` often; `at` is then the better (x, y)."""

    def __init__(self):
        self.towers: list = []               # [x, y, scans]
        self.at = None
        self.offset = np.zeros(2)            # `at` minus what the autopilot believes
        self.turn = 0.0                      # true heading minus the autopilot's, radians
        self.fixed_at = -1e9
        self.trail: list = []                # (time, x, y), to match a scan with its moment

    def step(self, now, believed, velocity):
        """`believed`: the autopilot's own (x, y). Between scans its speed carries the position."""
        believed = np.array(believed[:2], float)
        if self.at is not None and self.trail and now - self.fixed_at < FRESH_S:
            self.at = self.at + np.array(velocity[:2]) * min(0.5, now - self.trail[-1][0])
            self.offset = self.at - believed
        else:
            self.at = believed + self.offset
        self.trail = (self.trail + [(now, *self.at)])[-60:]
        return self.at

    def add_scan(self, ranges, taken, yaw, learn=True):
        """`learn`: may it remember new towers? Not when its own position is in doubt."""
        if not self.trail:
            return
        then = np.array(min(self.trail, key=lambda p: abs(p[0] - taken))[1:])
        found = find_towers(ranges)
        yaw += self.turn
        pairs, new = [], []
        for p in found @ _turned(yaw) + then:
            known = min(self.towers, key=lambda t: math.dist(t[:2], p), default=None)
            if known is None or math.dist(known[:2], p) > SAME_M:
                new.append(p)
            else:
                pairs.append((known, p - then))
        if pairs:
            marks = np.array([k[:2] for k, _ in pairs])
            arms = np.array([a for _, a in pairs])      # from the drone to each, turned to the map
            # Near towers count more: what is left of the heading error moves a far one a lot.
            w = 1 / (4 + np.linalg.norm(arms, axis=1)) ** 2
            w = w[:, None] / w.sum()
            if len(pairs) > 1:
                m, a = marks - (w * marks).sum(0), arms - (w * arms).sum(0)
                turn = math.atan2((w * (a[:, :1] * m[:, 1:] - a[:, 1:] * m[:, :1])).sum(),
                                  (w * a * m).sum())
                self.turn += TURN_GAIN * turn
                arms = arms @ _turned(turn)
            move = GAIN * ((w * (marks - arms)).sum(0) - then)
            self.at = self.at + move
            self.trail = [(t, x + move[0], y + move[1]) for t, x, y in self.trail]
            self.fixed_at = taken
            for (known, _), arm in zip(pairs, arms):
                if known[2] < LEARN_SCANS and learn:
                    known[2] += 1
                    known[0] += (then[0] + move[0] + arm[0] - known[0]) / known[2]
                    known[1] += (then[1] + move[1] + arm[1] - known[1]) / known[2]
        if learn or pairs:
            self.towers += [[*p, 1] for p in new]
