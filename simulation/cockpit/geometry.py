"""Keep-out shapes around a turbine, and the shortest way round them.

Near the ground a turbine is just a tower. At rotor height it is a capsule: the blades have
stopped, so they fill a flat slab across y, and the drone may work close in front or behind.
"""
from __future__ import annotations

import itertools
import math

from simulation.cockpit.layout import BLADE_LENGTH, HUB_HEIGHT, TOWER_RADIUS

TOWER_KEEPOUT = TOWER_RADIUS + 2.2           # from the tower axis
ROTOR_KEEPOUT = 4.0                          # in front: 2.3 m from the blades; behind: 2.5 m
ROTOR_CENTRE = 0.0                           # from the nacelle, which sticks out that way
ROTOR_Z = HUB_HEIGHT - BLADE_LENGTH - 1.5    # above this, keep clear of the blades
CORNER = 1.2                                 # extra room when flying round


def shape(t, z):
    """(centre x, centre y, half length along y, radius) of the no-fly capsule at height z."""
    if z > ROTOR_Z:
        return t.x + ROTOR_CENTRE, t.y, BLADE_LENGTH, ROTOR_KEEPOUT
    return t.x, t.y, 0.0, TOWER_KEEPOUT


def clearance(x, y, t, z):
    """(distance outside the no-fly area, unit vector pointing away from it)."""
    cx, cy, half, radius = shape(t, z)
    dx, dy = x - cx, y - min(max(y, cy - half), cy + half)
    r = math.hypot(dx, dy)
    return (r - radius, dx / r, dy / r) if r > 1e-6 else (-radius, -1.0, 0.0)


def _open(a, b, t, z, limit):
    """Is the straight line a-b at least `limit` metres outside the no-fly area?"""
    steps = max(1, int(math.dist(a, b) / 0.4))
    for i in range(steps + 1):
        if clearance(a[0] + (b[0] - a[0]) * i / steps, a[1] + (b[1] - a[1]) * i / steps,
                     t, z)[0] < limit:
            return False
    return True


def _far(a, b, t):
    """Quick test: the line a-b passes nowhere near this turbine."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    k = ((t.x - a[0]) * dx + (t.y - a[1]) * dy) / (dx * dx + dy * dy)
    k = min(max(k, 0.0), 1.0)
    return math.hypot(a[0] + k * dx - t.x, a[1] + k * dy - t.y) > (
        BLADE_LENGTH + ROTOR_KEEPOUT + abs(ROTOR_CENTRE) + 0.5)


def route_around(pos, target, turbines):
    """Next point to steer for: the target, or a corner on the shortest way round."""
    a, b, z = tuple(pos[:2]), tuple(target[:2]), max(pos[2], target[2])
    if math.dist(a, b) < 1e-6:
        return target
    first = None
    for t in turbines:
        if _far(a, b, t):
            continue
        near = min(clearance(*a, t, z)[0], clearance(*b, t, z)[0])
        limit = min(0.3, near - 0.05)        # gusts may already have pushed it closer
        if not _open(a, b, t, z, limit):
            distance = math.dist(a, (t.x, t.y))
            if first is None or distance < first[0]:
                first = distance, t, limit
    if first is None:
        return target
    _, t, limit = first
    cx, cy, half, radius = shape(t, z)
    off = radius + CORNER
    corners = [(cx + i * off, cy + j * (half + off)) for i in (-1, 1) for j in (-1, 1)]
    best = None
    for count in (1, 2, 3):
        if best is not None:
            break
        for via in itertools.permutations(corners, count):
            path = [a, *via, b]
            length = sum(math.dist(p, q) for p, q in zip(path, path[1:]))
            if (best is None or length < best[0]) and all(
                    _open(p, q, t, z, limit) for p, q in zip(path, path[1:])):
                best = length, via[0]
    return target if best is None else (*best[1], target[2])
