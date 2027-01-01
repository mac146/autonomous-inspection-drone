"""Things standing on the site that are NOT on the drone's map: crane, mast, tree, parked lift.

This is the truth, for the simulator, the fake LiDAR and for scoring. Flight code must never
import it; the drone only learns of these things from its scans (see obstacles.py).

Everything is made of solids: (shape, centre, size, yaw, roll), with shape and size one of
    box (x, y, z)    cylinder (radius, height), upright    sphere (radius,)
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from simulation.cockpit.layout import (
    AROUND_LAYERS, AROUND_MAX_M, AROUND_MIN_M, AROUND_RAYS, AROUND_UP, BLADE_CHORD, BLADE_LENGTH,
    BLADE_THICK, HUB_HEIGHT, HUB_Z, PAD, ROTOR_X, TOWER_RADIUS, Site, blade_site, default_site,
    photo_site)

KINDS = ("crane", "mast", "tree", "lift")


@dataclass
class Obstacle:
    kind: str
    solids: list


def make(kind, x, y, rng) -> Obstacle:
    yaw = rng.uniform(-math.pi, math.pi)
    c, s = math.cos(yaw), math.sin(yaw)
    if kind == "mast":
        h = rng.uniform(10, 28)
        solids = [("cylinder", (x, y, h / 2), (rng.uniform(0.12, 0.3), h), 0, 0)]
    elif kind == "tree":
        r, trunk = rng.uniform(1.6, 3.0), rng.uniform(2.0, 4.0)
        solids = [("cylinder", (x, y, trunk / 2), (0.25, trunk), 0, 0),
                  ("sphere", (x, y, trunk + 0.8 * r), (r,), 0, 0)]
    elif kind == "lift":                     # a car-sized base, a boom and a basket
        h = rng.uniform(5, 14)
        solids = [("box", (x, y, 0.9), (3.5, 2.0, 1.8), yaw, 0),
                  ("box", (x, y, h / 2), (0.4, 0.4, h), yaw, 0),
                  ("box", (x + 0.8 * c, y + 0.8 * s, h), (1.8, 1.0, 1.1), yaw, 0)]
    else:                                    # a tower crane: mast, long arm, short arm
        h, arm = rng.uniform(9, 24), rng.uniform(8, 16)
        solids = [("box", (x, y, (h + 2) / 2), (1.0, 1.0, h + 2), yaw, 0),
                  ("box", (x + c * arm / 2, y + s * arm / 2, h), (arm, 0.7, 0.8), yaw, 0),
                  ("box", (x - c * 2, y - s * 2, h), (4.0, 0.9, 1.0), yaw, 0)]
    return Obstacle(kind, solids)


def turbine_solids(t) -> list:
    """The same shapes as world.py draws."""
    out = [("cylinder", (t.x, t.y, HUB_HEIGHT / 2), (TOWER_RADIUS, HUB_HEIGHT), 0, 0),
           ("box", (t.x, t.y, HUB_Z), (3.0, 1.3, 1.3), 0, 0),
           ("sphere", (t.x + ROTOR_X, t.y, HUB_Z), (0.6,), 0, 0)]
    for k in range(3):
        a = math.radians((t.rotor_deg or 0.0) + 120 * k)
        out.append(("box", (t.x + ROTOR_X, t.y - math.sin(a) * BLADE_LENGTH / 2,
                            HUB_Z + math.cos(a) * BLADE_LENGTH / 2),
                    (BLADE_THICK, BLADE_CHORD, BLADE_LENGTH), 0, a))
    return out


def _turn(yaw, roll):
    """Columns are the solid's own axes in the world."""
    cy, sy, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll)
    return np.array([[cy, -sy * cr, sy * sr], [sy, cy * cr, -cy * sr], [0, sr, cr]])


def gap(solid, points):
    """Metres from each point (n, 3) to the solid's surface; 0 or less inside."""
    shape, centre, size, yaw, roll = solid
    p = np.atleast_2d(np.asarray(points, float)) - centre
    if shape == "sphere":
        return np.linalg.norm(p, axis=1) - size[0]
    if shape == "cylinder":
        side, end = np.hypot(p[:, 0], p[:, 1]) - size[0], np.abs(p[:, 2]) - size[1] / 2
        return np.where((side > 0) & (end > 0), np.hypot(side, end), np.maximum(side, end))
    q = np.abs(p @ _turn(yaw, roll)) - np.array(size) / 2
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def gap_to_obstacles(obstacles, pos) -> float:
    """Metres from the drone's centre to the nearest unknown obstacle."""
    return min((float(gap(s, pos)[0]) for o in obstacles for s in o.solids), default=1e9)


def _skeleton(solid):
    """Points through the middle of a solid, half a metre apart."""
    shape, centre, size, yaw, roll = solid
    size = {"box": size, "cylinder": (0, 0, size[-1]), "sphere": (0, 0, 0)}[shape]
    k = int(np.argmax(size))
    steps = np.linspace(-0.5, 0.5, max(2, int(size[k] / 0.5)))
    return np.array(centre) + np.outer(steps * size[k], _turn(yaw, roll)[:, k])


def _fits(new, turbines):
    """Well clear of the pad, and not touching any turbine."""
    for solid in new.solids:
        points, size = _skeleton(solid), solid[2]
        thick = size[0] if solid[0] != "box" else sorted(size)[1] / 2
        if np.hypot(points[:, 0] - PAD[0], points[:, 1] - PAD[1]).min() < 5.0 + thick:
            return False
        if any(gap(part, points).min() < 1.0 + thick
               for t in turbines for part in turbine_solids(t)):
            return False
    return True


def obstacle_site(seed=None, blades=False, count=6, photos=False) -> Site:
    """The small (or the blades, or the realistic photos) site with unknown obstacles where the drone wants to fly.

    They may also stand exactly where it wants to inspect from: then it has to give that up.
    """
    rng = random.Random(f"obstacles-{seed}")
    site = (photo_site() if photos else blade_site(seed) if blades else Site(default_site()))
    reach = max(abs(t.y) for t in site.turbines) + 5
    while len(site.obstacles) < count:
        new = make(rng.choice(KINDS), rng.uniform(3, 28), rng.uniform(-reach, reach), rng)
        if _fits(new, site.turbines):
            site.obstacles.append(new)
    return site


# --- the fake LiDAR --------------------------------------------------------------------

def _rays():
    way = -math.pi + 2 * math.pi / AROUND_RAYS * np.arange(AROUND_RAYS)
    up = np.linspace(-AROUND_UP, AROUND_UP, AROUND_LAYERS)[:, None]
    return np.stack(np.broadcast_arrays(np.cos(up) * np.cos(way), np.cos(up) * np.sin(way),
                                        np.sin(up)), -1).reshape(-1, 3)


RAYS = _rays()


def _hit(solid, origin, rays):
    """Distance along each ray to the solid, inf where it misses."""
    shape, centre, size, yaw, roll = solid
    o = np.asarray(origin, float) - centre
    with np.errstate(divide="ignore", invalid="ignore"):
        if shape == "sphere":
            b, c = rays @ o, o @ o - size[0] ** 2
            t = -b - np.sqrt(b * b - c)
        elif shape == "box":
            turn = _turn(yaw, roll)
            o, d, half = o @ turn, rays @ turn, np.array(size) / 2
            a, b = (-half - o) / d, (half - o) / d
            t, last = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
            t = np.where(t <= last, t, np.nan)
        else:
            a = rays[:, 0] ** 2 + rays[:, 1] ** 2
            b = rays[:, 0] * o[0] + rays[:, 1] * o[1]
            root = np.sqrt(b * b - a * (o[0] ** 2 + o[1] ** 2 - size[0] ** 2))
            ends = (-size[1] / 2 - o[2]) / rays[:, 2], (size[1] / 2 - o[2]) / rays[:, 2]
            t = np.maximum((-b - root) / a, np.minimum(*ends))
            t = np.where(t <= np.minimum((-b + root) / a, np.maximum(*ends)), t, np.nan)
    return np.where(t > 0, t, np.inf)


def scan_solids(solids, pos, yaw, rng) -> np.ndarray:
    """All ranges of one scan, layer by layer from the lowest, as Gazebo sends them.

    `rng` is a numpy Generator. inf: nothing there; nan: one ray in 200 is lost.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    rays = RAYS @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    with np.errstate(divide="ignore"):
        out = np.where(rays[:, 2] < 0, -pos[2] / rays[:, 2], np.inf)        # the ground
    for solid in solids:
        shape, centre, size, *_ = solid
        big = size[0] if shape == "sphere" else math.hypot(
            *(v / 2 for v in size)) if shape == "box" else math.hypot(size[0], size[1] / 2)
        to = np.subtract(centre, pos)
        far = float(np.linalg.norm(to))
        if far - big > AROUND_MAX_M:
            continue
        near = (np.arange(len(rays)) if far <= big else np.flatnonzero(
            rays @ (to / far) > math.sqrt(1 - (big / far) ** 2) - 1e-6))
        out[near] = np.minimum(out[near], _hit(solid, pos, rays[near]))
    out += rng.normal(0, 0.03, len(out))
    out[out < AROUND_MIN_M] = -np.inf
    out[out > AROUND_MAX_M] = np.inf
    out[rng.random(len(out)) < 0.005] = np.nan
    return out
