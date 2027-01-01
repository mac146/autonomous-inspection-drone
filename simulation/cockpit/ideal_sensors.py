"""What the camera and LiDAR would report, worked out from the true site.

For tests and flight evaluations without rendered pictures. The autopilot gets the same kind
of readings as from the real detectors, and never the truth itself.
"""
from __future__ import annotations

import math

from simulation.cockpit.layout import (
    BLADE_LENGTH, BLADE_THICK, CAM_FORWARD, HUB_Z, LIDAR_FOV, ROTOR_X, TOWER_RADIUS)

HALF_WIDE, HALF_HIGH = 0.68, 0.45        # what the camera sees, as a share of the distance


class Seen:
    def __init__(self, height, left, confidence=0.8):
        self.height, self.left, self.confidence = height, left, confidence

    def locate(self, camera_z, distance):
        return self.height, self.left


def mark_position(t, m):
    """(x, y, z, +1 if it is seen when facing +x else -1)."""
    if m.blade < 0:
        return t.x - TOWER_RADIUS, t.y, m.z, 1
    a = math.radians(t.rotor_deg + 120 * m.blade)
    sign = 1 if m.side == "front" else -1
    return (t.x + ROTOR_X - sign * BLADE_THICK / 2, t.y - math.sin(a) * m.along,
            HUB_Z + math.cos(a) * m.along, sign)


def _behind_tower(pos, t, x, y):
    """Is the tower between the drone (behind the rotor) and a point on a blade?"""
    dx, dy = x - pos[0], y - pos[1]
    k = ((t.x - pos[0]) * dx + (t.y - pos[1]) * dy) / (dx * dx + dy * dy)
    return 0 < k < 1 and math.hypot(pos[0] + k * dx - t.x, pos[1] + k * dy - t.y) < TOWER_RADIUS


def look(turbines, pos, yaw, keep=lambda m: m.is_defect):
    """Defects in view within 8 m."""
    out = []
    sign = 1 if math.cos(yaw) > 0 else -1
    if abs(math.sin(yaw)) > 0.25:
        return out
    for t in turbines:
        for m in t.marks:
            x, y, z, facing = mark_position(t, m)
            gap = sign * (x - pos[0]) - CAM_FORWARD
            if (facing == sign and 0 < gap < 8 and keep(m)
                    and abs(y - pos[1]) < gap * HALF_WIDE and abs(z - pos[2]) < gap * HALF_HIGH
                    and not (m.blade >= 0 and sign < 0 and z < HUB_Z
                             and _behind_tower(pos, t, x, y))):
                out.append(Seen(z, sign * (y - pos[1])))
    return out


def lidar_tower(turbines, pos, yaw, rng):
    """(forward, left) of the nearest tower in the LiDAR's view, or None."""
    best = None
    for t in turbines:
        dx, dy = t.x - pos[0], t.y - pos[1]
        forward = dx * math.cos(yaw) + dy * math.sin(yaw)
        left = -dx * math.sin(yaw) + dy * math.cos(yaw)
        r = math.hypot(dx, dy)
        if r < 15 and abs(math.atan2(left, forward)) < LIDAR_FOV / 2 and (
                best is None or r < best[0]):
            best = r, forward + rng.gauss(0, 0.05), left + rng.gauss(0, 0.05)
    return best and best[1:]


def sense(auto, turbines, pos, yaw, rng, believed_pos=None, believed_yaw=None):
    """Give the autopilot its LiDAR and blade-angle readings. About 5 a second is realistic.

    The reading depends on where the drone is; it is used with where the drone thinks it is.
    """
    tower = lidar_tower(turbines, pos, yaw, rng)
    if tower:
        auto.tower_seen(believed_pos or pos, yaw if believed_yaw is None else believed_yaw, *tower)
    if auto.wants_blade_angle and auto.i < len(turbines):
        auto.blade_angle_seen((turbines[auto.i].rotor_deg + rng.gauss(0, 2)) % 120)


def scan_around(site, pos, yaw, rng):
    """One scan of the all-round LiDAR, unknown obstacles included. `rng`: numpy Generator."""
    from simulation.cockpit.site_obstacles import scan_solids, turbine_solids
    return scan_solids([s for t in site.turbines for s in turbine_solids(t)]
                       + [s for o in site.obstacles for s in o.solids], pos, yaw, rng)


def gap_to_turbine(t, pos):
    """Metres from the drone's centre to the nearest part of the real turbine."""
    x, y, z = pos
    axis = math.hypot(x - t.x, y - t.y)
    if axis > 15:
        return axis - BLADE_LENGTH - 2           # far away: a safe underestimate
    gap = axis - TOWER_RADIUS if z < HUB_Z else 1e9
    gap = min(gap, math.dist(pos, (min(max(x, t.x - 1.7), t.x + 1.5), min(max(y, t.y - 0.65),
              t.y + 0.65), min(max(z, HUB_Z - 0.65), HUB_Z + 0.65))))        # nacelle
    for k in range(3):
        a = math.radians((t.rotor_deg or 0.0) + 120 * k)
        along = min(max(-math.sin(a) * (y - t.y) + math.cos(a) * (z - HUB_Z), 0.0), BLADE_LENGTH)
        gap = min(gap, math.dist(pos, (t.x + ROTOR_X, t.y - math.sin(a) * along,
                                       HUB_Z + math.cos(a) * along)) - 0.25)
    return gap
