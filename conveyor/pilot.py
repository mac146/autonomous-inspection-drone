"""The conveyor mission: out along one side, back along the other, returning to doubtful rollers.

Pure Python without Gazebo or PX4, so all of it is unit-tested. The flight program calls `step()`
at a fixed rate and passes on thermal pictures; it never passes anything about which rollers fail.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np

from conveyor import thermal
from conveyor.belief import Beliefs
from conveyor.count import match
from conveyor.layout import BEARING_Y, BEARING_Z, BELT_BEFORE, KEEP_OUT, ROLLERS, boxes, nearest
from conveyor.policies import REPORT_AT, _by_worth, energy_price
from conveyor.site import SPACING_M, Look
from simulation.cockpit.control import (
    BATTERY_WH, CRUISE_WH_M, HOVER_WH_S, MAX_ACCEL, MAX_CLIMB, MAX_SPEED, MAX_YAW, clamp)
from simulation.cockpit.layout import PAD

# Measured on development flights (seeds 902 and 903), not on those that are scored: readings
# against true temperatures, and seconds per look including the way there and back.
PASS = Look("fly past", 0.95, 1.4, 0.0)
CLOSE = Look("closer, same side", 1.0, 1.1, 12.0)
ACROSS = Look("closer, other side", 1.0, 1.1, 30.0, other_side=True)
OFFSET = {"pass": 0.75, "close": 1.0}

FAR_M, NEAR_M, DOWN = 8.0, 2.5, 0.45     # camera to roller, and how steeply it looks down
MOUNT_OUT, MOUNT_DOWN = 0.35, 0.30       # the camera hangs below the drone, on the belt's side
SURVEY_SPEED, LOOK_SPEED = 4.0, 3.5
APPROACH = 0.7                           # m/s per metre still to go; more overshoots in wind
RUN_UP_M = 2.0                           # flown beyond both ends
START_GATE_M = 2.5       # map (0.5) and position estimate (about 1) are never further off together
MAX_LOW_M, MAX_LIFT_M = 1.5, 2.0         # height errors beyond this are not believed
AHEAD_M, BEHIND_M = 2.6, 0.8             # a roller is read while this far ahead or behind
DWELL_PICTURES, DWELL_TIMEOUT_S = 10, 5.0
RESERVE = 0.15
SURE_OF_COUNT = 0.99      # before this no roller is worth a closer look: it may be the wrong one
FENCE_X, FENCE_Y, CEILING_Z = (-8.0, 112.0), (-8.0, 30.0), 12.0


def limit_velocity(pos, vel, solid):
    """Every command passes through here: (safe velocity, warning or None)."""
    if not all(map(math.isfinite, (*pos, *vel))):
        return (0.0, 0.0, 0.0), "Bad position or speed reading: stopping"
    warning = None
    speed = math.hypot(vel[0], vel[1])
    k = min(1.0, MAX_SPEED / speed) if speed else 1.0
    v = [vel[0] * k, vel[1] * k, clamp(vel[2], -MAX_CLIMB, MAX_CLIMB)]
    gap, away = nearest(pos, solid)
    inward = -sum(a * b for a, b in zip(v, away))
    allowed = gap - KEEP_OUT                      # slow down smoothly, stop at the limit ...
    if allowed < 0:
        allowed = max(-1.0, allowed - 0.2)        # ... and back out when inside it
    if inward > allowed:
        v = [a + (inward - allowed) * b for a, b in zip(v, away)]
        warning = "Too close to the conveyor"
    for axis, (low, high) in enumerate((FENCE_X, FENCE_Y, (PAD[2], CEILING_Z))):
        v[axis] = clamp(v[axis], 1.5 * (low - pos[axis]), 1.5 * (high - pos[axis]))
    return tuple(v), warning


class Place:
    """How far the rollers lie from where the map and the position estimate put them, in metres
    along the belt, how late pictures are, and how far the heading is off. A late picture shifts
    the rollers by speed x delay. A wrong heading shifts them by distance x angle, one way seen
    from one side of the belt and the other way from the other side (`arm`: distance with sign).

    Rollers repeat every 1.5 m, so they only refine a place that is already known to half of that.
    The start of the belt gives that before the first pass; see count.py for the second.

    Measured on PX4: the position along the belt is right to 0.2 m, but the heading is up to 11
    degrees off at first, comes right once the drone moves, and later wanders by 2 or 3."""

    def __init__(self):
        self.state = np.zeros(3)                                     # metres, seconds, radians
        self.sure = np.diag([0.4, 0.15, 0.12]) ** 2

    def shift(self, speed, arm=0.0):
        return float(self.state @ (1.0, speed, arm))

    def seen(self, off, speed, error=0.1, unique=False, arm=0.0):
        """Kalman update. unique: off is absolute, not just that of the nearest roller."""
        h = np.array([1.0, speed, arm])
        self.sure = self.sure + np.diag([0.003, 0.002, 0.003]) ** 2  # the estimates drift
        gain = self.sure @ h / (h @ self.sure @ h + error ** 2)
        miss = off - self.shift(speed, arm)
        self.state = self.state + gain * (miss if unique else math.remainder(miss, SPACING_M))
        self.sure = self.sure - np.outer(gain, h @ self.sure)

    def doubt(self):
        """Position and heading may have changed while it saw no rollers."""
        self.sure = self.sure + np.diag([0.1, 0.0, 0.03]) ** 2

    def move(self, metres, arm):
        """The rollers turned out to be elsewhere by whole spacings."""
        self.doubt()
        self.seen(self.shift(0.0, arm) + metres, 0.0, 0.01, unique=True, arm=arm)


class ConveyorPilot:
    def __init__(self, map_xy, look_seconds=90.0, on_event=lambda kind, text: None):
        """map_xy: where the map says the first roller frame is; may be half a metre off."""
        self.x0, self.y0 = map_xy
        self.on_event, self.budget = on_event, look_seconds
        self.solid = boxes(*map_xy)
        self.beliefs = Beliefs(ROLLERS)
        self.readings = {}                        # (roller, side) -> reading of the fly-past
        self.looks = []                           # {roller, look, side, reading, seconds, ...}
        self.reported = None                      # filled in once the survey is complete
        self.energy_wh, self.used = BATTERY_WH, 0.0
        self.phase, self.side, self.focus = "CLIMB", 0, None
        self.done = self._timing = self.anchored = False
        self.place = Place()
        self.lift = 0.0                           # how much higher it is than it believes
        self.vel, self.warning, self.pos = (0.0, 0.0, 0.0), None, None
        self._second, self._off, self.count_sure = [], 0, 0.0        # see _check_count
        self._seen, self._dwell, self._trail = defaultdict(list), None, deque(maxlen=40)
        self._script = self._mission()

    # --- where things are, as far as the drone knows -------------------------------

    @staticmethod
    def _arm(side, near):
        return thermal.along(side) * (NEAR_M if near else FAR_M)

    def roller(self, i, side=None, near=None):
        """Where along the belt roller i shows, seen from this side and distance (or as now)."""
        side = self.side if side is None else side
        near = self.phase == "LOOK" if near is None else near
        # Limited, so that it never waits for, or flies to, a roller beyond the end of the belt.
        return self.x0 + i * SPACING_M + clamp(
            self.place.shift(0.0, self._arm(side, near)), -START_GATE_M, START_GATE_M)

    def station(self, x, side, near=False):
        """Where the drone must be for its camera to see the roller ends at x."""
        d, s = NEAR_M if near else FAR_M, -1 if side == 0 else 1
        return (x, self.y0 + s * (BEARING_Y + d * math.cos(DOWN) + MOUNT_OUT),
                BEARING_Z + d * math.sin(DOWN) + MOUNT_DOWN)

    def camera(self, pos):
        """(x, y, z), yaw, downward tilt and distance to the line of roller ends."""
        s = -1 if self.side == 0 else 1
        y, z = pos[1] - s * MOUNT_OUT, pos[2] - MOUNT_DOWN
        out, up = max(0.5, s * (y - self.y0) - BEARING_Y), z - BEARING_Z
        return (pos[0], y, z), -s * math.pi / 2, math.atan2(up, out), math.hypot(out, up)

    # --- pictures --------------------------------------------------------------------

    def picture(self, kelvin, taken_at):
        """Use one thermal picture. Returns [(roller, column in the picture)] for drawing."""
        if self.phase not in ("START", "OUT", "BACK", "LOOK") or not self._trail:
            return []
        _, pos, side, phase, speed, lift = min(self._trail, key=lambda p: abs(p[0] - taken_at))
        if (side, phase) != (self.side, self.phase):
            return []                             # taken before it turned to something else
        (cx, _, _), _, down, distance = self.camera(pos)
        low = thermal.belt_low(kelvin, distance)
        if low is not None and abs(low) < MAX_LOW_M:
            self.lift += 0.2 * (clamp(lift + low / math.cos(down), -MAX_LIFT_M, MAX_LIFT_M) - self.lift)
        else:
            low = 0.0
        profile, x = thermal.warmest(kelvin, distance, low), thermal.places(cx, distance, side)
        arm = self._arm(side, phase == "LOOK")
        edge = thermal.belt_start(profile, x) if phase != "LOOK" else None
        if edge is not None and abs(edge - (self.x0 - BELT_BEFORE)) > START_GATE_M:
            edge = None                           # a gap in the warmth halfway along, not the start
        if edge is not None:
            self.place.seen(edge - (self.x0 - BELT_BEFORE), speed, unique=True, arm=arm)
            self.anchored = True
        elif self.anchored:
            # Whole spacings on the belt only, or the belt's own warmth would shift the answer.
            # Hovering close by, only the roller being looked at is surely in view.
            part = self._on_belt(x) if phase != "LOOK" else (
                np.abs(x - self.roller(self.focus)) <= SPACING_M / 2)
            off, clear = thermal.slip(profile[part], x[part], self.x0) if part.any() else (0, 0)
            if clear > 0.15:
                self.place.seen(off, speed, 0.1 if phase != "LOOK" else 0.3, arm=arm)
        late, seen = self.place.shift(speed) - self.place.shift(0.0), []
        # On the way back also where one more roller would be at either end: it may be one off.
        for i in range(-1, ROLLERS + 1) if phase == "BACK" else range(ROLLERS):
            at = self.roller(i) + late
            value = thermal.read(profile, x, at)
            if value is None:
                continue
            if 0 <= i < ROLLERS:
                seen.append((i, int(thermal.WIDTH / 2 + thermal.along(side) * (at - cx)
                                    * thermal.FOCAL / distance)))
            if phase == "LOOK" and i == self.focus and self._dwell is not None:
                self._dwell.append(value)
            elif (i, side) not in self.readings and phase in ("OUT", "BACK") and -BEHIND_M < thermal.along(side) * (at - cx) < AHEAD_M:
                self._seen[i, side].append(value)
        return seen

    def _on_belt(self, x):
        """Columns covering as many whole roller spacings as are in view."""
        low = max(x.min(), self.roller(0) - SPACING_M / 2)
        high = min(x.max(), self.roller(ROLLERS - 1) + SPACING_M / 2)
        whole = math.floor((high - low) / SPACING_M) if high > low else 0
        return (x >= low) & (x < low + whole * SPACING_M)

    def _finish(self, i):
        """The fly-past of a roller is over: believe the middle of its readings."""
        values = self._seen.pop((i, self.side), [])
        if not values:
            return
        value = float(np.median(values)) - OFFSET["pass"]
        if self.side == 1:
            self._second.append((i - self._off, value))
        if 0 <= i < ROLLERS:
            self.readings[i, self.side] = value
            self.beliefs.update(i, self.side, PASS, value)

    def _check_count(self):
        """Is the second pass one roller off? If so, put right what it read and where it is.

        Returns how many rollers the next ones moved by. Labels in `_second` are as they would be
        without any correction, and `_off` is the correction now in use."""
        first = [self.readings.get((i, 0), math.nan) for i in range(ROLLERS)]
        shifts, self.count_sure = match(first, self._second)
        if not shifts or self.count_sure < SURE_OF_COUNT:
            return 0
        right = {label + k: value for (label, value), k in zip(self._second, shifts)
                 if 0 <= label + k < ROLLERS}
        moved, self._off = shifts[-1] - self._off, shifts[-1]
        if right != {i: v for (i, side), v in self.readings.items() if side == 1}:
            self._believe_again(right, {label: k for (label, _), k in zip(self._second, shifts)})
        if moved:
            self.place.move(-moved * SPACING_M, self._arm(1, False))
            self._seen = defaultdict(list, {(i + moved, s): v for (i, s), v in self._seen.items()})
            self.on_event("warning", f"The warm spots do not match the first pass: it was "
                          f"{abs(moved)} roller{'s' * (abs(moved) > 1)} off. Counting again")
        return moved

    def _believe_again(self, second, shift_of):
        """Work out all beliefs anew with the second pass's readings at the right rollers."""
        self.readings = {k: v for k, v in self.readings.items() if k[1] == 0}
        self.readings.update({(i, 1): v for i, v in second.items()})
        b = self.beliefs = Beliefs(ROLLERS)
        for (i, side), value in self.readings.items():
            b.update(i, side, PASS, value)
        for k in self.looks:
            k["roller"] = min(max(k["label"] + shift_of.get(k["label"], self._off), 0), ROLLERS - 1)
            if k["reading"] is not None:
                b.update(k["roller"], k["side"], CLOSE, k["reading"])
        b.learn_normal()

    # --- the mission, one `yield` per control step -------------------------------------

    def _go(self, target, speed=LOOK_SPEED, still=False):
        """Fly straight to a point. still: also wait until it hovers there."""
        while True:
            gap = [t - p for t, p in zip(target, self.pos)]
            away = math.hypot(*gap)
            if away < 0.5 and (not still or math.hypot(*self.vel) < 0.4):
                return
            k = min(APPROACH, speed / max(away, 1e-6))
            yield [g * k for g in gap]

    def _cross(self, x, to_side):
        """Over the belt at survey height, then turn the camera round."""
        yield from self._go(self.station(x, self.side))
        yield from self._go(self.station(x, to_side))
        self.side = to_side

    def _survey(self, side):
        """Fly past everything on one side; yields None after each finished roller."""
        ahead, i = (1, 0) if side == 0 else (-1, ROLLERS)
        while -1 < i < ROLLERS or i == ROLLERS and side == 1:
            while ahead * (self.pos[0] - self.roller(i)) < BEHIND_M + 0.1:
                _, y, z = self.station(0, side)
                yield (ahead * SURVEY_SPEED, clamp(y - self.pos[1], -1.5, 1.5),
                       clamp(z - self.pos[2], -1.5, 1.5))
            self._finish(i)
            if side == 1:
                i += self._check_count()
            yield i
            i += ahead

    def _mission(self):
        b = self.beliefs
        x, y, _ = self.pos
        yield from self._go((x, y, self.station(0, 0)[2]))
        yield from self._go(self.station(self.x0, 0), still=True)
        self.phase, end = "START", self.energy_wh - 2.0 * HOVER_WH_S
        while self.energy_wh > end:               # compare the map with the rollers, hovering
            yield [0.8 * (t - p) for t, p in zip(self.station(self.x0, 0), self.pos)]
        if not self.anchored:
            self.on_event("warning", "Did not see where the belt begins: trusting the map")
            self.anchored = True
        yield from self._go(self.station(self.x0 - RUN_UP_M, 0), still=True)
        self.phase = "OUT"
        self.on_event("info", "First pass: reading every roller from the near side")
        for v in self._survey(0):
            if not isinstance(v, int):
                yield v
        b.learn_normal()
        self.on_event("info", f"Healthy rollers here run about {b.normal[0]:.0f} degrees above "
                      f"their surroundings. {int((b.fault() > 0.2).sum())} rollers look suspicious")
        self.phase = "CROSS"
        turn_x = self.x0 + ROLLERS * SPACING_M + 0.5
        yield from self._cross(turn_x, 1)

        self.phase = "BACK"
        self.on_event("info", "Second pass from the far side: sun glare shows from one side only")
        self.place.doubt()
        end = self.energy_wh - 1.5 * HOVER_WH_S   # find the rollers again before moving on
        while self.energy_wh > end:
            yield [0.8 * (t - p) for t, p in zip(self.station(turn_x, 1), self.pos)]
        waiting = ROLLERS - 1                     # looks wait until it is sure which is which
        for v in self._survey(1):
            if not isinstance(v, int):
                yield v
                continue
            if v % 10 == 0:
                self.beliefs.learn_normal()
            if self.count_sure >= SURE_OF_COUNT or v <= 0:
                for i in range(waiting, max(v, 0) - 1, -1):
                    yield from self._look_closer(i)
                waiting = v - 1
        b = self.beliefs
        b.learn_normal()
        self.reported = [int(i) for i in np.flatnonzero(b.fault() > REPORT_AT)]
        self.on_event("finding", "Report: rollers " + (", ".join(
            str(i + 1) for i in self.reported) or "none") + " are failing")
        self.phase = "HOME"
        yield from self._cross(self.x0 - 5.0, 0)
        yield from self._go((PAD[0], PAD[1], self.pos[2]))
        yield from self._go((PAD[0], PAD[1], 2.5), still=True)
        self.phase, self.done = "LAND", True
        while True:
            yield (0.0, 0.0, 0.0)

    @property
    def spare(self):
        """Seconds of closer looks left, in the time slot and in the battery."""
        metres = self.pos[0] + ROLLERS * SPACING_M / 4 + 25      # way home, not yet flown
        home_wh = metres / 2.0 * HOVER_WH_S + metres * CRUISE_WH_M
        battery_s = (self.energy_wh - RESERVE * BATTERY_WH - home_wh) / HOVER_WH_S
        return min(self.budget - self.used, battery_s)

    def _look_closer(self, i):
        """Return to roller i as long as another look is worth its price."""
        b, moved, left = self.beliefs, False, [CLOSE, ACROSS]
        while left:                               # the same look twice would show the same thing
            value, look = _by_worth(b, i, 1, left)
            if value <= 0 or look.seconds > self.spare:
                break
            rest = [_by_worth(b, k, 1, (CLOSE, ACROSS)) for k in range(i)]
            if value < energy_price(rest, self.spare):
                break
            left.remove(look)
            before, start = float(b.fault(i)), self.used
            side = 0 if look.other_side else 1
            self.on_event("decision", f"Roller {i + 1}: {before:.0%} likely failing. "
                          + ("Crossing the belt to see its other side" if look.other_side
                             else "Going closer"))
            self.focus, self.phase, self._timing = i, "RETURN", True
            if side != self.side:
                yield from self._cross(self.roller(i, side, near=True), side)
            yield from self._go(self.station(self.roller(i, side, near=True), side, near=True),
                                still=True)
            self.phase, self._dwell, end = "LOOK", [], self.used + DWELL_TIMEOUT_S
            while len(self._dwell) < DWELL_PICTURES and self.used < end:
                yield [0.8 * (t - p) for t, p in zip(
                    self.station(self.roller(i, side, near=True), side, near=True), self.pos)]
            values, self._dwell, self.phase, moved = self._dwell, None, "RETURN", True
            reading = float(np.median(values)) - OFFSET["close"] if values else None
            if values:
                b.update(i, 1, look, reading)
            self.looks.append({"roller": i, "label": i - self._off, "look": look.name, "side": side, "reading": reading,
                               "pictures": len(values), "before": round(before, 3),
                               "after": round(float(b.fault(i)), 3),
                               "seconds": round(self.used - start, 1)})
            if not values:
                self.on_event("warning", f"No picture of roller {i + 1}: moving on")
                break
            self.on_event("decision", f"Roller {i + 1}: {before:.0%} became {b.fault(i):.0%}")
        if moved:
            if self.side == 0:
                yield from self._cross(self.roller(i, 1, near=False), 1)
            yield from self._go(self.station(self.roller(i, 1, near=False), 1))
            self.looks[-1]["seconds"] = round(self.used - start, 1)
            self.focus, self.phase, self._timing = None, "BACK", False

    def _speed(self, now):
        """Along the belt, over the last quarter second as estimated; orders are not yet motion."""
        old = next((p for p in reversed(self._trail) if now - p[0] >= 0.25), None)
        return (self.pos[0] - old[1][0]) / (now - old[0]) if old else 0.0

    def step(self, dt, now, pos, yaw):
        """Next (vx, vy, vz, turn rate) in the world frame, from the estimated position."""
        moved = math.dist(pos[:2], self.pos[:2]) if self.pos else 0.0
        self.pos = (pos[0], pos[1], pos[2] + self.lift)
        self._trail.append((now, self.pos, self.side, self.phase, self._speed(now), self.lift))
        self.energy_wh -= HOVER_WH_S * dt + CRUISE_WH_M * moved
        self.used += dt if self._timing else 0.0
        wanted = next(self._script)
        change = [w - v for w, v in zip(wanted, self.vel)]
        k = min(1.0, MAX_ACCEL * dt / max(math.hypot(*change), 1e-9))
        smooth = tuple(v + c * k for v, c in zip(self.vel, change))
        self.vel, self.warning = limit_velocity(self.pos, smooth, self.solid)
        # Turned round while crossing, so that the camera is steady when it starts reading again.
        heading = 0.0 if self.phase in ("CLIMB", "START", "OUT") else math.pi
        turn = clamp(math.remainder(heading - yaw, 2 * math.pi), -MAX_YAW, MAX_YAW)
        return (*self.vel, turn)
