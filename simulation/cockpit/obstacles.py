"""Avoid what is not on the map (cranes, masts, trees, a parked lift), from LiDAR scans only.

The LiDAR looks all round, and 45 degrees up and down, because the drone also flies sideways,
backwards and straight up. Three parts:

    Avoider.add_scan   puts scans in a 3D map of half-metre cells, in the drone's own (drifting)
                       idea of where things are; what a later scan sees through is removed
    Avoider.route      the way round, through that map and the known turbines' keep-outs
    Avoider.limit      last resort: never faster than it can stop. Works on the newest scan
                       itself, turbines included, so neither drift nor a wrong map matters

Not seen: anything straight above or below that was never in view from the side, thin wires,
things lower than LOW_M, and gaps between rays (0.13 m wide at 10 m, 0.65 m high).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from simulation.cockpit.geometry import ROTOR_Z, route_around, shape
from simulation.cockpit.layout import (
    AROUND_LAYERS, AROUND_MAX_M, AROUND_MIN_M, AROUND_RAYS, AROUND_UP)

CLEAR_M = 1.5                 # from the drone's centre (radius 0.5) to anything, when stopped
BRAKE, REACT_S = 2.0, 0.4     # m/s^2, less than it can do; and the delay before it brakes
LOOK_M, KEPT_M = 15.0, 20.0   # 5 m/s needs 15 m to stop with the oldest scan, 9 m normally
FRESH_S = 1.0                 # five scans late: hold. Until then it slows with a scan's age
BLIND_HOLD_S, CRAWL = 3.0, 1.5      # then end the inspection and go home slowly

CELL_M, KEEP_M, BORDER_M = 0.5, 25.0, 4.0
HIT, ENOUGH, TOP = 2, 4, 8    # two scans make an obstacle; eight that see through it clear it
SEEN_THROUGH_M = 0.9          # a ray must pass this far beyond a cell to count against it
STALE_S = 90.0                # not seen for so long: the drone's position has drifted since
GROUND_OFF_M = 2.2            # the believed height has been 1.7 m wrong on PX4
LOW_M = 0.8                   # above the ground: the drone never flies this low
MAP_SLACK_M = 1.0             # returns this near a known turbine's keep-out are the turbine

ROOM_M, TIGHT_M = 2.5, 1.9    # the planner's distance from obstacles, and its second try
LINE_M = 1.8                  # the same for flying a straight line
REPLAN_S, MARGIN_M = 0.5, 20.0
LAYERS = 29                   # 1 m layers of the planner's grid, as bits of one integer
GAVE_UP_S, NO_WAY_S = 12.0, 4.0      # without getting nearer; without any way at all
BRISK = 1.0                   # m/s: flying slower than this by choice, it may take longer
MAX_DETOURS, HOME_TRIES = 5, 5       # then it is going round in circles; then it lands
SAME_TARGET_M = 1.0
REACHED_M = 0.8               # as in control.py


def _ray_table():
    way = -math.pi + 2 * math.pi / AROUND_RAYS * np.arange(AROUND_RAYS)
    up = np.linspace(-AROUND_UP, AROUND_UP, AROUND_LAYERS)[:, None]
    return np.stack(np.broadcast_arrays(np.cos(up) * np.cos(way), np.cos(up) * np.sin(way),
                                        np.sin(up)), -1).reshape(-1, 3)


RAYS = _ray_table()


def without_seams(ranges):
    """Gazebo draws this LiDAR as four pictures. In the column where two of them meet it sometimes
    reports something a few metres away that is not there. Such a return counts as no reading when
    the rays on both sides of it see past it; anything real is wider than one ray."""
    r = np.array(ranges, np.float32)
    if r.size == len(RAYS):
        image = r.reshape(AROUND_LAYERS, AROUND_RAYS)
        seams = AROUND_RAYS // 8 + AROUND_RAYS // 4 * np.arange(4)
        beside = np.fmin(image[:, seams - 1], image[:, (seams + 1) % AROUND_RAYS])
        image[:, seams] = np.where(image[:, seams] < beside - 0.5, np.nan, image[:, seams])
    return r


def _ball(radius):
    """Offsets of all grid cells (1 m) within `radius` of a point near the middle of one."""
    r = int(radius) + 1
    grid = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return grid[np.linalg.norm(grid, axis=1) <= radius + 0.2]


def _grow(a, out):
    """Spread bits one cell along x and y into `out`."""
    out[1:] |= a[:-1]
    out[:-1] |= a[1:]
    wide = out.copy()
    out[:, 1:] |= wide[:, :-1]
    out[:, :-1] |= wide[:, 1:]
    return out


class Avoider:
    def __init__(self, fence_x, fence_y):
        self.fence = fence_x, fence_y
        self.low = np.array([fence_x[0] - BORDER_M, fence_y[0] - BORDER_M, 0.0])
        size = np.array([fence_x[1] + BORDER_M, fence_y[1] + BORDER_M, 36.0]) - self.low
        self.shape = tuple(int(v) for v in np.ceil(size / CELL_M))
        self.score = np.zeros(self.shape, np.int8).ravel()
        self.seen = np.full(self.score.size, -1e9)
        self.known = np.zeros(0, int)        # cells with a score
        self.points = np.zeros((0, 3))       # centres of the occupied cells
        self.turbines: list = []
        self.poses = deque(maxlen=40)        # (time, position, heading) as believed
        self.now, self.since_tick = None, 0.0
        self.scan_at = None                  # when the newest scan was taken
        self.near = np.zeros((0, 3))         # that scan's returns, and remembered cells
        self.blind_since = None
        self.room, self.home_tries, self.routed_at = ROOM_M, 0, -1e9
        self.given_up: list = []             # targets it could not reach
        self.forget_target()

    # --- the map -------------------------------------------------------------------

    def add_scan(self, ranges, taken_at):
        """One scan, layers from the lowest up. inf: nothing there. nan: no reading.

        Anything nearer than AROUND_MIN_M is the drone itself and counts as no reading.
        """
        r = np.asarray(ranges, np.float32)
        if r.size != len(RAYS) or not self.poses or (
                self.scan_at is not None and taken_at <= self.scan_at):
            return
        _, pos, yaw = min(self.poses, key=lambda p: abs(p[0] - taken_at))
        pos = np.array(pos)
        hit = np.isfinite(r) & (r >= AROUND_MIN_M) & (r < AROUND_MAX_M)
        if not hit.any() and not (r == np.inf).any():
            return                           # a dead sensor: not a fresh scan
        c, s = math.cos(yaw), math.sin(yaw)
        p = (RAYS[hit] * r[hit, None]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + pos
        p = p[p[:, 2] > self._ground(p, pos) + LOW_M]
        self.scan_at = taken_at
        self.near_scan = p[np.linalg.norm(p - pos, axis=1) < KEPT_M]
        self._update_cells(p[self._unknown(p)], r, pos, yaw, taken_at)
        self._pick_near(pos)

    @staticmethod
    def _ground(p, pos):
        """Height of the ground as the drone believes it: its own height drifts too."""
        below = p[(p[:, 2] < GROUND_OFF_M) & (pos[2] - p[:, 2] > 0.3 * np.hypot(
            *(p[:, :2] - pos[:2]).T))]
        # Not the middle one: a container under the drone must not pass for the ground.
        return float(np.percentile(below[:, 2], 20)) if len(below) > 30 else 0.0

    def _unknown(self, p):
        """Which returns are not from a turbine the drone knows."""
        keep = np.ones(len(p), bool)
        for t in self.turbines:
            for z, here in ((0.0, p[:, 2] <= ROTOR_Z), (ROTOR_Z + 1, p[:, 2] > ROTOR_Z)):
                cx, cy, half, radius = shape(t, z)
                away = np.hypot(p[:, 0] - cx, np.maximum(np.abs(p[:, 1] - cy) - half, 0))
                keep &= ~(here & (away < radius + MAP_SLACK_M))
        return keep

    def _centres(self, cells):
        return (np.stack(np.unravel_index(cells, self.shape), 1) + 0.5) * CELL_M + self.low

    def _update_cells(self, p, r, pos, yaw, now):
        ijk = ((p[np.linalg.norm(p - pos, axis=1) < KEEP_M] - self.low) / CELL_M).astype(int)
        ijk = ijk[((ijk >= 0) & (ijk < self.shape)).all(1)]
        hits = np.unique(np.ravel_multi_index(ijk.T, self.shape))
        self.seen[hits] = now
        known = self.known[self.seen[self.known] != now]
        # Cells where this scan looked straight through, in every ray around the cell's centre.
        d = self._centres(known) - pos
        far = np.linalg.norm(d, axis=1)
        col = np.rint((np.arctan2(d[:, 1], d[:, 0]) - yaw + math.pi)
                      / (2 * math.pi) * AROUND_RAYS).astype(int)
        row = np.rint((np.arcsin(np.clip(d[:, 2] / np.maximum(far, 1e-6), -1, 1)) / AROUND_UP + 1)
                      / 2 * (AROUND_LAYERS - 1)).astype(int)
        through = (far < KEEP_M) & (row >= 0) & (row < AROUND_LAYERS)
        image = np.where(np.isnan(r), -1.0, r).reshape(AROUND_LAYERS, AROUND_RAYS)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                beyond = image[np.clip(row + i, 0, AROUND_LAYERS - 1), (col + j) % AROUND_RAYS]
                through &= beyond > far + SEEN_THROUGH_M
        self.score[known[through]] -= 1
        # A map corrected since, by measuring a turbine, may now explain an old cell.
        gone = (now - self.seen[known] > STALE_S) | ~self._unknown(self._centres(known))
        self.score[known[gone]] = 0
        self.score[hits] = np.minimum(self.score[hits] + HIT, TOP)
        self.known = np.concatenate([known[self.score[known] > 0], hits])
        self.points = self._centres(self.known[self.score[self.known] >= ENOUGH])

    def _pick_near(self, pos):
        """What `limit` must watch: the scan, and remembered cells it could not see."""
        d = self.points - pos
        far = np.linalg.norm(d, axis=1)
        hidden = (far < AROUND_MIN_M + 0.5) | (
            (far < KEPT_M) & (np.abs(d[:, 2]) > math.sin(AROUND_UP) * far))
        self.near = np.concatenate([self.near_scan, self.points[hidden]])

    # --- last resort ---------------------------------------------------------------

    def tick(self, now, pos, yaw, turbines):
        """Call first in every control step. Returns True once it has been blind too long."""
        before, self.now, self.turbines = self.now or now, now, turbines
        self.since_tick = now - before
        self.poses.append((now, tuple(pos), yaw))
        if now - self.routed_at > 1.0:       # somebody else was flying
            self.forget_target()
        if self.age <= FRESH_S:
            self.blind_since = None
            return False
        if self.blind_since is None:
            self.blind_since = now
        self.best_at += now - before         # waiting for a scan is not being stuck
        return now - self.blind_since > BLIND_HOLD_S

    @property
    def age(self):
        """Seconds since the newest scan."""
        return 1e9 if self.scan_at is None else self.now - self.scan_at

    def _closing(self, pos):
        """(unit vectors to the things near, fastest safe speed towards each, distances)."""
        things = self.near if self.age <= FRESH_S else np.concatenate([self.near, self.points])
        d = things - np.asarray(pos)
        far = np.linalg.norm(d, axis=1)
        close = (far < LOOK_M) & (far > 1e-6)
        d, far = d[close], far[close]
        wait = BRAKE * (REACT_S + min(self.age, FRESH_S))
        return d / far[:, None], np.sqrt(
            wait * wait + 2 * BRAKE * np.maximum(far - CLEAR_M, 0)) - wait, far

    def slide(self, pos, vel):
        """Turn a velocity along obstacles instead of into them, and away from one that a gust
        has pushed the drone too near to."""
        ways, allowed, far = self._closing(pos)
        allowed -= np.clip(CLEAR_M - 0.1 - far, 0, 0.8)
        v = np.array(vel, float)
        for _ in range(6):
            over = ways @ v - allowed if len(ways) else np.zeros(1)
            k = int(over.argmax())
            if over[k] <= 1e-6:
                break
            v -= over[k] * ways[k]
        return tuple(map(float, v))

    def limit(self, pos, vel, warning=None):
        """The same velocity, slowed until it can stop in time. Nothing may come after this."""
        speed = math.sqrt(sum(v * v for v in vel))
        if speed < 1e-9 or not math.isfinite(speed):
            return (0.0, 0.0, 0.0), warning
        scale = 1.0
        if self.age > FRESH_S:
            hold = self.scan_at is None or self.now - self.blind_since < BLIND_HOLD_S
            scale = 0.0 if hold else min(1.0, CRAWL / speed)
            warning = "No LiDAR: " + ("holding" if hold else "flying slowly")
        ways, allowed, _ = self._closing(pos)
        closing = ways @ np.array(vel)
        fast = closing * scale > allowed + 1e-9
        if fast.any():
            scale = float((allowed[fast] / closing[fast]).min())
            warning = "Obstacle ahead"
        self.held_back |= scale < 0.5
        return tuple(v * scale for v in vel), warning

    # --- the way round -------------------------------------------------------------

    def forget_target(self):
        self.target = None
        self.path: list = []
        self.planned_at = -1e9
        self.no_way_since = self.why = None
        self.held_back = False
        self.best, self.best_at, self.detours = 1e9, self.now or 0.0, 0

    def unhurried(self, speed):
        """The pilot wants only this speed now: getting nearer slowly is then not being stuck."""
        self.best_at += self.since_tick * (1 - min(1.0, speed / BRISK))

    def _line_is_clear(self, a, b):
        """Straight flight a-b stays LINE_M from obstacles, or leaves one it is already near."""
        if not len(self.points):
            return True
        a, d = np.asarray(a, float), np.subtract(b, a)
        rel = self.points - a
        k = np.clip(rel @ d / max(d @ d, 1e-9), 0, 1)
        nearest = np.linalg.norm(rel - k[:, None] * d, axis=1)
        start = np.linalg.norm(rel, axis=1)
        return bool((nearest >= np.minimum(LINE_M, start - 0.05)).all())

    def route(self, pos, target, turbines):
        """Next point to steer for. Hovers, and sets `stuck`, when there is no way."""
        pos, target, self.routed_at = tuple(map(float, pos)), tuple(map(float, target)), self.now
        if self.target is None or math.dist(target, self.target) > SAME_TARGET_M:
            self.forget_target()
            self.target = target
        point = route_around(pos, target, turbines)
        if self._line_is_clear(pos, point) and self._line_is_clear(point, target):
            self.path, self.no_way_since = [], None
            self._progress(math.dist(pos, target), math.dist(pos, target))
            return point
        if self.now - self.planned_at > REPLAN_S or (not self.path and self.no_way_since is None):
            self.planned_at = self.now
            self.path = self._plan(pos, target, turbines)
            self.held_back = True            # so that getting nowhere counts as stuck
            if self.path:
                self.no_way_since = None
            elif self.no_way_since is None:
                self.no_way_since, self.hover = self.now, pos
        if not self.path:
            self._progress(math.dist(pos, target), self.best)
            return self.hover
        while len(self.path) > 1 and (math.dist(pos, self.path[0]) < 0.7
                                      or self._open_cells(pos, self.path[1])):
            self.path.pop(0)
        way = [pos, *self.path]
        self._progress(math.dist(pos, target), sum(map(math.dist, way, way[1:])))
        return self.path[0]

    def _progress(self, straight, left):
        longer = left > self.best + 5        # the way it was following turned out to be closed
        self.detours += longer
        if longer or left < self.best - 0.5:
            self.best, self.best_at, self.held_back = left, self.now, False
        if straight < REACHED_M:
            self.best_at, self.detours = self.now, 0

    @property
    def stuck(self):
        """Time to give up on this target."""
        if self.target is None:
            return False
        return ((self.no_way_since is not None and self.now - self.no_way_since > NO_WAY_S)
                or (self.held_back and self.now - self.best_at > GAVE_UP_S)
                or self.detours > MAX_DETOURS)

    def _blocked_cells(self, turbines):
        """Grid of 1 m columns over the box in self.corner, a bit for each layer."""
        nx, ny = self.size
        x = self.corner[0] + 0.5 + np.arange(nx)[:, None]
        y = self.corner[1] + 0.5 + np.arange(ny)[None, :]
        out = np.full((nx, ny), 0b11, np.uint32)                 # not below 2 m
        under = np.uint32((1 << int(ROTOR_Z)) - 1)
        over = np.uint32(((1 << LAYERS) - 1) & ~int(under))
        for t in turbines:
            for z, bits in ((0.0, under), (ROTOR_Z + 1, over)):
                cx, cy, half, radius = shape(t, z)
                near = np.hypot(x - cx, np.maximum(np.abs(y - cy) - half, 0)) < radius + 0.3
                out[near] |= bits
        p = np.unique(np.floor(self.points - self.corner).astype(int), axis=0)
        cells = (p[:, None] + _ball(self.room)[None]).reshape(-1, 3)
        cells = cells[((cells >= 0) & (cells < (nx, ny, LAYERS))).all(1)]
        solid = np.zeros((nx, ny, LAYERS), bool)
        solid[tuple(cells.T)] = True
        return out | (solid * (np.uint32(1) << np.arange(LAYERS, dtype=np.uint32))).sum(
            2, dtype=np.uint32)

    def _cell(self, p):
        return tuple(int(min(max(math.floor(v - o), 0), n - 1))
                     for v, o, n in zip(p, self.corner, (*self.size, LAYERS)))

    def _free_near(self, p, reach):
        """The free cell nearest to a point, or None."""
        i, j, k = self._cell(p)
        best = None
        for a in range(max(0, i - reach), min(self.size[0], i + reach + 1)):
            for b in range(max(0, j - reach), min(self.size[1], j + reach + 1)):
                column = int(self.blocked[a, b])
                for c in range(max(0, k - reach), min(LAYERS, k + reach + 1)):
                    if not column >> c & 1:
                        d = math.dist(p, (a + 0.5 + self.corner[0], b + 0.5 + self.corner[1], c + 0.5))
                        if best is None or d < best[0]:
                            best = d, (a, b, c)
        return best and best[1]

    def _open_cells(self, a, b):
        """Is the straight line free in the grid? A blocked start (pushed too near) is allowed."""
        n = max(2, int(math.dist(a, b) / 0.4))
        p = np.asarray(a) + np.linspace(0, 1, n + 1)[:, None] * np.subtract(b, a)
        i, j, k = np.clip((p - self.corner).astype(int), 0,
                          (self.size[0] - 1, self.size[1] - 1, LAYERS - 1)).T
        shut = (self.blocked[i, j] >> k.astype(np.uint32)) & 1
        free = np.flatnonzero(shut == 0)
        return len(free) > 0 and free[0] * 0.4 < 3.0 and not shut[free[0]:].any()

    def _plan(self, pos, target, turbines):
        """Corners of a short way to the target, or [] if there is none."""
        # Too near an obstacle to fly there at all?
        if len(self.points) and np.linalg.norm(
                self.points - target, axis=1).min() < CLEAR_M + 0.2:
            self.why = "an unknown obstacle is in its place"
            return []
        self.why = "unknown obstacles block the way"
        low = [max(math.floor(min(pos[k], target[k]) - MARGIN_M), math.ceil(self.fence[k][0]))
               for k in (0, 1)]
        high = [min(math.ceil(max(pos[k], target[k]) + MARGIN_M), math.floor(self.fence[k][1]))
                for k in (0, 1)]
        self.corner = np.array([*low, 0.0])
        self.size = tuple(max(1, h - l) for l, h in zip(low, high))
        self.blocked = self._blocked_cells(turbines)
        start, goal = self._free_near(pos, 3), self._free_near(target, 2)
        if start and goal:
            cells = self._flood(start, goal)
            if cells:
                return self._straighten(pos, target, cells)
        # Alternate with a tighter squeeze, so that one call never does two searches.
        self.room = TIGHT_M if self.room == ROOM_M else ROOM_M
        return []

    def _flood(self, start, goal):
        """Spread from the goal until the start is reached, then walk back."""
        free = ~self.blocked & np.uint32((1 << LAYERS) - 1)
        wave = np.zeros(self.size, np.uint32)
        wave[goal[:2]] = 1 << goal[2]
        waves, home = [wave], 1 << start[2]
        one = np.uint32(1)
        while not int(wave[start[:2]]) & home:
            free &= ~wave
            up = wave | wave << one | wave >> one
            if len(waves) % 2:               # every other step includes the diagonals
                new = _grow(up, up.copy())
            else:
                new = up
                new[1:] |= wave[:-1]
                new[:-1] |= wave[1:]
                new[:, 1:] |= wave[:, :-1]
                new[:, :-1] |= wave[:, 1:]
            wave = new & free
            if not wave.any():
                return []
            waves.append(wave)
        cells = [start]
        for wave in waves[-2::-1]:
            i, j, k = cells[-1]
            cells.append(min(
                ((a, b, c) for a in range(max(0, i - 1), min(self.size[0], i + 2))
                 for b in range(max(0, j - 1), min(self.size[1], j + 2))
                 for c in range(max(0, k - 1), min(LAYERS, k + 2))
                 if int(wave[a, b]) >> c & 1), key=lambda n: math.dist(n, goal)))
        return cells

    def _straighten(self, pos, target, cells):
        """Keep only the corners: from each, go to the farthest cell in a free straight line."""
        points = [tuple(np.add(c, 0.5) + self.corner) for c in cells]
        out, at, here = [], 0, pos
        while at < len(points) - 1:
            good, bad = at + 1, len(points)
            while bad - good > 1:
                middle = (good + bad) // 2
                if self._open_cells(here, points[middle]):
                    good = middle
                else:
                    bad = middle
            at, here = good, points[good]
            out.append(here)
        # The last cell is only near the target; the target itself was checked.
        if out and self._line_is_clear(out[-1], target):
            out[-1:] = [target] if self._open_cells(out[-2] if len(out) > 1 else pos,
                                                    target) else [out[-1], target]
        return out or [target]


def watch(pilot, now, pos, yaw):
    """Every control step, before deciding where to fly: blind or stuck drones change their plan."""
    avoider = pilot.obstacles
    if avoider.tick(now, pos, yaw, pilot.turbines) and pilot.mode == "AUTO":
        pilot.on_event("warning", "No LiDAR: returning slowly")
        pilot.mode, pilot.auto = "HOME", None
    if avoider.stuck and pilot.mode in ("AUTO", "HOME"):
        _give_up(pilot, avoider)


def _give_up(pilot, avoider):
    """The current target cannot be reached: leave it out, say so, and carry on."""
    auto, why = pilot.auto, avoider.why or "an unknown obstacle is in the way"
    avoider.given_up.append(avoider.target)
    avoider.forget_target()
    if pilot.mode == "HOME":
        avoider.home_tries += 1
        if avoider.home_tries >= HOME_TRIES:
            pilot.on_event("warning", "No way home past unknown obstacles: landing here")
            pilot.mode, pilot.auto = "LANDING", None
    elif auto.phase in ("DWELL", "RELOOK"):
        auto._report(auto.focus["conf"], False)
        auto._finish_mark()
    elif auto.phase == "BLADES" and auto.stops:
        side, blade = auto.stops[0][:2]
        auto._skip(f"{side} of blade {'ABC'[blade]}", why)
        auto.stops = [s for s in auto.stops if s[:2] != (side, blade)]
        auto.spotted, auto.seen, auto.held_s = None, 0, 0.0
    elif auto.phase == "SCAN" and auto.blades:
        auto._skip("rest of the tower", why)
        auto.phase, auto.timer, auto.seen = "LOOK", 0.0, 0
    elif auto.phase in ("APPROACH", "SCAN", "LOOK"):
        auto._skip({"APPROACH": "turbine", "SCAN": "rest of the tower", "LOOK": "blades"}[
            auto.phase], why)
        auto._next_turbine()
    else:                                    # cannot even climb from the pad
        pilot.on_event("warning", f"Going back: {why}")
        pilot.mode, pilot.auto = "HOME", None
