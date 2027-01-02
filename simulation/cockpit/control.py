"""Flight control for the cockpit: hold-to-move input, safety limits, autopilot.

Pure Python with no Gazebo or ROS imports, so all of it is unit-tested. The server
calls `Pilot.step()` at a fixed rate and sends the returned body-frame velocity.

Every command, manual or automatic, passes through `limit_velocity`, and every
autopilot decision passes through the project's SafetyPolicy.
"""
from __future__ import annotations

import math

from decision_engine.types import Action
from environment_state.state import EnvironmentState
from perception.observation import Observation
from perception.zoom_photo import RotorDrift
from safety_policy.safety import SafetyPolicy
from simulation.cockpit.geometry import ROTOR_Z, clearance, route_around
from simulation.cockpit.layout import (
    BLADE_LENGTH, BLADE_THICK, CAM_FORWARD, HUB_Z, PAD, ROTOR_X, TOWER_RADIUS)
from simulation.cockpit.obstacles import watch

MAX_SPEED, MAX_CLIMB, MAX_YAW = 5.0, 3.0, 1.2
MAX_ACCEL = 3.0
INPUT_TIMEOUT_S = 0.5             # no fresh input -> stop
FLOOR_Z, CEILING_Z = PAD[2], 30.0
FENCE_X, FENCE_Y = (-15.0, 45.0), (-45.0, 45.0)

STANDOFF, CLOSE_UP = 5.0, 3.0     # camera-side distance from the tower surface
SCAN_BOTTOM, SCAN_TOP, SCAN_SPEED = 3.0, 14.0, 2.0
DWELL_S, RELOOK_S = 2.5, 1.0
# Blades, seen from the front (upwind) and then from behind. Distances from the blade plane.
LOOK_DISTANCE = 14.0              # far enough to see the whole rotor and its angle
BLADE_FRONT, BLADE_FRONT_CLOSE, BLADE_BACK = 4.5, 3.1, 7.0
BLADE_ROOT, BLADE_TIP, BLADE_SPEED = 1.3, 5.6, 1.5
FIND_TIMEOUT_S = 12.0
BLADES_S = 85.0                   # measured: both sides of three blades, and getting there
TOWER_READINGS, ANGLE_READINGS = 5, 5
CONFIRM_FRAMES = 3
ZOOM_BLADE_SPEED = 1.0            # at most; a photo shows 1.4 m of blade
ZOOM_STEP_M, ZOOM_SLOWEST = 0.5, 0.15    # blade between two judged photos; m/s on a slow computer
ZOOM_END_M = 0.25                 # how close to both ends of a blade a scan must get
ZOOM_HOLD_S = 8.0                 # longest stop, per blade side, to make sure of a sighting
ZOOM_LAST_PHOTOS, ZOOM_LAST_S = 2, 5.0   # wait for these at the end of a blade, at most so long
ZOOM_LOST, ZOOM_SEARCH_M = 2, 0.6 # photos without the blade: then look this far beside it
ZOOM_SEARCH_MAX_S = 4.0           # longest stop for that, per blade side; the tower may hide it
ZOOM_SEEN_AGAIN = 0.5             # share of close-up photos that must show the damage again
BATTERY_CHANGE_S = 30.0           # on the pad, before it flies on
SPARE_PCT = 4.0                   # kept above the critical battery when planning a turbine
REACHED_M = 0.8                   # gusts make a tighter tolerance unreachable
# Measured on PX4: this drone cannot fly faster than about 9.5 m/s through the air.
MAX_WIND = 5.0                    # m/s, average at takeoff
WIND_GO_HOME, WIND_LAND = 7.5, 9.5
# Once a squall overpowers the drone it goes where the wind goes, and no reaction is quick
# enough 5 m from a tower. So only inspect when the wind does not blow towards the towers.
MAX_WIND_TO_TOWERS, TO_TOWERS_GO_HOME = 1.5, 3.5
MAX_AIRSPEED = 7.5                # the rest is margin for gusts
WIND_SMOOTH_S = 1.5
BLOWN_AWAY_M = 2.0                # this far outside the fence: land at once
SAME_DEFECT_M = 1.5

# 18 Wh pack and hover/cruise draw, from dynamics.energy.FlightEnergyModel.calibrate().
BATTERY_WH, HOVER_WH_S, CRUISE_WH_M = 18.0, 0.016568, 0.0003
PLAN_SPEED = 3.5                  # slower than MAX_SPEED, to allow for braking
# On PX4 in 4 to 5 m/s wind, travel took 1.24 to 1.48 times as long as planned. Start from
# there, then learn the real figure in flight; PACE_TRUST_S is how long the guess counts.
PACE_GUESS, PACE_TRUST_S = 1.4, 90.0
LANDING_S = 20.0                  # coming down at the pad, measured on PX4
PACE_GUESS_BLADES = 1.1           # most of that plan is BLADES_S, which was measured on PX4


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def limit_velocity(pos, vel, turbines, fence_x=FENCE_X, fence_y=FENCE_Y):
    """Return (safe world velocity, warning or None)."""
    x, y, z = pos
    vx, vy, vz = vel
    warning = None
    # NaN passes every comparison below and would come out as full speed.
    if not all(map(math.isfinite, (*pos, *vel))):
        return (0.0, 0.0, 0.0), "Bad position or speed reading: stopping"

    for t in turbines:
        # Blades overhead: do not climb into them.
        if z <= ROTOR_Z and vz > 0 and clearance(x, y, t, ROTOR_Z + 1)[0] < 0:
            allowed = max(0.0, ROTOR_Z - 0.2 - z)
            if vz > allowed:
                vz, warning = allowed, "Blades above"
        gap, ux, uy = clearance(x, y, t, z)
        inward = -(vx * ux + vy * uy)
        allowed = max(0.0, gap)              # slow down smoothly, stop at the limit
        if gap < 0:
            allowed = -min(1.0, -gap + 0.2)  # inside the limit: back out
        if inward > allowed and gap < 4.0:
            vx += (inward - allowed) * ux
            vy += (inward - allowed) * uy
            warning = "Too close to turbine"

    # Fences last, so nothing above can push the drone through them.
    def fence(p, v, lo, hi, label):
        nonlocal warning
        safe = clamp(v, 1.5 * (lo - p), 1.5 * (hi - p))
        if abs(safe - v) > 0.3:
            warning = label
        return safe
    vx = fence(x, vx, *fence_x, "Edge of flight area")
    vy = fence(y, vy, *fence_y, "Edge of flight area")
    top = clamp(vz, 1.5 * (FLOOR_Z - z), 1.5 * (CEILING_Z - z))
    if vz > 0 and vz - top > 0.3:
        warning = "Maximum height"
    return (vx, vy, top), warning


class Autopilot:
    """Flies the turbine line, looks for defects with the camera, asks the engine."""

    def __init__(self, engine, turbines, on_event, close_look_s=DWELL_S, blades=False,
                 find_towers=False, zoom=False, recharge=False):
        self.engine, self.turbines, self.on_event = engine, turbines, on_event
        self.close_look_s, self.blades, self.find_towers = close_look_s, blades, find_towers
        self.recharge = recharge     # land for a fresh battery and fly on, instead of giving up
        self.unfinished = False      # went home with turbines left
        self.sides_done: set = set()     # (turbine number, side, blade) scanned to the end
        self.progress = None         # how far it was at the last battery change
        self.battery = 100.0
        self.zoom = zoom             # an aimed camera and a detector trained on real damage
        self.blade_speed = ZOOM_BLADE_SPEED if zoom else BLADE_SPEED
        self.damage = "damage" if zoom else "corrosion"
        self.spotted, self.held_s = None, 0.0    # a first sighting, and time spent on them
        self.photo_s, self.since_photo = 0.5, 0.0    # seconds between judged photos, smoothed
        self.drift = RotorDrift()    # where the blades are, compared with where they should be
        self.tracking = False        # has the camera found any blade yet
        self.unseen, self.searched_s = 0, 0.0    # photos since the blade was seen; time searching
        self.last_photos, self.last_s = 0, 0.0   # judged, and time waited, at a blade's end
        self.views: list = []        # (size in metres, kind) in each of those photos
        self.places: list = []       # (metres from the hub, doubt) of each sighting of one spot
        self.looks = self.hits = 0   # photos taken in this close look, and showing the damage
        self.safety = SafetyPolicy()
        self.i = 0
        self.phase = "CLIMB"  # CLIMB | APPROACH | SCAN | LOOK | BLADES | RELOOK | DWELL | HOME
        self.pad = None              # where the climb started
        self.timer = 0.0
        self.seen = self.stale = 0
        self.last_frame = -1
        self.focus = None            # the sighting being examined, see _sighting
        self.judged: list = []       # sightings already decided
        self.findings: list = []
        self.last_decision = ""
        self.yaw = 0.0
        self.wind_x = 0.0            # smoothed; + blows at the front of the turbines
        self.facing = 0.0            # heading the camera needs; pi: looking back at the rotor
        self.stops: list = []        # blade scan points still to fly: (side, blade, metres, scan)
        self.tower_fixes: list = []
        self.angles: list = []
        self.moving_s = self.planned_s = 0.0    # real and planned time, close looks left out
        self.not_inspected: list = []   # (turbine id, what, why)

    # --- what the sensors measured -------------------------------------------------

    def tower_seen(self, pos, yaw, forward, left):
        """LiDAR found a tower `forward`, `left` metres from the drone: correct the map."""
        if not self.find_towers or self.i >= len(self.turbines) or pos[2] > SCAN_TOP:
            return
        t = self.turbines[self.i]
        x = pos[0] + forward * math.cos(yaw) - left * math.sin(yaw)
        y = pos[1] + forward * math.sin(yaw) + left * math.cos(yaw)
        if math.hypot(x - t.x, y - t.y) > 4.0:
            return                   # some other turbine
        self.tower_fixes = (self.tower_fixes + [(x, y)])[-15:]
        if len(self.tower_fixes) >= TOWER_READINGS:
            t.x, t.y = (sorted(v)[len(v) // 2] for v in zip(*self.tower_fixes))

    @property
    def wants_blade_angle(self):
        """(distance, left, up) of the hub from the camera while the angle is needed."""
        if self.phase != "LOOK" or self.timer <= 0:
            return None
        return self.look_from

    def blade_angle_seen(self, degrees):
        self.angles.append(degrees)
        if len(self.angles) >= ANGLE_READINGS:
            # Blades repeat every 120 degrees, so average on a circle of that size.
            a = [math.radians(3 * v) for v in self.angles]
            mean = math.atan2(sum(map(math.sin, a)), sum(map(math.cos, a)))
            self.turbines[self.i].rotor_deg = math.degrees(mean) / 3 % 120

    def _hub(self, t):
        """(y, z) of the hub in the drone's own coordinates, as its photos show it."""
        return t.y + float(self.drift.at[0]), HUB_Z + float(self.drift.at[1])

    def _on_axis(self, t, blade, along):
        """(y, z) of a point on the middle line of a blade."""
        a, (y, z) = math.radians(t.rotor_deg + 120 * blade), self._hub(t)
        return y - math.sin(a) * along, z + math.cos(a) * along

    def blade_seen(self, turbine_id, angle, point, end=False):
        """A photo shows the middle line of a blade, or its tip, at `point` (y, z)."""
        if self.i >= len(self.turbines) or self.turbines[self.i].id != turbine_id:
            return
        t = self.turbines[self.i]
        y, z = point[0] - t.y, point[1] - HUB_Z
        if end:
            way = -math.sin(angle), math.cos(angle)
            self.drift.seen(way, y * way[0] + z * way[1] - BLADE_LENGTH, 0.2)
        elif self.drift.seen((math.cos(angle), math.sin(angle)),
                             y * math.cos(angle) + z * math.sin(angle)):
            self.tracking, self.unseen = True, 0

    def blade_missed(self, turbine_id):
        """No blade in a photo that was aimed at one."""
        if (self.phase == "BLADES" and self.stops and self.stops[0][3] and self.tracking
                and self.turbines[self.i].id == turbine_id):
            self.unseen += 1

    # --- sightings -----------------------------------------------------------------

    def _view(self, t):
        """(x of the surface being looked at, +1 if facing +x else -1)."""
        if self.phase == "BLADES" or (self.focus and self.focus["blade"] is not None):
            side = self.focus["side"] if self.focus else self.stops[0][0]
            return ((t.x + ROTOR_X - BLADE_THICK / 2, 1) if side == "front"
                    else (t.x + ROTOR_X + BLADE_THICK / 2, -1))
        return t.x - TOWER_RADIUS, 1

    def _sighting(self, t, y, z, conf):
        """Say which part of the turbine a point is on, or None if on neither."""
        if self.phase == "BLADES" or (self.focus and self.focus["blade"] is not None):
            side = self.focus["side"] if self.focus else self.stops[0][0]
            if self.zoom:
                # judge() has checked in the photo that this is on the blade it was aimed at.
                blade = self.focus["blade"] if self.focus else self.stops[0][1]
                a, hub = math.radians(t.rotor_deg + 120 * blade), self._hub(t)
                way = -math.sin(a), math.cos(a)
                r = (y - hub[0]) * way[0] + (z - hub[1]) * way[1]
                if not 0 < r < BLADE_LENGTH + 0.7:
                    return None
                y, z = self._on_axis(t, blade, r)
                return {"id": t.id, "blade": blade, "side": side, "at": r, "y": y, "z": z,
                        "conf": conf, "doubt": math.hypot(self.drift.doubt(way), 0.1)}
            r, direction = math.hypot(y - t.y, z - HUB_Z), math.atan2(-(y - t.y), z - HUB_Z)
            off, blade = min((abs(math.remainder(
                direction - math.radians(t.rotor_deg + 120 * k), 2 * math.pi)), k)
                for k in range(3))
            if r > BLADE_LENGTH + 0.7 or r * math.sin(min(off, math.pi / 2)) > 0.9:
                return None
            return {"id": t.id, "blade": blade, "side": side, "at": r, "y": y, "z": z, "conf": conf}
        if abs(y - t.y) > TOWER_RADIUS + 0.4:
            return None
        return {"id": t.id, "blade": None, "side": "front", "at": z, "y": t.y, "z": z, "conf": conf}

    def _candidate(self, pos, detections):
        """Best detection on the current turbine that has not been decided yet."""
        t = self.turbines[self.i]
        surface, sign = self._view(t)
        distance = sign * (surface - pos[0]) - CAM_FORWARD
        best = None
        for d in detections:
            # A zoom photo belongs to where the drone was when it was taken.
            x, y, z = getattr(d, "taken_from", pos)
            height, left = d.locate(z, distance + sign * (pos[0] - x))
            s = self._sighting(t, y + sign * left, height, d.confidence)
            if s and getattr(d, "size", 0):
                s["size"] = d.size * math.hypot(distance + sign * (pos[0] - x), left, height - z)
                s["kind"] = d.kind
            if s is None or any(all(j[k] == s[k] for k in ("id", "blade", "side"))
                                and abs(j["at"] - s["at"]) < SAME_DEFECT_M for j in self.judged):
                continue
            if best is None or s["conf"] > best["conf"]:
                best = s
        return best

    @staticmethod
    def place(s):
        """Where a sighting is, in the form used for findings and reports."""
        out = {"target_id": s["id"], "height": round(s["z"], 1)}
        if s["blade"] is not None:
            out.update(blade="ABC"[s["blade"]], side=s["side"], radius_m=round(s["at"], 1))
        return out

    @staticmethod
    def _where(s):
        if s["blade"] is None:
            return f"at {s['z']:.0f} m"
        return f"blade {'ABC'[s['blade']]} {s['side']}, {s['at']:.1f} m from the hub"

    @property
    def pace(self):
        """How many times longer than planned travel really takes, as learned so far."""
        guess = PACE_GUESS_BLADES if self.blades else PACE_GUESS
        planned = self.planned_s
        if self.i < len(self.turbines) and self.phase not in ("CLIMB", "APPROACH", "HOME"):
            planned += self._leg_s() + self._scan_s() - self._scan_left_s()
        return clamp((guess * PACE_TRUST_S + self.moving_s)
                     / (PACE_TRUST_S + planned), 1.0, 3.0)

    def _leg_s(self):
        """Planned time of the flight to the current turbine."""
        here = self.turbines[self.i]
        came_from = self.turbines[self.i - 1] if self.i else None
        leg = (math.dist((here.x, here.y), (came_from.x, came_from.y)) if came_from
               else math.dist(PAD[:2], (here.x - TOWER_RADIUS - STANDOFF, here.y)))
        return leg / PLAN_SPEED

    def _scan_left_s(self):
        """Planned time for what is left to scan at the current turbine."""
        if not self.stops:               # blades not started, or this turbine has none
            return self._scan_s()
        blades_s = self._scan_s() - (SCAN_TOP - SCAN_BOTTOM) / SCAN_SPEED
        return blades_s * len(self.stops) / len(self._plan_blades())

    def _scan_s(self):
        speed = self._detector_speed(self.photo_s) if self.zoom else self.blade_speed
        slower = 6 * (BLADE_TIP - BLADE_ROOT) * (1 / speed - 1 / BLADE_SPEED)
        return (SCAN_TOP - SCAN_BOTTOM) / SCAN_SPEED + (BLADES_S + slower if self.blades else 0.0)

    def zoom_target(self, pos):
        """(point on the blade to look at, blade angle, metres from the hub), or None."""
        if not self.zoom or self.i >= len(self.turbines):
            return None
        t = self.turbines[self.i]
        if self.focus and self.focus["blade"] is not None:
            return ((self._view(t)[0], *self._on_axis(t, self.focus["blade"], self.focus["at"])),
                    math.radians(t.rotor_deg + 120 * self.focus["blade"]), self.focus["at"])
        if self.phase != "BLADES" or not self.stops:
            return None
        a = math.radians(t.rotor_deg + 120 * self.stops[0][1])
        y, z = self._hub(t)
        along = clamp(-math.sin(a) * (pos[1] - y) + math.cos(a) * (pos[2] - z),
                      BLADE_ROOT, BLADE_LENGTH - 0.3)
        if self.spotted and self.held_s < ZOOM_HOLD_S:
            along = self.spotted["at"]   # keep looking at it while flying back to it
        y, z = self._on_axis(t, self.stops[0][1], along)
        if self.unseen >= ZOOM_LOST:     # not where it should be: look on both sides
            beside = ZOOM_SEARCH_M * (1 if self.unseen // ZOOM_LOST % 2 else -1)
            y, z = y + beside * math.cos(a), z + beside * math.sin(a)
        return (self._view(t)[0], y, z), a, along

    def _energy_plan(self, pos, battery):
        """What the engine needs to budget energy: known in flight, no ground truth."""
        # With a fresh battery waiting at the pad, only this turbine and the way back count.
        ahead = [] if self.recharge else self.turbines[self.i + 1:]
        stops = [(pos[0], pos[1])] + [(t.x - TOWER_RADIUS - STANDOFF, t.y) for t in ahead] + [PAD[:2]]
        legs = [math.dist(a, b) for a, b in zip(stops, stops[1:])]
        metres = sum(legs)
        scan_s, left_s, pace = self._scan_s(), self._scan_left_s(), self.pace
        seconds = pace * (metres / PLAN_SPEED + left_s + scan_s * len(ahead))
        move_s = 2 * (STANDOFF - CLOSE_UP) / SCAN_SPEED         # in for the close look, and out

        def energy(count):
            """To fly the next `count` legs, scanning at each stop on the way."""
            far = sum(legs[:count])
            scans_s = left_s + scan_s * (count - 1) if count else 0.0
            return (pace * (far / PLAN_SPEED + scans_s) * HOVER_WH_S
                    + far * CRUISE_WH_M)
        last_high = max((n for n, t in enumerate(ahead, 1) if t.priority == "high"), default=0)
        return {"to_last_high_wh": energy(last_high),
                "look_floor_wh": self.safety.investigate_min_battery / 100.0 * BATTERY_WH,
                "remaining_wh": battery / 100.0 * BATTERY_WH, "pack_wh": BATTERY_WH,
                "investigate_wh": (self.close_look_s + move_s) * HOVER_WH_S,
                "route_wh": (seconds + LANDING_S) * HOVER_WH_S + metres * CRUISE_WH_M,
                "high_priority_ahead": sum(t.priority == "high" for t in ahead)}

    def _decide(self, pos, battery):
        t = self.turbines[self.i]
        conf = self.focus["conf"]
        dist = max(0.0, t.x - TOWER_RADIUS - pos[0])
        obs = Observation("wind_turbine", True, self.damage, conf, dist,
                          (t.x, self.focus["y"], self.focus["z"]), t.id, t.priority)
        # Repeat sightings never get here, so findings on this tower are other defects.
        history = [f for f in self.findings if f["target_id"] != t.id]
        state = EnvironmentState(
            tuple(pos), pos[2], 0.0, battery, dist, self.i / len(self.turbines),
            True, conf, history, "INSPECTING", t.id,
            mission_context=self._energy_plan(pos, battery))
        try:
            proposed = self.engine.decide(state, obs)
        except Exception:            # a failed model call becomes a safe fallback
            proposed = None
        result = self.safety.validate(state, proposed)
        d = result.approved
        self.last_decision = f"{d.decision}: {d.reason}"
        self.on_event("decision", f"{t.id} {self._where(self.focus)}, {conf:.0%} sure: "
                      f"{d.decision.replace('_', ' ').lower()} ({d.reason})")
        return d.decision

    def _finish_mark(self):
        self.judged.append(self.focus)
        self.phase = "SCAN" if self.focus["blade"] is None else "BLADES"
        self.focus, self.seen, self.places, self.views = None, 0, [], []

    def stop_early(self, battery=False):
        """The flight ends here. Say what was being examined, and what was never reached."""
        if self.zoom and self.focus and self.hits >= ZOOM_SEEN_AGAIN * self.looks:
            self._report(self.focus["conf"], False)
            self.focus = None
        if self.phase != "HOME" and battery and self._go_on_later():
            return
        if self.phase != "HOME":
            for t in self.turbines[self.i:]:
                self.not_inspected.append((t.id, "all or part of it", "the flight ended early"))
            self.on_event("warning", "Not fully inspected: "
                          + ", ".join(t.id for t in self.turbines[self.i:]))

    def _go_on_later(self):
        """Fly on with a fresh battery? Not if the last one brought it no further."""
        now = self.i, len(self.sides_done)
        if not self.recharge or self.i >= len(self.turbines) or now == self.progress:
            return False
        self.progress, self.unfinished = now, True
        return True

    def resume(self):
        """Take off again and go on where it stopped."""
        self.unfinished, self.phase, self.pad, self.timer, self.seen = False, "CLIMB", None, 0.0, 0
        self.facing, self.focus, self.spotted, self.held_s = 0.0, None, None, 0.0
        self.tower_fixes, self.stops = [], []
        self.drift, self.unseen, self.searched_s, self.places = RotorDrift(), 0, 0.0, []
        self.views = []
        self.last_photos, self.last_s = 0, 0.0
        self.on_event("info", f"Fresh battery: going on at {self.turbines[self.i].id}")

    def _enough_for_next(self):
        """Battery for the flight to the current turbine, all of its blades, and home?"""
        t = self.turbines[self.i]
        seconds = (self._leg_s() + self._scan_s() + math.dist((t.x, t.y), PAD[:2]) / PLAN_SPEED)
        need = 100 * (self.pace * seconds + LANDING_S) * HOVER_WH_S / BATTERY_WH
        return self.battery - need > self.safety.critical_battery + SPARE_PCT

    def _next_turbine(self):
        self.planned_s += self._leg_s() + self._scan_s()
        self.i += 1
        self.seen, self.timer, self.facing = 0, 0.0, 0.0
        self.tower_fixes, self.angles, self.stops = [], [], []
        self.drift, self.unseen, self.searched_s, self.places = RotorDrift(), 0, 0.0, []
        self.views = []
        self.phase = "APPROACH" if self.i < len(self.turbines) else "HOME"
        if self.recharge and self.phase == "APPROACH" and not self._enough_for_next() \
                and self._go_on_later():
            self.on_event("info", f"Not enough battery for {self.turbines[self.i].id}: "
                          "home for a fresh one first")
            self.phase = "HOME"

    def _apply(self, action, relooked=False):
        if action == Action.RETURN_TO_BASE.value:
            self.stop_early(battery=True)
            self.phase = "HOME"
        elif action == Action.INVESTIGATE_ANOMALY.value:
            self.phase, self.timer, self.looks, self.hits = "DWELL", 0.0, 0, 0
        elif action in (Action.REVISIT_LOCATION.value,
                        Action.PAUSE_INSPECTION.value) and not relooked:
            self.phase, self.timer = "RELOOK", 0.0
        else:
            if self.zoom:            # no close look, but never keep quiet about it
                self._report(self.focus["conf"], False)
            self._finish_mark()

    def _remember(self, sighting):
        self.places.append((sighting["at"], sighting["doubt"]))
        if "size" in sighting:
            self.views.append((sighting["size"], sighting["kind"]))

    def _looks_like(self):
        """Size and kind of the damage, from all photos of it: one alone can be wrong."""
        if not self.views:
            return {}
        sizes, kinds = sorted(v[0] for v in self.views), [v[1] for v in self.views]
        out = {"size_cm": round(100 * sizes[len(sizes) // 2])}
        likely = max(set(kinds), key=kinds.count)
        if likely and kinds.count(likely) > len(kinds) / 2:
            out["damage_type"] = likely
        return out

    def _report(self, conf, up_close=True):
        if self.places:
            # The drone's position wanders along a blade unseen, so trust the surest sightings.
            weight = [1 / doubt ** 2 for _, doubt in self.places]
            at = sum(w * r for w, (r, _) in zip(weight, self.places)) / sum(weight)
            y, z = self._on_axis(self.turbines[self.i], self.focus["blade"], at)
            self.focus = {**self.focus, "at": at, "y": y, "z": z}
        finding = {**self.place(self.focus), "confidence": round(conf, 2),
                   "anomaly_type": self.damage, "seen_up_close": up_close,
                   **self._looks_like()}
        self.findings.append(finding)
        where = (f"at {finding['height']} m" if self.focus["blade"] is None
                 else self._where(self.focus))
        what = finding.get("damage_type", self.damage)
        if "size_cm" in finding:
            what += f", about {finding['size_cm']} cm,"
        self.on_event("finding", f"{self.focus['id']}: {what} {where} "
                      f"({finding['confidence']:.0%} sure"
                      + (")" if up_close else ", not examined up close)"))

    def _skip(self, what, why):
        t = self.turbines[self.i]
        self.not_inspected.append((t.id, what, why))
        self.on_event("warning", f"{t.id}: {what} not inspected, {why}")

    def _plan_blades(self):
        """Root to tip, tip to root, root to tip: in front, then behind."""
        out = []
        for side, order in (("front", (0, 1, 2)), ("back", (2, 1, 0))):
            for n, k in enumerate(order):
                ends = (BLADE_ROOT, BLADE_TIP) if n % 2 == 0 else (BLADE_TIP, BLADE_ROOT)
                out += [(side, k, ends[0], False), (side, k, ends[1], True)]
        return out

    def _blade_point(self, t, stop):
        side, k, r, _ = stop
        a = math.radians(t.rotor_deg + 120 * k)
        x = t.x + ROTOR_X + (-BLADE_FRONT if side == "front" else BLADE_BACK)
        y, z = self._hub(t)
        return (x, y - math.sin(a) * r, z + math.cos(a) * r)

    def _along_blade(self, t, pos):
        """Metres still to go to the next stop, counted along the blade only."""
        _, k, r, _ = self.stops[0]
        a, (y, z) = math.radians(t.rotor_deg + 120 * k), self._hub(t)
        return abs(-math.sin(a) * (pos[1] - y) + math.cos(a) * (pos[2] - z) - r)

    def _close_up(self, t, pos):
        s = self.focus
        if s["blade"] is None:
            return (t.x - TOWER_RADIUS - CLOSE_UP, t.y, clamp(s["z"], SCAN_BOTTOM - 1, SCAN_TOP))
        gap = -BLADE_FRONT_CLOSE if s["side"] == "front" else BLADE_BACK
        return (t.x + ROTOR_X + gap, s["y"], max(s["z"], ROTOR_Z + 0.5))

    def _scan_speed(self, dt, new_frame):
        """No faster than the detector can follow, so a busy computer cannot hide damage."""
        if not self.zoom:
            return self.blade_speed
        self.since_photo += dt
        if new_frame:
            self.photo_s += 0.3 * (self.since_photo - self.photo_s)
            self.since_photo = 0.0
        return self._detector_speed(max(self.photo_s, self.since_photo))

    def _detector_speed(self, photo_s):
        return clamp(ZOOM_STEP_M / max(photo_s, 1e-3), ZOOM_SLOWEST, self.blade_speed)

    def _look_for_new(self, pos, battery, detections, new_frame):
        """True once a sighting is confirmed and the engine has decided."""
        if not new_frame:
            return False
        found = self._candidate(pos, detections)
        if found and "doubt" in found:
            self._remember(found)
        # Zoom photos come slowly and one in a few misses, so one miss does not start over.
        if found:
            self.stale = self.stale if self.seen else 1
            self.seen += 1
        elif self.zoom and self.seen and self.stale:
            self.stale -= 1              # taken before the camera turned to the spot
        else:
            self.seen = max(0, self.seen - 1) if self.zoom else 0
        self.spotted = found or (self.spotted if self.seen else None)
        if not self.spotted:
            self.places, self.views = [], []
        if self.seen < CONFIRM_FRAMES:
            return False
        if not found:
            return False
        self.focus, self.spotted = found, None
        self._apply(self._decide(pos, battery))
        return True

    def step(self, dt, pos, battery, detections, frame_id):
        """Return (target point, speed limit)."""
        self.battery = battery
        if self.phase not in ("DWELL", "RELOOK"):
            self.moving_s += dt
        if self.phase != "HOME" and battery <= self.safety.critical_battery:
            self.on_event("warning", "Battery critical: returning to base")
            self.stop_early(battery=True)
            self.phase = "HOME"
        if self.phase == "HOME":
            return None, MAX_SPEED

        t = self.turbines[self.i]
        column = t.x - TOWER_RADIUS - STANDOFF
        new_frame = frame_id != self.last_frame
        if self.zoom and self.phase in ("BLADES", "RELOOK", "DWELL"):
            self.drift.later(dt)
        self.last_frame = frame_id

        if self.phase == "CLIMB":        # straight up first; PX4 will not lift off sideways
            if self.pad is None:
                self.pad = (pos[0], pos[1], max(SCAN_BOTTOM, pos[2]))
            if pos[2] < SCAN_BOTTOM - 0.5:
                return self.pad, MAX_CLIMB
            self.phase = "APPROACH"

        if self.phase == "APPROACH":
            target = (column, t.y, SCAN_BOTTOM)
            if math.dist(pos, target) < REACHED_M:
                self.timer += dt
                if not self.find_towers or len(self.tower_fixes) >= TOWER_READINGS:
                    self.phase, self.timer = "SCAN", 0.0
                    self.on_event("info", f"Inspecting {t.id}")
                elif self.timer > FIND_TIMEOUT_S:
                    self._skip("turbine", "the LiDAR cannot find it")
                    self._next_turbine()
            return target, MAX_SPEED

        if self.phase == "SCAN":
            if self._look_for_new(pos, battery, detections, new_frame):
                return pos, SCAN_SPEED
            if pos[2] >= SCAN_TOP - 0.5:
                if self.blades:
                    self.phase, self.timer, self.seen = "LOOK", 0.0, 0
                else:
                    self._next_turbine()
                return pos, SCAN_SPEED
            return (column, t.y, SCAN_TOP), SCAN_SPEED

        if self.phase == "LOOK":         # step back to see at what angle the blades stopped
            target = (t.x + ROTOR_X - LOOK_DISTANCE, t.y, HUB_Z)
            if math.dist(pos, target) < REACHED_M:
                self.timer += dt
                self.look_from = (t.x + ROTOR_X - pos[0] - CAM_FORWARD, t.y - pos[1], HUB_Z - pos[2])
                if t.rotor_deg is not None:
                    self.on_event("info", f"{t.id}: blades stopped at {t.rotor_deg:.0f} degrees")
                    self.stops = [s for s in self._plan_blades()
                                  if (self.i, s[0], s[1]) not in self.sides_done]
                    self.phase = "BLADES"
                    self.first_back = next((s for s in self.stops if s[0] == "back"), None)
                elif self.timer > FIND_TIMEOUT_S:
                    self._skip("blades", "their angle could not be seen")
                    self._next_turbine()
            return target, MAX_SPEED

        if self.phase == "BLADES":
            if not self.stops:
                self._next_turbine()
                return pos, SCAN_SPEED
            side, _, _, scanning = self.stops[0]
            # The front has the same rule in Pilot: a squall must not be able to push the
            # drone into the turbine. Behind the rotor that is the opposite wind.
            limit = MAX_WIND_TO_TOWERS if self.stops[0] == self.first_back else TO_TOWERS_GO_HOME
            if side == "back" and -self.wind_x > limit:
                self._skip("back of the blades", "the wind blows towards them from there")
                self.stops, self.focus = [], None
                return pos, SCAN_SPEED
            self.facing = 0.0 if side == "front" else math.pi
            target = self._blade_point(t, self.stops[0])
            if scanning:
                scan_speed = self._scan_speed(dt, new_frame)
            else:
                self.since_photo = 0.0
            if scanning and self._look_for_new(pos, battery, detections, new_frame):
                return pos, self.blade_speed
            if scanning and self.spotted and self.zoom and self.held_s < ZOOM_HOLD_S:
                # Something there: stop in front of it until it is sure, or turns out nothing.
                self.held_s += dt
                return (target[0], self.spotted["y"], self.spotted["z"]), self.blade_speed
            if self.unseen >= ZOOM_LOST and self.searched_s < ZOOM_SEARCH_MAX_S:
                self.searched_s += dt    # wait here while the camera searches for the blade
                return pos, self.blade_speed
            if math.dist(pos, target) < REACHED_M and (
                    abs(math.remainder(self.yaw - self.facing, 2 * math.pi)) < 0.1) and (
                    not self.zoom or self._along_blade(t, pos) < ZOOM_END_M or self.last_s):
                if scanning and self.zoom:
                    # A photo is judged a second after it was taken. Leaving at once would miss
                    # damage near the end: the answer would come on the way to the next blade.
                    self.last_photos += new_frame
                    self.last_s += dt
                    if self.last_photos < ZOOM_LAST_PHOTOS and self.last_s < ZOOM_LAST_S:
                        return target, self.blade_speed
                done = self.stops.pop(0)
                if done[3]:
                    self.sides_done.add((self.i, *done[:2]))
                self.held_s, self.spotted, self.seen = 0.0, None, 0
                self.unseen, self.searched_s, self.places, self.views = 0, 0.0, [], []
                self.last_photos, self.last_s = 0, 0.0
            return target, scan_speed if scanning else MAX_SPEED

        target = self._close_up(t, pos)
        if math.dist(pos, target) < REACHED_M:
            self.timer += dt
            if new_frame:
                self.looks += 1
                again = self._candidate(pos, detections)
                self.hits += again is not None
                if again and "doubt" in again:
                    self._remember(again)
        if self.phase == "RELOOK" and self.timer >= RELOOK_S:
            again = self._candidate(pos, detections)
            if again is None:
                self.on_event("info", f"{t.id}: nothing there on a closer look")
                self._finish_mark()
            else:
                self.focus = again
                self._apply(self._decide(pos, battery), relooked=True)
        elif (self.phase == "DWELL" and self.timer >= self.close_look_s and self.zoom
              and self.hits < ZOOM_SEEN_AGAIN * self.looks):
            self.on_event("info", f"{t.id} {self._where(self.focus)}: not confirmed up close, "
                          f"in {self.hits} of {self.looks} photos")
            self._finish_mark()
        elif self.phase == "DWELL" and self.timer >= self.close_look_s:
            again = self._candidate(pos, detections)
            conf = max(self.focus["conf"], again["conf"]) if again else self.focus["conf"]
            if again:            # steady and close: a better height than the first sighting
                self.focus = again
            self._report(conf)
            self._finish_mark()
        return target, SCAN_SPEED * 1.5


class Pilot:
    """Owns the flight mode. Any manual input takes over from the autopilot at once."""

    def __init__(self, engine, site, on_event=lambda kind, text: None):
        self.engine, self.site, self.on_event = engine, site, on_event
        self.turbines = site.surveyed()      # the drone's map, corrected as it measures
        self.mode = "LANDED"         # LANDED | MANUAL | TAKEOFF | AUTO | HOME | LANDING
        self.wind = 0.0              # reported before takeoff
        self.wind_to_towers = 0.0    # the part of it blowing towards the turbines (+x)
        self.wind_now = (0.0, 0.0)   # the drone's own estimate in flight (x, y)
        self.on_ground = False       # touchdown sensed by the flight controller
        self.watch_wind = True
        self._wind_avg = self._to_towers_avg = 0.0
        self.input = (0.0, 0.0, 0.0, 0.0)
        self.input_at = -1e9
        self.energy_wh = BATTERY_WH
        self.auto = None
        self.waiting = None          # the autopilot, while it goes home for a fresh battery
        self.waited_s = 0.0
        self.vel = (0.0, 0.0, 0.0)
        self.warning = None
        self.obstacles = None        # an obstacles.Avoider, if a LiDAR looks all round

    @property
    def battery(self) -> float:
        return 100.0 * self.energy_wh / BATTERY_WH

    def _too_windy(self) -> bool:
        if self.mode == "LANDED" and self.wind > MAX_WIND:
            self.on_event("warning", f"Not taking off: wind is {self.wind:g} m/s, "
                          f"the limit is {MAX_WIND:g}")
            return True
        return False

    def set_input(self, forward, left, up, turn, now):
        self.input = tuple(clamp(float(v), -1.0, 1.0) for v in (forward, left, up, turn))
        self.input_at = now
        if any(self.input) and self.mode not in ("MANUAL", "LANDING"):
            if self.mode == "LANDED" and self.input[2] <= 0:
                return               # on the pad only "up" does anything
            if self.mode == "LANDED" and self.wind > MAX_WIND:
                return
            if self.mode == "HOME" and self.battery <= self._critical():
                return               # a forced return cannot be cancelled
            if self.mode in ("AUTO", "HOME"):
                self.on_event("info", "You have control")
            self.mode, self.auto, self.waiting = "MANUAL", None, None

    def _stop_early(self, battery=False):
        """Only an empty battery is a reason to take off again; wind is not."""
        if self.auto:
            self.auto.stop_early(battery)
        self.waiting = self.auto if battery and self.auto and self.auto.unfinished else None

    def _critical(self):
        return SafetyPolicy().critical_battery

    def command(self, name, now):
        if self.mode == "LANDING" or (name in ("takeoff", "auto") and self._too_windy()):
            return
        if name == "stop":
            self.input, self.waiting = (0.0, 0.0, 0.0, 0.0), None
            if self.mode != "LANDED":
                self.mode, self.auto = "MANUAL", None
        elif name == "takeoff" and self.mode == "LANDED":
            self.mode = "TAKEOFF"
        elif name == "auto" and self.wind_to_towers > MAX_WIND_TO_TOWERS:
            self.on_event("warning", "Not inspecting: the wind blows towards the turbines")
        elif name == "auto" and self.mode != "AUTO" and self.battery > self._critical():
            self.auto = Autopilot(self.engine, self.turbines, self.on_event,
                                  self.site.close_look_s, self.site.blades,
                                  self.site.map_error_m > 0, self.site.zoom,
                                  self.site.recharge)
            self.mode, self.waiting = "AUTO", None
            self.on_event("info", "Autopilot started")
        elif name == "home":
            self.waiting = None
            if self.mode != "LANDED":
                self.mode = "HOME"

    def _ground_speed_limit(self, speed, d, dist):
        """Slow down into the wind so the drone keeps control margin for gusts."""
        wx, wy = self.wind_now
        ux, uy = d[0] / dist, d[1] / dist
        while speed > 1.0 and math.hypot(speed * ux - wx, speed * uy - wy) > MAX_AIRSPEED:
            speed -= 0.25
        return speed

    def _steer(self, pos, target, speed):
        route = self.obstacles.route if self.obstacles else route_around
        point = route(pos, target, self.turbines)
        d = [point[k] - pos[k] for k in range(3)]
        dist = math.sqrt(sum(c * c for c in d))
        if dist < 1e-6:
            return (0.0, 0.0, 0.0)
        speed = self._ground_speed_limit(speed, d, dist)
        if self.obstacles:
            self.obstacles.unhurried(speed)
        s = min(speed, 2.0 * dist, math.sqrt(6.0 * dist)) / dist     # brake at 3 m/s^2
        return (d[0] * s, d[1] * s, d[2] * s)

    def step(self, dt, now, pos, yaw, detections=(), frame_id=0):
        """Advance one tick. Returns body-frame (vx, vy, vz, yaw rate)."""
        if not all(map(math.isfinite, (*pos, yaw))):
            self.vel, self.warning = (0.0, 0.0, 0.0), "Bad position reading: holding still"
            return (0.0, 0.0, 0.0, 0.0)
        if not all(map(math.isfinite, self.wind_now)):
            self.wind_now = (0.0, 0.0)
        want, turn = (0.0, 0.0, 0.0), 0.0

        (x0, x1), (y0, y1) = self.site.fence_x, self.site.fence_y
        outside = max(x0 - pos[0], pos[0] - x1, y0 - pos[1], pos[1] - y1)
        if self.mode not in ("LANDED", "LANDING") and outside > BLOWN_AWAY_M:
            self.on_event("warning", "Pushed out of the flight area: landing now")
            self._stop_early()
            self.mode, self.auto = "LANDING", None

        self._wind_avg += ((math.hypot(*self.wind_now) - self._wind_avg)
                           * min(1.0, dt / WIND_SMOOTH_S))
        self._to_towers_avg += ((self.wind_now[0] - self._to_towers_avg)
                                * min(1.0, dt / WIND_SMOOTH_S))
        if self.watch_wind and self.mode not in ("LANDED", "LANDING"):
            if self._wind_avg > WIND_LAND:
                self.on_event("warning", "Wind is overpowering the drone: landing now")
                self._stop_early()
                self.mode, self.auto = "LANDING", None
            elif self._wind_avg > WIND_GO_HOME and self.mode in ("AUTO", "TAKEOFF"):
                self.on_event("warning", "Wind is getting too strong: returning")
                self._stop_early()
                self.mode, self.auto = "HOME", None
            elif self._to_towers_avg > TO_TOWERS_GO_HOME and self.mode == "AUTO":
                self.on_event("warning", "Wind now blows towards the turbines: returning")
                self._stop_early()
                self.mode, self.auto = "HOME", None

        if self.mode not in ("LANDED", "HOME", "LANDING") and self.battery <= self._critical():
            self.on_event("warning", "Battery critical: returning to base")
            self._stop_early(battery=True)
            self.mode, self.auto = "HOME", None

        if self.obstacles:
            watch(self, now, pos, yaw)

        if self.mode == "LANDED" and self.waiting:
            self.waited_s += dt
            calm = self.wind <= MAX_WIND and self.wind_to_towers <= MAX_WIND_TO_TOWERS
            if self.waited_s >= BATTERY_CHANGE_S and calm:
                self.auto, self.waiting, self.mode = self.waiting, None, "AUTO"
                self.auto.resume()

        if self.mode == "MANUAL":
            fwd, left, up, turn_in = (
                self.input if now - self.input_at < INPUT_TIMEOUT_S else (0.0,) * 4)
            c, s = math.cos(yaw), math.sin(yaw)
            want = ((fwd * c - left * s) * MAX_SPEED,
                    (fwd * s + left * c) * MAX_SPEED, up * MAX_CLIMB)
            turn = turn_in * MAX_YAW
        elif self.mode == "TAKEOFF":
            target = (pos[0], pos[1], 3.0)
            want = self._steer(pos, target, MAX_CLIMB)
            if abs(pos[2] - 3.0) < 0.2:
                self.mode = "MANUAL"
        elif self.mode == "LANDING":
            want = (0.0, 0.0, -1.5)
            if pos[2] - PAD[2] < 0.15 or self.on_ground:
                self.mode = "LANDED"
                self.on_event("warning", "Landed away from the pad")
        elif self.mode in ("AUTO", "HOME"):
            target = None
            if self.mode == "AUTO":
                self.auto.yaw, self.auto.wind_x = yaw, self._to_towers_avg
                target, speed = self.auto.step(dt, pos, self.battery, detections, frame_id)
                if target is None:
                    self.mode = "HOME"
                    self.waiting = self.auto if self.auto.unfinished else None
            if target is None:
                # Once descending over the pad, do not climb again for a small drift.
                reach = 0.5 if pos[2] > 2.8 else 1.5
                near = math.hypot(pos[0] - PAD[0], pos[1] - PAD[1]) < reach
                target = PAD if near else (PAD[0], PAD[1], clamp(pos[2], 3.0, SCAN_TOP))
                speed = MAX_CLIMB if near else MAX_SPEED
                if near and (pos[2] - PAD[2] < 0.15 or self.on_ground):
                    self.mode, self.auto, self.waited_s = "LANDED", None, 0.0
                    self.energy_wh = BATTERY_WH
                    self.on_event("info", "Landed: changing the battery" if self.waiting
                                  else "Landed and recharged")
            want = self._steer(pos, target, speed)
            facing = self.auto.facing if self.mode == "AUTO" else 0.0
            err = math.remainder(facing - yaw, 2 * math.pi)
            turn = clamp(1.5 * err, -MAX_YAW, MAX_YAW)

        # Smooth the pilot's request, then apply limits last so they always hold.
        step = MAX_ACCEL * dt
        smooth = tuple(v + clamp(w - v, -step, step) for v, w in zip(self.vel, want))
        safe, self.warning = limit_velocity(
            pos, smooth, self.turbines, self.site.fence_x, self.site.fence_y)
        if self.obstacles:
            safe = limit_velocity(pos, self.obstacles.slide(pos, safe), self.turbines,
                                  self.site.fence_x, self.site.fence_y)[0]
            safe, self.warning = self.obstacles.limit(pos, safe, self.warning)   # last of all
        if self.mode == "LANDED":
            safe, turn, self.warning = (0.0, 0.0, 0.0), 0.0, None
        else:
            speed_now = math.sqrt(sum(v * v for v in safe))
            self.energy_wh = max(
                0.0, self.energy_wh - dt * (HOVER_WH_S + CRUISE_WH_M * speed_now))
        self.vel = safe
        c, s = math.cos(yaw), math.sin(yaw)
        return (safe[0] * c + safe[1] * s, -safe[0] * s + safe[1] * c, safe[2], turn)
