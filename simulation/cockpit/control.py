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
from safety_policy.safety import SafetyPolicy
from simulation.cockpit.layout import (
    BLADE_LENGTH, CAM_FORWARD, HUB_HEIGHT, PAD, TOWER_RADIUS)

MAX_SPEED, MAX_CLIMB, MAX_YAW = 5.0, 3.0, 1.2
MAX_ACCEL = 3.0
INPUT_TIMEOUT_S = 0.5             # no fresh input -> stop
FLOOR_Z, CEILING_Z = PAD[2], 30.0
FENCE_X, FENCE_Y = (-15.0, 45.0), (-45.0, 45.0)
TOWER_KEEPOUT = TOWER_RADIUS + 2.2       # from the tower axis
ROTOR_KEEPOUT = BLADE_LENGTH + 1.5
ROTOR_Z = HUB_HEIGHT - BLADE_LENGTH - 1.5    # above this, keep clear of the blades

STANDOFF, CLOSE_UP = 5.0, 3.0     # camera-side distance from the tower surface
SCAN_BOTTOM, SCAN_TOP, SCAN_SPEED = 3.0, 14.0, 2.0
DWELL_S, RELOOK_S = 2.5, 1.0
CONFIRM_FRAMES = 3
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
PLAN_SPEED = 3.5                  # slower than MAX_SPEED, to allow for wind and braking


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def keepout_radius(z: float) -> float:
    return ROTOR_KEEPOUT if z > ROTOR_Z else TOWER_KEEPOUT


def limit_velocity(pos, vel, turbines, fence_x=FENCE_X, fence_y=FENCE_Y):
    """Return (safe world velocity, warning or None)."""
    x, y, z = pos
    vx, vy, vz = vel
    warning = None

    for t in turbines:
        dx, dy = x - t.x, y - t.y
        r = math.hypot(dx, dy) or 1e-6
        ux, uy = dx / r, dy / r
        # Blades overhead: do not climb into them.
        if r < ROTOR_KEEPOUT and z <= ROTOR_Z and vz > 0:
            allowed = max(0.0, ROTOR_Z - 0.2 - z)
            if vz > allowed:
                vz, warning = allowed, "Blades above"
        gap = r - keepout_radius(z)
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


def route_around(pos, target, turbines):
    """Next point to steer for: the target, or a side-step around a blocking tower."""
    x, y, z = pos
    tx, ty = target[0], target[1]
    lx, ly = tx - x, ty - y
    length = math.hypot(lx, ly)
    if length < 1e-6:
        return target
    ux, uy = lx / length, ly / length
    radius = keepout_radius(max(z, target[2]))
    blocking = None
    for t in turbines:
        along = (t.x - x) * ux + (t.y - y) * uy
        side = (t.x - x) * -uy + (t.y - y) * ux     # + means the tower is to the left
        if 0 < along < length and abs(side) < radius + 0.3:
            if blocking is None or along < blocking[0]:
                blocking = (along, side, t)
    if blocking is None:
        return target
    _, side, t = blocking
    away = -1.0 if side >= 0 else 1.0
    off = radius + 1.2
    return (t.x - uy * away * off, t.y + ux * away * off, target[2])


class Autopilot:
    """Flies the turbine line, looks for defects with the camera, asks the engine."""

    def __init__(self, engine, turbines, on_event, close_look_s=DWELL_S):
        self.engine, self.turbines, self.on_event = engine, turbines, on_event
        self.close_look_s = close_look_s
        self.safety = SafetyPolicy()
        self.i = 0
        self.phase = "CLIMB"         # CLIMB | APPROACH | SCAN | RELOOK | DWELL | HOME
        self.pad = None              # where the climb started
        self.timer = 0.0
        self.seen = 0
        self.last_frame = -1
        self.focus = None            # (height, confidence) being examined
        self.judged: list = []       # (turbine id, height) already decided
        self.findings: list = []
        self.last_decision = ""

    def _candidate(self, pos, detections):
        """Best detection on the current tower that has not been decided yet."""
        t = self.turbines[self.i]
        best = None
        for d in detections:
            distance = t.x - TOWER_RADIUS - (pos[0] + CAM_FORWARD)
            height, lateral = d.locate(pos[2], distance)
            if abs(pos[1] + lateral - t.y) > TOWER_RADIUS + 0.4:
                continue
            if any(j == t.id and abs(h - height) < SAME_DEFECT_M for j, h in self.judged):
                continue
            if best is None or d.confidence > best[1]:
                best = (height, d.confidence)
        return best

    def _energy_plan(self, pos, battery):
        """What the engine needs to budget energy: known in flight, no ground truth."""
        ahead = self.turbines[self.i + 1:]
        stops = [(pos[0], pos[1])] + [(t.x - TOWER_RADIUS - STANDOFF, t.y) for t in ahead] + [PAD[:2]]
        metres = sum(math.dist(a, b) for a, b in zip(stops, stops[1:]))
        scan_s = (SCAN_TOP - SCAN_BOTTOM) / SCAN_SPEED
        seconds = metres / PLAN_SPEED + scan_s * (len(ahead) + 1)
        move_s = 2 * (STANDOFF - CLOSE_UP) / SCAN_SPEED         # in for the close look, and out
        return {"remaining_wh": battery / 100.0 * BATTERY_WH, "pack_wh": BATTERY_WH,
                "investigate_wh": (self.close_look_s + move_s) * HOVER_WH_S,
                "route_wh": seconds * HOVER_WH_S + metres * CRUISE_WH_M,
                "high_priority_ahead": sum(t.priority == "high" for t in ahead)}

    def _decide(self, pos, battery):
        t = self.turbines[self.i]
        height, conf = self.focus
        dist = max(0.0, t.x - TOWER_RADIUS - pos[0])
        obs = Observation("wind_turbine", True, "corrosion", conf, dist,
                          (t.x, t.y, height), t.id, t.priority)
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
        self.on_event("decision", f"{t.id} at {height:.0f} m, {conf:.0%} sure: "
                      f"{d.decision.replace('_', ' ').lower()} ({d.reason})")
        return d.decision

    def _finish_mark(self):
        self.judged.append((self.turbines[self.i].id, self.focus[0]))
        self.focus, self.seen, self.phase = None, 0, "SCAN"

    def _next_turbine(self):
        self.i += 1
        self.seen = 0
        self.phase = "APPROACH" if self.i < len(self.turbines) else "HOME"

    def _apply(self, action, relooked=False):
        if action == Action.RETURN_TO_BASE.value:
            self.phase = "HOME"
        elif action == Action.INVESTIGATE_ANOMALY.value:
            self.phase, self.timer = "DWELL", 0.0
        elif action in (Action.REVISIT_LOCATION.value,
                        Action.PAUSE_INSPECTION.value) and not relooked:
            self.phase, self.timer = "RELOOK", 0.0
        else:
            self._finish_mark()

    def step(self, dt, pos, battery, detections, frame_id):
        """Return (target point, speed limit)."""
        if self.phase != "HOME" and battery <= self.safety.critical_battery:
            self.on_event("warning", "Battery critical: returning to base")
            self.phase = "HOME"
        if self.phase == "HOME":
            return None, MAX_SPEED

        t = self.turbines[self.i]
        column = t.x - TOWER_RADIUS - STANDOFF
        close = t.x - TOWER_RADIUS - CLOSE_UP
        new_frame = frame_id != self.last_frame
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
                self.phase = "SCAN"
                self.on_event("info", f"Inspecting {t.id}")
            return target, MAX_SPEED

        if self.phase == "SCAN":
            if new_frame:
                found = self._candidate(pos, detections)
                self.seen = self.seen + 1 if found else 0
                if self.seen >= CONFIRM_FRAMES:
                    self.focus = found
                    self._apply(self._decide(pos, battery))
                    return pos, SCAN_SPEED
            if pos[2] >= SCAN_TOP - 0.5:
                self._next_turbine()
                return pos, SCAN_SPEED
            return (column, t.y, SCAN_TOP), SCAN_SPEED

        target = (close, t.y, clamp(self.focus[0], SCAN_BOTTOM - 1, SCAN_TOP))
        if math.dist(pos, target) < REACHED_M:
            self.timer += dt
        if self.phase == "RELOOK" and self.timer >= RELOOK_S:
            again = self._candidate(pos, detections)
            if again is None:
                self.on_event("info", f"{t.id}: nothing there on a closer look")
                self._finish_mark()
            else:
                self.focus = again
                self._apply(self._decide(pos, battery), relooked=True)
        elif self.phase == "DWELL" and self.timer >= self.close_look_s:
            again = self._candidate(pos, detections)
            conf = max(self.focus[1], again[1]) if again else self.focus[1]
            if again:            # steady and close: a better height than the first sighting
                self.focus = (again[0], conf)
            finding = {"target_id": t.id, "height": round(self.focus[0], 1),
                       "confidence": round(conf, 2), "anomaly_type": "corrosion"}
            self.findings.append(finding)
            self.on_event("finding", f"{t.id}: corrosion at {finding['height']} m "
                          f"({finding['confidence']:.0%} sure)")
            self._finish_mark()
        return target, SCAN_SPEED * 1.5


class Pilot:
    """Owns the flight mode. Any manual input takes over from the autopilot at once."""

    def __init__(self, engine, site, on_event=lambda kind, text: None):
        self.engine, self.site, self.turbines, self.on_event = engine, site, site.turbines, on_event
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
        self.vel = (0.0, 0.0, 0.0)
        self.warning = None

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
            self.mode, self.auto = "MANUAL", None

    def _critical(self):
        return SafetyPolicy().critical_battery

    def command(self, name, now):
        if self.mode == "LANDING" or (name in ("takeoff", "auto") and self._too_windy()):
            return
        if name == "stop":
            self.input = (0.0, 0.0, 0.0, 0.0)
            if self.mode != "LANDED":
                self.mode, self.auto = "MANUAL", None
        elif name == "takeoff" and self.mode == "LANDED":
            self.mode = "TAKEOFF"
        elif name == "auto" and self.wind_to_towers > MAX_WIND_TO_TOWERS:
            self.on_event("warning", "Not inspecting: the wind blows towards the turbines")
        elif name == "auto" and self.mode != "AUTO" and self.battery > self._critical():
            self.auto = Autopilot(self.engine, self.turbines, self.on_event,
                                  self.site.close_look_s)
            self.mode = "AUTO"
            self.on_event("info", "Autopilot started")
        elif name == "home" and self.mode != "LANDED":
            self.mode = "HOME"

    def _ground_speed_limit(self, speed, d, dist):
        """Slow down into the wind so the drone keeps control margin for gusts."""
        wx, wy = self.wind_now
        ux, uy = d[0] / dist, d[1] / dist
        while speed > 1.0 and math.hypot(speed * ux - wx, speed * uy - wy) > MAX_AIRSPEED:
            speed -= 0.25
        return speed

    def _steer(self, pos, target, speed):
        point = route_around(pos, target, self.turbines)
        d = [point[k] - pos[k] for k in range(3)]
        dist = math.sqrt(sum(c * c for c in d))
        if dist < 1e-6:
            return (0.0, 0.0, 0.0)
        speed = self._ground_speed_limit(speed, d, dist)
        s = min(speed, 2.0 * dist, math.sqrt(6.0 * dist)) / dist     # brake at 3 m/s^2
        return (d[0] * s, d[1] * s, d[2] * s)

    def step(self, dt, now, pos, yaw, detections=(), frame_id=0):
        """Advance one tick. Returns body-frame (vx, vy, vz, yaw rate)."""
        want, turn = (0.0, 0.0, 0.0), 0.0

        (x0, x1), (y0, y1) = self.site.fence_x, self.site.fence_y
        outside = max(x0 - pos[0], pos[0] - x1, y0 - pos[1], pos[1] - y1)
        if self.mode not in ("LANDED", "LANDING") and outside > BLOWN_AWAY_M:
            self.on_event("warning", "Pushed out of the flight area: landing now")
            self.mode, self.auto = "LANDING", None

        self._wind_avg += ((math.hypot(*self.wind_now) - self._wind_avg)
                           * min(1.0, dt / WIND_SMOOTH_S))
        self._to_towers_avg += ((self.wind_now[0] - self._to_towers_avg)
                                * min(1.0, dt / WIND_SMOOTH_S))
        if self.watch_wind and self.mode not in ("LANDED", "LANDING"):
            if self._wind_avg > WIND_LAND:
                self.on_event("warning", "Wind is overpowering the drone: landing now")
                self.mode, self.auto = "LANDING", None
            elif self._wind_avg > WIND_GO_HOME and self.mode in ("AUTO", "TAKEOFF"):
                self.on_event("warning", "Wind is getting too strong: returning")
                self.mode, self.auto = "HOME", None
            elif self._to_towers_avg > TO_TOWERS_GO_HOME and self.mode == "AUTO":
                self.on_event("warning", "Wind now blows towards the turbines: returning")
                self.mode, self.auto = "HOME", None

        if self.mode not in ("LANDED", "HOME", "LANDING") and self.battery <= self._critical():
            self.on_event("warning", "Battery critical: returning to base")
            self.mode, self.auto = "HOME", None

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
                target, speed = self.auto.step(dt, pos, self.battery, detections, frame_id)
                if target is None:
                    self.mode = "HOME"
            if target is None:
                # Once descending over the pad, do not climb again for a small drift.
                reach = 0.5 if pos[2] > 2.8 else 1.5
                near = math.hypot(pos[0] - PAD[0], pos[1] - PAD[1]) < reach
                target = PAD if near else (PAD[0], PAD[1], clamp(pos[2], 3.0, SCAN_TOP))
                speed = MAX_CLIMB if near else MAX_SPEED
                if near and (pos[2] - PAD[2] < 0.15 or self.on_ground):
                    self.mode, self.auto = "LANDED", None
                    self.energy_wh = BATTERY_WH
                    self.on_event("info", "Landed and recharged")
            want = self._steer(pos, target, speed)
            err = math.atan2(math.sin(-yaw), math.cos(-yaw))      # face the turbines
            turn = clamp(1.5 * err, -MAX_YAW, MAX_YAW)

        # Smooth the pilot's request, then apply limits last so they always hold.
        step = MAX_ACCEL * dt
        smooth = tuple(v + clamp(w - v, -step, step) for v, w in zip(self.vel, want))
        safe, self.warning = limit_velocity(
            pos, smooth, self.turbines, self.site.fence_x, self.site.fence_y)
        if self.mode == "LANDED":
            safe, turn, self.warning = (0.0, 0.0, 0.0), 0.0, None
        else:
            speed_now = math.sqrt(sum(v * v for v in safe))
            self.energy_wh = max(
                0.0, self.energy_wh - dt * (HOVER_WH_S + CRUISE_WH_M * speed_now))
        self.vel = safe
        c, s = math.cos(yaw), math.sin(yaw)
        return (safe[0] * c + safe[1] * s, -safe[0] * s + safe[1] * c, safe[2], turn)
