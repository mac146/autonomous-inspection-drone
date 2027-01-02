"""Fly the conveyor inspection on PX4, with thermal pictures rendered by Gazebo.

    bash: source /opt/ros/jazzy/setup.bash
    python3 conveyor/fly.py --seed 1                    one flight, about four minutes
    python3 conveyor/fly.py --scored --out results/x.json     the flights reported in RESEARCH.md
    python3 conveyor/fly.py --seed 1 --film ~/belt      also chase.mp4, thermal.mp4, status.jsonl

The pilot gets position estimates from PX4, thermal pictures and a map that is up to half a metre
wrong. Which rollers fail is only looked up after landing, to score the report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GZ_PARTITION", f"conveyor_{os.getpid()}")

import cv2
import numpy as np

from conveyor.layout import BELT_Y, KEEP_OUT, LENGTH_M, START_X, boxes, nearest
from conveyor.pilot import PASS, ConveyorPilot
from conveyor.policies import passes, relative
from conveyor.render import BELT_K, RESOLUTION, through_the_lens
from conveyor.site import World, make_conveyor
from simulation.cockpit.layout import PAD

TICK_S, FPS = 0.05, 15
PICTURE_DELAY_S = 0.12               # rendering and delivery, as in the cockpit
SENSOR_NOISE = 0.05                  # degrees per pixel, as in render.py
DRONE_RADIUS_M = 0.5
# The real site. Twice as many faults as the drone assumes, to have enough of them to count.
SITES = {"usual": World(fault_rate=0.08),
         "warm": World(fault_rate=0.08, healthy_mean=7.0, healthy_sd=3.0)}
# 1 to 6 showed the faults that were then repaired; 21 to 26 were first flown after that. Seed 2 is
# the one filmed. 901 to 909 and 11 to 16 were used for development.
SCORED = [(1, "usual"), (2, "warm"), (3, "usual"), (4, "warm"), (5, "usual"), (6, "warm"),
          (21, "usual"), (22, "warm"), (23, "usual"), (24, "warm"), (25, "usual"), (26, "warm")]
SIMPLE_HOT = {"one_pass": 4.5, "two_passes": 4.0}        # from tune_simple()


def quaternion(yaw, pitch):
    cy, sy, cp, sp = (math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2))
    return cy * cp, -sy * sp, cy * sp, sy * cp           # w, x, y, z


def false_colour(kelvin, rollers, pilot, distance):
    """The thermal picture as shown in the film, with the rollers it is reading outlined."""
    grey = np.clip((kelvin - (BELT_K - 5)) / 32, 0, 1) ** 0.7 * 255
    view = cv2.applyColorMap(cv2.resize(grey.astype(np.uint8), (960, 768),
                                        interpolation=cv2.INTER_CUBIC), cv2.COLORMAP_INFERNO)
    half = max(16, int(0.24 * 3 * 378 / distance))
    for i, column in rollers:
        p, x = float(pilot.beliefs.fault(i)), column * 3
        colour = (60, 160, 255) if p > 1 / 3 else (220, 220, 220)
        cv2.rectangle(view, (x - half, 384 - half), (x + half, 384 + half), colour, 2)
        cv2.putText(view, f"{i + 1}", (x - half, 384 - half - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    colour, 2, cv2.LINE_AA)
    return view


def simple_reports(table, hot=SIMPLE_HOT):
    """What plain inspections would report from (rollers, 2) fly-past readings: everything hot from
    the near side, or everything hot from both sides. They too judge against the median roller."""
    above = np.nan_to_num(relative(table, PASS)[0], nan=-99.0)
    return {"one_pass": above[:, 0] > hot["one_pass"],
            "two_passes": above.min(1) > hot["two_passes"]}


def tune_simple():
    """The best thresholds for both, on other conveyors from the very sites that are flown."""
    score = {"one_pass": {}, "two_passes": {}}
    tables = [(c, passes(c, PASS)) for site in SITES.values()
              for c in (make_conveyor(s, 1500.0, site) for s in range(10_000, 10_020))]
    for hot in np.arange(2, 16, 0.5):
        for c, table in tables:
            for name, r in simple_reports(table, dict.fromkeys(score, hot)).items():
                score[name][float(hot)] = (score[name].get(float(hot), 0.0) + (r & c.fault).sum()
                                           - 0.5 * (r & ~c.fault).sum())
    return {name: max(v, key=v.get) for name, v in score.items()}


def count(reported, truth):
    reported = np.asarray(reported, bool)
    return {"found": int((reported & truth).sum()), "false_alarms": int((reported & ~truth).sum())}


class Flight:
    def __init__(self, seed, site, slot, wind, film=None):
        from gz.msgs10.image_pb2 import Image
        from gz.transport13 import Node
        from simulation.cockpit.px4_link import Px4Link
        from simulation.cockpit.server import start_gazebo
        from conveyor.world import build_world

        self.seed, self.site, self.film_dir = seed, site, film
        self.rng, self.wind = random.Random(seed), wind
        self.towards = self.rng.choice(["turbines", "left", "pad", "right"])
        self.truth = make_conveyor(seed, LENGTH_M, SITES[site])       # never given to the pilot
        angle, off = self.rng.uniform(0, 2 * math.pi), 0.5 * math.sqrt(self.rng.random())
        self.map_error = off * math.cos(angle), off * math.sin(angle)
        self.lock = threading.Lock()
        self.events = []
        self.pilot = ConveyorPilot((START_X + self.map_error[0], BELT_Y + self.map_error[1]),
                                   on_event=self._event)
        self.noise = np.random.default_rng([seed, 5])
        self.raw = self.chase_jpeg = self.thermal_jpeg = None
        self.fresh, self.running = threading.Event(), True
        self.true_speed, self.follow, self.pictures = 0.0, None, 0
        self.link = Px4Link(slot, wind=(0.0, 0.0))
        self.gazebo = None
        try:
            if not self.link.wait_ready():
                raise RuntimeError(f"PX4 did not start: {self.link.log.name}")
            self.gazebo = start_gazebo(build_world(self.truth, outside=film is not None),
                                       f"conveyor_{slot}")
            self.node = Node()
            self.node.subscribe(Image, "/conveyor/thermal", self._on_thermal)
            if film:
                self.node.subscribe(Image, "/cockpit/chase", self._on_chase)
            for loop in (self._draw_loop, self._picture_loop):
                threading.Thread(target=loop, daemon=True).start()
            end = time.monotonic() + 90
            while self.thermal_jpeg is None or (film and self.chase_jpeg is None):
                if time.monotonic() > end or self.gazebo.poll() is not None:
                    raise RuntimeError("No pictures from Gazebo: see ~/sim/conveyor_*.log")
                time.sleep(0.2)
        except BaseException:
            self.close()
            raise

    def close(self):
        from simulation.cockpit.server import stop_gazebo
        self.running = False
        self.link.close()
        if self.gazebo:
            stop_gazebo(self.gazebo)

    def _event(self, kind, text):
        self.events.append({"id": len(self.events), "kind": kind, "text": text})
        print(f"[{kind}] {text}", flush=True)

    # --- pictures ----------------------------------------------------------------------

    def _on_thermal(self, m):
        self.raw = m, time.monotonic() - PICTURE_DELAY_S
        self.fresh.set()

    def _on_chase(self, m):
        rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        self.chase_jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def _picture_loop(self):
        """Judge the newest thermal picture; older ones are skipped if this falls behind."""
        while self.running:
            if not self.fresh.wait(1.0):
                continue
            self.fresh.clear()
            self.pictures += 1
            m, taken = self.raw
            kelvin = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width) * RESOLUTION
            distance = self.pilot.camera(self.pilot.pos)[3] if self.pilot.pos else 8.0
            kelvin = through_the_lens(kelvin, distance, self.true_speed, self.noise, SENSOR_NOISE)
            with self.lock:
                rollers = self.pilot.picture(kelvin, taken)
                view = false_colour(kelvin, rollers, self.pilot, distance)
            self.thermal_jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

    def _draw_loop(self):
        """Put the drone where it truly is; aim the thermal camera as the pilot asks."""
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_v_pb2 import Pose_V
        while self.running:
            time.sleep(1 / 30)
            with self.link.lock:
                truth, q, v, estimate = (self.link.truth, self.link.truth_quat, self.link.velocity,
                                         self.link.estimate)
            if not truth or not estimate:
                continue
            self.true_speed = abs(v[0])
            x, y, z = truth[0][0], truth[0][1], truth[0][2] + PAD[2]
            models = Pose_V()

            def put(name, place, turn):
                p = models.pose.add()
                p.name = name
                p.position.x, p.position.y, p.position.z = place
                p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = turn
            put("drone", (x, y, z), q)
            believed = (*estimate[0][:2], estimate[0][2] + PAD[2] + self.pilot.lift)
            lens, yaw, down, _ = self.pilot.camera(believed)
            wrong = truth[1] - estimate[1]                 # the gimbal turns with the drone
            put("thermal", [t + c - b for t, c, b in zip((x, y, z), lens, believed)],
                quaternion(yaw + wrong, down))
            if self.film_dir:
                put("chase", *self._outside_view(x, y, z))
            self.node.request("/world/conveyor/set_pose_vector", models, Pose_V, Boolean, 200)

    def _outside_view(self, x, y, z):
        """Level camera behind the drone and a little further out than it, looking past it."""
        back = self.pilot.phase in ("BACK", "LOOK", "RETURN", "HOME", "LAND")
        wanted = [x, y, z, -1.0 if back else 1.0, -1.0 if self.pilot.side == 0 else 1.0]
        self.follow = self.follow or wanted
        self.follow = [f + (w - f) * k for f, w, k in zip(self.follow, wanted, (.12, .12, .12, .04, .05))]
        x, y, z, ahead, out = self.follow
        eye = x - 5.0 * ahead, y + 2.6 * out, max(0.8, z + 1.5)
        look = x + 3.0 * ahead, y - 2.0 * out, max(0.5, z - 0.6)
        d = [b - a for a, b in zip(eye, look)]
        return eye, quaternion(math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1])))

    # --- recording ---------------------------------------------------------------------

    def status(self):
        p, n = self.pilot, self.pilot.beliefs.normal
        return {"phase": p.phase, "pos": [round(v, 2) for v in p.pos or (0, 0, 0)],
                "speed": round(math.hypot(*self.link.velocity), 1), "side": p.side, "focus": p.focus,
                "battery": round(100 * p.energy_wh / 18.0, 1), "wind": self.wind,
                "belief": [round(float(v), 3) for v in p.beliefs.fault()], "normal": n,
                "read": sorted({i for i, _ in p.readings}), "looked": [k["roller"] for k in p.looks],
                "used": round(p.used), "slot": p.budget, "events": self.events[-3:],
                "reported": p.reported}

    def _film_loop(self):
        from simulation.demo.record_flight import film
        self.film_dir.mkdir(parents=True, exist_ok=True)
        pipes = {n: film(self.film_dir / f"{n}.mp4") for n in ("chase", "thermal")}
        start, frame = time.monotonic(), 0
        with open(self.film_dir / "status.jsonl", "w") as out:
            while self.running:
                pipes["chase"].stdin.write(self.chase_jpeg)
                pipes["thermal"].stdin.write(self.thermal_jpeg)
                if frame % 3 == 0:
                    with self.lock:
                        s = {"t": round(frame / FPS, 2), **self.status()}
                    out.write(json.dumps(s) + "\n")
                frame += 1
                time.sleep(max(0.0, start + frame / FPS - time.monotonic()))
        for pipe in pipes.values():
            pipe.stdin.close()
            pipe.wait(30)

    # --- flying ------------------------------------------------------------------------

    def run(self, limit_s=600.0):
        from simulation.cockpit.evaluate_flight import GUST_STEP_S, wind_at
        link, pilot, plan = self.link, self.pilot, {"wind": self.wind, "towards": self.towards}
        recorder = threading.Thread(target=self._film_loop, daemon=True) if self.film_dir else None
        if recorder:
            recorder.start()
        result = {"seed": self.seed, "site": self.site, "wind": self.wind, "wind_towards": self.towards,
                  "map_error_m": [round(v, 2) for v in self.map_error], "landed": False}
        if not link.arm():
            return {**result, "error": "PX4 did not arm"}
        start = last = time.monotonic()
        closest, errors, loads = math.inf, [], []
        gusts, next_gust, warnings = [0.0, 0.0], 0.0, set()
        solid, land_at, trace, next_trace = boxes(), 0.0, [], 0.0
        while time.monotonic() - start < limit_s:
            time.sleep(TICK_S)
            now = time.monotonic()
            if now - start >= next_gust:
                next_gust += GUST_STEP_S
                link.set_wind(*wind_at(plan, now - start, gusts, self.rng))
                loads.append(os.getloadavg()[0])
            (x, y, z), yaw = link.estimate
            (tx, ty, tz), true_yaw = link.truth
            closest = min(closest, nearest((tx, ty, tz + PAD[2]), solid)[0])      # only for scoring
            errors.append(math.dist((x, y, z), (tx, ty, tz)))
            if now - start >= next_trace:                  # only to study what went wrong
                next_trace += 1.0
                turn = math.degrees(math.remainder(true_yaw - yaw, 2 * math.pi))
                trace.append([round(now - start), pilot.phase, pilot.side, round(x, 1), round(x - tx, 2),
                              round(turn, 1), round(tz - z, 2), round(pilot.lift, 2), *(round(float(v), 3) for v in pilot.place.state), pilot._off])
            if now - link.estimate_at > 0.5:               # no position: hold still
                link.set_velocity(0, 0, 0)
                continue
            if pilot.done:
                if not link.armed:
                    result["landed"] = True
                    break
                link.set_velocity(0, 0, 0)
                if now - land_at > 1.0:
                    land_at = now
                    link.land()
                continue
            if not (link.armed and link.offboard):
                return {**result, "error": f"PX4 left offboard flight in {pilot.phase}"}
            with self.lock:
                command = pilot.step(min(0.2, now - last), now, (x, y, z + PAD[2]), yaw)
            last = now
            if pilot.warning:
                warnings.add(pilot.warning)
            link.set_velocity(*command)
        result["trace"] = trace
        result["seconds"] = round(time.monotonic() - start)
        # A crowded computer makes pictures late and rare, which says nothing about the drone.
        result["computer_load"] = round(max(loads), 1)
        result["pictures_per_s"] = round(self.pictures / (time.monotonic() - start), 1)
        if recorder:
            time.sleep(2.0)
            self.running = False
            recorder.join(40)
        return {**result, **self._score(closest, errors, warnings)}

    def _score(self, closest, errors, warnings):
        """After landing: compare the report with what was really wrong."""
        p, c = self.pilot, self.truth
        reported = np.isin(np.arange(len(c)), p.reported or [])
        x, y, _ = self.link.truth[0]
        rows = [[i, side, round(float(c.heat[i] + c.glare[i, side]), 1), round(v, 2)]
                for (i, side), v in sorted(p.readings.items())]
        table = np.full((len(c), 2), np.nan)
        for (i, side), value in p.readings.items():
            table[i, side] = value
        return {"failing": int(c.fault.sum()), "rollers": len(c), **count(reported, c.fault),
                **{n: count(r, c.fault) for n, r in simple_reports(table).items()},
                "closest_m": round(closest, 2), "clear_of_hull_m": round(closest - DRONE_RADIUS_M, 2),
                "keep_out_m": KEEP_OUT, "landing_miss_m": round(math.hypot(x, y), 2),
                "position_error_max_m": round(max(errors), 2), "battery_left_pct":
                round(100 * p.energy_wh / 18.0, 1), "looks": [
                    {**k, "true": round(float(c.heat[k["roller"]] + c.glare[k["roller"], k["side"]]), 1),
                     "failing": bool(c.fault[k["roller"]])} for k in p.looks],
                "slip_m_and_delay_s": [round(float(v), 2) for v in p.place.state[:2]],
                "heading_off_deg": round(math.degrees(p.place.state[2]), 1), "rollers_off": p._off,
                "learned_normal": [round(v, 1) for v in p.beliefs.normal],
                "missed": [[int(i), round(float(c.heat[i]), 1), round(float(p.beliefs.fault(i)), 2)]
                           for i in np.flatnonzero(c.fault & ~reported)],
                "wrong": [[int(i), round(float(c.heat[i]), 1)]
                          for i in np.flatnonzero(reported & ~c.fault)],
                "warnings": sorted(warnings), "readings": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--site", choices=SITES, default="usual")
    ap.add_argument("--scored", type=int, nargs="*", metavar="SEED",
                    help="the flights chosen beforehand, or these seeds of them")
    ap.add_argument("--wind", type=float, default=3.0, help="average, m/s; gusts on top")
    ap.add_argument("--slot", type=int, default=4, help="PX4 slot")
    ap.add_argument("--film", type=Path, help="also record a film's material in this folder")
    ap.add_argument("--out", type=Path, default=Path("results/conveyor_flights.json"))
    args = ap.parse_args()
    chosen = [(args.seed, args.site)]
    if args.scored is not None:
        chosen = [v for v in SCORED if not args.scored or v[0] in args.scored]
    results = json.loads(args.out.read_text()) if args.out.exists() else []
    for seed, site in chosen:
        flight = Flight(seed, site, args.slot, args.wind, args.film)
        try:
            result = flight.run()
        finally:
            flight.close()
        print(json.dumps({k: v for k, v in result.items() if k not in ("readings", "trace")}), flush=True)
        results = [r for r in results if r["seed"] != seed] + [result]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results))
        if args.film:
            (args.film / "score.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
