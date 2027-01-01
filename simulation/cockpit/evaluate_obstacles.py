"""How well does the drone avoid things that are not on its map? Random sites, true paths.

    python simulation/cockpit/evaluate_obstacles.py --seeds 1000 1100       ideal drone
    ~/venv-drone/bin/python simulation/cockpit/evaluate_obstacles.py --px4 6 8 --seeds 2000 2006
    python3 simulation/cockpit/evaluate_obstacles.py --rendered 8771 --seeds 3000 3001

The first flies each site twice, without and with avoidance, on a simple drone that lags,
drifts from where it believes it is, and is pushed about. Contact ends a flight. The second
flies with avoidance on PX4 in gusty wind; the third through the whole cockpit. The first two use fake scans worked out from the site. step_ms is
processor time of one control step, its scan included: median, 99% and slowest.
Seeds below 1000 were used while writing the code.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from decision_engine.budget_planner import BudgetPlannerEngine
from simulation.cockpit import control as c
from simulation.cockpit.ideal_sensors import gap_to_turbine, look, scan_around, sense
from simulation.cockpit.layout import PAD
from simulation.cockpit.obstacles import Avoider
from simulation.cockpit.site_obstacles import gap_to_obstacles, obstacle_site

DT, SCAN_EVERY, SCAN_LATE = 0.05, 4, 2      # a scan every 0.2 s, delivered 0.1 s later
DRONE_RADIUS_M = 0.5
LAG_S, PUSH = 0.3, 0.3                      # of the simple drone: response, and gusts in m/s
TRUE_COLUMNS = ("true_x", "true_y", "true_z")       # in the recorder's track.csv
LIMIT_S = {False: 600.0, True: 1200.0}      # without and with blades


class Score:
    """True distances, standing still, and what was inspected."""

    def __init__(self, site):
        self.site, self.obstacle, self.turbine = site, 1e9, 1e9
        self.hover_s, self.contact = 0.0, None
        self.skips = []              # true gap from each place given up to the nearest obstacle

    def add(self, dt, pos, mode, pilot):
        if pilot.obstacles and len(pilot.obstacles.given_up) > len(self.skips):
            error = np.subtract(pilot.obstacles.poses[-1][1], pos)
            self.skips.append(round(gap_to_obstacles(
                self.site.obstacles, np.subtract(pilot.obstacles.given_up[-1], error)), 1))
        self.obstacle = min(self.obstacle, gap_to_obstacles(self.site.obstacles, pos))
        self.turbine = min(self.turbine, min(gap_to_turbine(t, pos) for t in self.site.turbines))
        if min(self.obstacle, self.turbine) < DRONE_RADIUS_M and not self.contact:
            self.contact = "obstacle" if self.obstacle < self.turbine else "turbine"
        if pilot.obstacles and mode in ("AUTO", "HOME") and pilot.obstacles.held_back and math.dist(
                pilot.vel, (0, 0, 0)) < 0.3:
            self.hover_s += dt

    def result(self, pilot, auto, seconds):
        missed = {t for t, *_ in auto.not_inspected}
        done = sum(t.id not in missed for t in auto.turbines[:auto.i])
        return dict(contact=self.contact, landed=pilot.mode == "LANDED", turbines_done=done,
                    turbines=len(self.site.turbines), not_inspected=auto.not_inspected,
                    findings=len(auto.findings), seconds=round(seconds),
                    held_up_s=round(self.hover_s), skipped_gap_m=self.skips,
                    obstacle_m=round(self.obstacle, 2),
                    turbine_m=round(self.turbine, 2))


def load():
    """How busy the machine is. Above about 9 (of 10 cores) a real-time flight proves nothing."""
    return float(Path("/proc/loadavg").read_text().split()[0])


def drift(seed):
    """Believed minus true position: wanders slowly, up to about a metre."""
    rng = random.Random(f"drift-{seed}")
    waves = [[(rng.uniform(0.2, 0.5), rng.uniform(60, 200), rng.uniform(0, 7)) for _ in range(2)]
             for _ in range(3)]
    return lambda t: [sum(a * (math.sin(6.28 * t / p + f) - math.sin(f)) for a, p, f in axis)
                      for axis in waves]


def fly_ideal(seed, blades, avoid, count=6, stop_scans_at=None):
    site, rng, noise = obstacle_site(seed, blades, count), random.Random(seed), np.random.default_rng(seed)
    events = []
    pilot = c.Pilot(BudgetPlannerEngine(), site, lambda k, text: events.append((k, text)))
    if avoid:
        pilot.obstacles = Avoider(site.fence_x, site.fence_y)
    off, pos, vel, yaw, t = drift(seed), list(PAD), [0.0] * 3, 0.0, 0.0
    score, push, waiting, slow = Score(site), [0.0] * 3, [], []
    # Scans first: the real server also waits for its sensors.
    for n in range(-10, int(LIMIT_S[blades] / DT)):
        t = n * DT
        believed = [p + o for p, o in zip(pos, off(max(t, 0)))]
        if avoid and n % SCAN_EVERY == 0 and not (stop_scans_at and t > stop_scans_at):
            waiting.append((t, scan_around(site, pos, yaw, noise)))
        began = time.thread_time()
        if waiting and t >= waiting[0][0] + SCAN_LATE * DT - 1e-6:
            taken, ranges = waiting.pop(0)
            pilot.obstacles.add_scan(ranges, taken)
        scan_s = time.thread_time() - began
        if n == 0:
            pilot.command("auto", t)
            auto = pilot.auto
        if n > 0 and n % 4 == 0 and pilot.auto:
            sense(auto, site.turbines, pos, yaw, rng, tuple(believed))
        seen = look(site.turbines, pos, yaw)
        pilot.on_ground = pos[2] <= PAD[2] + 0.02
        began = time.thread_time()
        turn = pilot.step(DT, t, believed, yaw, seen, n)[3]
        slow.append(1e3 * (time.thread_time() - began + scan_s))
        if n < 0:
            continue
        for k in range(3):
            push[k] += -push[k] * DT / 2 + rng.gauss(0, PUSH * math.sqrt(2 * DT / 2))
            vel[k] += (pilot.vel[k] + (push[k] if pos[2] > 1 else 0) - vel[k]) * DT / LAG_S
            pos[k] += vel[k] * DT
        pos[2], yaw = max(pos[2], PAD[2]), yaw + turn * DT
        score.add(DT, pos, pilot.mode, pilot)
        if score.contact or pilot.mode == "LANDED":
            break
    slow.sort()
    return dict(seed=seed, blades=blades, avoid=avoid, **score.result(pilot, auto, t),
                step_ms=[round(slow[int(len(slow) * q)], 1) for q in (0.5, 0.99)]
                + [round(slow[-1], 1)],
                from_pad=round(math.hypot(pos[0], pos[1]), 1),
                warnings=[text for k, text in events if k == "warning"])


def fly_px4(slot, seed, blades, wind):
    """Like `mission` in evaluate_flight.py, with the all-round LiDAR."""
    from simulation.cockpit.evaluate_flight import GUST_STEP_S, wind_at
    from simulation.cockpit.px4_link import Px4Link
    site, rng, noise = obstacle_site(seed, blades), random.Random(seed), np.random.default_rng(seed)
    plan = dict(wind=wind, towards=("left", "pad", "right")[seed % 3], seed=seed, blades=blades)
    events, link = [], Px4Link(slot)
    try:
        if not link.wait_ready() or not link.arm():
            return {**plan, "error": "PX4 not ready"}
        pilot = c.Pilot(BudgetPlannerEngine(), site, lambda k, text: events.append((k, text)))
        pilot.obstacles = Avoider(site.fence_x, site.fence_y)
        score, gusts, blow, next_gust = Score(site), [0.0, 0.0], (0.0, 0.0), 0.0
        start = last = time.monotonic()
        frame, errors, slow, top, slowest, busiest = 0, [], [], 0.0, 0.0, 0.0
        while time.monotonic() - start < LIMIT_S[blades]:
            time.sleep(DT)
            now, frame = time.monotonic(), frame + 1
            if now - start >= next_gust:
                next_gust += GUST_STEP_S
                blow = wind_at(plan, now - start, gusts, rng)
                top = max(top, math.hypot(*blow))
                link.set_wind(*blow)
                busiest = max(busiest, load())
            (x, y, z), yaw = link.estimate
            believed = x, y, z + PAD[2]
            (tx, ty, tz), true_yaw = link.truth
            true_pos = tx, ty, tz + PAD[2]
            scan_s = 0.0
            if frame % SCAN_EVERY == 1 or frame < 3:
                scan, scan_taken = scan_around(site, true_pos, true_yaw, noise), now
            if frame % SCAN_EVERY == 3:                  # so about 0.1 s late
                began = time.thread_time()
                pilot.obstacles.add_scan(scan, scan_taken)
                scan_s = time.thread_time() - began
            if frame == 10:
                pilot.command("auto", now)
                auto = pilot.auto
            if frame % 4 == 0 and pilot.auto:
                sense(auto, site.turbines, true_pos, true_yaw, rng, believed, yaw)
            pilot.wind_now, pilot.on_ground = link.wind_estimate, link.on_ground
            began = time.thread_time()
            turn = pilot.step(now - last, now, believed, yaw,
                              look(site.turbines, true_pos, true_yaw), frame)[3]
            slow.append(1e3 * (time.thread_time() - began + scan_s))
            link.set_velocity(*pilot.vel, turn)
            score.add(now - last, true_pos, pilot.mode, pilot)
            slowest, last = max(slowest, now - last), now
            errors.append(math.dist(believed, true_pos))
            if frame > 10 and pilot.mode == "LANDED":
                end = time.monotonic() + 20
                while link.armed and time.monotonic() < end:
                    link.land()
                    time.sleep(1.0)
                break
        slow.sort()
        return dict(plan, **score.result(pilot, auto, now - start), strongest_gust=round(top, 1),
                    highest_load=busiest,
                    motors_off=not link.armed, position_error_max_m=round(max(errors), 2),
                    from_pad=round(math.hypot(tx, ty), 1), slowest_loop_s=round(slowest, 2),
                    step_ms=[round(slow[int(len(slow) * q)], 1) for q in (0.5, 0.99)]
                    + [round(slow[-1], 1)],
                    save_failures=Path(link.log.name).read_text(errors="replace").count("export"),
                    warnings=[text for k, text in events if k == "warning"])
    finally:
        link.close()


def fly_rendered(port, seed, blades, wind, picture=None):
    """One flight of the real cockpit: Gazebo renders the LiDAR, PX4 flies. Scored from the
    true positions the recorder keeps, five a second."""
    import csv
    import signal
    import subprocess
    import urllib.request
    url, started = f"http://127.0.0.1:{port}", time.time()
    server = subprocess.Popen([sys.executable, str(Path(__file__).with_name("server.py")),
                               "--port", str(port), "--flight", "px4", "--wind", str(wind),
                               "--site", "obstacles_blades" if blades else "obstacles",
                               "--seed", str(seed), "--no-browser"])

    def status():
        return json.load(urllib.request.urlopen(f"{url}/status", timeout=5))
    try:
        ready, seen, ages = False, {}, []
        while not ready and server.poll() is None and time.time() - started < 120:
            time.sleep(1.0)
            try:
                ready = status()["ready"]
            except OSError:
                pass
        time.sleep(2.0)
        urllib.request.urlopen(urllib.request.Request(
            f"{url}/command", b'{"name": "auto"}', {"X-Cockpit": "1"}))
        began, busiest = time.time(), 0.0
        while time.time() - began < LIMIT_S[blades]:
            time.sleep(0.2)
            s = status()
            ages.append(s["lidar_age"])
            busiest = max(busiest, load())
            seen[s["warning"]] = seen.get(s["warning"], 0) + 1
            if picture and s["warning"] == "Obstacle ahead":
                with urllib.request.urlopen(f"{url}/video/chase") as video:
                    data = video.read(400_000)
                at = data.find(b"\xff\xd8")
                Path(picture).write_bytes(data[at:data.find(b"\xff\xd9", at) + 2])
                picture = None
            if time.time() - began > 10 and s["mode"] == "LANDED":
                break
        time.sleep(4.0)
    finally:
        server.send_signal(signal.SIGTERM)
        server.wait(30)
    folder = max((ROOT / "flights").glob("*/track.csv"), key=lambda p: p.stat().st_mtime).parent
    site = obstacle_site(seed, blades)
    points = [[float(row[k]) for k in TRUE_COLUMNS] for row in csv.DictReader(
        open(folder / "track.csv", encoding="utf-8")) if row[TRUE_COLUMNS[0]]]
    path = [[a + (b - a) * k / 4 for a, b in zip(p, q)] for p, q in zip(points, points[1:])
            for k in range(4)]
    flight = json.loads((folder / "flight.json").read_text(encoding="utf-8"))
    return dict(seed=seed, blades=blades, wind=wind, folder=folder.name, mode=s["mode"],
                seconds=round(time.time() - began), points=len(points),
                obstacle_m=round(min(gap_to_obstacles(site.obstacles, p) for p in path), 2),
                turbine_m=round(min(gap_to_turbine(t, p) for p in path for t in site.turbines), 2),
                from_pad=round(math.hypot(*points[-1][:2]), 1), warnings_shown=seen, highest_load=busiest,
                lidar_age_s=[sorted(ages)[int(len(ages) * q)] for q in (0.5, 0.99)],
                findings=len(flight["findings"]),
                events=[e["text"] for e in flight["events"]])


def summary(rows):
    done = [r for r in rows if "error" not in r]
    return {"flights": len(done), "errors": len(rows) - len(done),
            "hit_obstacle": sum(r["contact"] == "obstacle" for r in done),
            "hit_turbine": sum(r["contact"] == "turbine" for r in done),
            "landed": sum(r["landed"] for r in done),
            "landed_on_pad": sum(r["landed"] and r["from_pad"] < 2 for r in done),
            "turbines_done": f"{sum(r['turbines_done'] for r in done)}"
                             f" of {sum(r['turbines'] for r in done)}",
            "median_s": statistics.median([r["seconds"] for r in done if r["landed"]] or [0]),
            "held_up_over_10_s": sum(r["held_up_s"] > 10 for r in done),
            "given_up": sum(len(r["skipped_gap_m"]) for r in done),
            "given_up_with_over_2.5_m_of_room": sum(g > 2.5 for r in done
                                                    for g in r["skipped_gap_m"]),
            "nearest_obstacle_m": min(r["obstacle_m"] for r in done),
            "nearest_turbine_m": min(r["turbine_m"] for r in done),
            "slowest_step_ms": max(r["step_ms"][2] for r in done),
            "step_p99_ms": max(r["step_ms"][1] for r in done)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[1000, 1100], help="first, and after last")
    ap.add_argument("--blades", type=int, default=5, help="every Nth seed is a blades site; 0: none")
    ap.add_argument("--count", type=int, default=6, help="unknown obstacles, ideal drone only")
    ap.add_argument("--px4", type=int, nargs="+", help="fly on PX4 in these slots")
    ap.add_argument("--rendered", type=int, metavar="PORT",
                    help="one flight of the first seed through server.py, with Gazebo's LiDAR")
    ap.add_argument("--picture", help="with --rendered: save the outside view near an obstacle")
    ap.add_argument("--wind", type=float, default=4.5)
    ap.add_argument("--processes", type=int, default=3)
    ap.add_argument("--only-new", action="store_true", help="do not fly without avoidance")
    ap.add_argument("--out")
    args = ap.parse_args()
    seeds = [(s, args.blades > 0 and s % args.blades == 0) for s in range(*args.seeds)]
    rows, spawn = [], get_context("spawn")
    if args.rendered:
        print(json.dumps(fly_rendered(args.rendered, *seeds[0], args.wind, args.picture), indent=1))
        return
    if args.px4:
        free = queue.Queue()
        for slot in args.px4:
            free.put(slot)

        def fly(job):
            slot = free.get()
            try:
                with spawn.Pool(1) as worker:
                    return worker.apply(fly_px4, (slot, *job, args.wind))
            finally:
                time.sleep(1.0)
                free.put(slot)
        with ThreadPoolExecutor(len(args.px4)) as pool:
            for r in pool.map(fly, seeds):
                print(json.dumps(r), flush=True)
                rows.append(r)
        totals = {"px4": summary(rows)}
    else:
        jobs = [(s, b, avoid, args.count) for s, b in seeds
                for avoid in ((True,) if args.only_new else (False, True))]
        with spawn.Pool(args.processes) as pool:
            for job in [pool.apply_async(fly_ideal, j) for j in jobs]:
                rows.append(job.get())
                print(json.dumps(rows[-1]), flush=True)
        totals = {f"{'blades' if b else 'small'}, {'with' if a else 'without'} avoidance":
                  summary(some) for b in (False, True) for a in (False, True)
                  if (some := [r for r in rows if r["blades"] == b and r["avoid"] == a])}
    print(json.dumps(totals, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": totals, "flights": rows}, indent=1))


if __name__ == "__main__":
    main()
