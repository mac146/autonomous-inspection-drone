"""Fly full autopilot inspections on PX4 in different winds and score the TRUE path.

No Gazebo: defects are "seen" geometrically, so this isolates flying. Missions run side
by side, in real time.

    ~/venv-drone/bin/python simulation/cockpit/evaluate_flight.py --winds 0 4 8 12
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from decision_engine.budget_planner import BudgetPlannerEngine
from simulation.cockpit import control as c
from simulation.cockpit.layout import CAM_FORWARD, PAD, TOWER_RADIUS, default_site
from simulation.cockpit.px4_link import Px4Link


class Seen:
    def __init__(self, height, left):
        self.height, self.left, self.confidence = height, left, 0.8

    def locate(self, camera_z, distance):
        return self.height, self.left


def look(site, pos):
    out = []
    for t in site:
        gap = t.x - TOWER_RADIUS - pos[0] - CAM_FORWARD
        out += [Seen(m.z, t.y - pos[1]) for m in t.marks if m.is_defect and 0 < gap < 8
                and abs(pos[1] - t.y) < 2 and abs(m.z - pos[2]) < gap * 0.45]
    return out


def mission(instance, wind, verbose=False, limit_s=150.0):
    site, events = default_site(), []
    link = Px4Link(instance, wind=(-0.8 * wind, 0.6 * wind))
    result = {"wind_mps": wind, "landed": False}
    try:
        if not link.wait_ready() or not link.arm():
            return {**result, "error": "PX4 not ready"}
        pilot = c.Pilot(BudgetPlannerEngine(), site, lambda k, t: events.append((k, t)))
        pilot.command("auto", time.monotonic())
        auto, start = pilot.auto, time.monotonic()
        last, frame, errors, gap, shown = start, 0, [], 1e9, None
        while time.monotonic() - start < limit_s:
            time.sleep(0.05)
            now = time.monotonic()
            (x, y, z), yaw = link.estimate
            tx, ty, tz = link.truth[0]
            true = (tx, ty, tz + PAD[2])
            frame += 1
            turn = pilot.step(now - last, now, (x, y, z + PAD[2]), yaw, look(site, true), frame)[3]
            last = now
            stage = (pilot.mode, pilot.auto and (pilot.auto.phase, pilot.auto.i))
            if verbose and stage != shown:
                print(f"  wind {wind:g}: {now - start:5.1f}s {stage} at "
                      f"({x:.1f}, {y:.1f}, {z + PAD[2]:.1f})", flush=True)
                shown = stage
            link.set_velocity(*pilot.vel, turn)
            errors.append(math.dist((x, y, z), (tx, ty, tz)))
            gap = min(gap, *(math.hypot(tx - t.x, ty - t.y) - TOWER_RADIUS for t in site))
            if pilot.mode == "LANDED":
                result["blown_away"] = any("Pushed out" in t for _, t in events)
                link.land()
                end = time.monotonic() + 15
                while link.armed and time.monotonic() < end:
                    time.sleep(0.1)
                result["landed"] = not link.armed
                break
        tx, ty, _ = link.truth[0]
        result.update(
            seconds=round(time.monotonic() - start), ended=pilot.mode, found=[f["target_id"] for f in auto.findings],
            closest_to_tower_m=round(gap, 2), landing_miss_m=round(math.hypot(tx, ty), 2),
            position_error_mean_m=round(sum(errors) / len(errors), 2),
            position_error_max_m=round(max(errors), 2))
        return result
    finally:
        link.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--winds", type=float, nargs="+", default=[0, 4, 8, 12])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    with ThreadPoolExecutor(len(args.winds)) as pool:
        for r in pool.map(mission, range(1, len(args.winds) + 1), args.winds,
                          [args.verbose] * len(args.winds)):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
