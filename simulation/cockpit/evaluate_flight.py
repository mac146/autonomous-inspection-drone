"""Fly many full autopilot inspections on PX4 in gusty wind and score the TRUE path.

No Gazebo: defects are "seen" geometrically, so this isolates flying. Missions run side
by side in real time; the full set of 24 takes about 8 minutes.

    ~/venv-drone/bin/python simulation/cockpit/evaluate_flight.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import queue
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from decision_engine.budget_planner import BudgetPlannerEngine
from simulation.cockpit import control as c
from simulation.cockpit.layout import PAD, SITES
from simulation.cockpit.ideal_sensors import gap_to_turbine, look, sense
from simulation.cockpit.px4_link import Px4Link

GUSTINESS = 0.2                  # gust spread as a share of the mean wind
GUST_MEMORY_S, GUST_STEP_S = 3.0, 0.5
DRONE_RADIUS_M = 0.5
DIRECTIONS = {"turbines": (1, 0), "left": (0, 1), "pad": (-1, 0), "right": (0, -1)}


def wind_at(plan, t, state, rng):
    """Mean wind plus random gusts, plus an optional squall that arrives in 3 s."""
    mean = plan["wind"]
    if plan.get("squall") and t > plan["squall_at"]:
        mean += (plan["squall"] - mean) * min(1.0, (t - plan["squall_at"]) / 3.0)
    keep = math.exp(-GUST_STEP_S / GUST_MEMORY_S)
    spread = GUSTINESS * mean * math.sqrt(1 - keep * keep)
    state[0] = keep * state[0] + rng.gauss(0, spread)
    state[1] = keep * state[1] + rng.gauss(0, spread)
    along, across = mean + state[0], state[1]
    c, s = DIRECTIONS[plan["towards"]]
    return along * c - across * s, along * s + across * c


def mission(instance, plan):
    limit_s = {"farm": 1200.0, "blades": 900.0}.get(plan.get("site"), 240.0)
    name = plan.get("site", "small")
    where = SITES[name](plan["seed"]) if name == "blades" else SITES[name]()
    site, events, rng = where.turbines, [], random.Random(plan["seed"])
    link = Px4Link(instance)
    result = dict(plan, landed=False)
    try:
        if not link.wait_ready() or not link.arm():
            return {**result, "error": "PX4 not ready"}
        pilot = c.Pilot(BudgetPlannerEngine(), where, lambda k, t: events.append((k, t)))
        pilot.watch_wind = plan.get("protected", True)
        pilot.command("auto", time.monotonic())
        auto, start = pilot.auto, time.monotonic()
        lowest = 100.0
        last, frame, errors, gap, gusts, next_gust, top = start, 0, [], 1e9, [0.0, 0.0], 0.0, 0.0
        wind_errors, wind, slowest = [], (0.0, 0.0), 0.0
        while time.monotonic() - start < limit_s:
            time.sleep(0.05)
            now = time.monotonic()
            if now - start >= next_gust:
                next_gust += GUST_STEP_S
                wind = wind_at(plan, now - start, gusts, rng)
                top = max(top, math.hypot(*wind))
                link.set_wind(*wind)
            (x, y, z), yaw = link.estimate
            (tx, ty, tz), true_yaw = link.truth[0], link.truth[1]
            true_pos, frame = (tx, ty, tz + PAD[2]), frame + 1
            if frame % 4 == 0:           # readings are relative to where the drone truly is
                sense(auto, site, true_pos, true_yaw, rng, (x, y, z + PAD[2]), yaw)
            pilot.wind_now, pilot.on_ground = link.wind_estimate, link.on_ground
            if pilot.mode != "LANDED" and tz > 2:
                wind_errors.append(math.dist(pilot.wind_now, wind))
            turn = pilot.step(now - last, now, (x, y, z + PAD[2]), yaw,
                              look(site, true_pos, true_yaw), frame)[3]
            slowest, last = max(slowest, now - last), now
            link.set_velocity(*pilot.vel, turn)
            if pilot.mode != "LANDED":       # landing recharges
                lowest = min(lowest, pilot.battery)
            errors.append(math.dist((x, y, z), (tx, ty, tz)))
            near = min((gap_to_turbine(t, true_pos), k) for k, t in enumerate(site))
            if near[0] < gap:
                gap, t = near[0], site[near[1]]
                closest = {"at_s": round(now - start), "turbine": t.id, "phase": auto.phase,
                           "mode": pilot.mode, "from_tower": [round(true_pos[0] - t.x, 1),
                                                              round(true_pos[1] - t.y, 1),
                                                              round(true_pos[2], 1)],
                           "believed_error": [round(x - tx, 2), round(y - ty, 2)],
                           "map_error": [round(auto.turbines[near[1]].x - t.x, 2),
                                         round(auto.turbines[near[1]].y - t.y, 2)],
                           "wind": [round(v, 1) for v in wind], "warning": pilot.warning}
            if pilot.mode == "LANDED":
                end = time.monotonic() + 20
                while link.armed and time.monotonic() < end:
                    link.land()
                    time.sleep(1.0)
                result["landed"] = not link.armed
                break
        tx, ty, _ = link.truth[0]
        result.update(
            closest=closest, battery_at_end_pct=round(lowest, 1),
            seconds=round(time.monotonic() - start), strongest_gust=round(top, 1),
            found=[f["target_id"] + f.get("blade", "") + f.get("side", "")[:1] for f in auto.findings],
            defects=sum(m.is_defect for t in site for m in t.marks),
            not_inspected=auto.not_inspected, closest_to_tower_m=round(gap, 2),
            hit_tower=gap < DRONE_RADIUS_M, landing_miss_m=round(math.hypot(tx, ty), 2),
            position_error_max_m=round(max(errors), 2),
            wind_estimate_error=round(sum(wind_errors) / max(1, len(wind_errors)), 2),
            ended=pilot.mode, armed=link.armed, offboard=link.offboard,
            save_failures=Path(link.log.name).read_text(errors="replace").count("parameter export to"),
            slowest_loop_s=round(slowest, 2), warnings=[text for kind, text in events if kind == "warning"])
        return result
    finally:
        link.close()


def steady_plans(winds, repeats, first_seed):
    """Gusty but squall-free missions: each wind, `repeats` times in each direction
    the autopilot accepts (never towards the turbines)."""
    return [dict(wind=w, towards=d, seed=first_seed + i) for i, (w, d, _) in enumerate(
        itertools.product(winds, [d for d in DIRECTIONS if d != "turbines"], range(repeats)))]


def plans():
    """Every condition with wind towards each of the four directions."""
    out = []
    for group in ([dict(wind=4), dict(wind=6)],
                  [dict(wind=8), dict(wind=5, squall=12, protected=False)],
                  [dict(wind=5, squall=12), dict(wind=5, squall=9)]):
        for base in group:
            for k, towards in enumerate(DIRECTIONS):
                plan = dict(base, towards=towards, seed=len(out))
                if "squall" in base:
                    plan["squall_at"] = 35 + 20 * k      # at different points in the mission
                out.append(plan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8, 9],
                    help="PX4 slots; one mission runs in each at a time")
    ap.add_argument("--out", default="results/flight_reliability.json")
    ap.add_argument("--winds", type=float, nargs="+",
                    help="only these average winds, without squalls")
    ap.add_argument("--repeats", type=int, default=1, help="with --winds")
    ap.add_argument("--first-seed", type=int, default=100, help="with --winds")
    ap.add_argument("--site", choices=SITES, default="small",
                    help="farm: 12 turbines, about 15 minutes per flight; "
                         "blades: 4 random turbines with blades, about 6 minutes")
    ap.add_argument("--only-seeds", type=int, nargs="+", help="repeat just these missions")
    args = ap.parse_args()
    todo = steady_plans(args.winds, args.repeats, args.first_seed) if args.winds else plans()
    todo = [dict(plan, site=args.site) for plan in todo
            if not args.only_seeds or plan["seed"] in args.only_seeds]
    free = queue.Queue()
    for slot in args.slots:
        free.put(slot)

    def fly(plan):
        slot = free.get()
        try:                         # own process, so missions cannot slow each other
            with get_context("spawn").Pool(1) as worker:
                return worker.apply(mission, (slot, plan))
        finally:
            time.sleep(1.0)
            free.put(slot)
    results = []
    with ThreadPoolExecutor(len(args.slots)) as pool:
        for r in pool.map(fly, todo):
            print(json.dumps(r), flush=True)
            results.append(r)
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
