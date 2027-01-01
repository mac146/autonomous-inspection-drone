"""Compare decision engines by flying the cockpit's own autopilot over random wind farms.

The drone here is an ideal one without wind or physics, so a 15-minute flight takes about a
second: this measures decisions. evaluate_flight.py --site farm measures the flying.

    python simulation/cockpit/compare_farm.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from decision_engine.ai_adapter import AIModelAdapter
from decision_engine.budget_planner import BudgetPlannerEngine
from decision_engine.rule_based import RuleBasedEngine
from simulation.cockpit import control as c
from simulation.cockpit.layout import CAM_FORWARD, PAD, TOWER_RADIUS, farm_site

ENGINES = {"rule_based": RuleBasedEngine, "ai_heuristic": AIModelAdapter,
           "budget_planner": BudgetPlannerEngine}
DT = 0.1


class Seen:
    def __init__(self, height, left, confidence):
        self.height, self.left, self.confidence = height, left, confidence

    def locate(self, camera_z, distance):
        return self.height, self.left


def sightings(site, seed, miss, false_alarm):
    """What the camera will report on each tower; the same for every engine."""
    rng, out = random.Random(f"camera-{seed}"), {}
    for t in site.turbines:
        spots = [(m.z, rng.uniform(0.60, 0.95)) for m in t.marks
                 if m.is_defect and rng.random() > miss]
        if not any(m.is_defect for m in t.marks) and rng.random() < false_alarm:
            spots.append((rng.uniform(5, 12), rng.uniform(0.50, 0.80)))
        out[t.id] = spots
    return out


def fly(job):
    name, seed, miss, false_alarm = job
    site = farm_site(seed)
    reports = sightings(site, seed, miss, false_alarm)
    pilot = c.Pilot(ENGINES[name](), site)
    pilot.command("auto", 0)
    auto, pos, yaw, t, lowest, frame = pilot.auto, list(PAD), 0.0, 0.0, 100.0, 0
    while pilot.mode != "LANDED" and t < 2000:
        t, frame, seen = t + DT, frame + 1, []
        if auto.i < len(site.turbines):
            tower = site.turbines[auto.i]
            gap = tower.x - TOWER_RADIUS - pos[0] - CAM_FORWARD
            if 0 < gap < 8 and abs(pos[1] - tower.y) < 2:
                seen = [Seen(z, tower.y - pos[1], conf) for z, conf in reports[tower.id]
                        if abs(z - pos[2]) < gap * 0.45]
        pilot.step(DT, t, pos, yaw, seen, frame)
        pos = [p + v * DT for p, v in zip(pos, pilot.vel)]
        if pilot.mode != "LANDED":                       # landing recharges
            lowest = min(lowest, pilot.battery)
    found = {f["target_id"] for f in auto.findings}
    real = {x.id for x in site.turbines if any(m.is_defect for m in x.marks)}
    high = {x.id for x in site.turbines if x.priority == "high"} & real
    return {"engine": name, "seed": seed, "high": len(high), "high_found": len(high & found),
            "defects": len(real), "found": len(real & found), "wasted_looks": len(found - real),
            "minutes": t / 60, "battery_left": lowest, "landed": pilot.mode == "LANDED",
            "ran_dry": lowest <= 0, "saw_all": auto.i >= len(site.turbines)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--farms", type=int, default=200)
    ap.add_argument("--miss", type=float, default=0.15)
    ap.add_argument("--false-alarm", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = [(n, s, args.miss, args.false_alarm) for s in range(args.farms) for n in ENGINES]
    with Pool(args.workers) as pool:
        rows = pool.map(fly, jobs, 6)

    def share(rs, a, b):
        return sum(r[a] for r in rs) / max(1, sum(r[b] for r in rs))
    by = {n: [r for r in rows if r["engine"] == n] for n in ENGINES}
    summary = {n: {
        "high_priority_found": round(share(rs, "high_found", "high"), 3),
        "all_defects_found": round(share(rs, "found", "defects"), 3),
        "wasted_looks_per_flight": round(sum(r["wasted_looks"] for r in rs) / len(rs), 2),
        "visited_every_turbine": round(sum(r["saw_all"] for r in rs) / len(rs), 3),
        "ran_dry": sum(r["ran_dry"] for r in rs), "not_landed": sum(not r["landed"] for r in rs),
        "lowest_battery_pct": round(min(r["battery_left"] for r in rs), 1),
        "minutes": round(sum(r["minutes"] for r in rs) / len(rs), 1)} for n, rs in by.items()}
    # 95% range of the lead over the rules: resample whole farms, keeping engines paired.
    rng = random.Random(0)
    for n in ENGINES:
        if n == "rule_based":
            continue
        leads = []
        for _ in range(2000):
            pick = rng.choices(range(args.farms), k=args.farms)
            leads.append(share([by[n][i] for i in pick], "high_found", "high")
                         - share([by["rule_based"][i] for i in pick], "high_found", "high"))
        leads.sort()
        summary[n]["high_priority_lead_over_rules_95"] = [round(leads[50], 3), round(leads[1949], 3)]
    print(json.dumps(summary, indent=1))
    out = Path("results/farm_comparison.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
