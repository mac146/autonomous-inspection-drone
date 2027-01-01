"""AI brain vs hard rules on REAL physics: the wind-farm mission, real energy.

The same head-to-head as run_comparison.py, but every battery cost now comes from the
flight-energy model calibrated off the RotorPy plant (dynamics/energy.py): getting to a
turbine costs the real energy of that leg, a close-up INVESTIGATE costs a real orbit,
and RETURN_TO_BASE flies the real distance home. So the verdict is decided on physics,
not a made-up per-action cost.

    python run_flight_comparison.py                      # the local engines
    AI_PROVIDER=typesafe python run_flight_comparison.py # + Jev / TypeSafe System One

No winner is asserted; metrics are reported and averaged over seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics

from dynamics.energy import FlightEnergyModel
from missions.wind_farm import random_wind_farm_mission, wind_farm_mission
from benchmarking.flight_runner import run_flight_scenario
from decision_engine.rule_based import RuleBasedEngine
from decision_engine.ai_adapter import AIModelAdapter
from decision_engine.budget_planner import BudgetPlannerEngine

SEEDS = [1, 7, 13, 21, 29]
RANDOM_LAYOUTS = 200          # local engines only: free and fast
HOSTED_LAYOUTS = 10           # each layout costs ~12 calls to a hosted model

KEYS = ["high_priority_caught_rate", "correct_investigations", "false_investigations",
        "missed_anomalies", "stranded", "completed",
        "energy_wh", "distance_m", "wh_per_useful_inspection", "safe_fallback_rate"]

LABELS = {
    "high_priority_caught_rate": "HIGH-priority turbines caught (rate)",
    "correct_investigations":    "Correct investigations (count)",
    "false_investigations":      "False investigations (count)",
    "missed_anomalies":          "Missed anomalies (count)",
    "stranded":                  "Stranded: ran dry (frac)",
    "completed":                 "Completed the sortie (frac)",
    "energy_wh":                 "Energy used (Wh)",
    "distance_m":                "Distance flown (m)",
    "wh_per_useful_inspection":  "Energy per useful inspection (Wh)",
    "safe_fallback_rate":        "Answers replaced by safety (frac)",
}


def build_engines():
    engines = [("rule_based", RuleBasedEngine()), ("ai_heuristic", AIModelAdapter()),
               ("budget_planner", BudgetPlannerEngine())]
    if os.environ.get("AI_PROVIDER", "").lower() == "typesafe":
        from decision_engine.typesafe_model import make_typesafe_model
        model = os.environ.get("AI_MODEL", "jev-latest")
        engines.append((f"jev[{model}]",
                        AIModelAdapter(make_typesafe_model(model), timeout_s=25.0)))
    return engines


def _avg(vals):
    nums = [(1.0 if v is True else 0.0 if v is False else v)
            for v in vals if isinstance(v, (int, float, bool))]
    return round(statistics.mean(nums), 3) if nums else None


def paired_ci(a, b, n=2000):
    """95% bootstrap interval for mean(a - b) over the same layouts."""
    diffs = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return (round(statistics.mean(diffs), 3),
            round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3))


def random_layouts(engines, model, noise):
    """Same engines on randomly placed priorities and defects."""
    count = HOSTED_LAYOUTS if len(engines) > 3 else RANDOM_LAYOUTS
    runs = {name: [run_flight_scenario(eng, random_wind_farm_mission(s), model, seed=s, **noise).summary()
                   for s in range(count)] for name, eng in engines}
    agg = {name: {k: _avg([r.get(k) for r in rs]) for k in KEYS} for name, rs in runs.items()}
    key = "high_priority_caught_rate"
    diffs = {name: paired_ci([r[key] for r in rs], [r[key] for r in runs["rule_based"]])
             for name, rs in runs.items() if name != "rule_based"}
    return count, agg, diffs


def print_table(agg, names, lw=38, cw=16):
    print("metric".ljust(lw) + "".join(n.ljust(cw) for n in names))
    print("-" * (lw + cw * len(names)))
    for k in KEYS:
        print(LABELS.get(k, k).ljust(lw) + "".join(str(agg[n][k]).ljust(cw) for n in names))


def main() -> None:
    ap = argparse.ArgumentParser(description="AI vs rules with real flight energy")
    ap.add_argument("--miss", type=float, default=0.15, help="share of defects the camera misses")
    ap.add_argument("--false-alarm", type=float, default=0.10,
                    help="share of healthy turbines the camera flags")
    args = ap.parse_args()
    noise = {"false_neg": args.miss, "false_pos": args.false_alarm}
    print("calibrating the flight-energy model from the real plant ...")
    model = FlightEnergyModel.calibrate()
    print("  ", model.to_dict())

    mission = wind_farm_mission()
    engines = build_engines()
    names = [n for n, _ in engines]

    agg = {}
    sample = None
    for name, eng in engines:
        runs = [run_flight_scenario(eng, mission, model, seed=s, **noise).summary() for s in SEEDS]
        sample = runs[0]
        agg[name] = {k: _avg([r.get(k) for r in runs]) for k in KEYS}

    print(f"\n=== wind_farm (real physics, real energy) ===")
    print(f"turbines={sample['points']}  anomalies={sample['anomalies_present']}  "
          f"high_priority={sample['high_priority_present']}  "
          f"start_battery={mission['start_battery_pct']}%  pack={model.battery_wh}Wh  seeds={SEEDS}\n")
    print_table(agg, names)

    count, random_agg, diffs = random_layouts(engines, model, noise)
    print(f"\n=== random layouts (n={count}; priorities and defects placed at random) ===\n")
    print_table(random_agg, names)
    print("\nHIGH-priority catch rate vs rule_based, same layouts (95% interval):")
    for name, (mean, lo, hi) in diffs.items():
        print(f"  {name}: {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    os.makedirs("results", exist_ok=True)
    out = {"seeds": SEEDS, "detection_noise": noise, "energy_model": model.to_dict(),
           "start_battery_pct": mission["start_battery_pct"], "engines": agg,
           "random_layouts": {"n": count, "engines": random_agg,
                              "high_priority_diff_vs_rules_95ci": diffs}}
    with open("results/flight_comparison.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nNo winner asserted -- read the metrics. Data: results/flight_comparison.json\n")


if __name__ == "__main__":
    main()
