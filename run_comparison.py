"""AI brain vs hard rules: head-to-head across several scenarios.

Each decision engine runs the SAME routes under the SAME perception noise and the
SAME safety layer; every decision is scored against ground truth and averaged over
seeds. The scenarios are chosen to probe where CONTEXT matters -- battery budgeting,
target priority, and inspection history -- which fixed rules and a simple heuristic
ignore but a real decision model can use.

    python run_comparison.py                        # rule-based vs local heuristic
    AI_PROVIDER=typesafe python run_comparison.py   # + Jev / TypeSafe System One

No winner is asserted; the metrics are reported so the hypothesis is judged on evidence.
"""
from __future__ import annotations

import json
import os
import statistics

from benchmarking.scenarios import (
    pipeline_inspection_scenario, tight_battery_scenario, revisit_memory_scenario)
from benchmarking.runner import run_scenario
from decision_engine.rule_based import RuleBasedEngine
from decision_engine.ai_adapter import AIModelAdapter

SEEDS = [1, 7, 13]

SCENARIOS = [
    ("pipeline (clear cases)", pipeline_inspection_scenario(n_points=24, anomaly_every=3),
     ["correct_investigation_rate", "missed_anomaly_rate", "false_investigations",
      "unnecessary_revisits", "battery_used", "completed"]),
    ("tight_battery (budget + priority)", tight_battery_scenario(),
     ["high_priority_caught_rate", "correct_investigation_rate", "stranded",
      "battery_used", "completed"]),
    ("revisit_memory (uses history)", revisit_memory_scenario(),
     ["redundant_reinvestigations", "correct_investigations", "battery_used", "completed"]),
]

LABELS = {
    "correct_investigation_rate": "Anomalies correctly investigated (rate)",
    "missed_anomaly_rate":        "Anomalies missed (rate)",
    "false_investigations":       "False investigations (count)",
    "unnecessary_revisits":       "Unnecessary revisits (count)",
    "high_priority_caught_rate":  "HIGH-priority anomalies caught (rate)",
    "redundant_reinvestigations": "Re-inspected a known defect (count)",
    "stranded":                   "Stranded: ran out of battery (frac)",
    "battery_used":               "Battery used (%)",
    "completed":                  "Completed the route (frac)",
    "correct_investigations":     "Correct investigations (count)",
}


def build_engines():
    engines = [("rule_based", RuleBasedEngine()), ("ai_heuristic", AIModelAdapter())]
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


def main() -> None:
    engines = build_engines()
    names = [n for n, _ in engines]
    out = {"seeds": SEEDS, "scenarios": {}}

    for title, scenario, keys in SCENARIOS:
        agg = {}
        sample = None
        for name, eng in engines:
            runs = [run_scenario(eng, scenario, seed=s).summary() for s in SEEDS]
            sample = runs[0]
            agg[name] = {k: _avg([r.get(k) for r in runs]) for k in keys}
        out["scenarios"][scenario["name"]] = agg

        lw, cw = 42, 16
        print(f"\n=== {title} ===")
        print(f"points={sample['points']}  anomalies={sample['anomalies_present']}"
              f"  high_priority={sample['high_priority_present']}  seeds={SEEDS}\n")
        print("metric".ljust(lw) + "".join(n.ljust(cw) for n in names))
        print("-" * (lw + cw * len(names)))
        for k in keys:
            print(LABELS.get(k, k).ljust(lw) + "".join(str(agg[n][k]).ljust(cw) for n in names))

    os.makedirs("results", exist_ok=True)
    with open("results/comparison_ai_vs_rules.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nNo winner asserted -- read the metrics. Data: results/comparison_ai_vs_rules.json\n")


if __name__ == "__main__":
    main()
