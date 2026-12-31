"""Entry point (PRD section 6).

Runs the rule-based baseline and the AI model adapter through the SAME repeatable
scenario under the SAME safety layer, prints a metric comparison, and writes
results/comparison.json.

    python run_benchmark.py [seed]

Pure standard library; no simulator required. No winner is asserted — the metrics are
reported so the hypothesis (does AI beat rules?) can be judged from evidence.
"""
from __future__ import annotations

import json
import os
import sys

from benchmarking.scenarios import pipeline_inspection_scenario
from benchmarking.runner import run_scenario
from decision_engine.rule_based import RuleBasedEngine
from decision_engine.ai_adapter import AIModelAdapter

REPORT_KEYS = [
    "correct_investigation_rate", "false_investigations", "missed_anomaly_rate",
    "unnecessary_revisits", "completed", "battery_used", "avg_decision_latency_ms",
    "invalid_decision_rate", "safe_fallback_rate",
]


def main(seed: int = 42) -> None:
    scenario = pipeline_inspection_scenario()
    engines = [RuleBasedEngine(), AIModelAdapter()]

    results = {}
    for engine in engines:
        results[engine.name] = run_scenario(engine, scenario, seed=seed).summary()

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "comparison.json"), "w") as fh:
        json.dump({"scenario": scenario["name"], "seed": seed, "engines": results}, fh, indent=2)

    names = list(results.keys())
    any_name = names[0]
    label_w = 28
    col_w = 18
    print(f"\nScenario: {scenario['name']}   seed={seed}   "
          f"anomalies={results[any_name]['anomalies_present']}/{results[any_name]['points']}\n")
    print("metric".ljust(label_w) + "".join(n.ljust(col_w) for n in names))
    print("-" * (label_w + col_w * len(names)))
    for key in REPORT_KEYS:
        row = key.ljust(label_w) + "".join(str(results[n].get(key)).ljust(col_w) for n in names)
        print(row)
    print("\nNo winner is asserted — compare the metrics above. "
          "Full data: results/comparison.json\n")


if __name__ == "__main__":
    seed_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    main(seed_arg)
