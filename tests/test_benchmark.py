import unittest

from benchmarking.scenarios import pipeline_inspection_scenario
from benchmarking.runner import run_scenario
from decision_engine.rule_based import RuleBasedEngine
from decision_engine.ai_adapter import AIModelAdapter


class TestBenchmark(unittest.TestCase):
    def test_deterministic(self):
        # Decisions and metrics must be reproducible for a fixed seed. Decision
        # latency is wall-clock and inherently non-deterministic, so exclude it.
        s = pipeline_inspection_scenario()
        a = run_scenario(RuleBasedEngine(), s, seed=1).summary()
        b = run_scenario(RuleBasedEngine(), s, seed=1).summary()
        a.pop("avg_decision_latency_ms", None)
        b.pop("avg_decision_latency_ms", None)
        self.assertEqual(a, b)

    def test_runs_and_scores(self):
        s = pipeline_inspection_scenario()
        m = run_scenario(RuleBasedEngine(), s, seed=1)
        self.assertGreaterEqual(m.ticks, 1)
        self.assertEqual(m.anomalies_present, sum(1 for p in s["points"] if p["anomaly"]))

    def test_both_engines_run(self):
        s = pipeline_inspection_scenario()
        for eng in (RuleBasedEngine(), AIModelAdapter()):
            m = run_scenario(eng, s, seed=7)
            self.assertEqual(m.engine, eng.name)
            self.assertGreaterEqual(m.ticks, 1)


if __name__ == "__main__":
    unittest.main()
