import json
import time
import unittest

from decision_engine.rule_based import RuleBasedEngine
from decision_engine.ai_adapter import AIModelAdapter, ModelError
from decision_engine.types import Action, ACTION_NAMES
from perception.observation import Observation
from tests.test_state import good_state


def obs(detected=True, conf=0.9):
    return Observation(
        object="pipeline", anomaly_detected=detected,
        anomaly_type="surface_corrosion" if detected else None,
        confidence=conf, distance=3.0, position=(0.0, 0.0, 3.0), target_id="t1",
    )


class TestRuleBased(unittest.TestCase):
    def test_high_conf_investigates(self):
        d = RuleBasedEngine().decide(good_state(battery=80), obs(True, 0.9))
        self.assertEqual(d.decision, Action.INVESTIGATE_ANOMALY.value)

    def test_low_battery_returns(self):
        d = RuleBasedEngine().decide(good_state(battery=10), obs(True, 0.9))
        self.assertEqual(d.decision, Action.RETURN_TO_BASE.value)


class TestAIAdapter(unittest.TestCase):
    def test_default_model_runs(self):
        d = AIModelAdapter().decide(good_state(battery=80), obs(True, 0.8))
        self.assertIn(d.decision, ACTION_NAMES)

    def test_invalid_json(self):
        eng = AIModelAdapter(model_fn=lambda p: "{not json")
        with self.assertRaises(ModelError):
            eng.decide(good_state(), obs())

    def test_unknown_decision(self):
        eng = AIModelAdapter(model_fn=lambda p: json.dumps({"decision": "NOPE"}))
        with self.assertRaises(ModelError):
            eng.decide(good_state(), obs())

    def test_timeout(self):
        eng = AIModelAdapter(model_fn=lambda p: time.sleep(2) or "{}", timeout_s=0.2)
        with self.assertRaises(ModelError):
            eng.decide(good_state(), obs())


if __name__ == "__main__":
    unittest.main()
