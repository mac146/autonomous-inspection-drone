import unittest

from decision_engine.types import Action, Decision
from safety_policy.safety import SafetyPolicy
from tests.test_state import good_state


class TestSafety(unittest.TestCase):
    def setUp(self):
        self.sp = SafetyPolicy()

    def test_valid_passthrough(self):
        r = self.sp.validate(good_state(battery=80), Decision(Action.CONTINUE_INSPECTION.value))
        self.assertFalse(r.overridden)
        self.assertEqual(r.approved.decision, Action.CONTINUE_INSPECTION.value)

    def test_malformed_fallback(self):
        r = self.sp.validate(good_state(), None)
        self.assertTrue(r.is_fallback)
        self.assertEqual(r.approved.decision, Action.RETURN_TO_BASE.value)

    def test_unknown_action(self):
        r = self.sp.validate(good_state(), Decision("FLY_TO_MOON"))
        self.assertTrue(r.is_fallback)

    def test_critical_battery_forces_return(self):
        r = self.sp.validate(good_state(battery=10), Decision(Action.CONTINUE_INSPECTION.value))
        self.assertEqual(r.approved.decision, Action.RETURN_TO_BASE.value)

    def test_investigate_below_min_battery(self):
        r = self.sp.validate(good_state(battery=20), Decision(Action.INVESTIGATE_ANOMALY.value))
        self.assertTrue(r.overridden)
        self.assertEqual(r.approved.decision, Action.RETURN_TO_BASE.value)

    def test_out_of_bounds(self):
        sp = SafetyPolicy(bounds=((0, 10), (0, 10), (0, 10)))
        r = sp.validate(good_state(drone_position=(99, 5, 5)), Decision(Action.CONTINUE_INSPECTION.value))
        self.assertTrue(r.is_fallback)


if __name__ == "__main__":
    unittest.main()
