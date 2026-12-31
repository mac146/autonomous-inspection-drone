import unittest

from environment_state.state import EnvironmentState


def good_state(**kw) -> EnvironmentState:
    base = dict(
        drone_position=(0.0, 0.0, 3.0), altitude=3.0, velocity=1.0, battery=80.0,
        distance_to_target=3.0, mission_progress=0.5, anomaly_detected=False,
        detection_confidence=0.2, previous_inspection_results=[],
        flight_status="INSPECTING", current_target_id="t1",
    )
    base.update(kw)
    return EnvironmentState(**base)


class TestState(unittest.TestCase):
    def test_valid(self):
        self.assertTrue(good_state().is_valid())

    def test_bad_battery(self):
        self.assertIn("battery out of range", good_state(battery=150).validate())

    def test_bad_confidence(self):
        self.assertIn("confidence out of range", good_state(detection_confidence=1.5).validate())

    def test_bad_status(self):
        self.assertTrue(any("flight_status" in e for e in good_state(flight_status="FOO").validate()))

    def test_roundtrip(self):
        s = good_state()
        self.assertEqual(EnvironmentState.from_dict(s.to_dict()).to_dict(), s.to_dict())


if __name__ == "__main__":
    unittest.main()
