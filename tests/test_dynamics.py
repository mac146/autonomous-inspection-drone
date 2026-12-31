"""Tests for the real quadrotor flight dynamics (dynamics/quadrotor.py).

Skipped automatically where RotorPy/numpy are not installed, so the stdlib-only
core tests still run everywhere.
"""
import unittest

try:
    import numpy as np
    from dynamics.quadrotor import QuadrotorPlant
    _HAVE_DYN = True
except Exception:  # rotorpy/numpy not installed
    _HAVE_DYN = False


@unittest.skipUnless(_HAVE_DYN, "rotorpy/numpy not installed")
class TestQuadrotorPlant(unittest.TestCase):
    def _hover(self, plant, seconds):
        for _ in range(int(seconds / plant.dt)):
            plant.step_towards(plant.position)

    def test_hover_is_stable(self):
        p = QuadrotorPlant()
        p.teleport((0.0, 0.0, 3.0))
        self._hover(p, 2.0)
        drift = float(np.linalg.norm(np.array(p.position) - [0.0, 0.0, 3.0]))
        self.assertLess(drift, 0.3, "drone drifted while hovering")

    def test_reaches_waypoint_with_real_motion(self):
        p = QuadrotorPlant()
        p.teleport((0.0, 0.0, 2.0))
        peak = 0.0
        for _ in range(1500):
            if p.reached((6.0, 0.0, 5.0)):
                break
            p.step_towards((6.0, 0.0, 5.0))
            peak = max(peak, p.speed)
        self.assertTrue(p.reached((6.0, 0.0, 5.0)), "did not reach the waypoint")
        self.assertGreater(peak, 1.0, "no real acceleration (looks kinematic)")

    def test_energy_drains_and_scales_with_distance(self):
        p = QuadrotorPlant()
        start = p.battery_pct
        self._hover(p, 1.0)
        self.assertLess(p.battery_pct, start, "battery did not drain while hovering")
        self.assertGreaterEqual(p.battery_pct, 0.0)

        def energy_to_fly(dx):
            q = QuadrotorPlant()
            q.teleport((0.0, 0.0, 2.0))
            for _ in range(1500):
                if q.reached((dx, 0.0, 2.0)):
                    break
                q.step_towards((dx, 0.0, 2.0))
            return 100.0 - q.battery_pct

        self.assertGreater(energy_to_fly(10.0), energy_to_fly(3.0),
                           "flying farther should cost more energy")

    def test_battery_never_negative(self):
        p = QuadrotorPlant(flight_minutes=0.05)  # tiny battery
        for _ in range(500):
            p.step_towards((20.0, 0.0, 10.0))
        self.assertGreaterEqual(p.battery_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
