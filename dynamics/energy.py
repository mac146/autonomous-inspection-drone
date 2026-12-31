"""Calibrated flight-energy model, derived from the real QuadrotorPlant.

Flying the full rigid-body plant for every inspection leg is accurate but slow
(~1.6 ms per 20 ms tick). Benchmarking several decision engines across several
seeds and dozens of waypoints would mean tens of thousands of ticks per run. So
we CALIBRATE a cheap energy model from the real plant ONCE -- a fixed per-leg
manoeuvre cost (take-off, accelerate, decelerate, settle) plus a linear cruise
cost per metre, plus a hover cost per second -- and then charge those REAL
watt-hours in the benchmark.

The model is validated against the full plant in tests/test_energy.py (energy for
a held-out leg length is predicted within tolerance), so the speed-up does not
cost realism. Everything is in SI + watt-hours.

    model = FlightEnergyModel.calibrate()      # flies the real plant a few times
    wh = model.leg_wh(80.0)                     # real energy to cruise 80 m
    wh += model.hover_wh(25.0)                  # + a 25 s close-up inspection
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class FlightEnergyModel:
    cruise_wh_per_m: float      # marginal energy per metre of cruise
    hover_wh_per_s: float       # energy per second of station-keeping / orbit
    maneuver_wh: float          # fixed per-leg cost (accel + decel + settle)
    battery_wh: float           # usable pack energy at 100 %
    cruise_speed_mps: float     # effective point-to-point speed (for timing)

    def leg_wh(self, distance_m: float) -> float:
        """Real energy to fly a straight leg of `distance_m` metres."""
        if distance_m <= 0.0:
            return 0.0
        return self.maneuver_wh + self.cruise_wh_per_m * distance_m

    def leg_seconds(self, distance_m: float) -> float:
        if distance_m <= 0.0 or self.cruise_speed_mps <= 0.0:
            return 0.0
        return distance_m / self.cruise_speed_mps

    def hover_wh(self, seconds: float) -> float:
        return self.hover_wh_per_s * max(0.0, seconds)

    def to_dict(self) -> dict:
        return {k: round(v, 6) for k, v in asdict(self).items()}

    @classmethod
    def calibrate(cls, plant_factory=None, short_m: float = 30.0,
                  long_m: float = 120.0, hover_s: float = 10.0,
                  alt: float = 20.0) -> "FlightEnergyModel":
        """Fit the model by flying the real plant two legs + a hover.

        Two leg lengths separate the fixed manoeuvre overhead (accel/decel/settle,
        which does not scale with distance) from the per-metre cruise cost.
        """
        if plant_factory is None:
            from dynamics.quadrotor import QuadrotorPlant
            plant_factory = QuadrotorPlant

        def fly(dist: float):
            p = plant_factory()
            p.teleport((0.0, 0.0, alt))
            _, ticks = p.fly_to((dist, 0.0, alt))
            return p.energy_used_wh, ticks * p.dt, p.battery_wh

        e_short, _, battery_wh = fly(short_m)
        e_long, t_long, _ = fly(long_m)

        cruise_wh_per_m = max(0.0, (e_long - e_short) / (long_m - short_m))
        maneuver_wh = max(0.0, e_short - cruise_wh_per_m * short_m)
        cruise_speed_mps = long_m / t_long if t_long > 0 else 1.0

        p = plant_factory()
        p.teleport((0.0, 0.0, alt))
        e0 = p.energy_used_wh
        for _ in range(max(1, int(hover_s / p.dt))):
            p.step_towards((0.0, 0.0, alt))
        hover_wh_per_s = (p.energy_used_wh - e0) / hover_s

        return cls(
            cruise_wh_per_m=cruise_wh_per_m,
            hover_wh_per_s=hover_wh_per_s,
            maneuver_wh=maneuver_wh,
            battery_wh=battery_wh,
            cruise_speed_mps=cruise_speed_mps,
        )
