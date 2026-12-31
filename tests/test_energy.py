"""The calibrated energy model must match the real plant it was fitted from.

These tests need RotorPy (they fly the real plant); they skip if it is absent.
"""
import pytest

pytest.importorskip("rotorpy")

from dynamics.quadrotor import QuadrotorPlant
from dynamics.energy import FlightEnergyModel

MODEL = FlightEnergyModel.calibrate()


def _fly_plant_wh(distance_m, alt=20.0):
    p = QuadrotorPlant()
    p.teleport((0.0, 0.0, alt))
    p.fly_to((distance_m, 0.0, alt))
    return p.energy_used_wh


def test_predicts_held_out_leg_within_tolerance():
    # 60 m was not one of the calibration legs (30 m, 120 m).
    predicted = MODEL.leg_wh(60.0)
    actual = _fly_plant_wh(60.0)
    assert actual > 0
    assert abs(predicted - actual) / actual < 0.25, (predicted, actual)


def test_hover_cost_matches_hover_power():
    # hover_power_w defaults to 60 W -> 60/3600 Wh per second.
    assert abs(MODEL.hover_wh_per_s - 60.0 / 3600.0) < 0.1 * (60.0 / 3600.0)


def test_leg_energy_scales_with_distance():
    assert MODEL.leg_wh(200.0) > MODEL.leg_wh(20.0) > 0.0


def test_zero_distance_costs_nothing():
    assert MODEL.leg_wh(0.0) == 0.0
    assert MODEL.leg_wh(-5.0) == 0.0


def test_battery_and_speed_are_physical():
    assert MODEL.battery_wh > 0.0
    assert MODEL.cruise_speed_mps > 1.0           # it actually cruises
    assert MODEL.cruise_wh_per_m > 0.0
