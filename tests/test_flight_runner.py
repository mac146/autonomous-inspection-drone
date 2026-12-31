"""The flight runner charges REAL watt-hours and respects the energy budget.

These use a fixed FlightEnergyModel (the calibration constants the real plant
produces), so they run fast and need no RotorPy.
"""
from dynamics.energy import FlightEnergyModel
from missions.wind_farm import wind_farm_mission
from benchmarking.flight_runner import run_flight_scenario
from decision_engine.rule_based import RuleBasedEngine

# Calibration constants the real plant yields (see tests/test_energy.py).
MODEL = FlightEnergyModel(
    cruise_wh_per_m=0.0025, hover_wh_per_s=0.01657, maneuver_wh=0.027,
    battery_wh=18.0, cruise_speed_mps=7.6,
)


def test_mission_runs_and_charges_real_energy():
    mission = wind_farm_mission()
    m = run_flight_scenario(RuleBasedEngine(), mission, MODEL, seed=7)
    assert m.ticks > 0
    assert m.energy_wh > 0.0
    assert m.distance_m > 0.0
    assert m.flight_time_s > 0.0


def test_energy_within_budget_when_completed():
    mission = wind_farm_mission()
    m = run_flight_scenario(RuleBasedEngine(), mission, MODEL, seed=7)
    budget_wh = MODEL.battery_wh * mission["start_battery_pct"] / 100.0
    if m.completed:
        assert m.energy_wh <= budget_wh + 1e-6


def test_tiny_budget_strands_or_returns_early():
    # A near-empty pack cannot finish 12 turbines -> must cut the sortie short.
    mission = wind_farm_mission(start_battery_pct=8.0)
    m = run_flight_scenario(RuleBasedEngine(), mission, MODEL, seed=7)
    assert m.returned_early or m.stranded
    assert not m.completed


def test_summary_has_literature_metrics():
    mission = wind_farm_mission()
    s = run_flight_scenario(RuleBasedEngine(), mission, MODEL, seed=7).summary()
    assert "wh_per_useful_inspection" in s
    assert "energy_wh" in s and "distance_m" in s and "flight_time_s" in s


def test_high_priority_accounting_is_bounded():
    mission = wind_farm_mission()
    m = run_flight_scenario(RuleBasedEngine(), mission, MODEL, seed=7)
    assert 0 <= m.high_priority_caught <= m.high_priority_present
    assert m.high_priority_present == 3        # three high-value turbines in the layout
