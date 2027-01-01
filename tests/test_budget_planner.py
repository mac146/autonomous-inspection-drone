from benchmarking.flight_runner import run_flight_scenario
from decision_engine.budget_planner import BudgetPlannerEngine
from missions.wind_farm import random_wind_farm_mission
from tests.test_flight_runner import MODEL
from environment_state.state import EnvironmentState
from perception.observation import Observation


def _decide(priority="normal", conf=0.8, remaining=18.0, ahead=0, detected=True):
    state = EnvironmentState((0, 0, 5), 5, 0, 100 * remaining / 18, 5, 0.2, detected, conf,
                             [], "INSPECTING", mission_context={
                                 "remaining_wh": remaining, "pack_wh": 18.0,
                                 "investigate_wh": 2.5, "route_wh": 3.0,
                                 "high_priority_ahead": ahead})
    obs = Observation("t", detected, "x", conf, 5, (0, 0, 5), "t1", priority)
    return BudgetPlannerEngine().decide(state, obs).decision


def test_saves_energy_for_high_priority_targets_ahead():
    assert _decide(remaining=12, ahead=0) == "INVESTIGATE_ANOMALY"
    assert _decide(remaining=12, ahead=3) == "SKIP_LOW_PRIORITY_TARGET"
    assert _decide("high", remaining=12, ahead=3) == "INVESTIGATE_ANOMALY"


def test_never_strands_on_random_missions():
    for seed in range(40):
        m = run_flight_scenario(BudgetPlannerEngine(), random_wind_farm_mission(seed),
                                MODEL, seed=seed)
        assert not m.stranded


def test_random_missions_are_reproducible():
    assert random_wind_farm_mission(4) == random_wind_farm_mission(4)
    assert random_wind_farm_mission(4) != random_wind_farm_mission(5)


def test_saves_enough_to_be_allowed_a_look_at_the_last_serious_target():
    """Found on PX4: it got home fine, but the safety layer refused the last close look."""
    from decision_engine.budget_planner import BudgetPlannerEngine
    from environment_state.state import EnvironmentState
    from perception.observation import Observation
    obs = Observation("wind_turbine", True, "corrosion", 0.9, 5.0, (0, 0, 0), "T3", "low")
    context = dict(pack_wh=18.0, investigate_wh=2.5, route_wh=4.0, high_priority_ahead=2,
                   to_last_high_wh=3.5, look_floor_wh=4.5)

    def choose(remaining):
        state = EnvironmentState((0, 0, 0), 5.0, 0.0, remaining / 18 * 100, 5.0, 0.2, True, 0.9,
                                 [], "INSPECTING", "T3",
                                 mission_context=dict(context, remaining_wh=remaining))
        return BudgetPlannerEngine().decide(state, obs).decision
    assert choose(12.9) == "SKIP_LOW_PRIORITY_TARGET"
    assert choose(14.5) == "INVESTIGATE_ANOMALY"
