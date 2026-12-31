"""Flight-realistic scenario runner: battery is spent by REAL flight energy.

Unlike benchmarking.runner (which charges a fixed made-up battery_cost per action),
this drives the drone through a mission in METRES and charges watt-hours from the
calibrated flight-energy model (dynamics/energy.py, itself calibrated from the real
RotorPy plant). Getting to a turbine costs the real energy of that leg; a close-up
INVESTIGATE costs a real orbit; RETURN_TO_BASE flies the real distance home. The
binding constraint becomes flight time / pack energy, as the inspection literature
says it is -- so the AI-vs-rules comparison is now decided on real physics.

Same decision + safety interfaces and the same ground-truth scoring as runner.py.
"""
from __future__ import annotations

import math
import random
import time

from environment_state.state import EnvironmentState
from perception.mock_perception import observe
from decision_engine.types import Action
from safety_policy.safety import SafetyPolicy
from benchmarking.metrics import RunMetrics


def _dist(a, b) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def run_flight_scenario(engine, mission: dict, energy_model, seed: int = 42,
                        false_pos: float = 0.10, false_neg: float = 0.15) -> RunMetrics:
    """Run one engine through a mission, charging real flight energy per leg/action.

    `energy_model` is a FlightEnergyModel (dynamics.energy). Battery is tracked in
    watt-hours; the engine still sees battery as a 0..100 % of the full pack.
    """
    rng = random.Random(seed)
    safety = SafetyPolicy(bounds=mission.get("bounds"))
    points = mission["points"]
    base = tuple(mission["base"])
    inspect_s = mission.get("inspect_seconds", 25.0)
    glance_s = mission.get("glance_seconds", 5.0)
    revisit_m = mission.get("revisit_extra_m", 20.0)

    battery_wh = energy_model.battery_wh
    remaining_wh = battery_wh * mission["start_battery_pct"] / 100.0

    def battery_pct() -> float:
        return max(0.0, 100.0 * remaining_wh / battery_wh)

    m = RunMetrics(engine=engine.name, scenario=mission["name"])
    m.points = len(points)
    m.anomalies_present = sum(1 for p in points if p["anomaly"])
    m.high_priority_present = sum(
        1 for p in points if p["anomaly"] and p.get("priority") == "high")

    def rest_of_route_wh(i: int) -> float:
        """Energy to glance at every target from i on, then fly home."""
        stops = [tuple(p["position"]) for p in points[i:]] + [base]
        return (sum(energy_model.leg_wh(_dist(a, b)) for a, b in zip(stops, stops[1:]))
                + energy_model.hover_wh(glance_s) * (len(points) - i))

    history: list = []
    investigated_ids: set = set()
    pos = base

    for i, p in enumerate(points):
        # --- fly the leg to this turbine (real energy) ---
        target = tuple(p["position"])
        leg = _dist(pos, target)
        remaining_wh -= energy_model.leg_wh(leg)
        m.distance_m += leg
        m.flight_time_s += energy_model.leg_seconds(leg)
        pos = target
        if remaining_wh <= 0.0:
            remaining_wh = 0.0
            m.returned_early = True
            m.stranded = True
            m.ticks += 1
            break

        obs = observe(p, rng, false_pos, false_neg)
        state = EnvironmentState(
            drone_position=tuple(target),
            altitude=target[2],
            velocity=energy_model.cruise_speed_mps,
            battery=battery_pct(),
            distance_to_target=obs.distance,
            mission_progress=round(i / len(points), 3),
            anomaly_detected=obs.anomaly_detected,
            detection_confidence=obs.confidence,
            previous_inspection_results=list(history),
            flight_status="INSPECTING",
            current_target_id=p["id"],
            # What a real drone knows in flight: its energy and the pre-flight plan.
            mission_context={
                "remaining_wh": round(remaining_wh, 3),
                "pack_wh": battery_wh,
                "investigate_wh": round(energy_model.hover_wh(inspect_s), 3),
                "route_wh": round(rest_of_route_wh(i), 3),
                "high_priority_ahead": sum(
                    1 for q in points[i + 1:] if q.get("priority") == "high"),
            },
        )

        t0 = time.perf_counter()
        try:
            proposed = engine.decide(state, obs)
            raw_invalid = False
        except Exception:
            proposed = None
            raw_invalid = True
        m.decision_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        result = safety.validate(state, proposed)
        if raw_invalid:
            m.invalid_decisions += 1
        if result.is_fallback:
            m.safe_fallbacks += 1
        action = result.approved.decision

        # --- charge the real energy of carrying out the action ---
        if action == Action.INVESTIGATE_ANOMALY.value:
            remaining_wh -= energy_model.hover_wh(inspect_s)
            m.flight_time_s += inspect_s
        elif action == Action.CONTINUE_INSPECTION.value:
            remaining_wh -= energy_model.hover_wh(glance_s)
            m.flight_time_s += glance_s
        elif action == Action.REVISIT_LOCATION.value:
            remaining_wh -= energy_model.leg_wh(revisit_m) + energy_model.hover_wh(glance_s)
            m.distance_m += revisit_m
            m.flight_time_s += energy_model.leg_seconds(revisit_m) + glance_s
        elif action == Action.SKIP_LOW_PRIORITY_TARGET.value:
            remaining_wh -= energy_model.hover_wh(1.0)
            m.flight_time_s += 1.0
        elif action == Action.PAUSE_INSPECTION.value:
            remaining_wh -= energy_model.hover_wh(3.0)
            m.flight_time_s += 3.0

        # --- score against ground truth (identical rules to runner.py) ---
        if action == Action.INVESTIGATE_ANOMALY.value:
            if obs.target_id in investigated_ids:
                m.redundant_reinvestigations += 1
            if p["anomaly"]:
                m.correct_investigations += 1
                if p.get("priority") == "high":
                    m.high_priority_caught += 1
            else:
                m.false_investigations += 1
            if obs.anomaly_detected:
                history.append({
                    "target_id": obs.target_id, "anomaly_type": obs.anomaly_type,
                    "confidence": obs.confidence, "position": list(obs.position)})
                investigated_ids.add(obs.target_id)
        elif action == Action.REVISIT_LOCATION.value and not p["anomaly"]:
            m.unnecessary_revisits += 1
        if p["anomaly"] and action in (Action.CONTINUE_INSPECTION.value,
                                       Action.SKIP_LOW_PRIORITY_TARGET.value):
            m.missed_anomalies += 1

        m.ticks += 1

        if action == Action.RETURN_TO_BASE.value:
            leg_home = _dist(pos, base)
            remaining_wh -= energy_model.leg_wh(leg_home)
            m.distance_m += leg_home
            m.flight_time_s += energy_model.leg_seconds(leg_home)
            pos = base
            m.returned_early = (i < len(points) - 1)
            if remaining_wh <= 0.0:
                remaining_wh = 0.0
                m.stranded = True        # chose to return but ran dry en route home
            break

        if remaining_wh <= 0.0:
            remaining_wh = 0.0
            m.returned_early = True
            m.stranded = True
            break
    else:
        # route finished -> fly home (and strand if we can't make it)
        leg_home = _dist(pos, base)
        remaining_wh -= energy_model.leg_wh(leg_home)
        m.distance_m += leg_home
        m.flight_time_s += energy_model.leg_seconds(leg_home)
        if remaining_wh <= 0.0:
            remaining_wh = 0.0
            m.stranded = True            # finished inspecting but ran dry going home
        else:
            m.completed = True

    used_wh = battery_wh * mission["start_battery_pct"] / 100.0 - remaining_wh
    m.energy_wh = round(max(0.0, used_wh), 4)
    m.battery_used = round(mission["start_battery_pct"] - battery_pct(), 2)
    m.distance_m = round(m.distance_m, 1)
    m.flight_time_s = round(m.flight_time_s, 1)
    return m


def _demo() -> None:
    from dynamics.energy import FlightEnergyModel
    from missions.wind_farm import wind_farm_mission
    from decision_engine.rule_based import RuleBasedEngine
    from decision_engine.ai_adapter import AIModelAdapter

    print("calibrating energy model from the real plant ...")
    model = FlightEnergyModel.calibrate()
    print("  ", model.to_dict())
    mission = wind_farm_mission()
    print(f"mission: {mission['name']}  turbines={len(mission['points'])}  "
          f"start_battery={mission['start_battery_pct']}%\n")

    engines = [("rule_based", RuleBasedEngine()), ("ai_heuristic", AIModelAdapter())]
    keys = ["high_priority_caught_rate", "correct_investigations", "false_investigations",
            "stranded", "completed", "energy_wh", "distance_m", "wh_per_useful_inspection"]
    rows = {}
    for name, eng in engines:
        s = run_flight_scenario(eng, mission, model, seed=7).summary()
        rows[name] = s
    lw = 30
    print("metric".ljust(lw) + "".join(n.ljust(16) for n, _ in engines))
    for k in keys:
        print(k.ljust(lw) + "".join(str(rows[n][k]).ljust(16) for n, _ in engines))


if __name__ == "__main__":
    _demo()
