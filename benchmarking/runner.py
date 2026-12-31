"""Scenario runner (PRD sections 5, 6).

Drives one decision engine through a scenario under the deterministic safety layer and
collects metrics. Reproducible given a seed: perception noise, scenario and safety are
all deterministic, so re-running yields identical metrics.
"""
from __future__ import annotations

import random
import time

from environment_state.state import EnvironmentState
from perception.mock_perception import observe
from decision_engine.types import Action
from safety_policy.safety import SafetyPolicy
from benchmarking.metrics import RunMetrics


def run_scenario(engine, scenario: dict, seed: int = 42,
                 false_pos: float = 0.10, false_neg: float = 0.15) -> RunMetrics:
    rng = random.Random(seed)
    safety = SafetyPolicy(bounds=scenario.get("bounds"))
    battery = scenario["start_battery"]
    cost = scenario["battery_cost"]
    points = scenario["points"]

    m = RunMetrics(engine=engine.name, scenario=scenario["name"])
    m.points = len(points)
    m.anomalies_present = sum(1 for p in points if p["anomaly"])
    m.high_priority_present = sum(
        1 for p in points if p["anomaly"] and p.get("priority") == "high")

    history: list = []              # confirmed inspection findings so far
    investigated_ids: set = set()

    for i, p in enumerate(points):
        obs = observe(p, rng, false_pos, false_neg)
        state = EnvironmentState(
            drone_position=tuple(p["position"]),
            altitude=p["position"][2],
            velocity=2.0,
            battery=battery,
            distance_to_target=obs.distance,
            mission_progress=round(i / len(points), 3),
            anomaly_detected=obs.anomaly_detected,
            detection_confidence=obs.confidence,
            previous_inspection_results=list(history),
            flight_status="INSPECTING",
            current_target_id=p["id"],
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

        # score against ground truth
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

        battery -= cost.get(action, 2.0)
        m.ticks += 1

        if action == Action.RETURN_TO_BASE.value:
            m.returned_early = (i < len(points) - 1)
            break
        if battery <= 0:
            battery = 0.0
            m.returned_early = True
            m.stranded = True
            break
    else:
        m.completed = True

    m.battery_used = round(scenario["start_battery"] - battery, 2)
    return m
