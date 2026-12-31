"""Deterministic rule-based baseline decision engine (PRD section 3.3, approach A).

Fixed thresholds on confidence and battery. This is the baseline the AI model must
beat; it is intentionally simple and fully deterministic.
"""
from __future__ import annotations

from decision_engine.interface import DecisionEngine
from decision_engine.types import Action, Decision
from environment_state.state import EnvironmentState
from perception.observation import Observation


class RuleBasedEngine(DecisionEngine):
    name = "rule_based"

    def __init__(self, high: float = 0.75, mid: float = 0.45, battery_return: float = 20.0):
        self.high = high
        self.mid = mid
        self.battery_return = battery_return

    def decide(self, state: EnvironmentState, obs: Observation) -> Decision:
        if state.battery <= self.battery_return:
            return Decision(Action.RETURN_TO_BASE.value,
                            "Battery at/below return threshold.", 1.0, obs.target_id)
        if obs.anomaly_detected and obs.confidence >= self.high:
            return Decision(Action.INVESTIGATE_ANOMALY.value,
                            "High-confidence anomaly.", obs.confidence, obs.target_id)
        if obs.anomaly_detected and obs.confidence >= self.mid:
            return Decision(Action.REVISIT_LOCATION.value,
                            "Uncertain anomaly; revisit for another look.",
                            obs.confidence, obs.target_id)
        if obs.anomaly_detected:
            return Decision(Action.SKIP_LOW_PRIORITY_TARGET.value,
                            "Low-confidence detection; skip.", obs.confidence, obs.target_id)
        return Decision(Action.CONTINUE_INSPECTION.value,
                        "No anomaly; continue.", round(1.0 - obs.confidence, 2), obs.target_id)
