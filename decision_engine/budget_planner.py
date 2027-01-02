"""Energy-budgeting decision engine: deterministic, local, no model or API.

Before spending energy on a target it sets aside what the rest of the mission needs:
finishing the route, getting home, and a thorough look at every high-priority target
still ahead. It relies on `EnvironmentState.mission_context`; without one it behaves
like a plain confidence threshold.

mission_context keys (watt-hours unless noted):
    remaining_wh, pack_wh, investigate_wh, route_wh (rest of route plus return),
    high_priority_ahead (count, from the pre-flight plan, not from ground truth)
    to_last_high_wh (optional: energy to reach the last high-priority target)
    look_floor_wh (optional: the safety layer forbids a close look below this)
"""
from __future__ import annotations

from decision_engine.interface import DecisionEngine
from decision_engine.types import Action, Decision


class BudgetPlannerEngine(DecisionEngine):
    name = "budget_planner"

    def __init__(self, min_confidence: float = 0.60, high_min_confidence: float = 0.50,
                 reserve_frac: float = 0.15):
        self.min_confidence = min_confidence
        self.high_min_confidence = high_min_confidence
        self.reserve_frac = reserve_frac

    def decide(self, state, obs) -> Decision:
        def act(action, why, conf=1.0):
            return Decision(action.value, why, round(conf, 2), obs.target_id)

        ctx = state.mission_context
        high = obs.priority == "high"
        spare = float("inf")
        if ctx:
            spare = (ctx["remaining_wh"] - ctx["route_wh"]
                     - self.reserve_frac * ctx["pack_wh"])
        elif state.battery <= 20.0:
            return act(Action.RETURN_TO_BASE, "Battery low.")

        done = {r.get("target_id") for r in state.previous_inspection_results}
        needed = self.high_min_confidence if high else self.min_confidence
        if (obs.anomaly_detected and obs.confidence >= needed
                and (not ctx or obs.target_id not in done)):
            if ctx:
                cost = ctx["investigate_wh"]
                ahead = 0 if high else ctx["high_priority_ahead"]
                held = ahead * cost
                # The last serious target must still be reached with enough left to be
                # allowed a close look, not just enough to get home.
                blocked = ahead and (ctx["remaining_wh"] - ahead * cost
                                     - ctx.get("to_last_high_wh", 0.0)
                                     < ctx.get("look_floor_wh", 0.0))
                # Proposing a look that the safety layer forbids would end the mission.
                blocked = blocked or ctx["remaining_wh"] <= ctx.get("look_floor_wh", 0.0)
                if spare - held < cost or blocked:
                    return act(Action.SKIP_LOW_PRIORITY_TARGET,
                               "Saving energy for higher-priority targets."
                               if held else "Not enough energy for a close look.",
                               obs.confidence)
            return act(Action.INVESTIGATE_ANOMALY,
                       "Likely defect and the energy budget allows it.", obs.confidence)
        if ctx and spare < 0:
            return act(Action.SKIP_LOW_PRIORITY_TARGET, "Energy is tight; moving on.")
        return act(Action.CONTINUE_INSPECTION, "Nothing worth a close look.",
                   1.0 - obs.confidence)
