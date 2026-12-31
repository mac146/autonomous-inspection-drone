"""Deterministic safety & policy layer (PRD section 3.4).

Validates EVERY proposed decision, independently of the decision model. The model can
never bypass these checks. On any violation or malformed response it substitutes a
safe fallback. This layer stays deterministic and model-agnostic by design.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from decision_engine.types import Action, Decision, ACTION_NAMES
from environment_state.state import EnvironmentState

CRITICAL_BATTERY = 15.0
INVESTIGATE_MIN_BATTERY = 25.0


@dataclass
class SafetyResult:
    approved: Decision          # the action that will actually be executed
    overridden: bool            # True if it differs from what the engine proposed
    violations: list = field(default_factory=list)
    is_fallback: bool = False   # True if a safe fallback replaced the proposal


def _fallback(reason: str, target_id=None) -> Decision:
    return Decision(Action.RETURN_TO_BASE.value, f"SAFETY FALLBACK: {reason}", 1.0, target_id)


class SafetyPolicy:
    def __init__(self, bounds=None,
                 critical_battery: float = CRITICAL_BATTERY,
                 investigate_min_battery: float = INVESTIGATE_MIN_BATTERY):
        # bounds: optional ((xmin,xmax),(ymin,ymax),(zmin,zmax))
        self.bounds = bounds
        self.critical_battery = critical_battery
        self.investigate_min_battery = investigate_min_battery

    def validate(self, state: EnvironmentState, proposed) -> SafetyResult:
        # 1. malformed or unknown action -> fallback
        if (proposed is None or not isinstance(proposed, Decision)
                or proposed.decision not in ACTION_NAMES):
            tid = getattr(proposed, "target_id", None)
            return SafetyResult(_fallback("malformed or unknown decision", tid),
                                overridden=True, violations=["invalid_action"], is_fallback=True)

        # 2. critical battery: only RETURN_TO_BASE is allowed
        if state.battery <= self.critical_battery and proposed.decision != Action.RETURN_TO_BASE.value:
            return SafetyResult(_fallback("battery critical", proposed.target_id),
                                overridden=True, violations=["battery_critical"], is_fallback=True)

        # 3. too little battery to start a costly investigation
        if (proposed.decision == Action.INVESTIGATE_ANOMALY.value
                and state.battery < self.investigate_min_battery):
            return SafetyResult(
                Decision(Action.RETURN_TO_BASE.value,
                         "SAFETY: insufficient battery to investigate.", 1.0, proposed.target_id),
                overridden=True, violations=["investigate_below_min_battery"], is_fallback=True)

        # 4. mission boundary check
        if self.bounds is not None:
            violations = []
            for value, (lo, hi), axis in zip(state.drone_position, self.bounds, "xyz"):
                if not (lo <= value <= hi):
                    violations.append(f"out_of_bounds_{axis}")
            if violations:
                return SafetyResult(_fallback("outside mission boundary", proposed.target_id),
                                    overridden=True, violations=violations, is_fallback=True)

        # approved as proposed
        return SafetyResult(proposed, overridden=False, violations=[], is_fallback=False)
