"""Decision action set and the decision record (PRD section 3.3).

The decision layer only chooses high-level inspection actions — it never issues raw
flight commands. `Decision` is the structured output every engine returns.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional


class Action(str, Enum):
    CONTINUE_INSPECTION = "CONTINUE_INSPECTION"
    INVESTIGATE_ANOMALY = "INVESTIGATE_ANOMALY"
    REVISIT_LOCATION = "REVISIT_LOCATION"
    SKIP_LOW_PRIORITY_TARGET = "SKIP_LOW_PRIORITY_TARGET"
    PAUSE_INSPECTION = "PAUSE_INSPECTION"
    RETURN_TO_BASE = "RETURN_TO_BASE"


ACTION_NAMES = {a.value for a in Action}


@dataclass
class Decision:
    decision: str
    reason: str = ""
    confidence: float = 0.0
    target_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Decision":
        return cls(
            decision=d["decision"],
            reason=d.get("reason", ""),
            confidence=float(d.get("confidence", 0.0)),
            target_id=d.get("target_id"),
        )
