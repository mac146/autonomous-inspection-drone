"""Structured perception observation (PRD section 3.1).

The perception layer produces these; everything downstream reads observations, not
raw images. The real CV detector (later milestone) and the mock detector both emit
this schema.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Sequence


@dataclass
class Observation:
    object: str
    anomaly_detected: bool
    anomaly_type: Optional[str]
    confidence: float                # 0..1
    distance: float                  # metres to the inspected object
    position: Sequence[float]        # (x, y, z)
    target_id: Optional[str] = None
    priority: str = "normal"         # "high" | "normal" | "low" (target importance)

    def validate(self) -> list:
        errors = []
        if not (0.0 <= self.confidence <= 1.0):
            errors.append("confidence out of range")
        if self.distance < 0:
            errors.append("distance negative")
        if len(tuple(self.position)) != 3:
            errors.append("position must have 3 coordinates")
        return errors

    def to_dict(self) -> dict:
        d = asdict(self)
        d["position"] = list(self.position)
        return d
