"""Structured environment state passed to the decision layer (PRD section 3.2).

Combines perception + telemetry into a single, predictable schema. The decision
engine and safety layer both consume this; nothing downstream reads raw sensors.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Sequence

VALID_FLIGHT_STATUS = {
    "IDLE", "TAKEOFF", "CRUISE", "INSPECTING", "HOVER", "RETURNING", "LANDED",
}


@dataclass
class EnvironmentState:
    drone_position: Sequence[float]      # (x, y, z)
    altitude: float
    velocity: float
    battery: float                       # percent, 0..100
    distance_to_target: float
    mission_progress: float              # 0..1
    anomaly_detected: bool
    detection_confidence: float          # 0..1
    previous_inspection_results: list
    flight_status: str
    current_target_id: Optional[str] = None
    timestamp: float = 0.0
    mission_context: Optional[dict] = None   # energy budget + plan, when known

    def validate(self) -> list:
        """Return a list of schema violations (empty == valid)."""
        errors = []
        if not (0.0 <= self.battery <= 100.0):
            errors.append("battery out of range")
        if not (0.0 <= self.detection_confidence <= 1.0):
            errors.append("confidence out of range")
        if not (0.0 <= self.mission_progress <= 1.0):
            errors.append("mission_progress out of range")
        if self.altitude < 0:
            errors.append("altitude negative")
        if self.flight_status not in VALID_FLIGHT_STATUS:
            errors.append(f"invalid flight_status: {self.flight_status}")
        if len(tuple(self.drone_position)) != 3:
            errors.append("drone_position must have 3 coordinates")
        return errors

    def is_valid(self) -> bool:
        return not self.validate()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["drone_position"] = list(self.drone_position)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "EnvironmentState":
        return cls(**d)
