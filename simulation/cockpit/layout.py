"""Site geometry shared by the world builder, the flight controller and the tests.

Turbines stand in a north-south line; the drone's pad is to the west and defects are
on the west faces, so the drone inspects facing +x. Units are metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TOWER_RADIUS = 0.8
HUB_HEIGHT = 22.0
BLADE_LENGTH = 6.0
SPACING = 18.0
PAD = (0.0, 0.0, 0.35)

CAM_FORWARD = 0.6            # nose camera offset from the drone centre
CAM_W, CAM_H, CAM_HFOV = 640, 480, 1.2


@dataclass
class Mark:
    """Something painted on a tower: a real defect ("rust") or a harmless decoy."""
    kind: str                # rust | faint_rust | red_band | mud | label
    z: float
    size: float = 0.8

    @property
    def is_defect(self) -> bool:
        return self.kind in ("rust", "faint_rust")


@dataclass
class Turbine:
    id: str
    x: float
    y: float
    priority: str = "normal"
    marks: list = field(default_factory=list)


def default_site() -> list:
    """Four turbines: two real defects, and harmless markings that could fool a camera."""
    marks = [
        ("normal", [Mark("label", 5.0, 0.6)]),
        ("low", [Mark("rust", 8.0, 0.9)]),
        ("normal", [Mark("red_band", 10.0), Mark("mud", 6.0, 0.7)]),
        ("high", [Mark("faint_rust", 11.0, 0.9)]),
    ]
    return [Turbine(f"T{i + 1}", 18.0, (1.5 - i) * SPACING, pr, mk)
            for i, (pr, mk) in enumerate(marks)]
