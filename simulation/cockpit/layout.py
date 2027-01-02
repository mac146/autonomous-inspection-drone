"""Site geometry shared by the world builder, the flight controller and the tests.

Turbines stand in a north-south line; the drone's pad is to the west and defects are
on the west faces, so the drone inspects facing +x. Units are metres.
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

TOWER_RADIUS = 0.8
HUB_HEIGHT = 22.0
BLADE_LENGTH = 6.0
ROTOR_X = -1.7                # blade plane, relative to the tower axis
HUB_Z = HUB_HEIGHT + 0.5
BLADE_CHORD, BLADE_THICK = 0.5, 0.12
SPACING = 18.0
PAD = (0.0, 0.0, 0.35)

CAM_FORWARD = 0.6            # nose camera offset from the drone centre
CAM_W, CAM_H, CAM_HFOV = 640, 480, 1.2
LIDAR_FOV, LIDAR_RAYS = 2.0, 161
# The LiDAR for obstacles that are not on the map: all round, and 45 degrees up and down.
AROUND_RAYS, AROUND_LAYERS, AROUND_UP = 480, 25, 0.7854
AROUND_MIN_M, AROUND_MAX_M, AROUND_HZ = 1.0, 40.0, 5    # its own rotor tips are at 0.83 m


@dataclass
class Mark:
    """Something painted on a tower or blade: a real defect ("rust") or a harmless decoy."""
    kind: str                # rust | faint_rust | red_band | mud | label
    z: float                 # height on the tower
    size: float = 0.8
    blade: int = -1          # 0, 1, 2: on that blade instead of the tower
    along: float = 0.0       # metres from the hub, on a blade
    side: str = "front"      # front | back of the blade
    photo: str = ""          # a real photo, see simulation/assets/blade_photos

    @property
    def is_defect(self) -> bool:
        return self.kind in ("rust", "faint_rust", "damage")


@dataclass
class Turbine:
    id: str
    x: float
    y: float
    priority: str = "normal"
    marks: list = field(default_factory=list)
    rotor_deg: float | None = 0.0    # where blade 0 stopped, from straight up; None: unknown


@dataclass
class Site:
    """Turbines in the order they are inspected, the flight area and the length of a close look."""
    turbines: list
    fence_x: tuple = (-15.0, 45.0)
    fence_y: tuple = (-45.0, 45.0)
    close_look_s: float = 2.5
    blades: bool = False             # inspect the blades too, front and back
    map_error_m: float = 0.0         # the drone's map is this far off, up to, in x and in y
    zoom: bool = False               # real damage photos on the blades, judged by zoom camera
    recharge: bool = False           # a fresh battery waits at the pad: land for it and fly on
    obstacles: list = field(default_factory=list)   # not on the drone's map, see site_obstacles

    def surveyed(self) -> list:
        """The turbines as the drone's map has them: wrong by a little, blade angle unknown."""
        rng, out = random.Random("survey"), copy.deepcopy(self.turbines)
        for t in out:
            t.marks = []             # never leak the answers to the autopilot
            t.x += rng.uniform(-1, 1) * self.map_error_m
            t.y += rng.uniform(-1, 1) * self.map_error_m
            t.rotor_deg = None
        return out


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


FARM_ROWS, FARM_COLS, FARM_SPACING = 3, 4, 45.0
# (priority, defect) in flying order, as in missions/wind_farm.py: minor defects come first
# and the serious ones last, so a drone that looks closely at everything runs out early.
FARM_LAYOUT = [
    ("low", "rust"), ("normal", None), ("low", "faint_rust"), ("normal", None),
    ("normal", None), ("normal", None), ("normal", "rust"), ("normal", None),
    ("high", "rust"), ("normal", None), ("high", "faint_rust"), ("high", "rust"),
]


def farm_site(seed=None) -> Site:
    """Twelve turbines on one battery. A close look takes 150 s, so at most about four fit.

    With a seed, priorities and defects are random, as in random_wind_farm_mission.
    """
    rng = random.Random(f"farm-{seed}")
    layout = FARM_LAYOUT
    if seed is not None:
        layout = []
        for _ in range(FARM_ROWS * FARM_COLS):
            priority = rng.choices(["high", "normal", "low"], weights=[3, 5, 4])[0]
            defect = rng.random() < (0.7 if priority == "high" else 0.35)
            layout.append((priority, rng.choice(["rust", "faint_rust"]) if defect else None))
    turbines = []
    for i, (priority, defect) in enumerate(layout):
        col, k = divmod(i, FARM_ROWS)
        row = k if col % 2 == 0 else FARM_ROWS - 1 - k          # up one column, down the next
        mark = (Mark(defect, round(rng.uniform(5.0, 12.0), 1), 0.9) if defect
                else Mark(rng.choice(["label", "mud", "red_band"]), 7.0, 0.7))
        turbines.append(Turbine(f"T{i + 1}", 18.0 + col * FARM_SPACING,
                                (1 - row) * FARM_SPACING, priority, [mark]))
    return Site(turbines, (-15.0, 18.0 + (FARM_COLS - 1) * FARM_SPACING + 20.0),
                (-65.0, 65.0), close_look_s=150.0)


def blade_site(seed=None) -> Site:
    """Four turbines with defects on the blades and towers, stopped at any angle, on a map
    that is up to 1.5 m wrong. With a seed, everything is random."""
    rng = random.Random(f"blades-{seed}")
    turbines = []
    for i, priority in enumerate(["normal", "low", "normal", "high"]):
        marks = []
        for side in ("front", "back"):
            for blade in range(3):
                if rng.random() < 0.3:
                    marks.append(Mark(rng.choice(["rust", "faint_rust", "mud"]), 0.0, 0.42,
                                      blade, round(rng.uniform(2.0, 5.2), 1), side))
        if rng.random() < 0.5:
            marks.append(Mark(rng.choice(["rust", "label", "red_band"]), 9.0, 0.8))
        turbines.append(Turbine(f"T{i + 1}", 18.0, (1.5 - i) * 22.0, priority, marks,
                                round(rng.uniform(0, 120), 1)))
    return Site(turbines, (-15.0, 45.0), (-52.0, 52.0), blades=True, map_error_m=1.5)


def photo_site(seed=None) -> Site:
    """Six turbines with photos of real damage, and of real healthy surface, on the blades.

    The detector never saw these photos in training. At most one photo per blade side.
    """
    rng = random.Random(f"photos-{seed}")
    folder = Path(__file__).resolve().parents[1] / "assets" / "blade_photos"
    names = sorted(json.loads((folder / "index.json").read_text()))
    damage = [n for n in names if n.startswith("damage")]
    healthy = [n for n in names if n.startswith("healthy")]
    chosen = rng.sample(damage, 14) + rng.sample(healthy, 8)
    places = rng.sample([(t, blade, side) for t in range(6) for blade in range(3)
                         for side in ("front", "back")], len(chosen))
    marks = [[] for _ in range(6)]
    for name, (t, blade, side) in zip(chosen, places):
        marks[t].append(Mark("damage" if name.startswith("damage") else "clean", 0.0, 0.5, blade,
                             round(rng.uniform(2.0, 4.9), 1), side, name))
    spots = [(18.0, 26.0), (18.0, 0.0), (18.0, -26.0), (64.0, -26.0), (64.0, 0.0), (64.0, 26.0)]
    priorities = ["normal", "low", "normal", "high", "normal", "high"]
    turbines = [Turbine(f"T{i + 1}", x, y, priorities[i], marks[i], round(rng.uniform(0, 120), 1))
                for i, (x, y) in enumerate(spots)]
    return Site(turbines, (-15.0, 90.0), (-56.0, 56.0), close_look_s=5.0, blades=True,
                map_error_m=1.5, zoom=True, recharge=True)


def _with_obstacles(blades=False, photos=False):
    def site(seed=None):
        from simulation.cockpit.site_obstacles import obstacle_site    # it imports this file
        return obstacle_site(seed, blades, photos=photos)
    return site


SITES = {"small": lambda: Site(default_site()), "farm": farm_site, "blades": blade_site,
         "photos": photo_site, "obstacles": _with_obstacles(False),
         "obstacles_blades": _with_obstacles(True),
         "obstacles_photos": _with_obstacles(photos=True)}
