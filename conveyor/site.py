"""A long conveyor whose failing rollers run hot, and what a thermal camera reads from it.

The trap: sun reflecting off a clean roller also looks hot, but only from one side of the
belt. Looking closer from the same side does not help; looking from the other side does.

Every number in `World` is an ASSUMPTION chosen to be plausible, not a measurement. What the
camera reads (`Look`) was measured on rendered thermal pictures, see render.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SPACING_M = 1.5                  # one roller frame every 1.5 m
SIDES = (0, 1)                   # the two sides of the belt


@dataclass(frozen=True)
class World:
    """Temperatures are degrees above the belt."""
    fault_rate: float = 0.04
    healthy_mean: float = 4.0
    healthy_sd: float = 2.0
    fault_median: float = 18.0
    fault_spread: float = 0.5    # of the logarithm: some faults are barely warm
    glare_rate: float = 0.06     # per roller and side
    glare_min: float = 5.0
    glare_scale: float = 15.0


@dataclass(frozen=True)
class Look:
    """A way of looking: blur mixes the roller with its cooler surroundings."""
    name: str
    blur: float
    noise: float
    seconds: float               # extra hover and manoeuvre time; 0 while flying past
    other_side: bool = False


# Blur and noise: conveyor/measured_views.json. The close ones at 2.5 m, hovering.
PASSES = {"8 m": Look("fly past", 0.81, 2.7, 0.0), "6 m": Look("fly past, nearer", 0.85, 1.3, 0.0),
          "assumed": Look("fly past, first guess", 0.5, 3.0, 0.0)}
PASS = PASSES["8 m"]
CLOSE = Look("closer, same side", 1.0, 0.8, 8.0)
ACROSS = Look("closer, other side", 1.0, 0.8, 14.0, other_side=True)
LOOKS = (CLOSE, ACROSS)
MISREAD = 0.03                   # share of readings that come from the next roller instead


@dataclass
class Conveyor:
    fault: np.ndarray            # bool per roller
    heat: np.ndarray             # true temperature per roller
    glare: np.ndarray            # (rollers, 2): added as seen from each side
    rng: np.random.Generator = field(repr=False)

    def __len__(self):
        return len(self.fault)

    def read(self, i, side, look):
        side = 1 - side if look.other_side else side
        if self.rng.random() < MISREAD:
            i = min(max(i + self.rng.choice((-1, 1)), 0), len(self) - 1)
        true = self.heat[i] + self.glare[i, side]
        return look.blur * true + self.rng.normal(0, look.noise)


def make_conveyor(seed, length_m=1500.0, world=World()) -> Conveyor:
    rng = np.random.default_rng([seed, 7])
    n = int(length_m / SPACING_M)
    fault = rng.random(n) < world.fault_rate
    heat = np.where(fault, world.fault_median * np.exp(rng.normal(0, world.fault_spread, n)),
                    rng.normal(world.healthy_mean, world.healthy_sd, n))
    glare = np.where(rng.random((n, 2)) < world.glare_rate,
                     world.glare_min + rng.exponential(world.glare_scale, (n, 2)), 0.0)
    return Conveyor(fault, heat, glare, np.random.default_rng([seed, 11]))
