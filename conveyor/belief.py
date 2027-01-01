"""What the drone believes about each roller, and what another look would be worth.

For every roller there is a probability for each combination of true temperature, glare seen
from side 0, glare seen from side 1, and failing or not. Each reading reweights them (Bayes'
rule). Glare is a separate unknown per side, so "hot from here" and "hot from there" count as
different evidence; that is what makes crossing the belt worth its battery.

A look is worth how much better the final report is expected to be after it: average, over
the readings it might give, the value of the best report then, minus the value of the best
report now. A look that cannot change the report is worth nothing, however suspicious the
roller seems.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from conveyor.site import ACROSS, CLOSE, MISREAD, PASS, World

HEAT = np.concatenate([np.arange(-3, 24, 1.0), np.arange(24, 50, 2.0), np.arange(50, 91, 4.0)])
GLARE = np.concatenate([[0.0], np.arange(6, 30, 2.0), np.arange(30, 81, 5.0)])
MISSED, FALSE_ALARM = 1.0, 0.5   # a report is worth +1 per real fault, -0.5 per false alarm


def _phi(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2)))


def _bins(grid):
    """Edges halfway between grid points, open at both ends."""
    return np.concatenate([[-np.inf], (grid[1:] + grid[:-1]) / 2, [np.inf]])


def _within_step(grid):
    """Variance from not knowing where within its step a value lies."""
    return np.gradient(grid) ** 2 / 12


HEAT_VAR = _within_step(HEAT)
GLARE_VAR = np.concatenate([[0.0], _within_step(GLARE[1:])])      # exactly 0 means no glare


def report_value(p):
    """Value of the better of reporting and not reporting at fault probability p."""
    return np.maximum(0.0, p * MISSED - (1 - p) * FALSE_ALARM)


def _other_roller(reading, look, world=World()):
    """Density of a reading that came from a neighbour by mistake: nearly always healthy."""
    sd = math.hypot(look.noise, look.blur * world.healthy_sd)
    z = (reading - look.blur * world.healthy_mean) / sd
    healthy = np.exp(-0.5 * z * z) / (sd * math.sqrt(2 * math.pi))
    return 0.85 * healthy + 0.15 * np.exp(-np.maximum(reading, 0) / 20) / 20


@lru_cache(maxsize=None)
def _likelihood(look):
    """Chance of each reading for each (heat, glare on the side looked at). Never changes."""
    mean = look.blur * (HEAT[:, None] + GLARE).ravel()
    sd = np.sqrt(look.noise ** 2 + look.blur ** 2 * (HEAT_VAR[:, None] + GLARE_VAR)).ravel()
    step = 1.5 * look.noise
    readings = np.arange(mean.min() - 2 * step, mean.max() + 2 * step, step)
    like = np.exp(-0.5 * ((readings[:, None] - mean) / sd) ** 2)
    like /= like.sum(0)
    return (1 - MISREAD) * like + MISREAD * _other_roller(readings, look)[:, None] * step


class Beliefs:
    def __init__(self, count, world=World(), prior=None, memory=None):
        """`prior`: fault probability per roller, e.g. from notes.
        `memory`: (rollers, state, heat) from the last flight, see memory.py; replaces `prior`.
        """
        prior = np.broadcast_to(world.fault_rate if prior is None else prior, count)
        edges = _bins(HEAT)
        healthy = np.diff(_phi((edges - world.healthy_mean) / world.healthy_sd))
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.where(edges > 0, np.log(np.maximum(edges, 1e-9) / world.fault_median), -np.inf)
        failing = np.diff(_phi(logs / world.fault_spread))
        g = _bins(GLARE[1:])
        g[0] = world.glare_min
        glare = np.concatenate([[1 - world.glare_rate], world.glare_rate * -np.diff(
            np.exp(-(g - world.glare_min) / world.glare_scale))])
        self.heat = np.stack([healthy, failing])                      # (state, heat)
        if memory is None:
            memory = np.stack([1 - prior, prior], 1)[:, :, None] * self.heat
        # Glare starts fresh: the sun has moved since the last flight.
        self.p = np.einsum("ish,a,b->ishab", memory, glare, glare)

    def fault(self, i=slice(None)):
        """Probability that a roller is failing."""
        p = self.p[i]
        axes = tuple(range(p.ndim - 3, p.ndim))
        total = p.sum(axes)
        return total[..., 1] / total.sum(-1)

    def temperatures(self):
        """(rollers, state, heat): what is worth remembering. Glare is not."""
        return self.p.sum((3, 4))

    @staticmethod
    @lru_cache(maxsize=None)
    def _expected(look, side):
        """Mean and spread of the reading for every (heat, glare 0, glare 1)."""
        side = 1 - side if look.other_side else side
        shape = (1, -1, 1) if side == 0 else (1, 1, -1)
        spread = look.noise ** 2 + look.blur ** 2 * (
            HEAT_VAR[:, None, None] + GLARE_VAR.reshape(shape))
        return look.blur * (HEAT[:, None, None] + GLARE.reshape(shape)), np.sqrt(spread)

    def update(self, i, side, look, reading):
        mean, sd = self._expected(look, side)
        z = (reading - mean) / sd
        # One odd reading must not settle the matter: it may belong to the next roller.
        right = np.exp(-0.5 * z * z) / (sd * math.sqrt(2 * math.pi))
        q = self.p[i] * ((1 - MISREAD) * right + MISREAD * _other_roller(reading, look) + 1e-12)
        self.p[i] = q / q.sum()

    def worth(self, i, side, look):
        """Expected improvement of the report from one more look at roller i."""
        glare_side = 1 - side if look.other_side else side
        p = self.p[i].sum(3 if glare_side == 0 else 2).reshape(2, -1)   # (state, heat x glare)
        joint = _likelihood(look) @ p.T                               # (reading, state)
        joint /= joint.sum()
        # value x probability of that reading, without dividing by it
        after = np.maximum(0.0, joint[:, 1] * MISSED - joint[:, 0] * FALSE_ALARM).sum()
        now = joint.sum(0)
        return max(0.0, after - max(0.0, now[1] * MISSED - now[0] * FALSE_ALARM))


__all__ = ["ACROSS", "CLOSE", "PASS", "Beliefs", "report_value"]
