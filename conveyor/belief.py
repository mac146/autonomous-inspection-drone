"""What the drone believes about each roller, and what another look would be worth.

For every roller there is a probability for each combination of true temperature, glare seen
from side 0, glare seen from side 1, and failing or not. Each reading reweights them (Bayes'
rule). Glare is a separate unknown per side, so "hot from here" and "hot from there" count as
different evidence; that is what makes crossing the belt worth its battery. Given the true
temperature the two sides say nothing about each other, so each side keeps its own table.

A look is worth how much better the final report is expected to be after it: average, over
the readings it might give, the value of the best report then, minus the value of the best
report now. A look that cannot change the report is worth nothing, however suspicious the
roller seems.

How warm healthy rollers run differs from site to site, so it is learned in flight from all
rollers together (`learn_normal`): most of them are healthy, and the few that fail or glare are
explained by those possibilities instead of pulling the estimate up.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from conveyor.site import ACROSS, CLOSE, MISREAD, PASS, World

HEAT = np.concatenate([np.arange(-3, 24, 1.0), np.arange(24, 50, 2.0), np.arange(50, 91, 4.0)])
GLARE = np.concatenate([[0.0], np.arange(6, 30, 2.0), np.arange(30, 81, 5.0)])
# Normal temperatures a site might have: mean and spread of its healthy rollers.
MEANS, SPREADS = np.arange(-1, 15.1, 0.5), np.arange(1.0, 6.1, 0.5)
MEAN_DOUBT, SPREAD_DOUBT = 4.0, 0.5     # how far a site may be from `World`: degrees, and log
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


def _healthy(mean, sd):
    """Chance of each step of HEAT for a healthy roller. Never zero, so it can be unlearned."""
    return np.maximum(np.diff(_phi((_bins(HEAT) - mean) / sd)), 1e-20)


@lru_cache(maxsize=None)
def _normals():
    """Every (mean, spread) a site might have: the heat steps each predicts, and its prior."""
    pairs, world = [(m, s) for m in MEANS for s in SPREADS], World()
    far = [-0.5 * ((m - world.healthy_mean) / MEAN_DOUBT) ** 2
           - 0.5 * (math.log(s / world.healthy_sd) / SPREAD_DOUBT) ** 2 for m, s in pairs]
    return pairs, np.array([_healthy(*p) for p in pairs]), np.array(far)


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
        healthy = _healthy(world.healthy_mean, world.healthy_sd)
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.where(edges > 0, np.log(np.maximum(edges, 1e-9) / world.fault_median), -np.inf)
        failing = np.diff(_phi(logs / world.fault_spread))
        g = _bins(GLARE[1:])
        g[0] = world.glare_min
        glare = np.concatenate([[1 - world.glare_rate], world.glare_rate * -np.diff(
            np.exp(-(g - world.glare_min) / world.glare_scale))])
        self.heat = np.stack([healthy, failing])                      # (state, heat)
        self.normal = world.healthy_mean, world.healthy_sd            # healthy rollers, as believed
        if memory is None:
            memory = np.stack([1 - prior, prior], 1)[:, :, None] * self.heat
        self.start = np.array(memory, float)                          # (rollers, state, heat)
        # (rollers, side, heat, glare): glare starts fresh, as the sun has moved since last time.
        self.sides = np.tile(glare, (count, 2, len(HEAT), 1))
        self.p = self._combine()

    def _combine(self, i=slice(None)):
        seen = self.sides[i].sum(-1)
        p = self.start[i] * (seen[..., 0, :] * seen[..., 1, :])[..., None, :]
        return p / p.sum((-2, -1), keepdims=True)

    def fault(self, i=slice(None)):
        """Probability that a roller is failing."""
        return self.p[i][..., 1, :].sum(-1)

    def temperatures(self):
        """(rollers, state, heat): what is worth remembering. Glare is not."""
        return self.p

    def learn_normal(self, seen=slice(None)):
        """Re-estimate how warm healthy rollers run here, from the rollers in `seen`.

        Empirical Bayes: the chance of everything read so far is worked out for each possible
        (mean, spread), summed over healthy, failing and glare, and the average of the likely
        ones is taken. All beliefs are then as if that had been assumed from the start.
        """
        pairs, heats, prior = _normals()
        p = self.p[seen]
        ratio = p[:, 0] @ (heats / self.heat[0]).T + p[:, 1].sum(1)[:, None]   # (rollers, pairs)
        log = np.log(ratio).sum(0) + prior
        weight = np.exp(log - log.max())
        mean, spread = weight @ np.array(pairs) / weight.sum()
        healthy = _healthy(mean, spread)
        self.start[:, 0] *= healthy / self.heat[0]
        self.heat[0], self.normal = healthy, (float(mean), float(spread))
        self.p = self._combine()

    @staticmethod
    @lru_cache(maxsize=None)
    def _expected(look):
        """Mean and spread of the reading for every (heat, glare on the side looked at)."""
        spread = look.noise ** 2 + look.blur ** 2 * (HEAT_VAR[:, None] + GLARE_VAR)
        return look.blur * (HEAT[:, None] + GLARE), np.sqrt(spread)

    def update(self, i, side, look, reading):
        mean, sd = self._expected(look)
        z = (reading - mean) / sd
        # One odd reading must not settle the matter: it may belong to the next roller.
        right = np.exp(-0.5 * z * z) / (sd * math.sqrt(2 * math.pi))
        table = self.sides[i, 1 - side if look.other_side else side]
        table *= (1 - MISREAD) * right + MISREAD * _other_roller(reading, look) + 1e-12
        table /= table.max()
        self.p[i] = self._combine(i)

    def worth(self, i, side, look):
        """Expected improvement of the report from one more look at roller i."""
        side = 1 - side if look.other_side else side
        p = self.start[i] * self.sides[i, 1 - side].sum(-1)
        p = (p[:, :, None] * self.sides[i, side]).reshape(2, -1)      # (state, heat x glare)
        joint = _likelihood(look) @ p.T                               # (reading, state)
        joint /= joint.sum()
        # value x probability of that reading, without dividing by it
        after = np.maximum(0.0, joint[:, 1] * MISSED - joint[:, 0] * FALSE_ALARM).sum()
        now = joint.sum(0)
        return max(0.0, after - max(0.0, now[1] * MISSED - now[0] * FALSE_ALARM))


__all__ = ["ACROSS", "CLOSE", "PASS", "Beliefs", "report_value"]
