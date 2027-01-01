"""Carry beliefs from one flight to the next.

What is remembered is the likely temperature of each roller, not just "70% faulty". Some
healthy rollers always run a little warm. Remembering only the fault probability counts the
same warmth as new evidence on every flight, until the drone is sure of a fault that is not
there. Once the temperature itself is remembered, reading it again teaches nothing new.
"""
from __future__ import annotations

import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from conveyor.belief import HEAT

FORGET = 0.02        # share of a belief replaced by a fresh one, so nothing is ever certain


def after_time(temperatures, fresh, appear=0.005, repaired=()):
    """What to believe at the start of the next flight.

    temperatures  (rollers, state, heat) from Beliefs.temperatures()
    fresh         the same for a roller nothing is known about
    appear        chance that a healthy roller starts failing between two flights
    repaired      rollers that were replaced since
    """
    p, fresh = np.array(temperatures, float), np.asarray(fresh, float)
    starts = appear * p[:, 0].sum(1)
    p[:, 0] *= 1 - appear
    p[:, 1] += starts[:, None] * fresh[1] / fresh[1].sum()
    p = (1 - FORGET) * p + FORGET * fresh
    p[list(repaired)] = fresh
    return p


def save(path, temperatures):
    """Write beside the file, then swap, so a crash never leaves half a memory."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, temperatures=np.asarray(temperatures, np.float32))
    os.replace(tmp, path)


def load(path, rollers):
    """The stored beliefs, or None on a first flight, a changed conveyor or a damaged file."""
    try:
        with np.load(path, allow_pickle=False) as z:
            p = z["temperatures"].astype(float)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None
    good = (p.shape == (rollers, 2, len(HEAT)) and np.isfinite(p).all() and (p >= 0).all()
            and (p.sum((1, 2)) > 0).all())
    return p / p.sum((1, 2), keepdims=True) if good else None
