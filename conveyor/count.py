"""Which roller is which on the way back: compare both passes' temperatures.

All rollers look alike, so on the second pass the drone can be one roller off without noticing.
But a roller is about as warm from either side. Read along the belt, the second pass repeats the
pattern of the first, and the shift at which it does so tells how many rollers it is off.
"""
from __future__ import annotations

import numpy as np

SHIFTS = np.arange(-2, 3)                        # rollers it may be off
PRIOR = np.array([0.02, 0.12, 0.72, 0.12, 0.02])
SWITCH = 0.002                                   # chance, per roller, that the shift changes
NOISE = 2.0                                      # degrees between two readings of one roller
ODD, ODD_RANGE = 0.15, 40.0                      # share with glare from one side, and its range


def match(first, second):
    """first: temperature per roller. second: [(label, temperature)] in the order read.

    Returns (shift per reading, how sure the last one is). A reading belongs to label + shift.
    """
    first = np.asarray(first, float)
    known = np.flatnonzero(~np.isnan(first))
    path = []
    belief = score = None
    for label, value in second:
        like = ((1 - ODD) * np.exp(-0.5 * ((value - first) / NOISE) ** 2)
                / (NOISE * np.sqrt(2 * np.pi)) + ODD / ODD_RANGE)
        anyone = like[known].mean() if len(known) else 1.0
        at = label + SHIFTS
        here = np.array([like[j] if 0 <= j < len(first) and not np.isnan(first[j]) else anyone
                         for j in at])
        if belief is None:
            belief, score, back = PRIOR * here, np.log(PRIOR * here), np.arange(len(SHIFTS))
        else:
            belief = ((1 - SWITCH) * belief + SWITCH * belief.sum() / len(SHIFTS)) * here
            jump = score.max() + np.log(SWITCH / len(SHIFTS))
            back = np.where(score >= jump, np.arange(len(SHIFTS)), score.argmax())
            score = np.maximum(score, jump) + np.log(here)
        belief = belief / belief.sum()
        path.append(back)
    if not path:
        return [], 0.0
    k, shifts = int(score.argmax()), []
    sure = float(belief[k])
    for back in reversed(path):                  # the likeliest history, from its end
        shifts.append(int(SHIFTS[k]))
        k = int(back[k])
    return shifts[::-1], sure
