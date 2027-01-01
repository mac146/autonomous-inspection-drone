"""Ways to inspect a conveyor on one battery: out along one side, back along the other.

Every policy flies the same route, gets the same free readings while flying past, and has the
same spare energy for extra looks. They differ only in which looks they buy and what they
report. All thresholds are tuned on conveyors that are not used for the final score.

Nobody is told how warm healthy rollers run on this site. The Bayesian policies learn it from all
rollers together; the simple ones get the same chance by judging each roller against the median
roller and the usual spread. (Trying it: this suited them better than the median alone.)

    fixed        no extra looks; reports rollers that read hot from both sides
    passive      no extra looks; Bayesian beliefs from the free readings
    threshold    looks closer at anything hot, first come first served
    hottest      surveys first, then looks closer at the hottest rollers on the way back
    suspicion    Bayesian beliefs, looks closer at the most likely faults
    active       Bayesian beliefs, buys the look that improves the report most per second
    active_assumed   the same without learning how warm healthy rollers run here
"""
from __future__ import annotations

import numpy as np

from conveyor.belief import FALSE_ALARM, MISSED, Beliefs
from conveyor.site import ACROSS, CLOSE, LOOKS, PASS, SPACING_M, World

# Same drone as the cockpit: 18 Wh, hover draw and the 15% landing reserve.
BATTERY_WH, HOVER_WH_S, CRUISE_WH_M = 18.0, 0.016568, 0.0003
RESERVE, CRUISE_MPS = 0.15, 6.0
REPORT_AT = FALSE_ALARM / (MISSED + FALSE_ALARM)


def spare_seconds(rollers):
    """Hover time left for extra looks after flying out and back with the reserve kept."""
    metres = 2 * rollers * SPACING_M
    route = metres / CRUISE_MPS * HOVER_WH_S + metres * CRUISE_WH_M
    return max(0.0, (BATTERY_WH * (1 - RESERVE) - route) / HOVER_WH_S)


def score(conveyor, reported, used):
    reported = np.asarray(reported, bool)
    hit, wrong = int((reported & conveyor.fault).sum()), int((reported & ~conveyor.fault).sum())
    return {"faults": int(conveyor.fault.sum()), "found": hit, "false_alarms": wrong,
            "value": MISSED * hit - FALSE_ALARM * wrong, "seconds": used}


def passes(conveyor, fly_past=PASS):
    n = len(conveyor)
    return np.array([[conveyor.read(i, s, fly_past) for s in (0, 1)] for i in range(n)])


def relative(seen, fly_past):
    """Readings as the simple policies judge them: degrees above the median roller, scaled by how
    much the rollers differ on this site. Returns (readings, median, scale)."""
    middle = float(np.nanmedian(seen))
    usual = np.hypot(fly_past.noise, fly_past.blur * World().healthy_sd)
    wide = float(1.48 * np.nanmedian(np.abs(seen - middle)) / usual)
    return (seen - middle) / wide, middle, wide


def compare(conveyor, fly_past):
    """Free readings and a function for closer ones, both as in `relative`."""
    seen, middle, wide = relative(passes(conveyor, fly_past), fly_past)
    return seen, lambda i, side: (conveyor.read(i, side, CLOSE) - middle / fly_past.blur) / wide


def fixed(conveyor, budget, hot=6.0, fly_past=PASS, **_):
    return score(conveyor, compare(conveyor, fly_past)[0].min(1) > hot, 0.0)


def threshold(conveyor, budget, hot=9.0, sure=12.0, fly_past=PASS, **_):
    (seen, closer), used = compare(conveyor, fly_past), 0.0
    n = len(conveyor)
    reported = np.zeros(n, bool)
    for side, order in ((0, range(n)), (1, range(n - 1, -1, -1))):
        for i in order:
            if seen[i, side] > hot and not reported[i] and used + CLOSE.seconds <= budget:
                used += CLOSE.seconds
                reported[i] = closer(i, side) > sure
    return score(conveyor, reported, used)


def hottest(conveyor, budget, hot=9.0, sure=12.0, fly_past=PASS, **_):
    """Strong simple rival: both free readings first, then the battery goes to the hottest."""
    seen, closer = compare(conveyor, fly_past)
    used, heat = 0.0, seen.min(1)                # hot from both sides, so not glare
    reported = heat > hot
    for i in np.argsort(-seen.max(1)):
        if used + CLOSE.seconds > budget:
            break
        used += CLOSE.seconds
        side = int(seen[i].argmin())             # the side less affected by glare
        reported[i] = closer(i, side) > sure
    return score(conveyor, reported, used)


def passive(conveyor, budget, world=World(), prior=None, fly_past=PASS, learn=True, **_):
    seen, b = passes(conveyor, fly_past), Beliefs(len(conveyor), world, prior)
    for i in range(len(conveyor)):
        for side in (0, 1):
            b.update(i, side, fly_past, seen[i, side])
    if learn:
        b.learn_normal()
    return score(conveyor, b.fault() > REPORT_AT, 0.0)


def energy_price(best, left):
    """The bar a look must clear: what the last look is worth if the seconds `left` go to the
    most valuable of the looks in `best`, a list of (worth per second, look)."""
    price = 0.0
    for value, look in sorted(best, key=lambda v: -v[0]):
        if value <= 0 or left < look.seconds:
            return max(price, 1e-9) if value > 0 else 1e-9
        left, price = left - look.seconds, value
    return 1e-9


def _bayes(conveyor, budget, rank, world, prior, beliefs_out=None, memory=None, fly_past=PASS,
           learn=True):
    """Survey on the way out. On the way back, look where `rank` says it pays best.

    The price of energy assumes the rest of the belt is as it seems now. It is worked out again
    as beliefs change. Remembered rollers already carry their own temperatures, so with `memory`
    the site's normal temperature is not learned again.
    """
    n, used, learn = len(conveyor), 0.0, learn and memory is None
    seen, b = passes(conveyor, fly_past), Beliefs(len(conveyor), world, prior, memory)
    for i in range(n):
        b.update(i, 0, fly_past, seen[i, 0])
    if learn:
        b.learn_normal()
    best = [rank(b, i, 1) for i in range(n)]             # (score, look) per roller
    price = energy_price(best, budget)
    for count, i in enumerate(range(n - 1, -1, -1)):
        b.update(i, 1, fly_past, seen[i, 1])
        for _ in range(4):
            value, look = rank(b, i, 1)
            if value < price or used + look.seconds > budget:
                break
            b.update(i, 1, look, conveyor.read(i, 1, look))
            used += look.seconds
        if count % 20 == 0:
            price = energy_price(best[:i], budget - used)
    if learn:
        b.learn_normal()
    if beliefs_out is not None:
        beliefs_out.append(b)
    return score(conveyor, b.fault() > REPORT_AT, used)


def _by_suspicion(b, i, side):
    p = float(b.fault(i))
    return (p if 0.05 < p < 0.95 else 0.0), CLOSE


def _by_worth(b, i, side, looks=LOOKS):
    p = float(b.fault(i))
    if min(p * MISSED, (1 - p) * FALSE_ALARM) < 0.01:    # a look can never be worth more than this
        return 0.0, CLOSE
    return max(((b.worth(i, side, look) / look.seconds, look) for look in looks),
               key=lambda v: v[0])


def suspicion(conveyor, budget, world=World(), prior=None, fly_past=PASS, learn=True, **_):
    return _bayes(conveyor, budget, _by_suspicion, world, prior, fly_past=fly_past, learn=learn)


def active(conveyor, budget, world=World(), prior=None, beliefs_out=None, memory=None,
           fly_past=PASS, learn=True, **_):
    return _bayes(conveyor, budget, _by_worth, world, prior, beliefs_out, memory, fly_past, learn)


def active_assumed(conveyor, budget, **options):
    """`active` as it was before it learned the site's normal temperature."""
    return active(conveyor, budget, **{**options, "learn": False})


POLICIES = {"fixed": fixed, "passive": passive, "threshold": threshold, "hottest": hottest,
            "suspicion": suspicion, "active": active, "active_assumed": active_assumed}
__all__ = ["ACROSS", "POLICIES", "spare_seconds"]
