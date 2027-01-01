"""Beliefs, the value of a look, and the conveyor policies."""
import numpy as np
import pytest

from conveyor import memory
from conveyor.belief import Beliefs
from conveyor.policies import active, hottest, spare_seconds
from conveyor.site import ACROSS, CLOSE, PASS, make_conveyor


def belief(*readings, prior=None):
    b = Beliefs(1, prior=prior)
    for side, look, value in readings:
        b.update(0, side, look, value)
    return b


def test_hot_from_one_side_only_is_doubted_but_hot_from_both_is_a_fault():
    one = belief((0, PASS, 14.0), (1, PASS, 2.0)).fault(0)
    both = belief((0, PASS, 14.0), (1, PASS, 14.0)).fault(0)
    assert one < 0.15 and both > 0.8


def test_crossing_the_belt_is_worth_more_than_going_closer_when_it_may_be_glare():
    b = belief((0, PASS, 14.0))
    assert b.worth(0, 0, ACROSS) > 2 * b.worth(0, 0, CLOSE)


def test_a_look_that_cannot_change_the_report_is_worth_nothing():
    certain = belief((0, CLOSE, 38.0), (1, CLOSE, 38.0))
    cold = belief((0, CLOSE, 3.0), (1, CLOSE, 3.0))
    for b in (certain, cold):
        assert max(b.worth(0, 0, look) for look in (CLOSE, ACROSS)) < 0.01


def test_worth_matches_actually_taking_the_look_many_times():
    """Checks the integral against brute force, drawing the truth from the belief itself."""
    from conveyor.belief import GLARE, HEAT, report_value
    rng, start = np.random.default_rng(1), belief((0, PASS, 9.0))
    flat = start.p[0].ravel()
    gains = []
    for k in rng.choice(flat.size, 4000, p=flat / flat.sum()):
        _, h, _, g1 = np.unravel_index(k, start.p[0].shape)
        b = Beliefs(1)
        b.p = start.p.copy()
        b.update(0, 0, ACROSS, ACROSS.blur * (HEAT[h] + GLARE[g1]) + rng.normal(0, ACROSS.noise))
        gains.append(float(report_value(b.fault(0))))
    expected = np.mean(gains) - float(report_value(start.fault(0)))
    assert start.worth(0, 0, ACROSS) == pytest.approx(expected, abs=0.02)


def test_probabilities_mean_what_they_say():
    """Of the rollers given about 70%, about 70% should really be failing."""
    p, truth = [], []
    for seed in range(12):
        conveyor, out = make_conveyor(70_000 + seed), []
        active(conveyor, spare_seconds(len(conveyor)), beliefs_out=out)
        p.append(out[0].fault())
        truth.append(conveyor.fault)
    p, truth = np.concatenate(p), np.concatenate(truth)
    for low, high in ((0.0, 0.05), (0.05, 0.3), (0.3, 0.7), (0.7, 1.01)):
        band = (p >= low) & (p < high)
        error = 3 * np.sqrt(0.25 / band.sum()) if low else 0.01
        assert abs(p[band].mean() - truth[band].mean()) < error, (low, band.sum())


@pytest.mark.parametrize("heat", [19.0, 25.3, 38.0, 52.0, 67.9])
def test_a_clear_fault_is_recognised_at_any_temperature(heat):
    """Temperatures are tracked in steps; one that falls between two steps must not get lost."""
    assert belief((0, CLOSE, heat), (1, CLOSE, heat)).fault(0) > 0.95


def test_never_spends_more_battery_than_it_has_and_beats_the_simple_rival():
    ours = rival = 0.0
    for seed in range(8):
        budget = spare_seconds(1000)
        a = active(make_conveyor(seed), budget)
        h = hottest(make_conveyor(seed), budget, hot=6.0, sure=12.0)
        assert a["seconds"] <= budget and h["seconds"] <= budget
        ours, rival = ours + a["value"], rival + h["value"]
    assert ours > rival


def test_an_always_warm_healthy_roller_does_not_become_a_fault_by_repetition():
    """It reads the same mildly warm value on ten flights: that is one fact, not ten."""
    memory_now, fresh, seen = None, Beliefs(1).temperatures()[0], []
    for _ in range(10):
        b = Beliefs(1, memory=memory_now)
        for side in (0, 1):
            b.update(0, side, CLOSE, 0.95 * 8.0)
        seen.append(float(b.fault(0)))
        memory_now = memory.after_time(b.temperatures(), fresh, appear=0.0)
    assert seen[-1] < 2 * seen[0] + 0.02


def test_memory_notices_change_forgets_repairs_and_survives_a_bad_file(tmp_path):
    fresh, b = Beliefs(1).temperatures()[0], Beliefs(3)
    for i, value in enumerate((4.0, 35.0, 35.0)):
        b.update(i, 0, CLOSE, value), b.update(i, 1, CLOSE, value)
    p = memory.after_time(b.temperatures(), fresh, repaired=[2])
    assert np.allclose(p.sum((1, 2)), 1)
    later = Beliefs(3, memory=p)
    assert later.fault(0) < 0.02 and later.fault(1) > 0.8 and abs(later.fault(2) - 0.04) < 0.01
    later.update(0, 0, CLOSE, 30.0), later.update(0, 1, CLOSE, 30.0)
    assert later.fault(0) > 0.5                   # healthy last time, clearly failing now

    path = tmp_path / "belt.npz"
    assert memory.load(path, 3) is None
    memory.save(path, p)
    assert np.allclose(memory.load(path, 3), p, atol=1e-5) and memory.load(path, 4) is None
    path.write_bytes(b"broken")
    assert memory.load(path, 3) is None
