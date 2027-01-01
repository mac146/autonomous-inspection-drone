"""Beliefs, the value of a look, and the conveyor policies."""
import copy

import numpy as np
import pytest

from conveyor import memory
from conveyor.belief import Beliefs
from conveyor.policies import active, hottest, spare_seconds
from conveyor.site import ACROSS, CLOSE, PASS, World, make_conveyor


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
    heat, glare = start.start[0].sum(0), start.sides[0]
    flat = (heat[:, None] * glare[0].sum(1)[:, None] * glare[1]).ravel()      # (heat, glare on side 1)
    gains = []
    for k in rng.choice(flat.size, 4000, p=flat / flat.sum()):
        h, g1 = np.unravel_index(k, glare[1].shape)
        b = copy.deepcopy(start)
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


@pytest.mark.parametrize("mean, spread", [(2.0, 1.5), (4.0, 2.0), (9.0, 3.0)])
def test_learns_how_warm_healthy_rollers_run_despite_faults_and_glare(mean, spread):
    conveyor, out = make_conveyor(70_100, world=World(healthy_mean=mean, healthy_sd=spread)), []
    result = active(conveyor, spare_seconds(1000), beliefs_out=out)
    assert out[0].normal == pytest.approx((mean, spread), abs=0.6)
    assert result["false_alarms"] < 15


def test_on_a_warm_site_learning_removes_most_false_alarms():
    learned = assumed = 0
    for seed in range(70_110, 70_113):
        world = World(healthy_mean=7.0, healthy_sd=3.0)
        learned += active(make_conveyor(seed, world=world), 369)["false_alarms"]
        assumed += active(make_conveyor(seed, world=world), 369, learn=False)["false_alarms"]
    assert learned < assumed / 3


def test_learning_changes_nothing_else_about_the_evidence():
    """Learning late must give the same beliefs as knowing the normal temperature all along."""
    late, known = Beliefs(3), None
    readings = [(0, 0, 9.0), (0, 1, 8.0), (1, 0, 30.0), (1, 1, 28.0), (2, 0, 7.0)]
    for i, side, value in readings:
        late.update(i, side, PASS, value)
    late.learn_normal()
    known = Beliefs(3, World(healthy_mean=late.normal[0], healthy_sd=late.normal[1]))
    for i, side, value in readings:
        known.update(i, side, PASS, value)
    assert np.allclose(late.p, known.p) and late.normal[0] > 4.5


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
