"""Keeping its place by the towers, with GPS drifting or gone."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from perception.tower_position import TowerPosition, find_towers
from simulation.cockpit.ideal_sensors import scan_around
from simulation.cockpit.layout import photo_site

SITE = photo_site(42)


def test_finds_the_towers_and_nothing_else():
    rng = np.random.default_rng(0)
    for pos in ((4, 0, 10), (30, -12, 4), (40, 10, 18), (10, 20, 14)):
        real = [np.array([t.x - pos[0], t.y - pos[1]]) for t in SITE.turbines]
        found = find_towers(scan_around(SITE, pos, 0.0, rng))
        assert len(found) >= sum(np.linalg.norm(r) < 30 for r in real) > 0
        assert all(min(np.linalg.norm(r - f) for r in real) < 0.3 for f in found)


def test_no_towers_in_an_empty_scan():
    for nothing in (np.inf, np.nan, 0.2, 10.0):           # the last: a wall all round
        assert len(find_towers(np.full(480 * 25, nothing))) == 0


def fly(wander, compass_off, towers=True):
    """Along a path near the turbines; the autopilot's position wanders off after 10 s."""
    rng, place, errors = np.random.default_rng(1), TowerPosition(), []
    for k in range(400):
        t = k * 0.1
        true = np.array([8 * math.sin(0.1 * t), 6 * math.sin(0.17 * t)])
        speed = np.array([0.8 * math.cos(0.1 * t), 1.02 * math.cos(0.17 * t)])
        lost = max(0.0, t - 10)
        at = place.step(t, true + np.array(wander) * lost, speed)
        if towers and k % 2 == 0:
            scan = scan_around(SITE, (*true, 9.0), 0.3, rng)
            place.add_scan(scan, t, 0.3 - compass_off * min(1.0, lost / 5), learn=lost == 0)
        errors.append(math.dist(at, true))
    return max(errors[100:])


def test_towers_correct_a_wandering_position():
    assert fly((0.3, -0.2), 0.0, towers=False) > 9
    assert fly((0.3, -0.2), 0.0) < 0.5


def test_towers_correct_the_compass_too():
    assert fly((0.1, 0.1), math.radians(4)) < 0.6


def test_learns_nothing_new_while_lost():
    place, rng = TowerPosition(), np.random.default_rng(0)
    place.step(0.0, (0, 0), (0, 0))
    place.add_scan(scan_around(SITE, (0, 0, 9), 0.0, rng), 0.0, 0.0, learn=False)
    assert place.towers == [] and place.fixed_at < 0
