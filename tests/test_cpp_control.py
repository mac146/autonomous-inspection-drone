"""The C++ safety code must do exactly what the Python does."""
import itertools
import math
import os
import random

import pytest

from cpp import flight_safety as cpp
from simulation.cockpit import geometry as g
from simulation.cockpit.control import limit_velocity
from simulation.cockpit.layout import Turbine

# With FAIL_IF_SKIPPED set, as on GitHub, a missing library is a failure and not a skip.
pytestmark = pytest.mark.skipif(not cpp.LIBRARY.exists() and os.environ.get("FAIL_IF_SKIPPED") != "1",
                                reason="C++ not built, see cpp/README.md")
TOLERANCE = 1e-9
STATES = 30_000


def random_site(rng):
    """1 to 6 turbines, sometimes close enough for their keep-outs to overlap."""
    return [Turbine(f"T{i}", rng.uniform(5, 40), rng.uniform(-40, 40))
            for i in range(rng.randint(1, 6))]


def random_place(rng, site):
    """Anywhere; near or inside a keep-out; or exactly on a fence, floor or height limit."""
    t, kind = rng.choice(site), rng.random()
    if kind < 0.4:
        p = [rng.uniform(-20, 50), rng.uniform(-50, 50), rng.uniform(0, 32)]
    else:
        p = [t.x + rng.uniform(-6, 6), t.y + rng.uniform(-12, 12), rng.uniform(0, 32)]
    if kind > 0.9:
        axis, values = rng.choice([(0, (-15.0, 45.0)), (1, (-45.0, 45.0)),
                                   (2, (0.35, 30.0, g.ROTOR_Z))])
        p[axis] = rng.choice(values)
    if kind > 0.99:
        p[:2] = t.x, t.y                     # dead centre, where "away" has no direction
    return tuple(p)


def close(a, b):
    return all(abs(p - q) <= TOLERANCE for p, q in zip(a, b))


def test_limited_speed_is_the_same():
    rng, warnings = random.Random(1), set()
    for _ in range(STATES):
        site = random_site(rng)
        pos = random_place(rng, site)
        vel = tuple(rng.uniform(-6, 6) for _ in range(3))
        want, want_warning = limit_velocity(pos, vel, site)
        got, got_warning = cpp.SafetyLimits(len(site)).limit_velocity(pos, vel, site)
        assert close(got, want) and got_warning == want_warning, (pos, vel, site)
        warnings.add(want_warning)
    assert warnings == set(cpp.WARNINGS)     # every branch was really visited


def path_length(pos, target, corner, t):
    """Shortest open way that starts with this corner: for judging ties."""
    a, b, z = pos[:2], target[:2], max(pos[2], target[2])
    near = min(g.clearance(*a, t, z)[0], g.clearance(*b, t, z)[0])
    limit = min(0.3, near - 0.05)
    cx, cy, half, radius = g.shape(t, z)
    off = radius + g.CORNER
    corners = [(cx + i * off, cy + j * (half + off)) for i in (-1, 1) for j in (-1, 1)]
    for count in (1, 2, 3):
        lengths = [sum(math.dist(p, q) for p, q in zip(path, path[1:]))
                   for via in itertools.permutations(corners, count)
                   for path in [[a, *via, b]] if math.dist(via[0], corner) < 1e-6
                   and all(g._open(p, q, t, z, limit) for p, q in zip(path, path[1:]))]
        if lengths:
            return min(lengths)
    return math.inf


def test_route_is_the_same():
    rng, detours = random.Random(2), 0
    for _ in range(STATES):
        site = random_site(rng)
        pos, target = random_place(rng, site), random_place(rng, site)
        want = g.route_around(pos, target, site)
        got = cpp.SafetyLimits(len(site)).route_around(pos, target, site)
        assert close(got, want), (pos, target, site, want, got)
        detours += want != target
    assert detours > STATES / 20


def test_when_left_and_right_are_equally_long_either_is_allowed():
    """Straight through the middle, both ways round tie, and the last rounded digit decides."""
    rng = random.Random(3)
    for _ in range(500):
        t = Turbine("T", rng.uniform(5, 40), rng.uniform(-40, 40))
        z = rng.uniform(1, 28)
        pos, target = (t.x - rng.uniform(6, 15), t.y, z), (t.x + rng.uniform(6, 15), t.y, z)
        want = g.route_around(pos, target, [t])
        got = cpp.SafetyLimits(1).route_around(pos, target, [t])
        if not close(got, want):
            assert abs(path_length(pos, target, got[:2], t)
                       - path_length(pos, target, want[:2], t)) <= TOLERANCE


def test_bad_numbers_and_wrong_sizes_are_refused():
    site = [Turbine("T", 18.0, 0.0)]
    safety = cpp.SafetyLimits(1)
    for bad in (math.nan, math.inf, 1e6):
        with pytest.raises(ValueError):
            safety.limit_velocity((0, 0, 5), (bad, 0, 0), site)
        with pytest.raises(ValueError):
            safety.route_around((bad, 0, 5), (30, 0, 5), site)
    with pytest.raises(ValueError):
        safety.limit_velocity((0, 0, 5), (1, 0, 0), site * 2)
    assert safety.limit_velocity((0, 0, 5), (1, 0, 0), site) == ((1.0, 0.0, 0.0), None)
