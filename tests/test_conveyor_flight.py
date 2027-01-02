"""The flown conveyor mission: reading pictures, keeping clear, and choosing where to return.

The thermal pictures here are drawn with numpy, so this runs without Gazebo and PX4.
"""
import math
import random

import numpy as np
import pytest

from conveyor import thermal
from conveyor.count import match
from conveyor.layout import (
    BEARING_Y, BEARING_Z, BELT_BEFORE, BELT_Y, KEEP_OUT, LENGTH_M, ROLLERS, START_X, boxes, nearest, roller_x)
from conveyor.pilot import ConveyorPilot, Place, limit_velocity
from conveyor.render import HEIGHT, WIDTH
from conveyor.site import World, make_conveyor
from simulation.cockpit.control import MAX_SPEED
from simulation.cockpit.layout import PAD

BACKGROUND = 296.0
ROWS, COLUMNS = np.mgrid[:HEIGHT, :WIDTH]


def picture(pilot, conveyor, true_pos, heading=0.0, rise=0.0):
    """What the thermal camera sees from true_pos: one warm disc per roller end.
    heading: how far the drone is turned from where it believes it points, in radians.
    rise: how much higher it is than it believes, in metres."""
    (cx, cy, cz), _, down, distance = pilot.camera(
        (*true_pos[:2], true_pos[2] - rise + pilot.lift))      # the camera is aimed from there
    cz += rise - pilot.lift
    expected = distance
    s = -1 if pilot.side == 0 else 1
    distance = math.hypot(s * (cy - BELT_Y) - BEARING_Y, cz - BEARING_Z)
    middle = HEIGHT / 2 + (rise - pilot.lift) * math.cos(down) / expected * thermal.FOCAL
    cx -= thermal.along(pilot.side) * distance * heading
    image = np.full((HEIGHT, WIDTH), BACKGROUND)
    rows, columns = ROWS, COLUMNS
    along_belt = cx + thermal.along(pilot.side) * (columns - WIDTH / 2) * distance / thermal.FOCAL
    belt = (along_belt > START_X - BELT_BEFORE) & (np.abs(rows - middle + 0.215 / distance * thermal.FOCAL)
                                                   < 0.425 / distance * thermal.FOCAL)
    image[belt] = BACKGROUND + 2                 # the belt: 0.64 m above the rollers to 0.21 below
    for i in range(len(conveyor)):
        column = WIDTH / 2 + thermal.along(pilot.side) * (roller_x(i) - cx) / distance * thermal.FOCAL
        if -50 < column < WIDTH + 50:
            radius = 0.09 / distance * thermal.FOCAL
            near = (slice(max(0, int(middle - radius)), max(0, int(middle + radius)) + 2),
                    slice(max(0, int(column - radius)), max(0, int(column + radius) + 2)))
            disc = np.hypot(rows[near] - middle, columns[near] - column) < radius
            image[near][disc] = BACKGROUND + 2 + conveyor.heat[i] + conveyor.glare[i, pilot.side]
    return image


def fly(seed=5, map_error=(0.4, -0.3), site=World(fault_rate=0.1), late=0.0, seconds=600,
        drift=0.0, heading=0.0, rise=lambda t: 0.0):
    """A whole mission with a simple drone that follows its orders a little late, in gusts."""
    conveyor, rng = make_conveyor(seed, LENGTH_M, site), random.Random(seed)
    events = []
    pilot = ConveyorPilot((START_X + map_error[0], BELT_Y + map_error[1]),
                          on_event=lambda kind, text: events.append(text))
    image_rng = np.random.default_rng(seed)
    pos, vel, t, closest, path = list(PAD), [0.0] * 3, 0.0, math.inf, []
    yaw, turning_while_reading = 0.0, 0
    while not pilot.done and t < seconds:
        command = pilot.step(0.05, t, (pos[0] + drift, pos[1], pos[2] - rise(t)), yaw)
        yaw += command[3] * 0.05
        turning_while_reading += abs(command[3]) > 0.1 and pilot.phase in ("OUT", "BACK", "LOOK")
        path.append(tuple(pos))
        if len(path) % 4 == 0:                   # the picture shows where it was `late` ago
            shown = path[max(0, len(path) - 1 - round(late / 0.05))]
            pilot.picture(picture(
                pilot, conveyor, shown, heading(t) if callable(heading) else heading, rise(t))
                          + image_rng.normal(0, 0.05, (HEIGHT, WIDTH)), t)
        vel = [v + (c - v) * 0.15 for v, c in zip(vel, command)]
        pos = [p + (v + rng.gauss(0, 0.3)) * 0.05 for p, v in zip(pos, vel)]
        closest, t = min(closest, nearest(pos, boxes())[0]), t + 0.05
    pilot.turning_while_reading = turning_while_reading
    return pilot, conveyor, closest, pos, events


@pytest.fixture(scope="module")
def flown():
    return fly()


def test_reads_every_roller_from_both_sides_and_gets_their_temperatures_right(flown):
    pilot, conveyor, *_ = flown
    assert len(pilot.readings) == 2 * ROLLERS
    errors = [value - conveyor.heat[i] - conveyor.glare[i, side]
              for (i, side), value in pilot.readings.items()]
    assert np.std(errors) < 1.0                  # one roller mistaken for the next would show


def test_finds_clear_faults_comes_home_and_keeps_its_distance(flown):
    pilot, conveyor, closest, pos, _ = flown
    clear = set(np.flatnonzero(conveyor.fault & (conveyor.heat > 14)))
    assert clear and clear <= set(pilot.reported)
    assert pilot.done and math.hypot(pos[0], pos[1]) < 1.0
    assert closest > 1.5


def test_returns_only_to_doubtful_rollers_and_within_its_time(flown):
    pilot, conveyor, *_ = flown
    assert 0 < len(pilot.looks) < 15 and pilot.used < pilot.budget + 30
    assert all(k["pictures"] >= 5 for k in pilot.looks)
    # The same view of the same roller is never paid for twice.
    assert len({(k["roller"], k["look"]) for k in pilot.looks}) == len(pilot.looks)
    for k in pilot.looks:
        true = conveyor.heat[k["roller"]] + conveyor.glare[k["roller"], k["side"]]
        assert k["reading"] == pytest.approx(true, abs=3.0)


def test_never_turns_while_it_reads_rollers(flown):
    """The heading estimate lags in a turn, which swings the camera along the belt."""
    assert flown[0].turning_while_reading == 0


def test_late_pictures_do_not_shift_it_to_the_next_roller():
    pilot, conveyor, *_ = fly(seed=6, map_error=(-0.45, 0.2), late=0.15)
    errors = [value - conveyor.heat[i] - conveyor.glare[i, side]
              for (i, side), value in pilot.readings.items()]
    assert np.std(errors) < 1.0


@pytest.mark.parametrize("map_error, drift", [(-0.45, 0.7), (0.45, -0.7)])
def test_is_not_one_roller_off_when_map_and_position_are_both_wrong(map_error, drift):
    """Together they are off by more than half the distance between two rollers."""
    pilot, conveyor, *_ = fly(seed=7, map_error=(map_error, 0.1), drift=drift, late=0.15)
    errors = [value - conveyor.heat[i] - conveyor.glare[i, side]
              for (i, side), value in pilot.readings.items()]
    assert len(errors) == 2 * ROLLERS and np.std(errors) < 1.0


@pytest.mark.parametrize("seed, heading", [(5, 0.06), (6, -0.06), (8, 0.045), (9, -0.05), (10, 0.0)])
def test_a_wrong_heading_does_not_make_the_way_back_one_roller_off(seed, heading):
    """Seen in flight: it moves the view one way on the first pass and the other way on the second,
    together by more than half the distance between two rollers."""
    pilot, conveyor, *_ = fly(seed=seed, heading=heading, late=0.12)
    for side in (0, 1):
        errors = [value - conveyor.heat[i] - conveyor.glare[i, side]
                  for (i, s), value in pilot.readings.items() if s == side]
        assert len(errors) == ROLLERS and np.std(errors) < 1.0
    for k in pilot.looks:
        true = conveyor.heat[k["roller"]] + conveyor.glare[k["roller"], k["side"]]
        assert k["reading"] == pytest.approx(true, abs=3.0)


def measured_heading(t):
    """Of a real PX4 flight: 11 degrees off until it moves, then wandering."""
    return math.radians(np.interp(t, [9, 15, 29, 33, 60, 66, 78, 84, 96, 111, 120, 129, 144, 156],
                                  [5.6, 11.4, 11, 3.2, 2.5, -0.6, 0.5, 1.6, -0.9, -2, -2.4, -1.4, -1.7, 0.4]))


@pytest.mark.parametrize("seed", [5, 11, 12])
def test_keeps_count_and_looks_at_the_right_roller_with_a_wandering_heading(seed):
    pilot, conveyor, *_, events = fly(seed=seed, heading=measured_heading, late=0.12)
    errors = [value - conveyor.heat[i] - conveyor.glare[i, side]
              for (i, side), value in pilot.readings.items()]
    assert len(errors) == 2 * ROLLERS and np.std(errors) < 1.0
    assert sum("Counting again" in e for e in events) <= 1
    for k in pilot.looks:
        true = conveyor.heat[k["roller"]] + conveyor.glare[k["roller"], k["side"]]
        assert k["reading"] == pytest.approx(true, abs=3.0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_still_sees_the_rollers_when_its_height_is_a_metre_wrong(sign):
    """Seen in flight: on the way back every roller read as warm as the belt, and none was found."""
    pilot, conveyor, closest, *_ = fly(seed=11, rise=lambda t: sign * min(1.0, t / 60))
    for side in (0, 1):
        errors = [value - conveyor.heat[i] - conveyor.glare[i, side]
                  for (i, s), value in pilot.readings.items() if s == side]
        assert len(errors) == ROLLERS and np.std(errors) < 1.0
    assert pilot.lift == pytest.approx(sign, abs=0.25) and closest > 1.5


def test_place_tells_a_wrong_map_from_late_pictures():
    place, rng = Place(), np.random.default_rng(1)
    for k, speed in enumerate([0.0] * 15 + [2.0] * 5 + [4.0] * 100 + [-4.0] * 100):
        off = 0.9 - 0.1 * speed + rng.normal(0, 0.05)
        place.seen(off if k < 15 else math.remainder(off, 1.5), speed, unique=k < 15)
    assert place.state[:2] == pytest.approx((0.9, -0.1), abs=0.03)


def test_slip_is_read_from_the_spacing_of_the_rollers_even_with_one_very_hot():
    x = np.linspace(20, 27, 319)
    profile = np.zeros_like(x)
    for i in range(6):
        profile[np.abs(x - (START_X + 0.4 + (8 + i) * 1.5)) < 0.08] = 60.0 if i == 2 else 4.0
    off, clear = thermal.slip(profile, x, START_X)
    assert off == pytest.approx(0.4, abs=0.05) and clear > 0.3


@pytest.mark.parametrize("speed", [0.0, 4.0])
@pytest.mark.parametrize("camera_x", [6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 60.0, 95.0])
def test_place_stays_right_wherever_along_the_belt_it_looks(camera_x, speed):
    """Near the ends only part of the view is belt; that must not look like a shift."""
    pilot, conveyor = ConveyorPilot((START_X, BELT_Y)), make_conveyor(3, LENGTH_M)
    pilot.phase, pilot.anchored = "OUT", True
    pilot.place.sure = np.diag([0.1 ** 2, 0.02 ** 2, 0.001 ** 2])
    _, y, z = pilot.station(0, 0)
    for k in range(30):
        pos = (camera_x + 0.1 * speed * k / 30, y, z)
        pilot._trail.append((k * 0.1, pos, 0, "OUT", speed, 0.0))
        pilot.picture(picture(pilot, conveyor, pos), k * 0.1)
    assert abs(pilot.place.shift(speed, pilot._arm(0, False))) < 0.15


@pytest.mark.parametrize("seed", range(5))
def test_no_command_however_wrong_flies_it_into_the_conveyor(seed):
    rng, solid = random.Random(seed), boxes()
    pos = [rng.uniform(0, 100), rng.choice((2.0, 20.0)), rng.uniform(0.5, 6)]
    for _ in range(600):
        aim = [rng.uniform(0, 100), BELT_Y, rng.uniform(0, 1)]
        wanted = [9 * (a - p) for a, p in zip(aim, pos)]
        vel, _ = limit_velocity(pos, wanted, solid)
        assert math.hypot(vel[0], vel[1]) <= MAX_SPEED + 1e-6
        pos = [p + v * 0.05 for p, v in zip(pos, vel)]
        assert nearest(pos, solid)[0] > KEEP_OUT - 0.05


def test_backs_out_when_blown_inside_the_limit_and_stops_on_bad_numbers():
    inside = (50.0, BELT_Y - 1.9, 1.0)           # 1.05 m from the belt frame
    vel, warning = limit_velocity(inside, (0.0, 0.0, 0.0), boxes())
    assert vel[1] < -0.3 and warning
    assert limit_velocity((math.nan, 0, 5), (1, 0, 0), boxes())[0] == (0.0, 0.0, 0.0)


def test_every_way_over_the_belt_is_high_enough():
    pilot = ConveyorPilot((START_X, BELT_Y))
    for x in (START_X, START_X + 40, START_X + LENGTH_M + 0.5):
        a, b = pilot.station(x, 0), pilot.station(x, 1)
        for k in np.linspace(0, 1, 50):
            assert nearest([p + (q - p) * k for p, q in zip(a, b)], boxes())[0] > KEEP_OUT + 0.5


def test_without_pictures_it_still_comes_home():
    pilot = ConveyorPilot((START_X, BELT_Y))
    pos, t = list(PAD), 0.0
    while not pilot.done and t < 400:
        pos = [p + v * 0.05 for p, v in zip(pos, pilot.step(0.05, t, tuple(pos), 0.0))]
        t += 0.05
    assert pilot.done and pilot.reported == []


def test_goes_home_without_closer_looks_when_the_battery_is_low():
    pilot = ConveyorPilot((START_X, BELT_Y))
    pilot.pos = (90.0, 19.0, 5.0)
    assert pilot.spare == pilot.budget
    pilot.energy_wh = 0.15 * 18 + 0.8
    assert pilot.spare < 10


def test_something_like_a_belt_start_halfway_along_does_not_move_the_rollers(monkeypatch):
    """Seen in flight: the rollers jumped tens of metres and it waited at the fence for them."""
    pilot, conveyor = ConveyorPilot((START_X, BELT_Y)), make_conveyor(3, LENGTH_M)
    pilot.phase, pilot.anchored = "OUT", True
    monkeypatch.setattr(thermal, "belt_start", lambda profile, x: 60.0)
    _, y, z = pilot.station(0, 0)
    for k in range(10):
        pilot._trail.append((k * 0.1, (60.0, y, z), 0, "OUT", 0.0, 0.0))
        pilot.picture(picture(pilot, conveyor, (60.0, y, z)), k * 0.1)
    assert abs(pilot.place.shift(0.0)) < 0.3


@pytest.mark.parametrize("wrong", [-40.0, 40.0])
def test_a_pass_ends_at_the_end_of_the_belt_wherever_it_thinks_the_rollers_are(wrong):
    pilot = ConveyorPilot((START_X, BELT_Y))
    pos, t = list(PAD), 0.0
    while not pilot.done and t < 400:
        pilot.place.state = np.array([wrong, 0.0, 0.0])
        pos = [p + v * 0.05 for p, v in zip(pos, pilot.step(0.05, t, tuple(pos), 0.0))]
        t += 0.05
    assert pilot.done


def test_counting_finds_the_shift_and_where_it_changed():
    first = make_conveyor(5, LENGTH_M, World(fault_rate=0.08)).heat
    noise = np.random.default_rng(2).normal(0, 1.4, ROLLERS)
    order = range(ROLLERS - 2, 1, -1)            # labels; the first 25 are one roller off
    second = [(i, first[i + (n < 25)] + noise[i]) for n, i in enumerate(order)]
    shifts, sure = match(first, second)
    wrong = sum(k != (n < 25) for n, k in enumerate(shifts))
    assert sure > 0.99 and wrong <= 3
    assert match(first, []) == ([], 0.0)
