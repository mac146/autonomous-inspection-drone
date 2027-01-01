"""Position without GPS, on simulated walks where the true path is known.

Skips itself where cpp/odometry is not built. With FAIL_IF_SKIPPED=1 that is a failure instead,
so an automatic check cannot pass by quietly testing nothing.
"""
import csv
import os

import numpy as np
import pytest

from cpp.odometry.bindings import (ESTIMATOR, LOST, STANDING, TRACKER, TRACKING, WAITING, Odometry,
                                   State, phone_config)
from cpp.odometry.measure import estimate, mark
from phone import track as tracking
from phone.simulate import Simulation


@pytest.fixture(autouse=True)
def built():
    if not (ESTIMATOR.exists() and TRACKER.exists()):
        message = "C++ not built, see cpp/odometry/README.md"
        pytest.fail(message) if os.environ.get("FAIL_IF_SKIPPED") == "1" else pytest.skip(message)


@pytest.fixture(scope="module")
def walk():
    """Half a lap with a phone full of errors, as a tracker would see it."""
    sim = Simulation(1, laps=0.5, time_offset=0.02, focal=0.04)
    return sim, list(sim.tracks())


def play(sim, tracks, motion=None, **settings):
    odometry = Odometry(phone_config(*sim.size, **settings))
    odometry.add_motion(sim.motion if motion is None else motion)
    return [odometry.add_picture(*picture) for picture in tracks]


def test_follows_the_walk_and_knows_how_sure_it_is(walk):
    sim, tracks = walk
    states, lost = estimate(sim, tracks)
    result = mark(sim, states)
    assert not lost
    assert result["drift"] < 2.5                     # % of the distance
    assert result["nees"] < 12                       # 3 is perfectly honest, hundreds is bragging
    blind, _ = estimate(sim, [(t, [], []) for t, _, _ in tracks])
    assert mark(sim, blind)["final"] > 10 * result["final"]       # the camera does the work


def test_finds_out_the_clock_difference_and_focal_length(walk):
    sim, tracks = walk
    last = estimate(sim, tracks)[0][-1]
    assert abs(last.time_offset - 0.02) < 0.006      # started from 0
    assert abs(last.focal / sim.focal - 1) < 0.015   # started 4% off


def test_standing_still_is_noticed_and_stays_put(walk):
    sim, tracks = walk
    results = play(sim, tracks)
    assert results[0] == (WAITING, None)
    status, last = results[-1]
    assert status == STANDING
    middle = results[-24][1]                         # 2 s earlier, also standing
    assert np.linalg.norm(last.array("position") - middle.array("position")) < 0.05


def test_phone_on_its_side():
    for hold in ("left", "right"):
        sim = Simulation(3, laps=0.4, hold=hold, size=(640, 360))
        states, lost = estimate(sim, sim.tracks())
        assert not lost and mark(sim, states)["drift"] < 4
        assert tracking.how_held(sim.motion, sim.size) == hold
    # A tall picture settles it, however the phone is tilted: seen on the first real recordings.
    assert tracking.how_held(sim.motion, (640, 1138)) == "upright"


def test_rates_of_a_real_phone():
    sim = Simulation(6, laps=0.5, motion_kept=0.8, picture_rate=9.7)
    assert len(sim.motion) / sim.walk.duration < 50
    states, lost = estimate(sim, sim.tracks())
    assert not lost and mark(sim, states)["drift"] < 2.5


def test_bad_data_never_crashes_it(walk):
    sim, tracks = walk
    nan, rng = float("nan"), np.random.default_rng(5)
    motion = sim.motion.copy()
    motion[rng.random(len(motion)) < 0.05, rng.integers(0, 7)] = nan
    motion = np.delete(motion, slice(900, 930), axis=0)            # half a second missing
    motion[100], motion[101] = motion[101].copy(), motion[100].copy()
    dirty = []
    for k, (t, ids, pixels) in enumerate(tracks):
        ids, pixels = list(ids), np.array(pixels)
        if k % 7 == 0:
            pixels[::5] = nan
        if k % 11 == 0:
            pixels[::6] = 1e300
        if k % 13 == 0:
            ids[:10] = ids[10:20]                                  # two points with one name
        if 150 < k < 158 or k % 29 == 0:
            ids, pixels = [], np.zeros((0, 2))                     # nothing seen
        dirty.append((nan if k % 31 == 0 else t, ids, pixels))
        if k % 17 == 0:
            dirty.append(dirty[-1])
    results = play(sim, dirty, motion)
    good = [state for _, state in results if state]
    assert all(status != LOST for status, _ in results)
    assert np.isfinite([(*s.position, *s.covariance) for s in good]).all()
    assert mark(sim, good)["final"] < 1.0


def test_nothing_at_all_is_survived():
    odometry = Odometry(phone_config(640, 1138))
    assert odometry.add_picture(1.0, [1], [[3, 3]]) == (WAITING, None)
    assert odometry.add_motion(np.full((5, 7), np.nan)) == 0
    assert odometry.add_picture(2.0, [], []) == (WAITING, None)
    with pytest.raises(ValueError):
        odometry.add_picture(3.0, [1, 2], [[3, 3]])
    with pytest.raises(ValueError):
        Odometry(phone_config(640, 1138, focal=float("nan")))
    with pytest.raises(KeyError):
        phone_config(640, 1138, focall=3)


def test_says_when_it_was_moving_at_the_start(walk):
    sim, tracks = walk
    begin = sim.start + sim.walk.still + 2           # throw the resting part away
    moving = sim.motion[sim.motion[:, 0] > begin]
    results = play(sim, [t for t in tracks if t[0] > begin], moving)
    assert results[-1][0] in (TRACKING, STANDING) and not results[-1][1].started_still


def write_short_recording(folder, **changes):
    sim = Simulation(4, laps=0.3, still=3, hold="left", size=(640, 360))    # a third of the work
    sim.write(folder, **changes)
    return sim


def test_recording_to_report(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "walk"
    write_short_recording(folder)
    with open(folder / "motion.csv", "a") as file:   # a torn last line, as after a pulled cable
        file.write("123.4,0.1,9")
    (folder / "frames" / "000050.jpg").write_bytes(b"\xff\xd8 broken")
    monkeypatch.setattr("sys.argv", ["track", str(folder)])
    tracking.main()
    said = capsys.readouterr().out
    assert "1 pictures could not be read" in said and "Start to end" in said
    rows = tracking.read_numbers(folder / "track.csv", len(tracking.COLUMNS))
    off = np.linalg.norm(rows[:, 1:4] - tracking.read_truth(folder, rows, 0), axis=1)
    assert len(rows) > 50 and off[-1] < 0.05 * tracking.measure(rows)["distance"]
    page = (folder / "report.html").read_text(encoding="utf-8")
    assert "http" not in page and "could not be read" in page and "__" not in page

    # Clocks days apart, as on the first real phone; and no truth file, which it must not need.
    (folder / "truth.csv").unlink()
    motion = tracking.read_numbers(folder / "motion.csv", 7)
    motion[:, 0] += 831626.44
    with open(folder / "motion.csv", "w", newline="") as file:
        csv.writer(file).writerows([["seconds"]] + motion.tolist())
    again, _, warnings = tracking.track(folder)
    assert any("clocks were" in w for w in warnings)
    assert np.linalg.norm(again[-1, 1:4] - rows[-1, 1:4]) < 0.3

    # In the dark nothing can be followed, and then there must be no path at all.
    import cv2
    for file in sorted((folder / "frames").iterdir()):
        cv2.imwrite(str(file), np.random.default_rng(1).integers(0, 9, (360, 640)).astype(np.uint8))
    with pytest.raises(SystemExit, match="cannot be used.*clocks"):
        tracking.main()
    motion[:, 0] -= 831626.44
    with open(folder / "motion.csv", "w", newline="") as file:
        csv.writer(file).writerows(motion.tolist())
    with pytest.raises(SystemExit, match="cannot be used"):
        tracking.main()
    page = (folder / "report.html").read_text(encoding="utf-8")
    assert "Too dark" in page and "cannot be used" in page and "<svg" not in page
    assert not (folder / "track.csv").exists()


def test_refuses_to_call_nonsense_a_result():
    """As in the first real recording: 277 m in a small room, unsure by 64 m, 3 of 4 points refused."""
    rows = np.zeros((100, len(tracking.COLUMNS)))
    rows[:, 0] = np.arange(100) / 2
    rows[:, 1] = np.linspace(0, 20, 100)
    rows[:, 5:8] = 0.1
    state = State(used=900, rejected=20)
    assert tracking.unusable(rows, state) is None
    assert "contradict" in tracking.unusable(rows, State(used=367, rejected=1066))
    unsure, fast = rows.copy(), rows.copy()
    unsure[50:, 5] = 64
    fast[:, 1] *= 14
    assert "unsure" in tracking.unusable(unsure, state)
    assert "faster" in tracking.unusable(fast, state)
    assert tracking.unusable(rows[:0], None)


def test_same_files_as_the_recorder(tmp_path):
    """The simulator must write what phone/server.py writes, or none of this says anything."""
    from phone.server import MOTION, Recording
    write_short_recording(tmp_path / "pretend", seconds=0.5)
    real = Recording(tmp_path)
    real.add_frame(1.0, b"\xff\xd8")
    real.add_motion([[1.0] * 7])
    real.close({"width": 640, "height": 360})
    for name in ("frames.csv", "motion.csv"):
        heads = [next(csv.reader(open(f / name))) for f in (tmp_path / "pretend", real.folder)]
        assert heads[0] == heads[1]
    assert heads[0] == MOTION
    assert (tmp_path / "pretend" / "frames" / "000000.jpg").read_bytes()[:2] == b"\xff\xd8"
    assert (real.folder / "frames" / "000000.jpg").exists()
    import json
    infos = [json.loads((f / "info.json").read_text()) for f in (tmp_path / "pretend", real.folder)]
    assert set(infos[1]) <= set(infos[0])
