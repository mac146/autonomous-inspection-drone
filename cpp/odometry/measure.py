"""Marks the odometry on simulated walks.

    python3 -m cpp.odometry.measure                   a quick look, on walks used for developing
    python3 -m cpp.odometry.measure --publish points      recorded_results/odometry_points.json
    python3 -m cpp.odometry.measure --publish pictures    recorded_results/odometry_pictures.json

Seeds below 1000 are for developing. The published seeds were fixed beforehand and never used
to choose a setting.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from cpp.odometry.bindings import LOST, Odometry, phone_config
from phone.simulate import Simulation, same_heading

POINT_SEEDS, LONG_SEEDS, PICTURE_SEEDS = range(1000, 1030), range(1100, 1120), range(2000, 2020)
RESULTS = Path(__file__).resolve().parents[2] / "recorded_results"

# What the filter normally works out about the phone by itself. 0 makes it trust the settings.
FIXED_FOCAL, FIXED_CLOCK = {"focal_sd": 0}, {"time_offset_sd": 0}
FIXED_ALL = {name: 0 for name in ("focal_sd", "time_offset_sd", "centre_sd", "distortion_sd",
                                  "readout_sd", "mount_sd", "gyro_lag_sd")}
# name: (errors pinned in the simulated phone, settings of the filter, how points are followed)
CASES = {
    "normal": ({}, {}, {}),
    "motion sensors only": ({}, {}, None),
    "learns nothing about the phone": ({}, FIXED_ALL, {}),
    "focal 5% longer": ({"focal": 0.05}, {}, {}),
    "focal 5% longer, not learned": ({"focal": 0.05}, FIXED_FOCAL, {}),
    "focal 5% shorter": ({"focal": -0.05}, {}, {}),
    "focal 5% shorter, not learned": ({"focal": -0.05}, FIXED_FOCAL, {}),
    "clock 30 ms ahead": ({"time_offset": 0.03}, {}, {}),
    "clock 30 ms ahead, not learned": ({"time_offset": 0.03}, FIXED_CLOCK, {}),
    "clock 30 ms behind": ({"time_offset": -0.03}, {}, {}),
    "clock 30 ms behind, not learned": ({"time_offset": -0.03}, FIXED_CLOCK, {}),
    "15% wrong points": ({}, {}, {"outliers": 0.15}),
    "only 30 points": ({}, {}, {"wanted": 30}),
}


def estimate(sim, tracks, **settings):
    """Runs the filter. Returns the states it gave, in order, and whether it got lost."""
    odometry = Odometry(phone_config(*sim.size, sim.hold, **settings))
    odometry.add_motion(sim.motion)
    states, status = [], None
    for stamp, ids, pixels in tracks:
        status, state = odometry.add_picture(stamp, ids, pixels)
        if state:
            states.append(state)
    return states, status == LOST


def line_up(got_r, got_p, true_r, true_p):
    """Puts the truth on the estimate's starting point and heading, which were free to choose."""
    spin = same_heading(got_r, true_r[0])
    return spin @ true_r, (true_p - true_p[0]) @ spin.T + got_p


def mark(sim, states):
    """Compares with the truth."""
    times = np.array([s.time for s in states])
    got_p = np.array([s.position for s in states])
    got_r = np.array([s.rotation for s in states]).reshape(-1, 3, 3)
    cov = np.array([s.covariance for s in states]).reshape(-1, 6, 6)
    true_r, true_p = line_up(got_r[0], got_p[0], *sim.truth(times))
    off = true_p - got_p
    error = np.linalg.norm(off, axis=1)
    d = true_r @ np.swapaxes(got_r, 1, 2)
    turned = 0.5 * np.stack([d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0],
                             d[:, 1, 0] - d[:, 0, 1]], axis=1)
    distance = path_length(sim, times)
    # NEES: the squared error divided by what the filter expected. Honest is 3 for a position.
    nees = np.einsum("ni,nij,nj->n", off, np.linalg.inv(cov[:, 3:, 3:] + 1e-9 * np.eye(3)), off)
    walking = times > sim.start + sim.walk.still + 3
    seconds = times - times[0]
    return dict(distance=distance, final=error[-1], drift=100 * error[-1] / distance,
                rms=np.sqrt((error ** 2).mean()), heading=abs(np.degrees(turned[-1, 2])),
                nees=nees[walking].mean(), heading_nees=turned[-1, 2] ** 2 / cov[-1, 2, 2],
                curve=[np.interp(t, seconds, error) for t in range(0, int(seconds[-1]) + 1, 5)])


def path_length(sim, times):
    """Distance walked, in half-second steps, without the bobbing up and down."""
    _, p = sim.truth(np.arange(times[0], times[-1], 0.5))
    return np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()


def camera_only(sim, tracks):
    """The textbook way without motion sensors: two views at a time, chained together.

    One camera cannot tell a big step from a small one, so this is told the true length of every
    step and the true focal length. The filter above gets neither.
    """
    import cv2
    rotation, place, chain, last = np.eye(3), np.zeros(3), [], None
    for stamp, ids, pixels in tracks[::6]:                         # every half second
        now = dict(zip(ids, pixels))
        t = stamp + sim.errors.time_offset
        if last:
            both = [i for i in now if i in last[1]]
            a, b = (np.array([view[i] for i in both]).reshape(-1, 2) for view in (last[1], now))
            step = np.linalg.norm(np.diff(sim.truth([last[0], t])[1], axis=0))
            if len(both) >= 8 and step > 0.05:
                k = np.array([[sim.focal, 0, sim.centre[0]], [0, sim.focal, sim.centre[1]], [0, 0, 1]])
                e, good = cv2.findEssentialMat(a, b, k, cv2.RANSAC, 0.999, 1.5)
                if e is not None and e.shape == (3, 3):
                    _, r, move, _ = cv2.recoverPose(e, a, b, k, mask=good)
                    place = place - rotation @ r.T @ move[:, 0] * step
                    rotation = rotation @ r.T
        chain.append((t, place))
        last = (t, now)
    times, got = np.array([c[0] for c in chain]), np.array([c[1] for c in chain])
    true_r, true_p = sim.truth(times)
    first = true_r[0] @ sim.mount                                  # starts with the true direction
    error = np.linalg.norm(got @ first.T + true_p[0] - true_p, axis=1)
    distance = path_length(sim, times)
    return dict(distance=distance, final=error[-1], drift=100 * error[-1] / distance,
                rms=np.sqrt((error ** 2).mean()))


def run_filter(sim, tracks, seed, **settings):
    states, lost = estimate(sim, tracks, **settings)
    if lost or not states:
        return dict(seed=seed, lost=True)
    last, e = states[-1], sim.errors
    return dict(seed=seed, lost=False, **mark(sim, states),
                focal_error=100 * (last.focal / sim.focal - 1),
                clock_error=1000 * (last.time_offset - e.time_offset),
                rejected=100 * last.rejected / max(1, last.used + last.rejected))


def one_walk(seed, case="normal", laps=1):
    errors, settings, follow = CASES[case]
    sim = Simulation(seed, laps=laps, **errors)
    tracks = [(t, [], []) for t in sim.picture_times] if follow is None else list(sim.tracks(**follow))
    return run_filter(sim, tracks, seed, **settings)


def one_camera_walk(seed):
    sim = Simulation(seed)
    return dict(seed=seed, lost=False, **camera_only(sim, list(sim.tracks())))


def one_recording(seed):
    """All the way from JPEG files, through the same steps as phone/track.py."""
    from cpp.odometry.bindings import State
    from phone import track
    sim = Simulation(seed)
    with tempfile.TemporaryDirectory(prefix="odometry_") as folder:
        sim.write(folder)
        kept = []
        real = Odometry.add_picture

        def remember(self, *args):                                 # keep every state for marking
            status, state = real(self, *args)
            if state:
                kept.append(State.from_buffer_copy(state))
            return status, state
        Odometry.add_picture = remember
        try:
            rows, state, warnings = track.track(folder)
        finally:
            Odometry.add_picture = real
    if state is None or any("broke down" in w for w in warnings):
        return dict(seed=seed, lost=True, warnings=warnings)
    numbers = track.measure(rows)
    return dict(seed=seed, lost=False, **mark(sim, kept), gap=numbers["gap"], gap_percent=numbers["drift"],
                focal_error=100 * (state.focal / sim.focal - 1),
                clock_error=1000 * (state.time_offset - sim.errors.time_offset),
                rejected=100 * state.rejected / max(1, state.used + state.rejected), warnings=warnings)


def summary(rows):
    good = [r for r in rows if not r["lost"]]
    out = dict(walks=len(rows), lost=len(rows) - len(good))
    of = lambda k: np.array([r[k] for r in good])                  # noqa: E731
    if good:
        out.update(distance=np.median(of("distance")), drift_median=np.median(of("drift")),
                   drift_p90=np.percentile(of("drift"), 90), drift_worst=of("drift").max(),
                   rms_median=np.median(of("rms")))
    if good and "nees" in good[0]:
        seconds = min(len(r["curve"]) for r in good)
        out.update(heading_median=np.median(of("heading")), nees_mean=of("nees").mean(),
                   nees_median=np.median(of("nees")), heading_nees_mean=of("heading_nees").mean(),
                   focal_error=np.median(abs(of("focal_error"))),
                   clock_error=np.median(abs(of("clock_error"))), rejected=of("rejected").mean(),
                   error_every_5_s=np.median([r["curve"][:seconds] for r in good], axis=0).tolist())
    return rounded(out)


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 3) if isinstance(value, (float, np.floating)) else value


def show(name, s):
    print(f"{name:34}", {k: v for k, v in s.items() if k != "error_every_5_s"}, flush=True)


def publish(pool, what):
    out = {"note": "Simulated walks only; see cpp/odometry/README.md", "cases": {}, "walks": {}}
    if what == "points":
        jobs = {name: (partial(one_walk, case=name), POINT_SEEDS) for name in CASES}
        jobs["camera only, told every step length"] = (one_camera_walk, POINT_SEEDS)
        jobs["three laps"] = (partial(one_walk, laps=3), LONG_SEEDS)
    else:
        jobs = {"pictures": (one_recording, PICTURE_SEEDS)}
    for name, (job, seeds) in jobs.items():
        rows = list(pool.map(job, seeds))
        out["cases"][name], out["walks"][name] = summary(rows), rounded(rows)
        show(name, out["cases"][name])
    out["walks"] = {k: v for k, v in out["walks"].items() if k in ("normal", "pictures", "three laps")}
    (RESULTS / f"odometry_{what}.json").write_text(json.dumps(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--publish", choices=["points", "pictures"])
    ap.add_argument("--walks", type=int, default=6)
    ap.add_argument("--case", choices=CASES, default="normal")
    args = ap.parse_args()
    with ProcessPoolExecutor(3) as pool:
        if args.publish:
            return publish(pool, args.publish)
        rows = list(pool.map(partial(one_walk, case=args.case), range(args.walks)))
        for r in rounded(rows):
            print({k: v for k, v in r.items() if k != "curve"})
        show(args.case, summary(rows))


if __name__ == "__main__":
    main()
