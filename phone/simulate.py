"""A pretend phone: walks loops in a pretend room and writes what phone/server.py would write.

    python -m phone.simulate --out recordings/practice --seed 1

The point is that here the true path is known (truth.csv), so position estimates can be marked.
Nothing that estimates positions may read that file; phone/track.py only uses it for its report.

The errors are those expected of a real phone: biased and noisy sensors that Chrome rounds to
0.1 m/s^2 and 0.1 degrees/s (seen on a Redmi Note 8 too), clocks that disagree, a camera that reads its rows one after the other, a lens and a mounting known only roughly.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cpp.odometry.bindings import FOCAL_PER_LONG_SIDE, MOUNTS

GRAVITY = np.array([0, 0, -9.81])
IMU_RATE, PICTURE_RATE = 60, 12
FLIP = np.diag([1.0, -1.0, -1.0])            # camera axes to the axes of a phone held upright


@dataclass
class Errors:
    """How this phone differs from the one the estimator believes in. All unknown to it."""
    focal: float = 0.0                       # fraction
    time_offset: float = 0.0                 # s, motion clock minus picture clock
    readout: float = 0.02                    # s, from the top picture row to the bottom one
    gyro_lag: float = 0.0                    # s, the recorder pairs each row with an older turn rate
    gyro_bias: tuple = (0, 0, 0)
    accel_bias: tuple = (0, 0, 0)
    gyro_scale: tuple = (0, 0, 0)            # fraction, per axis; the estimator has no name for these
    accel_scale: tuple = (0, 0, 0)
    mount: tuple = (0, 0, 0)                 # rad
    lever: tuple = (0, 0.05, 0)              # m
    centre: tuple = (0, 0)                   # px
    distortion: float = 0.0
    gyro_noise: float = 0.0015               # rad/s per reading
    accel_noise: float = 0.02                # m/s^2 per reading
    motion_kept: float = 1.0                 # share of motion readings that arrive
    picture_rate: float = PICTURE_RATE

    @classmethod
    def draw(cls, rng, **fixed):
        drawn = dict(
            focal=rng.normal(0, 0.03), time_offset=rng.normal(0, 0.015),
            readout=rng.uniform(0.01, 0.03), gyro_lag=rng.uniform(0, 0.016),
            gyro_bias=tuple(rng.normal(0, 0.01, 3)), accel_bias=tuple(rng.normal(0, 0.08, 3)),
            gyro_scale=tuple(rng.normal(0, 0.005, 3)), accel_scale=tuple(rng.normal(0, 0.005, 3)),
            mount=tuple(rng.normal(0, 0.008, 3)),
            lever=tuple(np.array([0, 0.05, 0]) + rng.normal(0, 0.015, 3)),
            centre=tuple(rng.normal(0, 4, 2)), distortion=rng.normal(0, 0.01))
        return cls(**{**drawn, **fixed})


def turn(vectors):
    """Small rotation vectors (..., 3) to rotation matrices."""
    v = np.asarray(vectors, float)
    angle = np.linalg.norm(v, axis=-1)[..., None, None]
    k = np.zeros(v.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    k -= np.swapaxes(k, -1, -2).copy()
    return np.eye(3) + np.sinc(angle / np.pi) * k + 0.5 * np.sinc(angle / 2 / np.pi) ** 2 * k @ k


def same_heading(got, true):
    """The turn about the vertical that makes the true rotation agree with the estimated one.

    Nobody tells the estimator where north is, so it may choose; it is marked from there on.
    """
    d = got @ true.T
    a = math.atan2(d[1, 0] - d[0, 1], d[0, 0] + d[1, 1])
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


class Walk:
    """Stand still, walk a closed loop round the middle of the room, stand still where you began."""

    def __init__(self, rng, laps=1, still=5.0, hold="upright"):
        self.size = np.array([rng.uniform(8, 12), rng.uniform(7, 10), rng.uniform(2.5, 3.2)])
        self.block = np.array([rng.uniform(1.5, 2.5), rng.uniform(1.2, 2), rng.uniform(0.8, 2.2)])
        self.radius = self.size[:2] / 2 - rng.uniform(1.2, 1.8, 2)
        self.wave = rng.uniform(-0.06, 0.06, 2), rng.uniform(0, 2 * np.pi, 2)
        self.begin, self.sense = rng.uniform(0, 2 * np.pi), rng.choice([-1, 1])
        self.angle, self.still, self.ramp = 2 * np.pi * laps, still, 1.5
        # Speed is steady in angle; the slow start and stop each cover half a ramp's worth.
        cruise = rng.uniform(0.6, 1.0) / self.radius.mean()
        self.moving = self.angle / cruise + self.ramp
        self.cruise = cruise
        self.duration = 2 * still + self.moving
        self.step_rate = rng.uniform(1.6, 2.0)
        self.step_phase = rng.uniform(0, 2 * np.pi, 5)
        self.tremor = [(rng.uniform(0.3, 1.5, 6), rng.uniform(0, 2 * np.pi, 6), size)
                       for size in (0.0015, 0.002)]                  # metres, radians
        self.tilt = rng.uniform(-0.15, 0.05)
        self.mount = FLIP @ np.array(MOUNTS[hold], float).reshape(3, 3).T

    def _progress(self, t):
        """Fraction of walking speed (0 to 1), and the angle walked so far."""
        t = np.clip(t - self.still, 0, self.moving)
        u, v = np.clip(t / self.ramp, 0, 1), np.clip((self.moving - t) / self.ramp, 0, 1)
        speed = np.minimum(u * u * (3 - 2 * u), v * v * (3 - 2 * v))
        part = lambda x: self.ramp * (x ** 3 - x ** 4 / 2)           # noqa: E731
        middle = np.clip(t, self.ramp, self.moving - self.ramp) - self.ramp
        return speed, self.cruise * (part(u) + middle + self.ramp / 2 - part(v))

    def pose(self, t):
        """True rotation (phone axes to world) and position at times t."""
        t = np.atleast_1d(np.asarray(t, float))
        speed, angle = self._progress(t)
        a = self.begin + self.sense * angle
        (w2, w3), (f2, f3) = self.wave
        r = 1 + w2 * np.sin(2 * a + f2) + w3 * np.sin(3 * a + f3)
        dr = 2 * w2 * np.cos(2 * a + f2) + 3 * w3 * np.cos(3 * a + f3)
        x, y = self.radius[0] * r * np.cos(a), self.radius[1] * r * np.sin(a)
        dx = self.radius[0] * (dr * np.cos(a) - r * np.sin(a)) * self.sense
        dy = self.radius[1] * (dr * np.sin(a) + r * np.cos(a)) * self.sense
        heading = np.arctan2(dy, dx)

        step, p = 2 * np.pi * self.step_rate * t, self.step_phase
        bob = 0.022 * speed * np.sin(step + p[0])                    # up and down at every step
        sway = 0.02 * speed * np.sin(step / 2 + p[1])                # side to side at every other
        yaw = heading + 0.03 * speed * np.sin(step / 2 + p[2])
        pitch = self.tilt + 0.02 * speed * np.sin(step + p[3])
        roll = 0.02 * speed * np.sin(step / 2 + p[4])
        move, shake = [size * np.sin(2 * np.pi * np.outer(t, rate) + phase).reshape(len(t), 3, 2)
                       .sum(axis=2) for rate, phase, size in self.tremor]
        position = np.stack([x - sway * np.sin(heading), y + sway * np.cos(heading),
                             1.4 + bob], axis=1) + move

        zero = np.zeros_like(yaw)
        forward = np.stack([np.cos(yaw), np.sin(yaw), zero], axis=1)
        right = np.stack([np.sin(yaw), -np.cos(yaw), zero], axis=1)
        up = np.stack([zero, zero, zero + 1], axis=1)
        level = np.stack([right, up, -forward], axis=2)
        rotation = level @ turn(np.stack([pitch, zero, roll], axis=1)) @ turn(shake)
        return rotation @ self.mount, position

    def motion(self, t, h=1e-3):
        """What perfect sensors would read: acceleration with gravity, and turn rate."""
        (r0, p0), (r1, p1), (r2, p2) = (self.pose(t + d) for d in (-h, 0, h))
        accel = np.einsum("nji,nj->ni", r1, (p0 - 2 * p1 + p2) / h ** 2 - GRAVITY)
        d = np.einsum("nji,njk->nik", r0, r2)
        gyro = np.stack([d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0],
                         d[:, 1, 0] - d[:, 0, 1]], axis=1) / (4 * h)
        return accel, gyro


class Simulation:
    """One recording. Everything follows from the seed; `errors` pins some of them by name."""

    def __init__(self, seed, laps=1, still=5.0, hold="upright", size=(640, 1138), **errors):
        self.rng = rng = np.random.default_rng(seed)
        self.walk, self.size, self.hold = Walk(rng, laps, still, hold), size, hold
        self.errors = e = Errors.draw(rng, **errors)
        self.focal = FOCAL_PER_LONG_SIDE * max(size) * (1 + e.focal)
        self.centre = np.array(size) / 2 + e.centre
        self.mount = turn(np.array(e.mount)) @ np.array(MOUNTS[hold], float).reshape(3, 3)
        self.start = 100.0                   # the phone's clock does not begin at zero
        n = int(self.walk.duration * e.picture_rate)
        taken = np.arange(n) / e.picture_rate + rng.uniform(0, 0.01, n)
        self.taken = taken[rng.random(n) > 0.02]                    # a few pictures never arrive
        self.picture_times = self.start + self.taken - e.time_offset
        self.motion = self._motion()

    def _motion(self):
        rng, e = self.rng, self.errors
        t = np.arange(0, self.walk.duration, 1 / IMU_RATE)
        t = t + rng.uniform(0, 0.001, len(t))
        accel, _ = self.walk.motion(t)
        _, gyro = self.walk.motion(t - e.gyro_lag)
        wander = np.cumsum(rng.normal(0, 1, (len(t), 6)), axis=0) / math.sqrt(IMU_RATE)
        accel *= 1 + np.array(e.accel_scale)
        gyro *= 1 + np.array(e.gyro_scale)
        accel += e.accel_bias + 0.001 * wander[:, :3] + rng.normal(0, e.accel_noise, accel.shape)
        gyro += e.gyro_bias + 0.00005 * wander[:, 3:] + rng.normal(0, e.gyro_noise, gyro.shape)
        step = math.radians(0.1)
        rows = np.column_stack([self.start + t, np.round(accel, 1), np.round(gyro / step) * step])
        return rows if e.motion_kept == 1 else rows[rng.random(len(rows)) < e.motion_kept]

    def truth(self, motion_time):
        """True rotation and position at a time on the motion sensors' clock."""
        return self.walk.pose(np.asarray(motion_time) - self.start)

    def _camera(self, t):
        """Where the camera is and how it is turned (camera axes to world) at true times t."""
        rotation, position = self.walk.pose(t)
        return rotation @ self.mount, position + rotation @ np.array(self.errors.lever)

    def _project(self, points, t):
        """Pixels and depth of world points in the picture taken at true time t."""
        row = np.full(len(points), self.size[1] / 2)
        for _ in range(3):                   # the row depends on the moment and the other way round
            rotation, centre = self._camera(t + (row / self.size[1] - 0.5) * self.errors.readout)
            c = np.einsum("nji,nj->ni", rotation, points - centre)
            z = np.where(c[:, 2] > 0.1, c[:, 2], np.inf)
            flat = c[:, :2] / z[:, None]
            flat = flat * (1 + self.errors.distortion * (flat ** 2).sum(axis=1, keepdims=True))
            pixel = self.focal * flat + self.centre
            row = np.clip(pixel[:, 1], 0, self.size[1])
        return pixel, z

    # ------------------------------------------------ the quick way: points without pictures

    def tracks(self, outliers=0.03, noise=0.4, wanted=150):
        """Yields (picture time, ids, pixels) as a tracker would give them, with its faults."""
        rng = np.random.default_rng(self.rng.integers(1 << 32))
        world = self._landmarks(rng, 3000)
        half = self.walk.block / 2
        alive, next_id = {}, 0               # landmark number -> [id, drift, drift per picture]
        for stamp, t in zip(self.picture_times, self.taken):
            pixel, depth = np.zeros((len(world), 2)), np.full(len(world), np.inf)
            rotation, centre = self._camera(t)               # first roughly, which is far quicker
            c = (world - centre) @ rotation[0]
            near = np.flatnonzero((c[:, 2] > 0.1) & (abs(c[:, :2]) < 1.2 * c[:, 2:]).all(axis=1))
            pixel[near], depth[near] = self._project(world[near], t)
            inside = np.isfinite(depth) & (pixel > 8).all(axis=1) & (pixel < np.array(self.size) - 8).all(axis=1)
            middle = [0, 0, half[2]]
            inside &= ~hits_box(centre, world - centre, middle - half, middle + half)
            alive = {k: v for k, v in alive.items() if inside[k] and rng.random() > 0.03}
            free = [k for k in rng.permutation(np.flatnonzero(inside)) if k not in alive]
            for k in free[:max(0, wanted - len(alive))]:
                wild = rng.normal(0, 3, 2) if rng.random() < outliers else np.zeros(2)
                alive[k] = [next_id, np.zeros(2), wild]
                next_id += 1
            for track in alive.values():     # a followed point slowly slides off the true one
                track[1] = track[1] + track[2] + rng.normal(0, 0.05, 2)
            chosen = list(alive)
            seen = pixel[chosen] + [alive[k][1] for k in chosen] + rng.normal(0, noise, (len(chosen), 2)) \
                if chosen else np.zeros((0, 2))
            yield stamp, [alive[k][0] for k in chosen], seen

    def _landmarks(self, rng, count):
        """Points on the walls, floor and ceiling and on the block in the middle."""
        def on_box(size, n):
            p = rng.uniform(-0.5, 0.5, (n, 3))
            area = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
            axis = rng.choice(3, n, p=area / area.sum())
            p[np.arange(n), axis] = rng.choice([-0.5, 0.5], n)
            return p * size + [0, 0, size[2] / 2]
        # Just off the surface, so that the block does not hide the points on itself.
        return np.vstack([on_box(self.walk.size, count), on_box(self.walk.block * 1.01, count // 8)])

    # ------------------------------------------------ the slow way: real pictures

    def write(self, folder, seconds=None):
        """Writes the files of phone/server.py, and truth.csv."""
        import cv2
        folder = Path(folder)
        (folder / "frames").mkdir(parents=True)
        room = Room(self, np.random.default_rng(self.rng.integers(1 << 32)))
        keep = self.taken <= (seconds or np.inf)
        with open(folder / "frames.csv", "w", newline="") as file:
            out = csv.writer(file)
            out.writerow(["n", "seconds"])
            for n, (stamp, t) in enumerate(zip(self.picture_times[keep], self.taken[keep])):
                cv2.imwrite(str(folder / "frames" / f"{n:06d}.jpg"), room.picture(t),
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
                out.writerow([n, round(stamp, 4)])
        rows = self.motion[self.motion[:, 0] <= self.start + (seconds or np.inf)]
        with open(folder / "motion.csv", "w", newline="") as file:
            csv.writer(file).writerows([["seconds", "ax", "ay", "az", "gx", "gy", "gz"]]
                                       + [[round(v, 5) for v in row] for row in rows])
        rotation, position = self.truth(rows[:, 0])
        with open(folder / "truth.csv", "w", newline="") as file:
            csv.writer(file).writerows(
                [["seconds", "x", "y", "z"] + [f"r{i}{j}" for i in range(3) for j in range(3)]]
                + [[round(v, 6) for v in (t, *p, *r.ravel())]
                   for t, p, r in zip(rows[:, 0], position, rotation)])
        (folder / "info.json").write_text(json.dumps(
            {"width": self.size[0], "height": self.size[1], "note": "simulated",
             "frames": int(keep.sum()), "motion_samples": len(rows)}, indent=1))


def box_distances(start, direction, low, high):
    """Along each ray: when it enters the box and when it leaves (slab method), and both faces."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (low - start) / direction, (high - start) / direction
    near, far = np.minimum(a, b), np.maximum(a, b)
    return near.max(axis=-1), far.min(axis=-1), near.argmax(axis=-1), far.argmin(axis=-1)


def hits_box(start, direction, low, high):
    """Does the line from start to start + direction pass through the box?"""
    enter, leave, _, _ = box_distances(start, direction, low, high)
    return (enter < leave) & (enter < 1) & (leave > 0)


class Room:
    """Draws the room by following a line of sight out of every pixel."""
    TEXEL = 0.01                             # metres per texture pixel
    SIDE = 2048

    def __init__(self, sim, rng, shrink=2, exposure=0.008):
        import cv2
        self.cv2, self.sim, self.rng, self.exposure = cv2, sim, rng, exposure
        w, h = (s // shrink for s in sim.size)
        u = ((np.arange(w) + 0.5) * shrink - 0.5 - sim.centre[0]) / sim.focal
        v = ((np.arange(h) + 0.5) * shrink - 0.5 - sim.centre[1]) / sim.focal
        x, y = np.meshgrid(u, v)
        straight = 1 - sim.errors.distortion * (x * x + y * y)
        self.rays = np.stack([x * straight, y * straight, np.ones_like(x)], axis=2).astype(np.float32)
        self.rows = (np.arange(h) + 0.5) / h - 0.5
        self.paint = self._paint()
        self.offset = rng.uniform(0, self.SIDE, (12, 2)).astype(np.float32)
        self.shade = rng.uniform(90, 170, 12).astype(np.float32)
        self.contrast = rng.uniform(0.5, 1.0, 12).astype(np.float32)
        self.contrast[5] = 0.25              # a nearly blank ceiling

    def _paint(self):
        """Stains of all sizes, and posters with sharp corners."""
        cv2, rng, n = self.cv2, self.rng, self.SIDE
        out = np.zeros((n, n), np.float32)
        for cells, strength in ((16, 12), (64, 10), (256, 8), (1024, 5)):
            out += strength * cv2.resize(rng.normal(0, 1, (cells, cells)).astype(np.float32), (n, n),
                                         interpolation=cv2.INTER_CUBIC)
        for _ in range(900):
            x, y = (int(v) for v in rng.integers(0, n - 80, 2))
            w, h = (int(v) for v in rng.integers(8, 80, 2))
            cv2.rectangle(out, (x, y), (x + w, y + h), float(rng.uniform(-70, 70)), -1)
        return cv2.GaussianBlur(out, (0, 0), 0.8)

    def _glance(self, t):
        sim, walk = self.sim, self.sim.walk
        rotation, centre = sim._camera(t + self.rows * sim.errors.readout)
        rays = np.einsum("hij,hwj->hwi", rotation.astype(np.float32), self.rays)
        start = centre.astype(np.float32)[:, None, :]
        room, block = walk.size.astype(np.float32), walk.block.astype(np.float32)
        low = np.array([-0.5, -0.5, 0], np.float32)
        _, far, _, face = box_distances(start, rays, low * room, (low + 1) * room)
        enter, leave, _, _ = near = box_distances(start, rays, low * block, (low + 1) * block)
        on_block = (enter < leave) & (enter > 0)
        face = np.where(on_block, near[2], face)
        point = start + rays * np.where(on_block, enter, far)[..., None]
        side = np.take_along_axis(rays, face[..., None], axis=2)[..., 0] > 0
        which = face * 2 + side + 6 * on_block                       # 5 is the ceiling
        across = np.where(face == 0, point[..., 1], point[..., 0]) / self.TEXEL
        along = np.where(face == 2, point[..., 1], point[..., 2]) / self.TEXEL
        offset = self.offset[which]
        paint = self.cv2.remap(self.paint, ((across + offset[..., 0]) % self.SIDE).astype(np.float32),
                               ((along + offset[..., 1]) % self.SIDE).astype(np.float32),
                               self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_WRAP)
        return self.shade[which] + self.contrast[which] * paint

    def picture(self, t):
        """Three looks during the exposure, averaged: that is motion blur."""
        light = sum(self._glance(t + d * self.exposure) for d in (-0.33, 0, 0.33)) / 3
        light = self.cv2.resize(light.astype(np.float32), self.sim.size, interpolation=self.cv2.INTER_LINEAR)
        light += self.rng.normal(0, 3, light.shape)
        return np.clip(light, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="folder to create")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--laps", type=int, default=1)
    args = ap.parse_args()
    Simulation(args.seed, laps=args.laps).write(args.out)
    print(f"Wrote {args.out}. Now: python -m phone.track {args.out}")


if __name__ == "__main__":
    main()
