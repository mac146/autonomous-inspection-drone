"""Call the C++ odometry from Python. Build it first: see cpp/odometry/README.md."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

BUILD = Path(__file__).parent / "build"
ESTIMATOR, TRACKER = BUILD / "libodometry.so", BUILD / "libtracker.so"
WAITING, TRACKING, STANDING, LOST = range(4)
ROOM = 1000                                  # most points one picture may hand over

# Camera axes (x right, y down, z into the scene) in phone axes (x right, y up, z out of the
# screen), for the camera on the back. Columns are the camera's x, y and z.
MOUNTS = {
    "upright": [1, 0, 0, 0, -1, 0, 0, 0, -1],
    "left": [0, -1, 0, -1, 0, 0, 0, 0, -1],      # lying on its side, top of the phone to the left
    "right": [0, 1, 0, 1, 0, 0, 0, 0, -1],       # ... to the right
}
# Width of the view: a phone's main camera is close to a 26 mm lens on a 35 mm film camera, and
# video uses the full long side. Focal length = this times the long side of the picture.
FOCAL_PER_LONG_SIDE = 0.76


class _Plain(ctypes.Structure):
    def array(self, name):
        return np.array(getattr(self, name))


class Config(_Plain):
    """Same fields and order as odometry::Config in src/filter.hpp, where they are explained."""
    _fields_ = [(k, ctypes.c_double) for k in ("focal", "centre_x", "centre_y", "height", "distortion", "readout")] + [
        ("mount", ctypes.c_double * 9), ("lever", ctypes.c_double * 3)] + [
        (k, ctypes.c_double) for k in (
            "time_offset", "gyro_lag", "focal_sd", "centre_sd", "distortion_sd", "readout_sd",
            "mount_sd", "time_offset_sd", "gyro_lag_sd",
            "gyro_noise", "accel_noise", "gyro_drift", "accel_drift",
            "gyro_bias_sd", "accel_bias_sd", "pixel_noise", "window", "use_standstill")]


class State(_Plain):
    """Same fields and order as State in src/c_api.cpp."""
    _fields_ = [("time", ctypes.c_double)] + [
        (k, ctypes.c_double * n) for k, n in (
            ("position", 3), ("velocity", 3), ("rotation", 9), ("gyro_bias", 3),
            ("accel_bias", 3))] + [
        (k, ctypes.c_double) for k in ("time_offset", "gyro_lag", "focal", "speed_sd")] + [
        ("covariance", ctypes.c_double * 36)] + [
        (k, ctypes.c_double) for k in ("used", "rejected", "started_still")]


def phone_config(width, height, hold="upright", focal=None, **changes):
    """Sensible settings for a phone. Every field of Config can be given by name."""
    values = dict(
        focal=focal or FOCAL_PER_LONG_SIDE * max(width, height),
        centre_x=width / 2, centre_y=height / 2, height=height, distortion=0.0, readout=0.02,
        centre_sd=0.01 * width, distortion_sd=0.01, readout_sd=0.006,
        mount=MOUNTS[hold], lever=[0.0, 0.05, 0.0], time_offset=0.0,
        # phone/index.html stores each acceleration with the newest turn rate it has, which is up
        # to one reading (1/60 s) older. On average that is half a reading.
        gyro_lag=0.008, gyro_lag_sd=0.006, mount_sd=0.01, time_offset_sd=0.03,
        # Two to ten times the noise on the data sheets. The filter assumes every error is new each
        # time, but rounding, scale errors and points that slowly slide off target are not.
        gyro_noise=0.002, accel_noise=0.02, gyro_drift=0.0001, accel_drift=0.002,
        gyro_bias_sd=0.02, accel_bias_sd=0.1, pixel_noise=2.0, window=20, use_standstill=1)
    values["focal_sd"] = 0.05 * values["focal"]
    values.update(changes)
    config = Config()
    for name, value in values.items():
        kind = dict(Config._fields_)[name]   # a misspelt name must not pass silently
        setattr(config, name, kind(*value) if name in ("mount", "lever") else value)
    return config


class Odometry:
    """Feed it motion readings and followed points in time order; it says where the phone is."""

    def __init__(self, config):
        self._lib = lib = ctypes.CDLL(str(ESTIMATOR))
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        lib.od_create.argtypes, lib.od_create.restype = [p], p
        lib.od_destroy.argtypes, lib.od_destroy.restype = [p], None
        lib.od_add_imu.argtypes = [p, p, i]
        lib.od_add_picture.argtypes = [p, d, p, p, i, p]
        self._filter = lib.od_create(ctypes.byref(config))
        if not self._filter:
            raise ValueError("the settings are not usable")

    def __del__(self):
        if getattr(self, "_filter", None):
            self._lib.od_destroy(self._filter)

    def add_motion(self, rows):
        """Rows of seconds, ax, ay, az, gx, gy, gz. Returns how many were usable."""
        rows = np.ascontiguousarray(rows, dtype=np.float64).reshape(-1, 7)
        return self._lib.od_add_imu(self._filter, rows.ctypes.data, len(rows))

    def add_picture(self, seconds, ids, pixels):
        """Returns (status, State), or (status, None) while it has no position."""
        ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        pixels = np.ascontiguousarray(pixels, dtype=np.float64).reshape(-1, 2)
        if len(ids) != len(pixels):
            raise ValueError("every point needs an id and a pixel")
        state = State()
        status = self._lib.od_add_picture(self._filter, seconds, ids.ctypes.data,
                                          pixels.ctypes.data, len(ids), ctypes.byref(state))
        return status, state if status in (TRACKING, STANDING) else None


class Tracker:
    """Follows points through picture files."""

    def __init__(self):
        self._lib = lib = ctypes.CDLL(str(TRACKER))
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.tr_create.argtypes, lib.tr_create.restype = [], p
        lib.tr_destroy.argtypes, lib.tr_destroy.restype = [p], None
        lib.tr_add.argtypes = [p, ctypes.c_char_p, p, p, i, p]
        self._tracker = lib.tr_create()
        self._ids, self._pixels = np.zeros(ROOM, np.int64), np.zeros((ROOM, 2))
        self.brightness, self.size = 0.0, None

    def __del__(self):
        if getattr(self, "_tracker", None):
            self._lib.tr_destroy(self._tracker)

    def add(self, file):
        """Returns (ids, pixels), or None if the file is not a picture."""
        about = (ctypes.c_double * 3)()
        n = self._lib.tr_add(self._tracker, str(file).encode(), self._ids.ctypes.data,
                             self._pixels.ctypes.data, ROOM, about)
        if n < 0:
            return None
        self.brightness, self.size = about[0], (int(about[1]), int(about[2]))
        return self._ids[:n].copy(), self._pixels[:n].copy()
