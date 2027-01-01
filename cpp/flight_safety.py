"""Call the C++ safety code from Python. Build it first: see cpp/README.md.

Same inputs and results as limit_velocity and route_around in simulation/cockpit.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

from simulation.cockpit import control, geometry
from simulation.cockpit.layout import BLADE_LENGTH

LIBRARY = Path(__file__).parent / "build" / "libflight_safety.so"
WARNINGS = (None, "Blades above", "Too close to turbine", "Edge of flight area", "Maximum height")


class Vec3(ctypes.Structure):
    _fields_ = [(k, ctypes.c_double) for k in ("x", "y", "z")]


class Turbine(ctypes.Structure):
    _fields_ = [(k, ctypes.c_double) for k in ("x", "y")]


class Config(ctypes.Structure):
    """Must list the fields of flight::Config in the same order."""
    _fields_ = [(k, ctypes.c_double) for k in (
        "tower_keepout", "rotor_keepout", "rotor_centre", "rotor_z", "blade_length", "corner",
        "floor_z", "ceiling_z", "fence_x_min", "fence_x_max", "fence_y_min", "fence_y_max")]


class SafetyLimits:
    """Holds the memory the C++ reads and writes, made once and reused by every call.

    One object per thread: two threads sharing it would overwrite each other's numbers.
    """

    def __init__(self, turbine_count, fence_x=control.FENCE_X, fence_y=control.FENCE_Y):
        lib = ctypes.CDLL(str(LIBRARY))
        self._limit, self._route = lib.fs_limit_velocity, lib.fs_route_around
        p = ctypes.c_void_p
        self._limit.argtypes = [p, p, p, p, ctypes.c_size_t, p, p]
        self._route.argtypes = [p, p, p, p, ctypes.c_size_t, p]
        self._limit.restype = self._route.restype = ctypes.c_int
        self._count = turbine_count
        self._config = Config(
            geometry.TOWER_KEEPOUT, geometry.ROTOR_KEEPOUT, geometry.ROTOR_CENTRE,
            geometry.ROTOR_Z, BLADE_LENGTH, geometry.CORNER,
            control.FLOOR_Z, control.CEILING_Z, *fence_x, *fence_y)
        self._pos, self._other, self._out = Vec3(), Vec3(), Vec3()
        self._turbines = (Turbine * turbine_count)()
        self._warning = ctypes.c_int32()
        ref = ctypes.addressof
        inputs = (ref(self._config), ref(self._pos), ref(self._other), ref(self._turbines),
                  turbine_count, ref(self._out))
        self._limit_args, self._route_args = (*inputs, ref(self._warning)), inputs

    def _load(self, pos, other, turbines):
        if len(turbines) != self._count:     # anything else would read past the array
            raise ValueError(f"made for {self._count} turbines, got {len(turbines)}")
        a, b = self._pos, self._other
        a.x, a.y, a.z = pos
        b.x, b.y, b.z = other
        for slot, t in zip(self._turbines, turbines):
            slot.x, slot.y = t.x, t.y        # the LiDAR may have moved them

    def limit_velocity(self, pos, vel, turbines):
        self._load(pos, vel, turbines)
        if self._limit(*self._limit_args):
            raise ValueError("position or speed is not a usable number")
        out = self._out
        return (out.x, out.y, out.z), WARNINGS[self._warning.value]

    def route_around(self, pos, target, turbines):
        self._load(pos, target, turbines)
        if self._route(*self._route_args):
            raise ValueError("position or target is not a usable number")
        out = self._out
        return (out.x, out.y, out.z)
