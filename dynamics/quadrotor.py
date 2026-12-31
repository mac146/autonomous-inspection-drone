"""Real quadrotor flight dynamics + a physics-grounded energy model.

Wraps RotorPy's validated rigid-body multirotor dynamics and SE3 geometric
controller, so the decision layer commands high-level WAYPOINTS and gets REAL
motion -- thrust, drag, inertia, acceleration limits, settling -- instead of the
kinematic "velocity = teleport" model. Battery is depleted by a real power model
(electrical power rises with rotor speed cubed), so flight time becomes the binding
constraint the inspection literature says it is.

    plant = QuadrotorPlant()           # 0.5 kg Hummingbird, ~18 min hover
    plant.teleport((0, 0, 2))          # set start pose (not during flight)
    while not plant.reached(target):
        plant.step_towards(target)     # one physics tick toward the waypoint
    print(plant.position, plant.battery_pct)

Units: SI (metres, seconds, watts, watt-hours). RotorPy convention: world ENU,
quaternion [x,y,z,w].
"""
from __future__ import annotations

import math

import numpy as np
from rotorpy.vehicles.multirotor import Multirotor
from rotorpy.vehicles.hummingbird_params import quad_params as HUMMINGBIRD
from rotorpy.controllers.quadrotor_control import SE3Control

G = 9.81


class QuadrotorPlant:
    """One quadrotor with real dynamics and a real energy budget."""

    def __init__(self, params: dict = HUMMINGBIRD, dt: float = 0.02,
                 hover_power_w: float = 60.0, avionics_w: float = 5.0,
                 flight_minutes: float = 18.0):
        self.params = params
        self.vehicle = Multirotor(params)
        self.controller = SE3Control(params)
        self.dt = float(dt)
        self.mass = float(params["mass"])
        self.k_eta = float(params["k_eta"])         # thrust = k_eta * omega^2
        self.n_rotors = int(params.get("num_rotors", 4))

        self.state = {k: np.array(v, dtype=float) if np.ndim(v) else v
                      for k, v in self.vehicle.initial_state.items()}
        self.state["x"] = np.array([0.0, 0.0, 2.0])
        self.t = 0.0

        # --- energy model (P = avionics + k_power * sum(omega_i^3)) ---
        # Calibrate k_power so that hover (omega that yields m*g) draws hover_power_w.
        omega_hover = math.sqrt((self.mass * G / self.n_rotors) / self.k_eta)
        self.avionics_w = float(avionics_w)
        self._k_power = max(1e-30, (hover_power_w - avionics_w) /
                            (self.n_rotors * omega_hover ** 3))
        self.hover_power_w = hover_power_w
        self.battery_wh = hover_power_w * (flight_minutes / 60.0)
        self.energy_used_wh = 0.0

    # --- state access ---
    @property
    def position(self) -> tuple:
        return tuple(float(c) for c in self.state["x"])

    @property
    def velocity(self) -> tuple:
        return tuple(float(c) for c in self.state["v"])

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.state["v"]))

    @property
    def battery_pct(self) -> float:
        return max(0.0, 100.0 * (1.0 - self.energy_used_wh / self.battery_wh))

    @property
    def power_w(self) -> float:
        omega = np.abs(np.asarray(self.state["rotor_speeds"], dtype=float))
        return self.avionics_w + self._k_power * float(np.sum(omega ** 3))

    def teleport(self, xyz, reset_motion: bool = True) -> None:
        """Place the drone (use before a run, not mid-flight)."""
        self.state["x"] = np.array(xyz, dtype=float)
        if reset_motion:
            self.state["v"] = np.zeros(3)
            self.state["w"] = np.zeros(3)

    def reached(self, target, tol: float = 0.4) -> bool:
        return float(np.linalg.norm(self.state["x"] - np.asarray(target, float))) < tol

    # --- one physics tick toward a waypoint ---
    def step_towards(self, target_xyz, yaw: float = 0.0,
                     max_speed: float = 4.0, lookahead: float = 3.0) -> tuple:
        """Advance the real dynamics one dt toward target_xyz.

        Pure-pursuit: the controller is given a nearby "carrot" setpoint a fixed
        `lookahead` ahead along the straight path (not the far endpoint, which makes
        the position-error term overshoot and oscillate) plus a cruise-speed velocity
        feedforward. This produces steady, roughly constant-speed cruise, so energy
        is ~linear in distance. The SE3 controller turns that into motor speeds the
        rigid-body model integrates; energy is accumulated from the rotor speeds.
        """
        pos = self.state["x"]
        err = np.asarray(target_xyz, dtype=float) - pos
        dist = float(np.linalg.norm(err))
        if dist > 1e-6:
            direction = err / dist
            carrot = pos + direction * min(dist, lookahead)
            # cruise at max_speed, easing to a stop over the final ~2 m
            v_des = direction * min(max_speed, max(0.0, dist - 0.5) * 2.0)
        else:
            carrot = np.asarray(target_xyz, dtype=float)
            v_des = np.zeros(3)
        flat = {
            "x": carrot,
            "x_dot": v_des,
            "x_ddot": np.zeros(3), "x_dddot": np.zeros(3), "x_ddddot": np.zeros(3),
            "yaw": yaw, "yaw_dot": 0.0, "yaw_ddot": 0.0,
        }
        control = self.controller.update(self.t, self.state, flat)
        self.state = self.vehicle.step(self.state, control, self.dt)
        self.t += self.dt
        self.energy_used_wh += self.power_w * (self.dt / 3600.0)
        return self.position

    def fly_to(self, target_xyz, yaw: float = 0.0, max_ticks: int = 2000,
               tol: float = 0.4):
        """Fly to a waypoint (many ticks). Returns (reached: bool, ticks: int)."""
        for i in range(max_ticks):
            if self.reached(target_xyz, tol):
                return True, i
            if self.battery_pct <= 0.0:
                return False, i
            self.step_towards(target_xyz, yaw)
        return self.reached(target_xyz, tol), max_ticks
