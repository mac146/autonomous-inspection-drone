"""Fly the real PX4 autopilot software instead of an idealised drone.

PX4 runs as on a real vehicle: state estimation from noisy simulated GPS, barometer and
IMU, attitude and position control, arming checks and failsafes. Its built-in simulator
(SIH) supplies the physics, including wind. We talk to it over MAVLink, the same
protocol a real PX4 drone uses.

Two positions matter and are kept apart:
    estimate   what the drone believes; the only one flight code may use
    truth      where it really is; only for drawing the picture and for scoring tests

Frames: ours is x forward (north), y left (west), z up; PX4 uses north, east, down.
"""
from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil

from simulation.cockpit.child import start_child

mav = mavutil.mavlink
PX4_DIR = Path(os.environ.get("PX4_DIR", Path.home() / "px4"))
OFFBOARD = 6                       # PX4 custom main mode
POS_VEL_YAWRATE = 0b0000_0101_1100_0000  # use position, velocity and yaw rate
LEASH_M = 0.8                      # how far the held point may lead the drone
SEND_S = 0.05
# Air drag per unit mass, 1/s: how hard the drone must lean at a given airspeed. Measured
# for PX4's simulated quadrotor; a real drone needs its own value from a hover test.
DRAG = 1.03
WIND_SMOOTH_S = 1.0


class Px4Link:
    def __init__(self, instance: int = 7, wind=(0.0, 0.0), params=None, speed: float = 1.0):
        """`wind` is the way the air moves, (forward, left) in m/s, in our frame. `instance` offsets the ports."""
        self.lock = threading.Lock()
        self.wind = wind
        self.wind_speed = round(math.hypot(*wind), 1)
        self.estimate = self.truth = None       # ((x, y, z), yaw)
        self.truth_quat = None                  # (w, x, y, z) in our frame
        self.velocity = (0.0, 0.0, 0.0)
        self.estimate_at = self.truth_at = 0.0
        self.armed = self.offboard = self.on_ground = False
        self.gps = True                         # has a position from satellites
        self.messages: list = []
        self._home = None                       # where PX4's map began when it took off
        self._flown = False
        self._target = (0.0, 0.0, 0.0, 0.0)
        self._hold = None                       # the point PX4 is asked to be at
        self.pitch = 0.0                        # nose up, radians, as estimated
        self.wind_estimate = (0.0, 0.0)         # from the drone's own lean and motion
        self._roll = 0.0
        self._last_v = None                     # (time, vx, vy) for acceleration
        self._running = True

        self.folder = tempfile.mkdtemp(
            prefix="px4_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        self.instance = instance
        env = dict(os.environ, PX4_SIM_MODEL="sihsim_quadx", PX4_SIM_SPEED_FACTOR=str(speed))
        self.log = open(Path.home() / "sim" / f"px4_{instance}.log", "w")
        self.proc = start_child(
            [str(PX4_DIR / "bin/px4"), "-d", "-i", str(instance), "-w", self.folder,
             str(PX4_DIR / "etc")],
            cwd=self.folder, env=env, stdout=self.log)
        port = 14549 if instance > 9 else 14540 + instance
        self.link = mavutil.mavlink_connection(
            f"udpin:127.0.0.1:{port}", source_system=245, source_component=190)
        self.truth_link = mavutil.mavlink_connection(f"udpin:127.0.0.1:{19410 + instance}")
        self.params = {
            "COM_RCL_EXCEPT": 4,        # no radio controller needed in offboard mode
            "NAV_RCL_ACT": 0, "NAV_DLL_ACT": 0,
            "COM_OF_LOSS_T": 1.0,       # our program stops talking for 1 s ...
            "COM_OBL_RC_ACT": 4,        # ... and PX4 lands by itself
            "SIM_BAT_DRAIN": 1080.0,    # 18 minutes, as in the energy model
            "EKF2_EV_CTRL": 1,          # also believe the position we send: see send_position
            "EKF2_EV_DELAY": 0.0, "EKF2_EVP_NOISE": 0.15,
            **(params or {}),
        }
        for loop in (self._read_loop, self._truth_loop, self._send_loop):
            threading.Thread(target=loop, daemon=True).start()

    def set_wind(self, forward, left):
        """Change the simulated wind, also in flight. PX4 wants where it comes FROM."""
        self.set_param("SIH_WIND_N", -float(forward))
        self.set_param("SIH_WIND_E", float(left))

    # --- incoming ---
    def _read_loop(self):
        yaw = None
        while self._running:
            m = self.link.recv_match(blocking=True, timeout=0.5)
            if m is None:
                continue
            kind = m.get_type()
            with self.lock:
                if kind == "ATTITUDE":
                    yaw, self.pitch = -m.yaw, m.pitch
                    self._roll = m.roll
                elif kind == "LOCAL_POSITION_NED" and yaw is not None:
                    self.estimate = ((m.x, -m.y, -m.z), yaw)
                    self.velocity = (m.vx, -m.vy, -m.vz)
                    self.estimate_at = time.monotonic()
                    self._estimate_wind(m.time_boot_ms / 1e3, m.vx, -m.vy, yaw)
                elif kind == "HEARTBEAT" and m.autopilot == mav.MAV_AUTOPILOT_PX4:
                    self.armed = bool(m.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                    self._flown = self._flown or self.armed
                    self.offboard = (m.custom_mode >> 16) & 0xFF == OFFBOARD
                elif kind == "EXTENDED_SYS_STATE":
                    self.on_ground = m.landed_state == mav.MAV_LANDED_STATE_ON_GROUND
                elif kind == "GPS_RAW_INT":
                    self.gps = m.fix_type >= 3
                elif kind == "STATUSTEXT":
                    self.messages.append(m.text)
                elif kind == "GPS_GLOBAL_ORIGIN" and not self._flown:
                    # In flight PX4 keeps correcting this height, by more than half a metre on a
                    # long flight. The ground does not move, so neither may our true position.
                    self._home = (m.latitude / 1e7, m.longitude / 1e7, m.altitude / 1e3)

    def _estimate_wind(self, t, vx, vy, yaw):
        """Wind = ground velocity minus velocity through the air.

        Leaning pushes the drone sideways. Whatever part of that push does not speed it
        up must be balancing drag, and drag gives the airspeed.
        """
        if self._last_v is None or not self.armed or self.on_ground:
            self._last_v, self.wind_estimate = (t, vx, vy), (0.0, 0.0)
            return
        t0, vx0, vy0 = self._last_v
        dt = t - t0
        if dt < 0.1:
            return
        self._last_v = (t, vx, vy)
        ahead, left = -9.81 * math.tan(self.pitch), -9.81 * math.tan(self._roll)
        co, si = math.cos(yaw), math.sin(yaw)
        push = (ahead * co - left * si, ahead * si + left * co)
        raw = (vx - (push[0] - (vx - vx0) / dt) / DRAG, vy - (push[1] - (vy - vy0) / dt) / DRAG)
        k = min(1.0, dt / WIND_SMOOTH_S)
        self.wind_estimate = tuple(w + (n - w) * k for w, n in zip(self.wind_estimate, raw))

    def _truth_loop(self):
        while self._running:
            m = self.truth_link.recv_match(type="HIL_STATE_QUATERNION", blocking=True, timeout=0.5)
            if m is None or self._home is None:
                continue
            lat, lon, alt = self._home
            north = math.radians(m.lat / 1e7 - lat) * 6371000.0
            east = math.radians(m.lon / 1e7 - lon) * 6371000.0 * math.cos(math.radians(lat))
            w, qx, qy, qz = m.attitude_quaternion
            q = (w, qx, -qy, -qz)
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            with self.lock:
                self.truth = ((north, -east, m.alt / 1e3 - alt), yaw)
                self.truth_quat, self.truth_at = q, time.monotonic()

    # --- outgoing ---
    def send_position(self, x, y):
        """Where the towers say the drone is. It keeps PX4 flying when GPS is lost; while there
        is GPS, PX4 only learns how the two differ. Send it often: five times a second at least."""
        (_, _, z), yaw = self.estimate
        self.link.mav.vision_position_estimate_send(0, x, -y, -z, 0, 0, -yaw)

    def lose_gps(self, lost=True):
        """For tests: the simulated receiver sees no satellites."""
        self.set_param("SIM_GPS_USED", 0 if lost else 10)

    def _send_loop(self):
        """Setpoints at 20 Hz. PX4 leaves offboard mode if they stop."""
        n = 0
        while self._running:
            if self.link.target_system:
                vx, vy, vz, rate = self._target
                hx, hy, hz = self._advance_hold((vx, vy, vz))
                self.link.mav.set_position_target_local_ned_send(
                    0, self.link.target_system, 1, mav.MAV_FRAME_LOCAL_NED, POS_VEL_YAWRATE,
                    hx, -hy, -hz, vx, -vy, -vz, 0, 0, 0, 0, -rate)
                if n % 20 == 0:
                    self.link.mav.heartbeat_send(
                        mav.MAV_TYPE_ONBOARD_CONTROLLER, mav.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                n += 1
            time.sleep(SEND_S)

    def _advance_hold(self, v):
        """Move the held point by the commanded velocity.

        Commanding velocity alone lets wind carry the drone away, because nothing pulls
        it back. The point is leashed to the drone so it cannot run ahead when the drone
        is slow to follow, and it stays put when the command is zero.
        """
        pos = self.estimate[0] if self.estimate else (0.0, 0.0, 0.0)
        if self._hold is None or not self.armed:
            self._hold = pos
        hold = [h + c * SEND_S for h, c in zip(self._hold, v)]
        gap = math.dist(hold, pos)
        if gap > LEASH_M and any(v):
            hold = [p + (h - p) * LEASH_M / gap for h, p in zip(hold, pos)]
        self._hold = tuple(hold)
        return self._hold

    def command(self, cmd, *p):
        p = list(p) + [0] * (7 - len(p))
        self.link.mav.command_long_send(self.link.target_system or 1, 1, cmd, 0, *p)

    def set_param(self, name, value):
        # PX4 sends integers as raw bytes inside the float field.
        if isinstance(value, int):
            import struct
            raw = struct.unpack("f", struct.pack("i", value))[0]
            self.link.mav.param_set_send(self.link.target_system or 1, 1, name.encode(), raw,
                                         mav.MAV_PARAM_TYPE_INT32)
        else:
            self.link.mav.param_set_send(self.link.target_system or 1, 1, name.encode(),
                                         float(value), mav.MAV_PARAM_TYPE_REAL32)

    def set_velocity(self, vx, vy, vz, yaw_rate=0.0):
        """World-frame velocity in our axes (m/s) and turn rate (rad/s, left positive)."""
        self._target = (vx, vy, vz, yaw_rate)

    def wait_ready(self, timeout=60.0) -> bool:
        """Wait until PX4 is talking, has a position, and has our parameters."""
        end, saving = time.monotonic() + timeout, True
        while time.monotonic() < end and self.proc.poll() is None:
            if self.link.target_system:
                if saving:
                    self._stop_saving()
                    saving = False
                for name, value in self.params.items():
                    self.set_param(name, value)
                self.set_wind(*self.wind)
                self.command(mav.MAV_CMD_REQUEST_MESSAGE, mav.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN)
                self.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL,
                             mav.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 200000)
                if self.estimate and self.truth:
                    return True
            time.sleep(0.5)
        return False

    def _stop_saving(self):
        """Give PX4 no settings file, so it does not save while flying.

        PX4 saves about every 2 s while settings change, then compares the file with memory.
        If the wind changes in between, they differ and PX4 sleeps 10 ms before a retry. That
        sleep counts simulated time, which cannot advance until the save is done: PX4 hangs
        for good. Our settings folder is thrown away anyway.
        """
        subprocess.run([str(PX4_DIR / "bin/px4-param"), "--instance", str(self.instance), "select"],
                       check=True, timeout=10, stdout=subprocess.DEVNULL)

    def arm(self, timeout=30.0) -> bool:
        """Enter offboard mode and arm; retries while PX4's own checks still fail."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.armed and self.offboard:
                return True
            self.command(mav.MAV_CMD_DO_SET_MODE, mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, OFFBOARD)
            self.command(mav.MAV_CMD_COMPONENT_ARM_DISARM, 1)
            time.sleep(0.5)
        return False

    def land(self):
        """Call about once a second until `armed` is False.

        PX4 normally stops the motors itself after touchdown. In gusts it can hesitate,
        so once it reports being on the ground we ask; PX4 refuses this in the air.
        """
        self.command(mav.MAV_CMD_COMPONENT_ARM_DISARM if self.on_ground
                     else mav.MAV_CMD_NAV_LAND)

    def close(self):
        self._running = False
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.proc.pid, sig)
                self.proc.wait(3)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        shutil.rmtree(self.folder, ignore_errors=True)     # our own temporary folder
