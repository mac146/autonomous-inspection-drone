"""One-window cockpit: runs Gazebo unseen and serves the controls to a browser.

    bash simulation/cockpit.sh          (or double-click fly.bat on Windows)

Listens on this computer only. Uses Gazebo's own Python bindings, so there is no ROS
bridge or extra terminal to start.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image
from gz.msgs10.laserscan_pb2 import LaserScan
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.twist_pb2 import Twist
from gz.transport13 import Node

from decision_engine.ai_adapter import AIModelAdapter
from decision_engine.budget_planner import BudgetPlannerEngine
from decision_engine.note_reader import by_urgency, read_notes
from decision_engine.rule_based import RuleBasedEngine
from perception.camera_detector import detect_corrosion
from perception.blade_detector import BACKBONE, BladeDetector
from perception.tower_position import FRESH_S as TOWERS_FRESH_S, TowerPosition
from perception.turbine_finder import find_blade_angle, find_tower
from perception.zoom_photo import aim, blade_end, blade_offset, crop, from_boxes, judge
from simulation.cockpit import control
from simulation.cockpit.child import start_child
from simulation.cockpit.control import Pilot
from simulation.cockpit.layout import (
    BLADE_LENGTH, CAM_FORWARD, CAM_HFOV, PAD, SITES, TOWER_RADIUS)
from simulation.cockpit.obstacles import Avoider, without_seams
from simulation.cockpit.recorder import Recorder
from simulation.cockpit.scenery import ZOOM_HFOV, chord, expose
from simulation.cockpit.world import build_world

TICK_S = 0.05
ENGINES = {"budget": BudgetPlannerEngine, "rules": RuleBasedEngine, "heuristic": AIModelAdapter}


def to_rgb(msg):
    return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)


def to_jpeg(rgb, quality=80):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


class Feed:
    """Latest JPEG of one camera; viewers wait for the next one."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg, self.n = None, 0

    def put(self, jpeg):
        with self.cond:
            self.jpeg, self.n = jpeg, self.n + 1
            self.cond.notify_all()

    def wait(self, seen, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.n != seen, timeout)
            return self.jpeg, self.n


class Cockpit:
    def __init__(self, engine, site):
        self.recorder = None
        self.towers = TowerPosition()        # keeps its place by the towers; only with PX4
        self.gps_cut = None          # (seconds after takeoff, for how long), to test that
        self.took_off_at = None
        self.px4 = None              # None: idealised drone moved directly by Gazebo
        self.arming = False
        self.lock = threading.Lock()
        self.events = deque(maxlen=60)
        self.photos: dict = {}
        self.findings: list = []
        self.feeds = {"nose": Feed(), "chase": Feed()}
        self.pose, self.pose_at = None, 0.0
        self.detections, self.frame_id = [], 0
        self.zoom = site.zoom
        self.zoom_aim = (0.0, 0.0)   # yaw from the heading, and pitch
        self.zoom_shots: list = []   # (time, aim, position, heading, distance): where it pointed
        self.zoom_photo = None       # newest photo waiting for the detector
        self.zoom_ready = threading.Event()
        if site.zoom:
            self.feeds["zoom"] = Feed()
            cv2.setNumThreads(4)     # leave the other cores to the simulator and PX4
            self.detector = BladeDetector(zoom=True)
        self.pilot = Pilot(engine, site, self._event)
        self.pilot.obstacles = Avoider(site.fence_x, site.fence_y)
        self.node = Node()
        self.pub = self.node.advertise("/model/drone/cmd_vel", Twist)
        self.node.subscribe(Pose, "/model/drone/pose", self._on_pose)
        self.node.subscribe(Image, "/cockpit/nose", self._on_nose)
        self.node.subscribe(Image, "/cockpit/chase", self._on_chase)
        if site.zoom:
            self.node.subscribe(Image, "/cockpit/zoom", self._on_zoom)
            threading.Thread(target=self._zoom_loop, daemon=True).start()
        self.node.subscribe(LaserScan, "/cockpit/lidar", self._on_lidar)
        self.node.subscribe(LaserScan, "/cockpit/around", self._on_around)

    # Called with self.lock held (from the control loop or a web request).
    def _event(self, kind, text):
        entry = {"id": time.time_ns(), "kind": kind, "text": text}
        camera = self.feeds["zoom" if self.zoom else "nose"]
        if kind == "finding" and camera.jpeg:
            entry["photo"] = f"/photo/{len(self.photos)}.jpg"
            self.photos[entry["photo"]] = camera.jpeg
        self.events.append(entry)
        print(f"[{kind}] {text}", flush=True)
        if self.recorder:
            auto = self.pilot.auto
            finding = auto.findings[-1] if kind == "finding" and auto and auto.findings else None
            self.recorder.event(kind, text, finding, self.photos.get(entry.get("photo")))

    def snapshot(self):
        """Copies for the recorder; holds the lock only while copying."""
        with self.lock:
            p, link = self.pilot, self.px4
            auto = p.auto or p.waiting
            truth = link.truth if link else None
            return {
                "mode": p.mode, "changing_battery": bool(p.waiting),
                "pos": self.pose[0] if self.pose else (0.0, 0.0, 0.0),
                "battery": p.battery, "speed": math.sqrt(sum(v * v for v in p.vel)),
                "wind": tuple(p.wind_now) if link else None,
                "true_pos": (truth[0][0], truth[0][1], truth[0][2] + PAD[2]) if truth else None,
                "flown_by": "PX4" if link else "simple drone",
                "turbines": [{"id": t.id, "x": t.x, "y": t.y, "priority": t.priority}
                             for t in p.turbines],
                "auto": {"index": auto.i, "looking": auto.phase in (
                             "SCAN", "LOOK", "BLADES", "RELOOK", "DWELL"),
                         "judged": [auto.place(j) for j in auto.judged],
                         "not_inspected": list(auto.not_inspected)} if auto else None,
            }

    def use_px4(self, link):
        self.px4 = link
        self.pilot.wind = link.wind_speed if link else 0.0
        self.pilot.wind_to_towers = link.wind[0] if link else 0.0
        self.pose = None             # from now on only PX4 says where the drone is

    def _on_pose(self, m):
        if self.px4:
            return
        p, q = m.position, m.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        self.pose, self.pose_at = ((p.x, p.y, p.z), yaw), time.monotonic()

    def _on_nose(self, m):
        rgb = to_rgb(m)
        found = [] if self.zoom else detect_corrosion(rgb, CAM_HFOV)
        view = rgb.copy()
        for d in found:
            x, y, w, h = d.box
            cv2.rectangle(view, (x, y), (x + w, y + h), (255, 210, 0), 2)
            cv2.putText(view, f"corrosion {d.confidence:.0%}", (x, max(16, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 210, 0), 2)
        self.feeds["nose"].put(to_jpeg(view))
        with self.lock:
            if not self.zoom:
                self.detections, self.frame_id = found, self.frame_id + 1
            auto = self.pilot.auto
            hub = auto and auto.wants_blade_angle
        if hub:                          # slow-ish, so not while holding the lock
            angle = find_blade_angle(rgb, CAM_HFOV, *hub, BLADE_LENGTH)
            if angle is not None:
                with self.lock:
                    auto.blade_angle_seen(angle)

    def _aim_zoom(self):
        """Point the zoom camera where the autopilot wants it. Called with the lock held."""
        auto = self.pilot.auto
        wanted = auto.zoom_target(self.pose[0]) if auto else None
        if wanted is None:
            self.zoom_aim, distance = (0.0, 0.0), None
        else:
            pos, yaw = self.pose
            (x, y, z), angle, along = wanted
            behind = pos[0] > x
            self.zoom_looks_at = angle, chord(along), behind
            self.zoom_near_tip = along > BLADE_LENGTH - 1.3
            self.zoom_point = auto.turbines[auto.i].id, y, z
            target = x, y, z
            camera = (pos[0] + CAM_FORWARD * math.cos(yaw), pos[1] + CAM_FORWARD * math.sin(yaw),
                      pos[2])
            self.zoom_aim, distance = aim(camera, target, yaw), math.dist(camera, target)
            if abs(self.zoom_aim[0]) > 0.6 or abs(self.zoom_aim[1]) > 0.6:
                self.zoom_aim, distance = (0.0, 0.0), None   # still turning, or not there yet
        self.zoom_shots = (self.zoom_shots + [(time.monotonic(), self.zoom_aim, *self.pose,
                                               distance,
                                               (self.zoom_looks_at, self.zoom_point, self.zoom_near_tip)
                                               if distance else None)])[-40:]

    def _on_zoom(self, m):
        taken = time.monotonic() - 0.12      # rendering and delivery, measured roughly
        rgb = to_rgb(m)
        with self.lock:
            shot = min(self.zoom_shots, key=lambda s: abs(s[0] - taken), default=None)
            self.zoom_photo = rgb, shot
        if shot and shot[4]:
            (angle, width, behind), (turbine, y, z), near_tip = shot[5]
            off = blade_offset(rgb, ZOOM_HFOV, shot[4], angle, width, behind)
            if off:
                end = near_tip and blade_end(rgb, ZOOM_HFOV, shot[4], angle, width, behind, off)
                y, z = y + (-off[0] if behind else off[0]), z + off[1]
                with self.lock:
                    if self.pilot.auto:
                        self.pilot.auto.blade_seen(turbine, angle, (y, z))
                        if near_tip and end is not None:
                            tip = y - math.sin(angle) * end, z + math.cos(angle) * end
                            self.pilot.auto.blade_seen(turbine, angle, tip, end=True)
            else:
                with self.lock:
                    if self.pilot.auto:
                        self.pilot.auto.blade_missed(turbine)
        self.zoom_ready.set()

    def _zoom_loop(self):
        """Judge the newest photo. Slower than the camera, so older photos are skipped."""
        while True:
            self.zoom_ready.wait()
            self.zoom_ready.clear()
            with self.lock:
                rgb, shot = self.zoom_photo
            distance = shot[4] if shot else None
            if distance:
                view, boxes = judge(self.detector, rgb, ZOOM_HFOV, distance, *shot[5][0], expose)
            else:
                view, boxes = expose(crop(rgb, ZOOM_HFOV, 5.0)), []
            picture = cv2.resize(view, (720, 720), interpolation=cv2.INTER_AREA)
            k = 720 / view.shape[0]
            for d in boxes:
                x, y, w, h = (int(v * k) for v in d.box)
                cv2.rectangle(picture, (x, y), (x + w, y + h), (255, 90, 40), 3)
                cv2.putText(picture, f"damage {d.confidence:.0%}", (x, max(22, y - 9)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 90, 40), 2)
            self.feeds["zoom"].put(to_jpeg(picture, 88))
            with self.lock:
                self.detections = from_boxes(boxes, view.shape[0], rgb.shape[0], ZOOM_HFOV,
                                             *shot[1], shot[2]) if distance else []
                self.frame_id += bool(distance)

    def _on_lidar(self, m):
        tower = find_tower(m.ranges, m.angle_min, m.angle_step, TOWER_RADIUS)
        with self.lock:
            if tower and self.pose and self.pilot.auto:
                # Measured from the LiDAR, which sits in front of the drone's centre.
                self.pilot.auto.tower_seen(*self.pose, tower[0] + CAM_FORWARD, tower[1])

    def _on_around(self, m):
        taken, ranges = time.monotonic() - 0.1, without_seams(m.ranges)
        with self.lock:
            link = self.px4
            if link and link.estimate and link.armed:
                self.towers.add_scan(ranges, taken, link.estimate[1], learn=link.gps)
            self.pilot.obstacles.add_scan(ranges, taken)

    def _on_chase(self, m):
        self.feeds["chase"].put(to_jpeg(to_rgb(m)))

    @property
    def ready(self):
        return self.pose is not None and all(f.jpeg for f in self.feeds.values())

    def control_loop(self):
        last = time.monotonic()
        while True:
            time.sleep(TICK_S)
            now = time.monotonic()
            dt, last = min(0.2, now - last), now
            if self.px4:
                self._px4_tick(dt, now)
                continue
            cmd = Twist()
            if self.pose and now - self.pose_at < 0.5:     # stale position -> hold still
                pos, yaw = self.pose
                with self.lock:
                    vx, vy, vz, w = self.pilot.step(
                        dt, now, pos, yaw, self.detections, self.frame_id)
                    self._aim_zoom()
                cmd.linear.x, cmd.linear.y, cmd.linear.z, cmd.angular.z = vx, vy, vz, w
            self.pub.publish(cmd)

    def _px4_tick(self, dt, now):
        """Fly on what PX4 believes; the true position is only used for the picture."""
        link = self.px4
        if link.proc.poll() is not None:
            return
        if link.estimate:
            (x, y, z), yaw = link.estimate
            with self.lock:
                x, y = (float(v) for v in self.towers.step(now, (x, y), link.velocity))
                yaw += self.towers.turn
                helped = now - self.towers.fixed_at < TOWERS_FRESH_S
            if helped:
                link.send_position(x, y)
            self.pose, self.pose_at = ((x, y, z + PAD[2]), yaw), link.estimate_at
            self._test_gps(link, now)
        if not self.pose or now - self.pose_at > 0.5:
            link.set_velocity(0, 0, 0)
            return
        with self.lock:
            mode = self.pilot.mode
            if mode != "LANDED" and not (link.armed and link.offboard):
                if not self.arming:
                    self.arming = True
                    threading.Thread(target=self._arm, daemon=True).start()
                link.set_velocity(0, 0, 0)
                return
            self.pilot.wind_now, self.pilot.on_ground = link.wind_estimate, link.on_ground
            _, _, _, turn = self.pilot.step(dt, now, *self.pose, self.detections, self.frame_id)
            self._aim_zoom()
            link.set_velocity(*self.pilot.vel, turn)
            if self.pilot.mode == "LANDED" and link.armed and now - self.land_at > 1.0:
                self.land_at = now
                link.land()          # PX4 touches down and disarms itself

    def _test_gps(self, link, now):
        if not self.gps_cut or not link.armed:
            return
        self.took_off_at = self.took_off_at or now
        start, seconds = self.gps_cut
        if now - self.took_off_at > start:
            link.lose_gps()
            with self.lock:
                self._event("warning", f"TEST: GPS switched off for {seconds:g} s")
            self.gps_cut = None
            threading.Timer(seconds, link.lose_gps, (False,)).start()

    land_at = 0.0
    follow = [0.0, 0.0, PAD[2], 0.0]

    def _arm(self):
        ok = self.px4.arm()
        with self.lock:
            if not ok:
                self.pilot.mode, self.pilot.auto = "LANDED", None
                self._event("warning", f"PX4 refused to start the motors: see {self.px4.log.name}")
            self.arming = False

    def draw_loop(self):
        """Show the drone where it truly is, with its real tilt."""
        while True:
            time.sleep(1 / 30)
            with self.px4.lock:
                truth, q = self.px4.truth, self.px4.truth_quat
            if not truth:
                continue
            both = Pose_V()
            m, level = both.pose.add(), both.pose.add()
            m.name, level.name = "drone", "gimbal"
            m.position.x, m.position.y = truth[0][0], truth[0][1]
            m.position.z = truth[0][2] + PAD[2]
            m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = q
            # The gimbal keeps the camera and LiDAR level: position and heading, no tilt.
            level.position.CopyFrom(m.position)
            level.orientation.w, level.orientation.z = math.cos(truth[1] / 2), math.sin(truth[1] / 2)
            if self.zoom:
                z = both.pose.add()
                z.name, heading = "zoom", truth[1]
                yaw, pitch = heading + self.zoom_aim[0], -self.zoom_aim[1]   # + pitch is down
                z.position.x = m.position.x + CAM_FORWARD * math.cos(heading)
                z.position.y = m.position.y + CAM_FORWARD * math.sin(heading)
                z.position.z = m.position.z
                cy, sy, cp, sp = (math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2),
                                  math.sin(pitch / 2))
                z.orientation.w, z.orientation.x = cy * cp, -sy * sp
                z.orientation.y, z.orientation.z = cy * sp, sy * cp
                # The outside camera follows smoothly and stays level: easier to watch.
                turn = math.remainder(heading - self.follow[3], 2 * math.pi)
                ease = (0.12, 0.12, 0.12, 0.06)
                for k, step in enumerate((truth[0][0] - self.follow[0], truth[0][1] - self.follow[1],
                                          m.position.z - self.follow[2], turn)):
                    self.follow[k] += ease[k] * step
                x, y, height, way = self.follow
                c = both.pose.add()
                c.name = "chase"
                c.position.x, c.position.y = x - 5.2 * math.cos(way), y - 5.2 * math.sin(way)
                c.position.z = max(0.6, height + 1.5)
                tilt = 0.14
                c.orientation.w = math.cos(way / 2) * math.cos(tilt / 2)
                c.orientation.x = -math.sin(way / 2) * math.sin(tilt / 2)
                c.orientation.y = math.cos(way / 2) * math.sin(tilt / 2)
                c.orientation.z = math.sin(way / 2) * math.cos(tilt / 2)
            self.node.request("/world/cockpit/set_pose_vector", both, Pose_V, Boolean, 200)

    def _flight_info(self):
        if not self.px4:
            return {"name": "simple", "error": None, "arming": False}
        e, t = self.pose, self.px4.truth
        return {"name": "PX4", "arming": self.arming, "wind": self.px4.wind_speed,
                "error": round(math.dist(e[0], (*t[0][:2], t[0][2] + PAD[2])), 2) if e and t else None,
                "sideways_error": round(math.dist(e[0][:2], t[0][:2]), 2) if e and t else None,
                "gps": self.px4.gps}

    def status(self):
        with self.lock:
            p = self.pilot
            pos, yaw = self.pose or ((0, 0, 0), 0)
            auto = p.auto
            return {
                "flight": self._flight_info(),
                "ready": self.ready, "mode": p.mode, "battery": round(p.battery, 1),
                "minutes": round(p.energy_wh / 0.016568 / 60, 1),
                "pos": [round(v, 2) for v in pos], "yaw": round(yaw, 3),
                "speed": round(math.sqrt(sum(v * v for v in p.vel)), 1),
                "lidar_age": round(min(99.0, p.obstacles.age), 2) if p.obstacles.now else None,
                "warning": p.warning, "engine": p.engine.name, "zoom": self.zoom,
                "changing_battery": bool(p.waiting),
                "looking_for": auto.damage if auto else "corrosion",
                "target": (auto.turbines[auto.i].id if auto and auto.i < len(auto.turbines)
                           else None),
                "photos": self.frame_id,         # judged so far
                "sees": [round(d.confidence, 2) for d in self.detections],
                "turbines": [{"id": t.id, "x": t.x, "y": t.y, "priority": t.priority,
                              "found": bool(auto) and any(f["target_id"] == t.id for f in auto.findings)}
                             for t in p.turbines],
                "events": list(self.events),
                "report": bool(self.recorder and self.recorder.latest_report),
            }


def make_handler(cockpit, port):
    page = (Path(__file__).parent / "index.html").read_bytes()
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True      # send small replies at once

        def log_message(self, *args):
            pass

        def _send(self, body, kind="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                self.wfile.write(body)
            except OSError:              # the browser went away
                self.close_connection = True

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self._send(b"{}", code=403)
            if self.path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif self.path == "/status":
                self._send(json.dumps(cockpit.status()).encode())
            elif self.path == "/report" and cockpit.recorder and cockpit.recorder.latest_report:
                self._send(cockpit.recorder.latest_report.read_bytes(), "text/html; charset=utf-8")
            elif self.path in cockpit.photos:
                self._send(cockpit.photos[self.path], "image/jpeg")
            elif self.path.startswith("/video/") and self.path[7:] in cockpit.feeds:
                self._stream(cockpit.feeds[self.path[7:]])
            else:
                self._send(b"{}", code=404)

        def _stream(self, feed):
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = 0
            try:
                while True:
                    jpeg, seen = feed.wait(seen)
                    if jpeg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except OSError:
                pass

        def do_POST(self):
            body = self.rfile.read(min(4096, int(self.headers.get("Content-Length") or 0)))
            # The custom header stops other websites from sending commands.
            if self.headers.get("Host") not in hosts or self.headers.get("X-Cockpit") != "1":
                return self._send(b"{}", code=403)
            try:
                data = json.loads(body)
                now = time.monotonic()
                with cockpit.lock:
                    if self.path == "/input":
                        cockpit.pilot.set_input(*(float(data[k]) for k in
                                                  ("forward", "left", "up", "turn")), now)
                    elif self.path == "/command":
                        cockpit.pilot.command(str(data["name"]), now)
                    else:
                        return self._send(b"{}", code=404)
            except (ValueError, KeyError, TypeError):
                return self._send(b"{}", code=400)
            self._send(b"{}")

    return Handler


def start_gazebo(world_xml, name="cockpit"):
    folder = Path.home() / "sim"
    folder.mkdir(exist_ok=True)
    world = folder / f"{name}.sdf"
    world.write_text(world_xml)
    log = open(folder / f"{name}.log", "w")
    # Its own process group, so stopping never touches another simulator.
    return start_child(["gz", "sim", "-s", "-r", str(world)], stdout=log)


def stop_gazebo(proc):
    for sig in (signal.SIGINT, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(4)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def start_px4(choice, wind, wind_to, port):
    """Start PX4, or return None to use the simple drone."""
    if choice == "simple":
        return None
    try:
        from simulation.cockpit.px4_link import PX4_DIR, Px4Link
        missing = None if (PX4_DIR / "bin/px4").exists() else f"PX4 is not in {PX4_DIR}"
    except ImportError as exc:
        missing = str(exc)
    if missing:
        if choice == "px4":
            sys.exit(f"{missing}. Run simulation/setup/03_install_px4.sh first.")
        print(f"Using the simple drone ({missing}; see simulation/setup/03_install_px4.sh).")
        return None
    dx, dy = {"away": (-0.8, 0.6), "turbines": (1, 0), "left": (0, 1), "right": (0, -1)}[wind_to]
    # Each cockpit port gets its own PX4 slot, so two can run side by side.
    link = Px4Link(instance=(port - 8765) % 10, wind=(wind * dx, wind * dy))
    if not link.wait_ready():
        link.close()
        sys.exit(f"PX4 did not start. Details: {link.log.name}")
    return link


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--engine", choices=ENGINES, default="budget")
    ap.add_argument("--flight", choices=["auto", "px4", "simple"], default="auto",
                    help="px4: real autopilot software; simple: idealised drone")
    ap.add_argument("--wind", type=float, default=3.0, help="wind speed in m/s (PX4 only)")
    ap.add_argument("--wind-to", choices=["away", "turbines", "left", "right"], 
                    help="where the wind blows; the autopilot refuses \"turbines\". Default: "
                         "away, or left on the blades site so that both sides can be inspected")
    ap.add_argument("--site", choices=SITES, default="small",
                    help="small: 4 turbines, 2 minutes; farm: 12 turbines, about 15 minutes, "
                         "with too little battery to look closely at everything; "
                         "blades: 4 turbines, both sides of every blade, about 6 minutes; "
                         "photos: 6 turbines with photos of real damage, judged by the "
                         "detector trained on real photos, about 15 minutes")
    ap.add_argument("--seed", type=int, help="another random layout, except on the small site")
    ap.add_argument("--notes", type=Path, help="JSON file of maintenance notes, {\"T1\": \"text\"}; "
                    "turbines with an urgent note are inspected first")
    ap.add_argument("--note-reader", choices=["keywords", "jev"], default="keywords",
                    help="who reads them, before takeoff: keywords is free and local; jev is a "
                         "hosted model that costs money for each note it has not read before")
    ap.add_argument("--battery-minutes", type=float, help="hovering time of one battery; usually 18")
    ap.add_argument("--lose-gps", metavar="START+SECONDS", help="a test: switch GPS off in flight, "
                    "for example 120+300 (PX4 only)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    # Not "localhost": Windows tries IPv6 first there, adding 2 s to each connection.
    url = f"http://127.0.0.1:{args.port}"

    ThreadingHTTPServer.daemon_threads = True
    if args.battery_minutes:         # before the pilot is made: it starts with a full one
        control.BATTERY_WH = args.battery_minutes * 60 * control.HOVER_WH_S
    site = SITES[args.site](args.seed) if args.seed and args.site != "small" else SITES[args.site]()
    if site.zoom and not BACKBONE.exists():
        sys.exit("The damage detector is missing: run "
                 "bash simulation/setup/04_blade_detector_data.sh --network-only")
    if site.zoom and args.flight == "simple":
        sys.exit("This site needs PX4: run simulation/setup/03_install_px4.sh")
    wind_to = args.wind_to or ("left" if site.blades else "away")
    if args.notes:
        readings = read_notes(json.loads(args.notes.read_text(encoding="utf-8")), args.note_reader,
                              ROOT / "results" / "jev_notes.json")
        site.turbines = by_urgency(site.turbines, readings)
        print("From the maintenance notes, urgent: "
              + (", ".join(t.id for t in site.turbines if readings.get(t.id)) or "none"), flush=True)
    cockpit = Cockpit(ENGINES[args.engine](), site)
    if args.lose_gps:
        try:
            start, seconds = map(float, args.lose_gps.split("+"))
        except ValueError:
            sys.exit("--lose-gps needs two numbers of seconds, for example 120+300")
        cockpit.gps_cut = start, seconds
    try:
        web = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(cockpit, args.port))
    except OSError:
        sys.exit(f"Port {args.port} is busy. The cockpit may already be open at {url}")

    def quit_now(*_):
        raise KeyboardInterrupt
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, quit_now)

    print("Starting the simulator...", flush=True)
    px4 = None
    gazebo = None
    try:
        px4 = start_px4(args.flight, args.wind, wind_to, args.port)
        gazebo = start_gazebo(build_world(site.turbines, gimbal=px4 is not None,
                                           photos=site.zoom, obstacles=site.obstacles),
                              f"cockpit_{args.port}")
        cockpit.use_px4(px4)
        cockpit.recorder = Recorder(ROOT / "flights", args.site, cockpit.pilot.engine.name,
                                    cockpit.snapshot).start()
        threading.Thread(target=web.serve_forever, daemon=True).start()
        threading.Thread(target=cockpit.control_loop, daemon=True).start()
        if px4:
            threading.Thread(target=cockpit.draw_loop, daemon=True).start()
        deadline = time.monotonic() + 60
        while not cockpit.ready:
            if gazebo.poll() is not None or time.monotonic() > deadline:
                sys.exit("The simulator did not start. Details: ~/sim/cockpit_*.log")
            time.sleep(0.2)
        print(f"\nReady. Fly here:  {url}\nTo stop: close this window or press Ctrl+C.\n",
              flush=True)
        if not args.no_browser:
            try:
                subprocess.Popen(["/mnt/c/Windows/explorer.exe", url],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                pass
        gazebo.wait()
        sys.exit("The simulator stopped. Details: ~/sim/cockpit_*.log")
    except KeyboardInterrupt:
        print("Stopping...", flush=True)
    finally:
        if cockpit.recorder:
            cockpit.recorder.close()
        if px4:
            px4.close()
        if gazebo:
            stop_gazebo(gazebo)


if __name__ == "__main__":
    main()
