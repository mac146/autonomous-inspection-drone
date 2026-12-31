#!/usr/bin/env python3
"""Side-by-side ROS 2 node: hard-rules drone vs AI-brain (Jev) drone.

Two drones inspect two identical towers at once. Both meet the SAME borderline
anomaly (confidence ~0.72, just under the rules' fixed 0.75 threshold):

  * drone_rule (hard rules): REVISITs -- a few hesitant bobs, then moves on
    without a thorough look (its fixed threshold says "not confident enough").
  * drone_ai  (Jev):        INVESTIGATEs -- weighs close range + ample battery
    and closes in for a proper inspection.

Same perception, same safety layer; only the decision engine differs. The AI model
runs async (its ~1-2 s latency never stalls the 5 Hz control/safety loop).
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist

from environment_state.state import EnvironmentState
from perception.observation import Observation
from decision_engine.rule_based import RuleBasedEngine
from decision_engine.types import Action, Decision
from safety_policy.safety import SafetyPolicy

STANDOFF = 4.0
INSPECT_TOP_Z = 18.0
ANOMALY_BAND = (9.0, 11.0)
BORDERLINE_CONF = 0.72          # under the rules' 0.75 high threshold
KP, VMAX, ARRIVE_EPS = 0.9, 0.9, 0.6
INVESTIGATE_TICKS, REVISIT_GIVEUP = 25, 3
CLIMB = 1.2


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class DroneAgent:
    def __init__(self, node: Node, name: str, tower_xy, engine, use_ai: bool):
        self.node, self.name, self.tower_xy = node, name, tower_xy
        self.engine, self.use_ai = engine, use_ai
        self.safety = SafetyPolicy()
        self.base = (0.0, tower_xy[1], 2.0)
        self.pose = None
        self.battery = 100.0
        self.investigate_left = 0
        self.revisits = 0
        self.anomaly_pending = False
        self.anomaly_done = False
        self.returning = False
        self.done = False
        self.last_action = ""
        self._lock = threading.Lock()
        self._latest = None
        self._decision = Decision(Action.CONTINUE_INSPECTION.value, "start", 0.5, name)
        node.create_subscription(Pose, f"/model/{name}/pose", self._on_pose, 10)
        self.pub = node.create_publisher(Twist, f"/model/{name}/cmd_vel", 10)
        if use_ai:
            threading.Thread(target=self._model_loop, daemon=True).start()

    def _on_pose(self, msg: Pose):
        self.pose = (msg.position.x, msg.position.y, msg.position.z)

    def _model_loop(self):
        while not self.done:
            with self._lock:
                snap = self._latest
            if snap is None:
                time.sleep(0.2); continue
            st, obs = snap
            try:
                d = self.engine.decide(st, obs)
                with self._lock:
                    self._decision = d
            except Exception:
                pass
            time.sleep(0.4)

    def _observe(self, x, y, z):
        dist = max(0.0, math.hypot(self.tower_xy[0] - x, self.tower_xy[1] - y) - 1.0)
        near = ANOMALY_BAND[0] <= z <= ANOMALY_BAND[1]
        close = dist < (STANDOFF + 2.0)
        if near and close and not self.anomaly_done:
            self.anomaly_pending = True
        anomaly = bool(self.anomaly_pending and not self.anomaly_done)
        conf = BORDERLINE_CONF if anomaly else 0.2
        obs = Observation("tower", anomaly, "corrosion" if anomaly else None,
                          conf, dist, [x, y, z], self.name)
        prog = _clamp((z - 2.0) / (INSPECT_TOP_Z - 2.0), 0.0, 1.0)
        st = EnvironmentState([x, y, z], z, VMAX, self.battery, dist, prog, anomaly,
                              conf, [], "INSPECTING", self.name, time.time())
        return st, obs, prog

    def _waypoint(self, action, x, y, z):
        cx, cy = self.tower_xy[0] - STANDOFF, self.tower_xy[1]
        if action == Action.RETURN_TO_BASE.value:
            return self.base
        if action == Action.PAUSE_INSPECTION.value:
            return (x, y, z)
        if action == Action.INVESTIGATE_ANOMALY.value:
            return (self.tower_xy[0] - (STANDOFF - 1.8), cy, z)   # close in
        if action == Action.REVISIT_LOCATION.value:
            return (cx, cy, max(6.0, z - 2.5))                    # bob down for a 2nd look
        if self.anomaly_pending and not self.anomaly_done:
            return (cx, cy, z)                                    # hold at anomaly
        return (cx, cy, min(INSPECT_TOP_Z, z + CLIMB))

    def tick(self):
        if self.pose is None or self.done:
            return
        x, y, z = self.pose
        self.battery = max(0.0, self.battery - 0.05)
        st, obs, prog = self._observe(x, y, z)
        with self._lock:
            self._latest = (st, obs)
            ai_dec = self._decision
        decision = ai_dec if self.use_ai else self.engine.decide(st, obs)
        result = self.safety.validate(st, decision)
        action = result.approved.decision

        if prog >= 0.95 or action == Action.RETURN_TO_BASE.value:
            self.returning = True
        if self.returning:
            action = Action.RETURN_TO_BASE.value
        if self.anomaly_done and action == Action.INVESTIGATE_ANOMALY.value:
            action = Action.CONTINUE_INSPECTION.value

        if action == Action.INVESTIGATE_ANOMALY.value:
            if self.investigate_left == 0:
                self.investigate_left = INVESTIGATE_TICKS
                self.node.get_logger().info(f"[{self.name}] INVESTIGATE_ANOMALY (closing in).")
            self.investigate_left -= 1
            if self.investigate_left <= 0:
                self.anomaly_done = True
                self.anomaly_pending = False
        elif action == Action.REVISIT_LOCATION.value and self.anomaly_pending:
            if self.revisits == 0 or z <= 7.0:   # count each downward bob
                self.revisits += 1
                self.node.get_logger().info(f"[{self.name}] REVISIT ({self.revisits}) -- not confident enough.")
            if self.revisits >= REVISIT_GIVEUP:
                self.anomaly_done = True
                self.anomaly_pending = False
                self.node.get_logger().info(f"[{self.name}] gave up; moving on WITHOUT a full inspection.")

        tgt = self._waypoint(action, x, y, z)
        tw = Twist()
        tw.linear.x = _clamp(KP * (tgt[0] - x), -VMAX, VMAX)
        tw.linear.y = _clamp(KP * (tgt[1] - y), -VMAX, VMAX)
        tw.linear.z = _clamp(KP * (tgt[2] - z), -VMAX, VMAX)
        self.pub.publish(tw)

        if action == Action.RETURN_TO_BASE.value and math.dist((x, y, z), self.base) < ARRIVE_EPS:
            self.pub.publish(Twist())
            self.node.get_logger().info(f"[{self.name}] done (battery {self.battery:.0f}%).")
            self.done = True


class CompareNode(Node):
    def __init__(self):
        super().__init__("compare_node")
        from decision_engine.ai_adapter import AIModelAdapter
        from decision_engine.typesafe_model import make_typesafe_model
        model = os.environ.get("AI_MODEL", "jev-latest")
        self.rule = DroneAgent(self, "drone_rule", (15.0, -6.0), RuleBasedEngine(), use_ai=False)
        self.ai = DroneAgent(self, "drone_ai", (15.0, 6.0),
                             AIModelAdapter(make_typesafe_model(model), timeout_s=25.0), use_ai=True)
        self.create_timer(1.0 / 5.0, self._tick)
        self.get_logger().info(f"compare: drone_rule=hard rules | drone_ai=Jev ({model}).")

    def _tick(self):
        self.rule.tick()
        self.ai.tick()
        if self.rule.done and self.ai.done:
            self.get_logger().info("Both missions complete.")
            rclpy.shutdown()


def main():
    rclpy.init()
    node = CompareNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        for a in (node.rule, node.ai):
            try:
                if rclpy.ok():
                    a.pub.publish(Twist())
            except Exception:
                pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
