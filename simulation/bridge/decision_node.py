#!/usr/bin/env python3
"""ROS 2 node: drive the Gazebo drone with the AI decision layer.

    /model/drone/pose (sim) -> perception -> EnvironmentState
                            -> decision engine -> safety policy
                            -> velocity command -> /model/drone/cmd_vel (sim)

Engine selection (env var):
    AI_MODEL=deepseek/deepseek-v4-flash   -> hosted LLM via OpenRouter (classifier)
    (unset)                               -> deterministic RuleBasedEngine

Because a hosted LLM is slow (~10-15 s) and the link is flaky, in AI mode the
model runs in a BACKGROUND thread: it re-decides continuously from the latest
state, and the 5 Hz control loop always applies the most recent decision. The
deterministic safety policy still validates every tick, so safety never waits on
the model. The mission is paced slowly in AI mode so the model's decisions have
time to take effect while the drone is still at the relevant spot.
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

# --- Mission geometry (matches worlds/inspection.sdf) ---
BASE = (0.0, 0.0, 2.0)
TOWER_XY = (15.0, 0.0)
TOWER_RADIUS = 1.0
STANDOFF = 4.0
INSPECT_START_Z = 2.0
INSPECT_TOP_Z = 18.0
ANOMALY_BAND = (9.0, 11.0)
TARGET_ID = "tower-1"

KP = 0.9
ARRIVE_EPS = 0.6
TICK_HZ = 5.0
INVESTIGATE_TICKS = 25
CLIMB_LOOKAHEAD = 1.5


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class DecisionNode(Node):
    def __init__(self) -> None:
        super().__init__("decision_node")
        self.safety = SafetyPolicy()

        model = os.environ.get("AI_MODEL", "").strip()
        provider = os.environ.get("AI_PROVIDER", "openrouter").strip().lower()
        self.use_ai = bool(model)
        if self.use_ai:
            from decision_engine.ai_adapter import AIModelAdapter
            if provider == "typesafe":
                from decision_engine.typesafe_model import make_typesafe_model
                model_fn = make_typesafe_model(model)
                label = f"TypeSafe System One (Jev) '{model}'"
            else:
                from decision_engine.openrouter_model import make_openrouter_model
                model_fn = make_openrouter_model(model, http_timeout=20.0)
                label = f"OpenRouter '{model}'"
            self.engine = AIModelAdapter(model_fn, timeout_s=25.0)
            self.vmax = 0.7                      # slow so slow decisions still apply
            self.get_logger().info(f"AI engine: {label} (async).")
        else:
            self.engine = RuleBasedEngine()
            self.vmax = 3.0
            self.get_logger().info("Engine: deterministic RuleBasedEngine.")

        self.pose: tuple[float, float, float] | None = None
        self.battery = 100.0
        self.investigate_left = 0
        self.anomaly_pending = False     # latched once the anomaly is seen
        self.pending_ticks = 0           # how long we've waited at the anomaly
        self.anomaly_done = False
        self.returning = False
        self.mission_done = False
        self.cycle = 0
        self.last_action = ""
        self.inspection_results: list = []

        # Shared state for the async model worker.
        self._lock = threading.Lock()
        self._latest = None                      # (state, obs) for the worker
        self._decision = Decision(
            Action.CONTINUE_INSPECTION.value, "startup default", 0.5, TARGET_ID)

        self.create_subscription(Pose, "/model/drone/pose", self._on_pose, 10)
        self.cmd_pub = self.create_publisher(Twist, "/model/drone/cmd_vel", 10)
        self.create_timer(1.0 / TICK_HZ, self._tick)

        if self.use_ai:
            self._worker = threading.Thread(target=self._model_loop, daemon=True)
            self._worker.start()
        self.get_logger().info("decision_node up; waiting for drone pose...")

    def _on_pose(self, msg: Pose) -> None:
        self.pose = (msg.position.x, msg.position.y, msg.position.z)

    # Background model worker (AI mode only): re-decide from the latest state.
    def _model_loop(self) -> None:
        while not self.mission_done:
            with self._lock:
                snap = self._latest
            if snap is None:
                time.sleep(0.2)
                continue
            state, obs = snap
            try:
                d = self.engine.decide(state, obs)
                with self._lock:
                    self._decision = d
                self.get_logger().info(f"[LLM] {d.decision}: {d.reason}")
            except Exception as exc:  # ModelError, network, timeout
                self.get_logger().warn(
                    f"[LLM] call failed ({exc}); keeping last decision.")
            time.sleep(0.4)

    def _observe(self, x: float, y: float, z: float):
        dist_to_tower = max(0.0, math.hypot(TOWER_XY[0] - x, TOWER_XY[1] - y) - TOWER_RADIUS)
        near_band = ANOMALY_BAND[0] <= z <= ANOMALY_BAND[1]
        close = dist_to_tower < (STANDOFF + 2.0)
        # Latch the anomaly: a real defect does not vanish between the model's
        # (slow, async) samples, so once seen it stays flagged until investigated.
        if near_band and close and not self.anomaly_done:
            self.anomaly_pending = True
        anomaly = bool(self.anomaly_pending and not self.anomaly_done)
        confidence = 0.85 if anomaly else 0.2
        obs = Observation(
            object="tower", anomaly_detected=anomaly,
            anomaly_type="corrosion" if anomaly else None, confidence=confidence,
            distance=dist_to_tower, position=[x, y, z], target_id=TARGET_ID)
        progress = _clamp(
            (z - INSPECT_START_Z) / (INSPECT_TOP_Z - INSPECT_START_Z), 0.0, 1.0)
        state = EnvironmentState(
            drone_position=[x, y, z], altitude=z, velocity=self.vmax,
            battery=self.battery, distance_to_target=dist_to_tower,
            mission_progress=progress, anomaly_detected=anomaly,
            detection_confidence=confidence,
            previous_inspection_results=self.inspection_results,
            flight_status="INSPECTING", current_target_id=TARGET_ID,
            timestamp=time.time())
        return state, obs, progress

    def _waypoint(self, action: str, pos, z: float):
        col_x, col_y = TOWER_XY[0] - STANDOFF, TOWER_XY[1]
        if action == Action.RETURN_TO_BASE.value:
            return BASE
        if action == Action.PAUSE_INSPECTION.value:
            return pos
        if action == Action.INVESTIGATE_ANOMALY.value:
            return (TOWER_XY[0] - (STANDOFF - 1.5), col_y, z)   # close in, hold height
        if action == Action.REVISIT_LOCATION.value:
            return (col_x, col_y, max(INSPECT_START_Z, z - CLIMB_LOOKAHEAD))
        # Hold at the detected anomaly while the AI evaluates it.
        if self.anomaly_pending and not self.anomaly_done:
            return (col_x, col_y, z)
        # CONTINUE_INSPECTION / SKIP_LOW_PRIORITY_TARGET -> approach column + climb
        return (col_x, col_y, min(INSPECT_TOP_Z, z + CLIMB_LOOKAHEAD))

    def _go_to(self, target, pos) -> None:
        tw = Twist()
        tw.linear.x = _clamp(KP * (target[0] - pos[0]), -self.vmax, self.vmax)
        tw.linear.y = _clamp(KP * (target[1] - pos[1]), -self.vmax, self.vmax)
        tw.linear.z = _clamp(KP * (target[2] - pos[2]), -self.vmax, self.vmax)
        self.cmd_pub.publish(tw)

    def _tick(self) -> None:
        if self.pose is None or self.mission_done:
            return
        x, y, z = self.pose
        self.battery = max(0.0, self.battery - (0.05 if self.use_ai else 0.12))

        state, obs, progress = self._observe(x, y, z)
        with self._lock:
            self._latest = (state, obs)
            ai_decision = self._decision
        if obs.anomaly_detected and not any(
                abs(r["height"] - z) < 1.0 for r in self.inspection_results):
            self.inspection_results.append(
                {"height": round(z, 1), "confidence": obs.confidence,
                 "type": obs.anomaly_type})

        decision = ai_decision if self.use_ai else self.engine.decide(state, obs)
        result = self.safety.validate(state, decision)
        action = result.approved.decision

        if progress >= 0.95 or action == Action.RETURN_TO_BASE.value:
            if not self.returning:
                self.get_logger().info("Inspection complete; returning to base.")
            self.returning = True
        if self.returning:
            action = Action.RETURN_TO_BASE.value

        # The anomaly is handled; ignore a stale INVESTIGATE held over the model's
        # empty-response gaps so the drone doesn't re-investigate in place.
        if self.anomaly_done and action == Action.INVESTIGATE_ANOMALY.value:
            action = Action.CONTINUE_INSPECTION.value

        if action == Action.INVESTIGATE_ANOMALY.value:
            if self.investigate_left == 0:
                self.investigate_left = INVESTIGATE_TICKS
                self.get_logger().info(
                    f"Investigating anomaly at z={z:.1f} (confidence {obs.confidence}).")
            self.investigate_left -= 1
            if self.investigate_left <= 0:
                self.anomaly_done = True
                self.anomaly_pending = False
                self.get_logger().info("Anomaly investigation complete; resuming ascent.")
        elif self.anomaly_pending and not self.anomaly_done:
            # Holding at the anomaly for the AI's call -- but don't wait forever.
            self.pending_ticks += 1
            if self.pending_ticks > 200:   # ~40 s
                self.anomaly_done = True
                self.anomaly_pending = False
                self.get_logger().info(
                    "AI did not divert to the anomaly; proceeding with inspection.")

        self._go_to(self._waypoint(action, (x, y, z), z), (x, y, z))

        if action != self.last_action:
            self.get_logger().info(
                f"ACTION {action}  ({result.approved.reason})"
                f"{'  [SAFETY OVERRIDE]' if result.overridden else ''}")
            self.last_action = action

        self.cycle += 1
        if self.cycle % 10 == 0:
            self.get_logger().info(
                f"t={self.cycle / TICK_HZ:5.1f}s pos=({x:5.1f},{y:4.1f},{z:4.1f}) "
                f"batt={self.battery:5.1f}% prog={progress*100:4.0f}% "
                f"dist={obs.distance:4.1f} anomaly={obs.anomaly_detected} -> {action}")

        if action == Action.RETURN_TO_BASE.value and math.dist((x, y, z), BASE) < ARRIVE_EPS:
            self.cmd_pub.publish(Twist())
            self.get_logger().info(
                f"MISSION COMPLETE: returned to base, battery {self.battery:.0f}%. "
                f"Findings: {self.inspection_results}")
            self.mission_done = True
            rclpy.shutdown()


def main() -> None:
    rclpy.init()
    node = DecisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            if rclpy.ok():
                node.cmd_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
