"""Build the Gazebo world from the site layout, so the map and the autopilot agree."""
from __future__ import annotations

import math
import random

from simulation.cockpit.layout import (
    BLADE_LENGTH, CAM_FORWARD, CAM_H, CAM_HFOV, CAM_W, HUB_HEIGHT, PAD, TOWER_RADIUS)

CHASE_W, CHASE_H = 960, 540

RUST = [(0.45, 0.20, 0.08), (0.38, 0.17, 0.07), (0.55, 0.27, 0.10), (0.30, 0.15, 0.08)]
FAINT = [(0.62, 0.45, 0.33), (0.58, 0.42, 0.31), (0.66, 0.50, 0.38)]
MUD = [(0.42, 0.38, 0.31), (0.36, 0.33, 0.28)]


def _material(rgb):
    c = " ".join(f"{v:.2f}" for v in rgb)
    return (f"<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse>"
            "<specular>0.02 0.02 0.02 1</specular></material>")


def _visual(name, shape, rgb, pose="0 0 0 0 0 0"):
    return (f'<visual name="{name}"><pose>{pose}</pose><geometry>{shape}</geometry>'
            f"{_material(rgb)}</visual>")


def _box(x, y, z):
    return f"<box><size>{x:.3f} {y:.3f} {z:.3f}</size></box>"


def _cyl(r, length):
    return f"<cylinder><radius>{r:.3f}</radius><length>{length:.3f}</length></cylinder>"


def _mark(name, mark, rng):
    face = -TOWER_RADIUS
    if mark.kind == "red_band":
        return _visual(name, _cyl(TOWER_RADIUS + 0.01, 0.8), (0.75, 0.07, 0.06),
                       f"0 0 {mark.z} 0 0 0")
    if mark.kind == "label":
        return _visual(name, _box(0.1, mark.size, mark.size * 0.7), (0.85, 0.70, 0.10),
                       f"{face} 0 {mark.z} 0 0 0")
    # An irregular patch: overlapping plates of varying tone.
    tones = {"rust": RUST, "faint_rust": FAINT, "mud": MUD}[mark.kind]
    out = []
    for k in range(9):
        s = mark.size * rng.uniform(0.25, 0.55)
        y = rng.uniform(-0.3, 0.3) * mark.size
        z = mark.z + rng.uniform(-0.35, 0.35) * mark.size
        out.append(_visual(f"{name}_{k}", _box(0.12 + 0.004 * k, s, s * rng.uniform(0.6, 1.4)),
                           rng.choice(tones),
                           f"{face} {y:.3f} {z:.3f} {rng.uniform(-0.6, 0.6):.2f} 0 0"))
    return "".join(out)


def _turbine(t, rng):
    white = (0.86, 0.87, 0.88)
    parts = [
        f'<collision name="tower"><pose>0 0 {HUB_HEIGHT / 2} 0 0 0</pose>'
        f"<geometry>{_cyl(TOWER_RADIUS, HUB_HEIGHT)}</geometry></collision>",
        _visual("tower", _cyl(TOWER_RADIUS, HUB_HEIGHT), white, f"0 0 {HUB_HEIGHT / 2} 0 0 0"),
        _visual("nacelle", _box(3.0, 1.3, 1.3), white, f"0 0 {HUB_HEIGHT + 0.5} 0 0 0"),
        _visual("hub", "<sphere><radius>0.6</radius></sphere>", white,
                f"-1.7 0 {HUB_HEIGHT + 0.5} 0 0 0"),
    ]
    for k in range(3):
        a = k * 2.0944
        y, z = -math.sin(a) * BLADE_LENGTH / 2, math.cos(a) * BLADE_LENGTH / 2
        parts.append(_visual(f"blade{k}", _box(0.12, 0.5, BLADE_LENGTH), white,
                            f"-1.7 {y:.3f} {HUB_HEIGHT + 0.5 + z:.3f} {a:.4f} 0 0"))
    parts += [_mark(f"mark{k}", m, rng) for k, m in enumerate(t.marks)]
    return (f'<model name="{t.id}"><static>true</static><pose>{t.x} {t.y} 0 0 0 0</pose>'
            f'<link name="link">{"".join(parts)}</link></model>')


def _camera(name, topic, pose, w, h, fov, rate):
    return (f'<sensor name="{name}" type="camera"><pose>{pose}</pose>'
            f"<update_rate>{rate}</update_rate><topic>{topic}</topic><always_on>1</always_on>"
            f"<camera><horizontal_fov>{fov}</horizontal_fov><image><width>{w}</width>"
            f"<height>{h}</height><format>R8G8B8</format></image>"
            "<clip><near>0.1</near><far>300</far></clip></camera></sensor>")


def _drone(chase):
    # Sensor names must differ from visual names: a clash crashes the Gazebo renderer.
    dark, red = (0.10, 0.10, 0.13), (1.0, 0.25, 0.08)
    parts = [_visual("body", _box(0.5, 0.32, 0.16), dark),
             _visual("nose", _box(0.12, 0.2, 0.1), red, "0.3 0 0 0 0 0")]
    for k, (x, y) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        parts.append(_visual(f"arm{k}", _box(0.62, 0.05, 0.05), dark,
                             f"{0.22 * x} {0.22 * y} 0.03 0 0 {0.785 * x * y}"))
        parts.append(_visual(f"rotor{k}", _cyl(0.24, 0.02), red if x > 0 else (0.7, 0.7, 0.72),
                             f"{0.42 * x} {0.42 * y} 0.12 0 0 0"))
    sensors = _camera("nose_camera", "/cockpit/nose", f"{CAM_FORWARD} 0 0 0 0 0",
                      CAM_W, CAM_H, CAM_HFOV, 10)
    if chase:
        sensors += _camera("chase_camera", "/cockpit/chase", "-4.5 0 1.8 0 0.25 0",
                           CHASE_W, CHASE_H, 1.25, 20)
    return f"""<model name="drone"><pose>{PAD[0]} {PAD[1]} {PAD[2]} 0 0 0</pose>
<link name="base_link"><gravity>false</gravity>
<inertial><mass>1.5</mass><inertia><ixx>0.03</ixx><iyy>0.03</iyy><izz>0.05</izz>
<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
<collision name="c"><geometry>{_box(1.0, 1.0, 0.25)}</geometry></collision>
{"".join(parts)}{sensors}</link>
<plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"/>
<plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">
<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose>
<use_pose_vector_msg>false</use_pose_vector_msg><update_frequency>50</update_frequency>
</plugin></model>"""


def build_world(turbines, chase: bool = True, seed: int = 1) -> str:
    rng = random.Random(seed)
    plugins = "".join(
        f'<plugin filename="gz-sim-{f}-system" name="gz::sim::systems::{n}">{extra}</plugin>'
        for f, n, extra in [
            ("physics", "Physics", ""), ("user-commands", "UserCommands", ""),
            ("scene-broadcaster", "SceneBroadcaster", ""),
            ("sensors", "Sensors", "<render_engine>ogre2</render_engine>")])
    return f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="cockpit">
<physics name="p" type="ignored"><max_step_size>0.004</max_step_size>
<real_time_factor>1.0</real_time_factor></physics>{plugins}
<scene><ambient>0.45 0.45 0.45 1</ambient><background>0.55 0.72 0.90 1</background>
<shadows>true</shadows><grid>false</grid></scene>
<light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 40 0 0 0</pose>
<diffuse>0.85 0.83 0.78 1</diffuse><specular>0.1 0.1 0.1 1</specular>
<direction>0.7 0.25 -0.6</direction></light>
<model name="ground"><static>true</static><link name="link">
<collision name="c"><geometry><plane><normal>0 0 1</normal><size>400 400</size></plane></geometry></collision>
{_visual("grass", "<plane><normal>0 0 1</normal><size>400 400</size></plane>", (0.27, 0.40, 0.24))}
{_visual("pad", _cyl(1.5, 0.04), (0.25, 0.27, 0.30), "0 0 0.02 0 0 0")}
{_visual("pad_mark", _cyl(0.9, 0.05), (0.9, 0.9, 0.9), "0 0 0.02 0 0 0")}
</link></model>
{"".join(_turbine(t, rng) for t in turbines)}
{_drone(chase)}
</world></sdf>"""
