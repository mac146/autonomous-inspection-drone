"""Build the Gazebo world from the site layout, so the map and the autopilot agree."""
from __future__ import annotations

import math
import random

from simulation.cockpit.layout import (
    AROUND_HZ, AROUND_LAYERS, AROUND_MAX_M, AROUND_MIN_M, AROUND_RAYS, AROUND_UP,
    BLADE_CHORD, BLADE_LENGTH, BLADE_THICK, CAM_FORWARD, CAM_H, CAM_HFOV, CAM_W, HUB_HEIGHT,
    HUB_Z, LIDAR_FOV, LIDAR_RAYS, PAD, ROTOR_X, TOWER_RADIUS)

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


def _blade_mark(name, mark, angle, rng):
    """The same kind of patch, lying on one face of a blade."""
    tones = {"rust": RUST, "faint_rust": FAINT, "mud": MUD}[mark.kind]
    face = ROTOR_X + (-1 if mark.side == "front" else 1) * BLADE_THICK / 2
    out = []
    for k in range(7):
        s = mark.size * rng.uniform(0.35, 0.6)
        across = rng.uniform(-0.2, 0.2) * mark.size
        r = mark.along + rng.uniform(-0.3, 0.3) * mark.size
        y = -math.sin(angle) * r + math.cos(angle) * across
        z = math.cos(angle) * r + math.sin(angle) * across
        out.append(_visual(f"{name}_{k}", _box(0.03 + 0.004 * k, s, s), rng.choice(tones),
                           f"{face} {y:.3f} {HUB_Z + z:.3f} {angle:.4f} 0 0"))
    return "".join(out)


def _mark(name, mark, rng, rotor=0.0):
    if mark.blade >= 0:
        return _blade_mark(name, mark, rotor + mark.blade * 2 * math.pi / 3, rng)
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
                f"{ROTOR_X} 0 {HUB_Z} 0 0 0"),
    ]
    rotor = math.radians(t.rotor_deg or 0.0)
    for k in range(3):
        a = rotor + k * 2 * math.pi / 3
        y, z = -math.sin(a) * BLADE_LENGTH / 2, math.cos(a) * BLADE_LENGTH / 2
        parts.append(_visual(f"blade{k}", _box(BLADE_THICK, BLADE_CHORD, BLADE_LENGTH), white,
                            f"{ROTOR_X} {y:.3f} {HUB_Z + z:.3f} {a:.4f} 0 0"))
    parts += [_mark(f"mark{k}", m, rng, rotor) for k, m in enumerate(t.marks)]
    return (f'<model name="{t.id}"><static>true</static><pose>{t.x} {t.y} 0 0 0 0</pose>'
            f'<link name="link">{"".join(parts)}</link></model>')


def _camera(name, topic, pose, w, h, fov, rate):
    return (f'<sensor name="{name}" type="camera"><pose>{pose}</pose>'
            f"<update_rate>{rate}</update_rate><topic>{topic}</topic><always_on>1</always_on>"
            f"<camera><horizontal_fov>{fov}</horizontal_fov><image><width>{w}</width>"
            f"<height>{h}</height><format>R8G8B8</format></image>"
            "<clip><near>0.1</near><far>300</far></clip></camera></sensor>")


def _lidar():
    half = LIDAR_FOV / 2
    return (f'<sensor name="lidar" type="gpu_lidar"><pose>{CAM_FORWARD} 0 -0.12 0 0 0</pose>'
            "<update_rate>5</update_rate><topic>/cockpit/lidar</topic><always_on>1</always_on>"
            f"<lidar><scan><horizontal><samples>{LIDAR_RAYS}</samples>"
            f"<min_angle>{-half}</min_angle><max_angle>{half}</max_angle></horizontal></scan>"
            "<range><min>0.3</min><max>40</max></range>"
            "<noise><type>gaussian</type><mean>0</mean><stddev>0.03</stddev></noise>"
            "</lidar></sensor>")


def _lidar_around():
    """Sees what is not on the map. Nothing nearer than its minimum, so not the drone itself."""
    last = math.pi - 2 * math.pi / AROUND_RAYS
    return (f'<sensor name="around" type="gpu_lidar"><update_rate>{AROUND_HZ}</update_rate>'
            "<topic>/cockpit/around</topic><always_on>1</always_on><lidar><scan>"
            f"<horizontal><samples>{AROUND_RAYS}</samples><min_angle>{-math.pi}</min_angle>"
            f"<max_angle>{last}</max_angle></horizontal>"
            f"<vertical><samples>{AROUND_LAYERS}</samples><min_angle>{-AROUND_UP}</min_angle>"
            f"<max_angle>{AROUND_UP}</max_angle></vertical></scan>"
            f"<range><min>{AROUND_MIN_M}</min><max>{AROUND_MAX_M}</max></range>"
            "<noise><type>gaussian</type><mean>0</mean><stddev>0.03</stddev></noise>"
            "</lidar></sensor>")


def _obstacle(name, obstacle):
    colour = {"crane": (0.9, 0.65, 0.05), "mast": (0.75, 0.2, 0.15), "tree": (0.16, 0.34, 0.12),
              "lift": (0.9, 0.4, 0.05)}[obstacle.kind]
    parts = "".join(_visual(f"part{k}", {
        "box": lambda s: _box(*s), "cylinder": lambda s: _cyl(*s),
        "sphere": lambda s: f"<sphere><radius>{s[0]:.3f}</radius></sphere>"}[shape](size), colour,
        "{:.3f} {:.3f} {:.3f}".format(*centre) + f" {roll:.4f} 0 {yaw:.4f}")
        for k, (shape, centre, size, yaw, roll) in enumerate(obstacle.solids))
    return (f'<model name="{name}"><static>true</static><link name="link">{parts}</link></model>')


def _gimbal(sensors):
    """Camera and LiDAR kept level, like a real gimbal: moved with the drone, not tilted."""
    return (f'<model name="gimbal"><static>false</static><pose>{PAD[0]} {PAD[1]} {PAD[2]} 0 0 0'
            '</pose><link name="link"><gravity>false</gravity><inertial><mass>0.1</mass>'
            "<inertia><ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz></inertia></inertial>"
            f"{sensors}</link></model>")


def _drone(chase, gimbal):
    # Sensor names must differ from visual names: a clash crashes the Gazebo renderer.
    dark, red = (0.10, 0.10, 0.13), (1.0, 0.25, 0.08)
    parts = [_visual("body", _box(0.5, 0.32, 0.16), dark),
             _visual("nose", _box(0.12, 0.2, 0.1), red, "0.3 0 0 0 0 0")]
    for k, (x, y) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        parts.append(_visual(f"arm{k}", _box(0.62, 0.05, 0.05), dark,
                             f"{0.22 * x} {0.22 * y} 0.03 0 0 {0.785 * x * y}"))
        parts.append(_visual(f"rotor{k}", _cyl(0.24, 0.02), red if x > 0 else (0.7, 0.7, 0.72),
                             f"{0.42 * x} {0.42 * y} 0.12 0 0 0"))
    parts += [_visual("shell", "<ellipsoid><radii>0.3 0.19 0.12</radii></ellipsoid>",
                      (0.16, 0.17, 0.21), "0 0 0.07 0 0 0"),
              _visual("eye", "<sphere><radius>0.07</radius></sphere>", (0.04, 0.05, 0.08),
                      "0.28 0 -0.12 0 0 0")]
    for k, side in enumerate((1, -1)):
        parts += [_visual(f"leg{k}", _box(0.03, 0.03, 0.2), dark, f"0 {0.2 * side} -0.16 {0.35 * side} 0 0"),
                  _visual(f"skid{k}", _box(0.5, 0.03, 0.03), dark, f"0 {0.235 * side} -0.25 0 0 0")]
    sensors = _camera("nose_camera", "/cockpit/nose", f"{CAM_FORWARD} 0 0 0 0 0",
                      CAM_W, CAM_H, CAM_HFOV, 10) + _lidar() + _lidar_around()
    stand = _gimbal(sensors) if gimbal else ""
    if gimbal:
        sensors = ""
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
</plugin></model>{stand}"""


def build_world(turbines, chase: bool = True, seed: int = 1, gimbal: bool = False,
                photos: bool = False, obstacles=()) -> str:
    """gimbal: the camera is a separate model that the caller keeps level (PX4 flight).
    photos: realistic scenery, real damage photos on the blades and a zoom camera."""
    rng = random.Random(seed)
    plugins = "".join(
        f'<plugin filename="gz-sim-{f}-system" name="gz::sim::systems::{n}">{extra}</plugin>'
        for f, n, extra in [
            ("physics", "Physics", ""), ("user-commands", "UserCommands", ""),
            ("scene-broadcaster", "SceneBroadcaster", ""),
            ("sensors", "Sensors", "<render_engine>ogre2</render_engine>")])
    grounds = (f"{_visual('grass', '<plane><normal>0 0 1</normal><size>400 400</size></plane>', (0.27, 0.40, 0.24))}"
               f"{_visual('pad', _cyl(1.5, 0.04), (0.25, 0.27, 0.30), '0 0 0.02 0 0 0')}"
               f"{_visual('pad_mark', _cyl(0.9, 0.05), (0.9, 0.9, 0.9), '0 0 0.02 0 0 0')}")
    models = "".join(_turbine(t, rng) for t in turbines) if not photos else ""
    if photos:
        from simulation.cockpit import scenery
        scenery.prepare(turbines)
        grounds = scenery.ground()
        models = ("".join(map(scenery.turbine, turbines)) + scenery.trees(turbines)
                  + scenery.zoom_camera() + scenery.SKYLIGHT
                  + (scenery.chase_camera() if chase else ""))
    models += "".join(_obstacle(f"obstacle{k}", o) for k, o in enumerate(obstacles))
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
{grounds}
</link></model>
{models}
{_drone(chase and not photos, gimbal)}
</world></sdf>"""
