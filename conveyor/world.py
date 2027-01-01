"""The Gazebo world with the belt conveyor: what the outside and the thermal camera see.

Every roller has two ends. Its temperature is that of its bearing; sun glare is modelled as extra
heat on one end, so it is seen from that side only. Nothing here is told to the drone.
"""
from __future__ import annotations

import math
import random
import re
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from conveyor.layout import BEARING_Y, BEARING_Z, BELT_BEFORE, BELT_Y, LENGTH_M, START_X
from conveyor.render import AMBIENT_K, BELT_K, HEIGHT, HFOV, RESOLUTION, WIDTH
from conveyor.site import SPACING_M
from simulation.cockpit import scenery
from simulation.cockpit.scenery import _paint, _picture, _visual
from simulation.cockpit.world import _drone

ASSETS = Path.home() / "sim" / "conveyor_assets"      # apart from the cockpit's own
STEEL, GALVANISED, RUBBER, ROLLER = (196, 128, 38), (150, 156, 160), (34, 35, 38), (92, 96, 102)
ORE, CONCRETE, MOTOR = (74, 62, 54), (150, 148, 142), (38, 84, 128)
WING = 0.42                          # how steeply the belt's edges are turned up, radians


def _warm(visual, kelvin):
    """Give a part a temperature; without one Gazebo makes up its own."""
    return visual.replace("</visual>", '<plugin filename="gz-sim-thermal-system" '
                          'name="gz::sim::systems::Thermal"><temperature>'
                          f"{kelvin:.2f}</temperature></plugin></visual>")


def _box(x, y, z):
    return f"<box><size>{x:.3f} {y:.3f} {z:.3f}</size></box>"


def _rod(radius, length):
    return f"<cylinder><radius>{radius:.3f}</radius><length>{length:.3f}</length></cylinder>"


def _ground_picture(path):
    """The cockpit's fields, with a gravel yard under the conveyor."""
    scenery._ground(path, [SimpleNamespace(x=START_X, y=BELT_Y)])
    image, rng = cv2.imread(str(path)), np.random.default_rng(4)
    per_m, middle = image.shape[1] / scenery.FIELD, image.shape[1] / 2
    x0, x1 = (int(middle + v * per_m) for v in (-12, START_X + LENGTH_M + 20))
    y0, y1 = (int(middle - v * per_m) for v in (BELT_Y + 17, -9))
    yard = image[y0:y1, x0:x1].astype(np.float32)
    yard[:] = (136, 150, 158)
    for cells, strength in ((14, 9), (120, 8)):
        noise = rng.normal(0, strength, (cells // 3, cells)).astype(np.float32)
        yard += cv2.resize(noise, yard.shape[1::-1], interpolation=cv2.INTER_CUBIC)[..., None]
    yard += rng.normal(0, 7, (*yard.shape[:2], 1))
    wheel = int(middle - (BELT_Y - 4.5) * per_m) - y0            # a service track beside the belt
    for k in (-6, 6):
        yard[wheel + k - 2:wheel + k + 2] -= 16
    image[y0:y1, x0:x1] = np.clip(yard, 0, 255)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _heap(path, radius, height, seed):
    """A stockpile: an uneven cone."""
    rng, turn = np.random.default_rng(seed), np.linspace(0, 2 * math.pi, 40, endpoint=False)
    rings = []
    for k in np.linspace(0, 1, 9):
        r = radius * (1 - k) + 0.25
        wobble = 1 + 0.07 * np.sin(3 * turn + seed) + rng.normal(0, 0.025, len(turn))
        rings.append([(r * w * math.cos(a), r * w * math.sin(a), height * k - 0.1)
                      for a, w in zip(turn, wobble)])
    scenery._write_obj(path, rings, smooth=True)


def prepare():
    ASSETS.mkdir(parents=True, exist_ok=True)
    scenery._hills_mesh(ASSETS / "hills.obj")
    for name, colour in (("hills", (112, 138, 122)), ("ore", ORE)):
        cv2.imwrite(str(ASSETS / f"{name}.png"), np.full((8, 8, 3), colour[::-1], np.uint8))
    _heap(ASSETS / "heap_a.obj", 8.0, 5.0, 1)
    _heap(ASSETS / "heap_b.obj", 2.6, 1.7, 2)
    _ground_picture(ASSETS / "ground.jpg")


def _roller_frame(i, heat, glare):
    """Three rollers in a trough and their bracket. Coordinates from the middle of the belt."""
    x, out = i * SPACING_M, []

    def add(name, shape, colour, pose, kelvin):
        out.append(_warm(_visual(f"{name}{i}", shape, _paint(colour, 0.5), pose), kelvin))
    add("middle", _rod(0.07, 0.44), ROLLER, f"{x} 0 1.06 1.5708 0 0", BELT_K + 0.3 * heat)
    add("sill", _box(0.08, 1.36, 0.06), STEEL, f"{x} 0 0.93 0 0 0", BELT_K - 2)
    for side, s in ((0, -1), (1, 1)):
        hot, tilt = heat + glare[side], math.pi / 2 + s * WING
        add(f"wing{side}_", _rod(0.07, 0.40), ROLLER,
            f"{x} {s * 0.44:.3f} {BEARING_Z - 0.11:.3f} {tilt:.4f} 0 0", BELT_K + 0.3 * hot)
        add(f"bearing{side}_", _rod(0.08, 0.10), (206, 170, 60),
            f"{x} {s * BEARING_Y} {BEARING_Z} {tilt:.4f} 0 0", BELT_K + hot)
        add(f"post{side}_", _box(0.05, 0.04, 0.24), STEEL, f"{x} {s * 0.64} 1.03 0 0 0", BELT_K - 2)
    if i % 2 == 0:
        for side, s in ((0, -1), (1, 1)):
            add(f"leg{side}_", _box(0.09, 0.09, 0.86), STEEL, f"{x} {s * 0.62} 0.43 0 0 0", BELT_K - 2)
            add(f"foot{side}_", _box(0.3, 0.3, 0.08), CONCRETE, f"{x} {s * 0.62} 0.04 0 0 0", AMBIENT_K + 3)
        add("tie", _box(0.05, 1.3, 0.05), STEEL, f"{x} 0 0.35 0 0 0", BELT_K - 2)
    return "".join(out)


def _conveyor(heat, glare):
    long, half = LENGTH_M + 0.3 + BELT_BEFORE, (LENGTH_M + 0.3 - BELT_BEFORE) / 2
    parts, rng = [_roller_frame(i, h, g) for i, (h, g) in enumerate(zip(heat, glare))], random.Random(2)

    def add(name, shape, colour, pose, kelvin=BELT_K - 2, rough=0.6):
        parts.append(_warm(_visual(name, shape, _paint(colour, rough), pose), kelvin))
    add("belt", _box(long, 0.50, 0.02), RUBBER, f"{half} 0 1.14 0 0 0", BELT_K, 0.9)
    add("belt_back", _box(long, 1.0, 0.02), RUBBER, f"{half} 0 0.72 0 0 0", BELT_K, 0.9)
    for side, s in ((0, -1), (1, 1)):
        add(f"belt_edge{side}", _box(long, 0.50, 0.02), RUBBER,
            f"{half} {s * 0.46:.3f} {1.14 + 0.25 * math.sin(WING) + 0.02:.3f} {s * WING} 0 0", BELT_K, 0.9)
        add(f"stringer{side}", _box(long, 0.06, 0.16), STEEL, f"{half} {s * 0.62} 0.84 0 0 0")
    for k in range(int(LENGTH_M / 1.1)):             # ore on the belt
        size = rng.uniform(0.75, 1.0)
        add(f"ore{k}", f"<ellipsoid><radii>{0.9 * size:.2f} {0.33 * size:.2f} {0.16 * size:.2f}</radii>"
            "</ellipsoid>", ORE, f"{k * 1.1:.2f} {rng.uniform(-.04, .04):.2f} 1.18 0 0 {rng.uniform(-.1, .1):.2f}",
            BELT_K - 1, 1.0)
    end = LENGTH_M
    add("tail_drum", _rod(0.25, 1.0), GALVANISED, f"{0.15 - BELT_BEFORE} 0 0.92 1.5708 0 0")
    add("head_drum", _rod(0.25, 1.0), GALVANISED, f"{end - 0.5} 0 0.92 1.5708 0 0")
    add("chute", _box(1.3, 1.3, 1.5), STEEL, f"{end + 0.75} 0 1.45 0 0 0")
    add("chute_top", _box(1.45, 1.45, 0.08), GALVANISED, f"{end + 0.75} 0 2.22 0 0 0")
    for k, (x, y) in enumerate([(0.2, -.55), (0.2, .55), (1.3, -.55), (1.3, .55)]):
        add(f"chute_leg{k}", _box(0.1, 0.1, 0.9), STEEL, f"{end + x} {y} 0.45 0 0 0")
    add("motor_base", _box(1.3, 1.5, 0.5), CONCRETE, f"{end + 2.5} 0 0.25 0 0 0", AMBIENT_K + 3)
    add("gearbox", _box(0.6, 0.7, 0.6), MOTOR, f"{end + 2.2} 0 0.8 0 0 0", BELT_K + 6)
    add("motor", _rod(0.27, 0.8), MOTOR, f"{end + 2.9} 0 0.8 0 1.5708 0", BELT_K + 9)
    return (f'<model name="conveyor"><static>true</static><pose>{START_X} {BELT_Y} 0 0 0 0</pose>'
            f'<link name="link">{"".join(parts)}</link></model>')


def _yard():
    def mesh(name, pose):
        return _warm(_visual(name, scenery._mesh(ASSETS / f"{name[:6]}.obj"),
                             _picture(ASSETS / "ore.png"), pose), AMBIENT_K + 3)
    return ('<model name="yard"><static>true</static><link name="link">'
            + mesh("heap_a1", f"40 {BELT_Y + 42} 0 0 0 0") + mesh("heap_a2", f"52 {BELT_Y + 46} 0 0 0 2")
            + mesh("heap_b1", f"{START_X + LENGTH_M + 0.9} {BELT_Y} 0 0 0 0") + "</link></model>")


def _trees():
    """The cockpit's trees, without those where this drone flies."""
    def far(tree):
        x, y = map(float, re.search(r"<pose>(\S+) (\S+)", tree).groups())
        return x > 135 or x < -30 or abs(y) > 65
    trees = scenery.trees([])
    return re.sub(r"<visual.*?</visual>", lambda m: m[0] if far(m[0]) else "", trees)


def _thermal_camera():
    return f"""<model name="thermal"><static>true</static><pose>0 0 1 0 0.4 1.57</pose><link name="link">
<sensor name="thermal_camera" type="thermal"><camera><horizontal_fov>{HFOV}</horizontal_fov>
<image><width>{WIDTH}</width><height>{HEIGHT}</height><format>L16</format></image>
<clip><near>0.1</near><far>400</far></clip></camera><always_on>1</always_on>
<update_rate>10</update_rate><topic>/conveyor/thermal</topic></sensor></link></model>"""


def build_world(conveyor, outside=False):
    """SDF for a `site.Conveyor`. outside: with scenery and the outside camera, for a film."""
    prepare()
    plugins = "".join(
        f'<plugin filename="gz-sim-{f}-system" name="gz::sim::systems::{n}">{extra}</plugin>'
        for f, n, extra in [
            ("physics", "Physics", ""), ("user-commands", "UserCommands", ""),
            ("scene-broadcaster", "SceneBroadcaster", ""),
            ("sensors", "Sensors", "<render_engine>ogre2</render_engine>")])
    ground = scenery.ground().replace(str(scenery.ASSETS), str(ASSETS))
    ground = "".join(_warm(v, AMBIENT_K + 3) for v in re.findall(r"<visual.*?</visual>", ground))
    drone = re.sub(r"<sensor .*?</sensor>", "", _drone(chase=False, gimbal=False))
    extra = (_trees() + _yard() + scenery.chase_camera()) if outside else ""
    return f"""<?xml version="1.0"?>
<sdf version="1.9"><world name="conveyor">
<physics name="p" type="ignored"><max_step_size>0.004</max_step_size>
<real_time_factor>1.0</real_time_factor></physics>{plugins}
<atmosphere type="adiabatic"><temperature>{AMBIENT_K}</temperature></atmosphere>
<scene><ambient>0.45 0.45 0.45 1</ambient><background>0.55 0.72 0.90 1</background>
<shadows>true</shadows><grid>false</grid></scene>
<light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 40 0 0 0</pose>
<diffuse>0.85 0.83 0.78 1</diffuse><specular>0.1 0.1 0.1 1</specular>
<direction>0.5 0.45 -0.7</direction></light>{scenery.SKYLIGHT}
<model name="ground"><static>true</static><link name="link">
<collision name="c"><geometry><plane><normal>0 0 1</normal><size>400 400</size></plane></geometry></collision>
{ground}</link></model>
{_conveyor(conveyor.heat, conveyor.glare)}{extra}{_thermal_camera()}{drone}
</world></sdf>"""


__all__ = ["RESOLUTION", "build_world"]
