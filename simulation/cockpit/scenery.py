"""A realistic-looking site: shaped blades carrying photos of real damage, fields and trees.

Meshes and ground pictures are generated into ~/sim/assets, so nothing has to be downloaded.
The flight geometry (blade length, tower, keep-out) is exactly that of the plain site.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np

from simulation.cockpit.layout import (
    BLADE_LENGTH, BLADE_THICK, HUB_HEIGHT, HUB_Z, PAD, ROTOR_X, TOWER_RADIUS)

PHOTOS = Path(__file__).resolve().parents[1] / "assets" / "blade_photos"
ASSETS = Path.home() / "sim" / "assets"
PAINT_RGB = (200, 204, 205)
ZOOM_SIDE, ZOOM_HFOV, ZOOM_RATE = 1600, 0.40, 3
FIELD = 600.0                    # metres
PATCH_M = 0.5                    # a real photo covers this much of a blade


def chord(r):
    """Blade width at r metres from the hub."""
    return 0.42 + 0.43 * r / 1.2 if r < 1.2 else 0.85 - 0.45 * (r - 1.2) / (BLADE_LENGTH - 1.2)


def _write_obj(path, rings, caps=True, smooth=False):
    """Skin a list of equally long closed rings of 3D points, with normals and a picture
    coordinate: without those Gazebo ignores the material and draws the mesh pure white."""
    n, faces = len(rings[0]), []
    points = np.array([p for ring in rings for p in ring], float)
    for i in range(len(rings) - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            faces += [(a, b, b + n), (a, b + n, a + n)]
    if caps:
        last = (len(rings) - 1) * n
        for k in range(1, n - 1):
            faces += [(0, k + 1, k), (last, last + k, last + k + 1)]
    lines = ["v {:.4f} {:.4f} {:.4f}".format(*p) for p in points] + ["vt 0.5 0.5"]
    corners = points[np.array(faces)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    if smooth:
        total = np.zeros_like(points)
        for f, v in zip(faces, normals):
            total[list(f)] += v
        normals = total
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    lines += ["vn {:.4f} {:.4f} {:.4f}".format(*v) for v in normals]
    for i, f in enumerate(faces):
        lines.append("f " + " ".join(f"{v + 1}/1/{(v if smooth else i) + 1}" for v in f))
    path.write_text("\n".join(lines) + "\n")


def _blade_mesh(path):
    """Flat in the middle, rounded at the edges, tapering to the tip."""
    rings = []
    for r in [0.2, 0.6, 0.9, 1.2, 2.4, 3.6, 4.8, *(5.2 + 0.8 * math.sin(k * math.pi / 32)
                                                    for k in range(17))]:
        wide = chord(r) / 2 * (1 if r < 5.2 else max(0.02, 1 - ((r - 5.2) / 0.8) ** 2) ** 0.5)
        half = BLADE_THICK / 2
        edge = min(0.06, wide * 0.5)
        ring = [(-half, -wide + edge), (-half, wide - edge), (-half * 0.5, wide - edge * 0.25),
                (0, wide), (half * 0.5, wide - edge * 0.25), (half, wide - edge),
                (half, -wide + edge), (half * 0.5, -wide + edge * 0.25), (0, -wide),
                (-half * 0.5, -wide + edge * 0.25)]
        rings.append([(x, y, r) for x, y in ring][::-1])
    _write_obj(path, rings)


def _hills_mesh(path):
    rng = np.random.default_rng(3)
    angles = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    height = sum(a * np.sin(f * angles + rng.uniform(0, 6)) for a, f in
                 [(5, 3), (4, 5), (3, 11), (1.5, 23)]) + 17
    rings = [[(r * math.cos(a), r * math.sin(a), h * k - 1) for a, h in zip(angles, height)]
             for r, k in [(230, 0), (255, 0.6), (280, 1.0)]]
    _write_obj(path, [ring[::-1] for ring in rings], caps=False, smooth=True)


def _ground(path, turbines):
    """Fields, tracks to the turbines and a concrete pad: 4096 px over FIELD metres."""
    side, rng = 4096, np.random.default_rng(7)
    per_m = side / FIELD

    def px(x, y):                # the picture's top is +y, its left is -x
        return int(side / 2 + x * per_m), int(side / 2 - y * per_m)
    image = np.zeros((side, side, 3), np.float32)
    shades = [(62, 112, 78), (70, 128, 96), (84, 140, 120), (58, 100, 66), (104, 158, 152),
              (74, 118, 84)]
    xs = np.cumsum(np.r_[0, rng.integers(260, 620, 20)])
    for x0, x1 in zip(xs, xs[1:]):
        ys = np.cumsum(np.r_[0, rng.integers(260, 720, 20)])
        for y0, y1 in zip(ys, ys[1:]):
            block = image[y0:y1, x0:x1]
            if block.size:
                block[:] = shades[rng.integers(len(shades))]
                lines = np.arange(block.shape[1]) if rng.random() < 0.5 else np.arange(
                    block.shape[0])[:, None]
                block += (4 * np.sin(lines * 2 * math.pi / 9))[..., None]
                cv2.rectangle(block, (0, 0), (block.shape[1], block.shape[0]), (52, 84, 60), 3)
    for cells, strength in ((24, 10), (160, 8), (1400, 9)):
        image += strength * cv2.resize(rng.normal(0, 1, (cells, cells)).astype(np.float32),
                                       (side, side), interpolation=cv2.INTER_CUBIC)[..., None]
    track = (140, 158, 168)
    near = min(t.x for t in turbines) - 9
    ys = [t.y for t in turbines]
    cv2.line(image, px(near, min(ys) - 12), px(near, max(ys) + 12), track, 22)
    cv2.line(image, px(-FIELD / 2, 0), px(near, 0), track, 22)
    for t in turbines:
        cv2.line(image, px(near, t.y), px(t.x, t.y), track, 16)
        cv2.circle(image, px(t.x, t.y), int(4.5 * per_m), (160, 168, 172), -1)
    image += rng.normal(0, 4, (side, side, 1))
    cv2.imwrite(str(path), np.clip(image, 0, 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def _paint(rgb, rough=0.7):
    c = " ".join(f"{(v / 255):.3f}" for v in rgb)
    return (f"<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse><specular>0.1 0.1 0.1 1"
            f"</specular><pbr><metal><roughness>{rough}</roughness><metalness>0</metalness>"
            "</metal></pbr></material>")


def _picture(path):
    return ("<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.1 0.1 0.1 1"
            f"</specular><pbr><metal><albedo_map>{path}</albedo_map><roughness>0.7</roughness>"
            "<metalness>0</metalness></metal></pbr></material>")


def _visual(name, geometry, material, pose="0 0 0 0 0 0", shadows=True):
    return (f'<visual name="{name}"><pose>{pose}</pose><cast_shadows>{int(shadows)}</cast_shadows>'
            f"<geometry>{geometry}</geometry>{material}</visual>")


def _mesh(path):
    return f"<mesh><uri>{path}</uri></mesh>"


def prepare(turbines):
    ASSETS.mkdir(parents=True, exist_ok=True)
    _blade_mesh(ASSETS / "blade.obj")
    _hills_mesh(ASSETS / "hills.obj")
    cv2.imwrite(str(ASSETS / "paint.png"), np.full((8, 8, 3), PAINT_RGB[::-1], np.uint8))
    cv2.imwrite(str(ASSETS / "hills.png"), np.full((8, 8, 3), (122, 138, 112), np.uint8))
    _ground(ASSETS / "ground.jpg", turbines)


def ground():
    plane = f"<plane><normal>0 0 1</normal><size>{FIELD:.0f} {FIELD:.0f}</size></plane>"
    pad = (f"{_visual('pad', '<cylinder><radius>1.8</radius><length>0.06</length></cylinder>', _paint((92, 98, 104)), '0 0 0.03 0 0 0')}"
           f"{_visual('pad_ring', '<cylinder><radius>1.3</radius><length>0.07</length></cylinder>', _paint((235, 235, 235)), '0 0 0.03 0 0 0')}"
           f"{_visual('pad_in', '<cylinder><radius>1.1</radius><length>0.08</length></cylinder>', _paint((92, 98, 104)), '0 0 0.03 0 0 0')}")
    return (_visual("grass", plane, _picture(ASSETS / "ground.jpg"), shadows=False) + pad
            + _visual("hills", _mesh(ASSETS / "hills.obj"), _picture(ASSETS / "hills.png"), shadows=False))


def trees(turbines, count=90):
    """Hedges and lone trees, all outside the flight area."""
    rng, out = random.Random(5), []
    while len(out) < 3 * count:
        x, y = rng.uniform(-90, 190), rng.uniform(-150, 150)
        if -25 < x < 105 and abs(y) < 72:
            continue
        h, k = rng.uniform(3.5, 7), len(out)
        green = (rng.randint(38, 60), rng.randint(78, 104), rng.randint(40, 58))
        out.append(_visual(f"trunk{k}", f"<cylinder><radius>0.2</radius><length>{h / 2:.1f}</length></cylinder>",
                           _paint((92, 72, 54), 1), f"{x:.1f} {y:.1f} {h / 4:.1f} 0 0 0", False))
        for j, (up, r) in enumerate([(0.55, 0.30), (0.82, 0.21)]):
            out.append(_visual(f"crown{k}_{j}", f"<ellipsoid><radii>{r * h:.2f} {r * h:.2f} "
                               f"{r * h * 1.1:.2f}</radii></ellipsoid>", _paint(green, 1),
                               f"{x:.1f} {y:.1f} {h * up:.1f} 0 0 0", False))
    return ('<model name="trees"><static>true</static><link name="link">'
            + "".join(out) + "</link></model>")


def turbine(t):
    white, paint = _paint(PAINT_RGB), _picture(ASSETS / "paint.png")
    parts = [f'<collision name="tower"><pose>0 0 {HUB_HEIGHT / 2} 0 0 0</pose><geometry><cylinder>'
             f"<radius>{TOWER_RADIUS}</radius><length>{HUB_HEIGHT}</length></cylinder></geometry></collision>",
             _visual("tower", f"<cylinder><radius>{TOWER_RADIUS}</radius><length>{HUB_HEIGHT}</length></cylinder>",
                     white, f"0 0 {HUB_HEIGHT / 2} 0 0 0"),
             _visual("flange", f"<cylinder><radius>{TOWER_RADIUS + 0.03}</radius><length>0.12</length></cylinder>",
                     _paint((150, 154, 156)), f"0 0 {HUB_HEIGHT * 0.45} 0 0 0"),
             _visual("door", "<box><size>0.1 0.6 1.3</size></box>", _paint((120, 126, 130)),
                     f"{-TOWER_RADIUS} 0 1.0 0 0 0"),
             _visual("nacelle", "<box><size>2.3 1.2 1.2</size></box>", white, f"0.1 0 {HUB_Z} 0 0 0"),
             _visual("nacelle_back", "<ellipsoid><radii>0.55 0.6 0.6</radii></ellipsoid>", white,
                     f"1.1 0 {HUB_Z} 0 0 0"),
             _visual("hub", "<ellipsoid><radii>0.75 0.55 0.55</radii></ellipsoid>", white,
                     f"{ROTOR_X} 0 {HUB_Z} 0 0 0")]
    rotor = math.radians(t.rotor_deg or 0.0)
    for k in range(3):
        parts.append(_visual(f"blade{k}", _mesh(ASSETS / "blade.obj"), paint,
                             f"{ROTOR_X} 0 {HUB_Z} {rotor + k * 2 * math.pi / 3:.4f} 0 0"))
    for n, m in enumerate(t.marks):
        a = rotor + m.blade * 2 * math.pi / 3
        x = ROTOR_X + (-1 if m.side == "front" else 1) * (BLADE_THICK / 2 + 0.001)
        size = min(PATCH_M, chord(m.along) - 0.07)
        parts.append(_visual(f"photo{n}", f"<box><size>0.006 {size:.3f} {size:.3f}</size></box>",
                             _picture(PHOTOS / f"{m.photo}.jpg"),
                             f"{x:.4f} {-math.sin(a) * m.along:.3f} {HUB_Z + math.cos(a) * m.along:.3f}"
                             f" {a:.4f} 0 0", False))
    return (f'<model name="{t.id}"><static>true</static><pose>{t.x} {t.y} 0 0 0 0</pose>'
            f'<link name="link">{"".join(parts)}</link></model>')


SKYLIGHT = ('<light type="directional" name="skylight"><cast_shadows>false</cast_shadows>'
            "<pose>0 0 40 0 0 0</pose><diffuse>0.42 0.46 0.52 1</diffuse><specular>0 0 0 1</specular>"
            "<direction>-0.8 -0.2 -0.35</direction></light>")


def expose(rgb):
    """Automatic exposure, as in any real camera: a shaded blade should not come out black."""
    bright = float(np.percentile(rgb[::8, ::8].max(axis=2), 50))
    gain = min(max(185.0 / max(bright, 1.0), 0.8), 2.5)
    return cv2.convertScaleAbs(rgb, alpha=gain)


def _camera_model(name, pose, sensor, rate, fov, width, height):
    return (f'<model name="{name}"><static>false</static><pose>{pose}</pose>'
            '<link name="link"><gravity>false</gravity><inertial><mass>0.1</mass><inertia><ixx>0.001</ixx>'
            "<iyy>0.001</iyy><izz>0.001</izz></inertia></inertial>"
            f'<sensor name="{sensor}" type="camera"><update_rate>{rate}</update_rate>'
            f"<topic>/cockpit/{name}</topic><always_on>1</always_on>"
            f"<camera><horizontal_fov>{fov}</horizontal_fov><image><width>{width}</width>"
            f"<height>{height}</height><format>R8G8B8</format></image>"
            "<clip><near>0.1</near><far>400</far></clip></camera></sensor></link></model>")


def zoom_camera():
    """A narrow camera on its own gimbal. The server points it by moving this model."""
    return _camera_model("zoom", f"{PAD[0]} {PAD[1]} {PAD[2]} 0 0 0", "zoom_camera", ZOOM_RATE,
                         ZOOM_HFOV, ZOOM_SIDE, ZOOM_SIDE)


def chase_camera():
    """The outside view. The server moves it after the drone, without the drone's tilt."""
    return _camera_model("chase", f"{PAD[0] - 5.2} {PAD[1]} 1.9 0 0.14 0", "chase_camera", 20, 1.15,
                         1600, 900)
