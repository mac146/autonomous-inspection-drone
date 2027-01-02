"""Pictures of real damage taken through the simulated zoom camera, to train and choose on.

    source /opt/ros/jazzy/setup.bash
    python3 perception/make_zoom_photos.py --part train --worlds 8      (about two minutes each)
    python3 perception/make_zoom_photos.py --part val --worlds 2

The detector learnt from ordinary photographs, but in flight it sees damage smaller, on a wide
plain blade, through a zoom lens and against fields and sky. Here damage cut from photos of ONE
part of the split is put on simulated blades and photographed the way the drone does it: at
inspection distance, off centre, anywhere along the 1.4 m of blade that it sees at once.

The photos on the blades in flights and in evaluate_zoom_photos.py come from the test part. This
program never touches those. Result: ~/data/zoom_photos/<part>/*.jpg and labels.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception import train_blade_detector as t
from perception.evaluate_clean_areas import MIN_SIDE, clean_square
from perception.evaluate_zoom_photos import BACK_M, FRONT_M, Camera
from perception.make_blade_patches import blend
from perception.zoom_photo import VIEW_M, crop, fade_background
from simulation.cockpit import scenery
from simulation.cockpit.layout import HUB_Z, ROTOR_X, Mark, Turbine

OUT = Path.home() / "data" / "zoom_photos"
SPOTS = [(18.0, 26.0), (18.0, 0.0), (18.0, -26.0), (64.0, -26.0), (64.0, 0.0), (64.0, 26.0)]
VIEWS = 3                        # of every photo on a blade
REACH_M = 0.4                    # how far off the middle of the picture it may be, along the blade


def square(box, grow):
    """A square around a damage box, inside the photo: (x, y, side)."""
    x0, y0, x1, y1 = box[:4]
    s = min(max(x1 - x0, y1 - y0) * grow, 1.0)
    return (min(max((x0 + x1) / 2 - s / 2, 0), 1 - s), min(max((y0 + y1) / 2 - s / 2, 0), 1 - s), s)


def cut(part, folder, rng):
    """Patches from this part's photos. {name: damage boxes as shares of the patch}"""
    names = [n for n in sorted((p.stem for p in (t.DATA / "JPEGImages").glob("*.jpg")), key=int)
             if t.load_boxes(n)]
    parts = t.split_groups(names, t.group_copies(names), 0)
    assert part in ("train", "val") and not set(parts[part]) & set(parts["test"])
    folder.mkdir(parents=True, exist_ok=True)
    index = {}
    for n in parts[part]:
        boxes, image = t.load_boxes(n), cv2.cvtColor(t.read_rgb(n), cv2.COLOR_RGB2BGR)
        size = image.shape[0], image.shape[1]
        biggest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        wanted = [(f"damage_{n}", square(biggest, rng.uniform(1.1, 1.8)))]
        side, x, y = clean_square(boxes)
        if side >= MIN_SIDE:
            wanted.append((f"healthy_{n}", (x, y, side)))
        for name, (x, y, s) in wanted:
            piece = image[int(y * size[0]):int((y + s) * size[0]), int(x * size[1]):int((x + s) * size[1])]
            if min(piece.shape[:2]) < 60:
                continue
            cv2.imwrite(str(folder / f"{name}.jpg"), blend(piece), [cv2.IMWRITE_JPEG_QUALITY, 88])
            inside = [[(b[0] - x) / s, (b[1] - y) / s, (b[2] - x) / s, (b[3] - y) / s] for b in boxes]
            index[name] = [b for b in (np.clip(b, 0, 1).tolist() for b in inside)
                           if b[2] - b[0] > 0.02 and b[3] - b[1] > 0.02]
    return index


def label(boxes, size, angle, middle, side, view_m):
    """Grid cells of the picture on damage: 1, near it: -1, elsewhere 0.

    middle: (right, up) metres of the patch from the middle of the picture."""
    grid = t.GRID
    at = ((np.arange(grid) + 0.5) / grid - 0.5) * view_m
    right, up = np.meshgrid(at - middle[0], -at - middle[1])
    left = -right if side == "front" else right            # towards +y, seen from behind mirrored
    along = -math.sin(angle) * left + math.cos(angle) * up
    across = math.cos(angle) * left + math.sin(angle) * up
    # How Gazebo lays a picture on the two faces of a box; seen upright from either side.
    u = 0.5 + (-across if side == "front" else across) / size
    v = 0.5 - along / size
    out, pad = np.zeros((grid, grid), np.int8), view_m / grid / size
    for x0, y0, x1, y1 in boxes:
        out[(u > x0 - pad) & (u < x1 + pad) & (v > y0 - pad) & (v < y1 + pad) & (out == 0)] = -1
        out[(u > x0) & (u < x1) & (v > y0) & (v < y1)] = 1
    return out


def make_site(index, rng, per_side=2):
    """Six turbines with two patches on every blade side, about two in three damaged."""
    damage = [n for n in index if n.startswith("damage")]
    healthy = [n for n in index if n.startswith("healthy")]
    turbines = []
    for k, (x, y) in enumerate(SPOTS):
        marks = []
        for blade in range(3):
            for side in ("front", "back"):
                for low, high in ((1.8, 2.8), (3.9, 5.1))[:per_side]:
                    pool = healthy if healthy and rng.random() < 0.33 else damage
                    marks.append(Mark("damage" if pool is damage else "clean", 0.0, 0.5, blade,
                                      round(rng.uniform(low, high), 2), side,
                                      pool.pop(rng.randrange(len(pool)))))
        turbines.append(Turbine(f"T{k + 1}", x, y, marks=marks, rotor_deg=round(rng.uniform(0, 120), 1)))
    return turbines


def shoot(part, world, index, out):
    """Photograph one site. Writes the detector's view, and the same with the background faded."""
    rng, rows = random.Random(f"{part}-{world}"), []
    turbines = make_site(index, rng)
    camera = Camera(turbines, f"zoom{part}{world}")
    try:
        for tb in turbines:
            spots = [(m.photo, m.blade, m.along, m.side) for m in tb.marks for _ in range(VIEWS)]
            for blade in range(3):
                for side in ("front", "back"):           # bare blade between the patches; the tip
                    spots += [("plain", blade, 3.35, side), ("tip", blade, rng.uniform(5.3, 5.7), side)]
            for name, blade, along, side in spots:
                a = math.radians(tb.rotor_deg + 120 * blade)
                move = rng.uniform(-REACH_M, REACH_M) if "_" in name else 0.0
                seen = along + move
                distance, sign = (FRONT_M, -1) if side == "front" else (BACK_M, 1)
                distance += rng.uniform(-0.4, 0.4)
                off = rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)
                y, z = -math.sin(a) * seen + off[0], HUB_Z + math.cos(a) * seen + off[1]
                photo = camera.photo(tb.x + ROTOR_X + sign * distance, tb.y + y, z,
                                     0.0 if side == "front" else math.pi)
                blade_args = (distance, a, scenery.chord(seen), side == "back")
                near = crop(photo, scenery.ZOOM_HFOV, distance)
                view = scenery.expose(near)
                fov = 2 * math.atan(math.tan(scenery.ZOOM_HFOV / 2) * near.shape[0] / photo.shape[0])
                cells = np.zeros((t.GRID, t.GRID), np.int8)
                for m in tb.marks:
                    if m.blade != blade or m.side != side or not index[m.photo]:
                        continue
                    py, pz = -math.sin(a) * m.along - y, HUB_Z + math.cos(a) * m.along - z
                    size = min(scenery.PATCH_M, scenery.chord(m.along) - 0.07)
                    own = label(index[m.photo], size, a, (-py if side == "front" else py, pz), side, VIEW_M)
                    cells = np.where(own != 0, own, cells)
                stem = f"{world}_{len(rows)}"
                for kind, picture in (("", view), ("_faded", fade_background(near, view, fov, *blade_args))):
                    small = cv2.resize(picture, (640, 640), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(out / f"{stem}{kind}.jpg"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"stem": stem, "photo": name, "side": side, "move": round(move, 2),
                             "turbine": tb.id, "blade": blade, "along": round(along, 2),
                             "cells": ["".join("x.#"[v + 1] for v in row) for row in cells]})
    finally:
        camera.close()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("train", "val"), required=True)
    ap.add_argument("--worlds", type=int, nargs="+", default=[0], help="which sites to photograph")
    args = ap.parse_args()
    out = OUT / args.part
    patches = OUT / f"{args.part}_patches"
    out.mkdir(parents=True, exist_ok=True)
    listing = patches / "index.json"
    if not listing.exists():
        index = cut(args.part, patches, random.Random(args.part))
        listing.write_text(json.dumps(index))
    index, scenery.PHOTOS = json.loads(listing.read_text()), patches
    for world in args.worlds:
        rows = shoot(args.part, world, index, out)
        (out / f"labels_{world}.json").write_text(json.dumps(rows))
        print(args.part, world, len(rows), "pictures", flush=True)


if __name__ == "__main__":
    main()
