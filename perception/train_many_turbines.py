"""Does training on photos of more turbines help on a turbine the detector has never seen?

    python perception/train_many_turbines.py --wtbs DIR --out results

Runs on GitHub's computers (.github/workflows/many-turbines.yml). Two training sets whose
licences allow any use:
  old  the 1,065 photos of train_blade_detector.py (CC BY 4.0)
  new  WTBs2025, 7,544 photos from wind farms (CC0, doi 10.6084/m9.figshare.28876406)
  healthy  frames of undamaged blades, see healthy_frames.py (CC BY 4.0); some videos kept for testing
Tested on the Nordtank photos of evaluate_real_drone.py, which are never used for training or
for choosing anything. Training photos that look like a copy of a test photo are left out.

--network dinov2 looks through DINOv2 small (Apache 2.0, needs torch and transformers) instead of
MobileNetV2: about ten times the work, but its features carry over better to unfamiliar pictures.

"ranking" is the chance that a damaged square scores higher than an unmarked one: 0.5 is guessing.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception import evaluate_real_drone as real
from perception import healthy_frames
from perception import train_blade_detector as t
from perception.blade_detector import MEAN, STD, Backbone, cells_to_boxes, score_cells

NOT_DAMAGE = {"surface stains", "oil leakage"}      # neither damage nor clean: cells ignored
KEEP = 256                       # features per cell after compression
CELLS = 60                       # per training photo, damaged and clean each
TOO_ALIKE = 0.90                 # average features of a training and a test photo
_net = None


class DinoV2:
    """Two layers of DINOv2 on the same 40 x 40 grid."""

    def __init__(self):
        import torch
        from transformers import AutoModel
        torch.set_num_threads(1)
        self.torch = torch
        self.net = AutoModel.from_pretrained("facebook/dinov2-small").eval()

    def __call__(self, rgb):
        side = 14 * t.GRID
        x = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = self.torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None])
        with self.torch.inference_mode():
            layers = self.net(x, output_hidden_states=True).hidden_states
        # the first value of each layer describes the whole picture
        return np.concatenate([layers[k][0, 1:].numpy() for k in (8, 12)], axis=1)


NETWORKS = {"mobilenet": Backbone, "dinov2": DinoV2}


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def boxes_from_yolo(path):
    """[(x0, y0, x1, y1, class)] as fractions; the class is the folder's name. Outlines too."""
    out, kind = [], path.parents[1].name
    for line in path.read_text().splitlines():
        v = [float(x) for x in line.split()[1:]]
        if len(v) == 4:
            x, y, w, h = v
            out.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2, kind))
        elif len(v) >= 6:
            out.append((min(v[::2]), min(v[1::2]), max(v[::2]), max(v[1::2]), kind))
    return out


def start(network, projection):
    global _net
    cv2.setNumThreads(1)
    _net = (NETWORKS[network](), *projection)


def raw_cells(path):
    """A few uncompressed cells, to fit the compression."""
    f = _net[0](read(path))
    return f[np.random.default_rng(0).permutation(len(f))[:60]]


def look(job):
    """Compressed features of one photo, or of one square of it."""
    path, square, mirrored = job
    rgb = read(path)
    if square:
        x, y, side = square
        rgb = rgb[y:y + side, x:x + side]
    if mirrored:
        rgb = rgb[:, ::-1].copy()
    net, center, axes = _net
    full = net(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return ((full - center) @ axes).astype(np.float16), full.mean(0), t.fingerprint(gray)


def groups_of(means, prints):
    """Photos that are near-copies of each other share a number."""
    z = (means - means.mean(0)) / (means.std(0) + 1e-6)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    p = prints.astype(np.float32)
    same = (z @ z.T > t.COPY_COSINE) | (p @ (1 - p).T + (1 - p) @ p.T <= t.COPY_BITS)
    label = np.full(len(z), -1)
    for i in range(len(z)):
        if label[i] < 0:
            label[i], todo = i, [i]
            while todo:
                more = np.flatnonzero(same[todo.pop()] & (label < 0))
                label[more] = i
                todo += more.tolist()
    return label.tolist()


def ranking(damaged, clean):
    """Chance that a damaged one scores higher; ties count half."""
    clean = np.sort(clean)
    return float((np.searchsorted(clean, damaged) + np.searchsorted(clean, damaged, "right")).mean()
                 / 2 / len(clean))


def on_nordtank(head, tiles, side):
    rows = [r for r in tiles if r["side"] == side]
    cells = [score_cells(r["x"].astype(np.float32), head) for r in rows]
    top = np.array([np.sort(c)[-4:].mean() for c in cells])
    bad, photo = np.array([bool(r["wanted"]) for r in rows]), np.array([r["photo"] for r in rows])
    out = {"ranking": round(ranking(top[bad], top[~bad]), 3)}
    rng, names, draws = np.random.default_rng(0), np.unique(photo), []
    where = {n: np.flatnonzero(photo == n) for n in names}
    for _ in range(300):             # other photos could have been taken: redraw whole photos
        i = np.concatenate([where[n] for n in rng.choice(names, len(names))])
        if bad[i].any() and not bad[i].all():
            draws.append(ranking(top[i][bad[i]], top[i][~bad[i]]))
    out["ranking_95"] = [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])]
    for limit in (*real.THRESHOLDS, "chosen"):
        level = float(head["threshold"]) if limit == "chosen" else limit
        hits, alarms = [], []
        for r, c in zip(rows, cells):
            found = cells_to_boxes(c, level, side, side)
            hits += [any(real.touches(b, d[:4], side / 40) for d in found) for _, b in r["wanted"]]
            if not r["wanted"]:
                alarms.append(bool(found))
        out[str(limit)] = {"level": round(level, 2), "found": f"{sum(hits)} of {len(hits)}",
                           "alarms_on_unmarked": f"{sum(alarms)} of {len(alarms)}"}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wtbs", type=Path, required=True)
    ap.add_argument("--healthy", type=Path, required=True, help="folder of healthy_frames.py")
    ap.add_argument("--network", choices=NETWORKS, default="mobilenet")
    ap.add_argument("--most", type=int, default=450, help="new photos per kind of damage")
    ap.add_argument("--old", type=int, default=2000)
    ap.add_argument("--nordtank", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    path, boxes, source = {}, {}, {}
    old = sorted(p.stem for p in (t.DATA / "JPEGImages").glob("*.jpg"))
    for n in rng.permutation(old)[:args.old]:
        if b := t.load_boxes(n):
            path[n], boxes[n], source[n] = t.DATA / "JPEGImages" / f"{n}.jpg", b, "old"
    for folder in sorted(p.parent for p in args.wtbs.rglob("labels") if p.is_dir()):
        pictures = sorted(p for p in (folder / "images").iterdir() if p.suffix in (".jpg", ".png"))
        for i in rng.permutation(len(pictures))[:args.most]:
            label = folder / "labels" / f"{pictures[i].stem}.txt"
            b = boxes_from_yolo(label) if label.exists() else []
            if b:
                n = f"{folder.name}/{pictures[i].stem}"
                path[n], boxes[n], source[n] = pictures[i], b, "new"
    on_blade, healthy_test = {}, []
    for picture in sorted(args.healthy.glob("*/*[0-9].png")):
        mask = cv2.imread(str(picture.with_name(picture.stem + "_mask.png")), cv2.IMREAD_GRAYSCALE)
        share = cv2.resize((mask > 127).astype(np.float32), (t.GRID, t.GRID),
                           interpolation=cv2.INTER_AREA)
        if (share > 0.5).sum() < 30:
            continue                 # hardly any blade in sight
        n = f"healthy/{picture.parent.name}/{picture.stem}"
        path[n], boxes[n], source[n], on_blade[n] = picture, [], "healthy", share > 0.5
        if int(picture.parent.name) in healthy_frames.TEST:
            healthy_test.append(n)
    names = list(path)
    print(Counter(source.values()), Counter(boxes[n][0][4] for n in names if boxes[n]), flush=True)

    # the test photos, cut into squares as in evaluate_real_drone.py
    marked = json.loads(real.get(real.MARKS))
    kinds = {c["id"]: c["name"] for c in marked["categories"]}
    marks = defaultdict(list)
    for a in marked["annotations"]:
        marks[a["image_id"]].append((kinds[a["category_id"]], a["bbox"]))
    where = {f["filename"]: f["content_details"]["download_url"]
             for f in json.loads(real.get(real.LISTING))["files"]}
    photos, folder = marked["images"][:args.nordtank], args.out / "nordtank"
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: (folder / i["file_name"]).write_bytes(
            real.get(where[i["file_name"]])), photos))
    tiles = []
    for info in photos:
        if cv2.imread(str(folder / info["file_name"])).shape[:2] != (info["height"], info["width"]):
            continue
        for side in (640, 1024):
            for x, y in real.squares(info["width"], info["height"], side):
                here, sliver = real.marks_in(marks[info["id"]], x, y, side)
                wanted = [(k, b) for k, b in here if k in real.KINDS]
                if wanted or not (here or sliver):
                    tiles.append({"photo": info["file_name"], "side": side, "wanted": wanted,
                                  "job": (folder / info["file_name"], (x, y, side), False)})

    spawn = mp.get_context("spawn")
    some = [path[n] for n in rng.permutation(names)[:240]]
    with spawn.Pool(4, start, (args.network, (None, None))) as pool:
        x = np.concatenate(pool.map(raw_cells, some, 8))
    center = x.mean(0)
    axes = np.linalg.eigh(np.cov((x - center).T))[1][:, ::-1][:, :KEEP].astype(np.float32)
    center = center.astype(np.float32)

    grids, means, prints, flipped = {}, [], [], {}
    with spawn.Pool(4, start, (args.network, (center, axes))) as pool:
        for k, (r, (f, m, p)) in enumerate(zip(tiles, pool.imap(look, [r["job"] for r in tiles], 8))):
            r["x"], r["mean"] = f, m
            if k % 500 == 0:
                print("test squares", k, "of", len(tiles), flush=True)
        for k, (n, (f, m, p)) in enumerate(zip(names, pool.imap(
                look, [(path[n], None, False) for n in names], 8))):
            grids[n] = f
            means.append(m)
            prints.append(p)
            if k % 500 == 0:
                print("photos", k, "of", len(names), flush=True)
        whole = np.array([m for _, m, _ in pool.map(
            look, [(folder / i["file_name"], None, False) for i in photos])])
        means, prints = np.array(means), np.array(prints)

        # Is a test photo, or a square of one, among the training photos?
        test = np.concatenate([whole, np.array([r["mean"] for r in tiles])])
        mid, spread = means.mean(0), means.std(0) + 1e-6
        a, b = ((v - mid) / spread for v in (means, test))
        a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
        alike = (a @ b.T).max(1)
        copies = {n for n, v in zip(names, alike) if v > TOO_ALIKE}
        group = dict(zip(names, groups_of(means, prints)))
        both = {g for g in group.values()} & {group[n] for n in names if source[n] == "old"} \
            & {group[n] for n in names if source[n] == "new"}
        facts = {"photos": dict(Counter(source.values())), "left_out_as_test_copies": len(copies),
                 "most_alike": [round(float(v), 3) for v in np.sort(alike)[-5:]],
                 "groups": len(set(group.values())), "groups_in_both_sets": len(both)}
        print(json.dumps(facts), flush=True)
        names = [n for n in names if n not in copies]
        marked_ones = [n for n in names if source[n] != "healthy"]
        parts = t.split_groups(marked_ones, [group[n] for n in marked_ones])
        parts["train"] += [n for n in names if source[n] == "healthy" and n not in healthy_test]
        for n, (f, _, _) in zip(parts["train"], pool.imap(
                look, [(path[n], None, True) for n in parts["train"]], 8)):
            flipped[n] = f

    def labels(n, mirrored=False):
        lab = t.cell_labels(boxes[n], mirrored)
        if boxes[n] and boxes[n][0][4] in NOT_DAMAGE:
            lab[lab == 1] = -1
        return lab

    def damage(n):
        return [b for b in boxes[n] if b[4] not in NOT_DAMAGE]

    def cells(use, rng):
        xs, ys = [], []
        for n in use:
            for f, lab in ((grids[n], labels(n)), (flipped[n], labels(n, True))):
                if n in on_blade:    # all clean: two thirds from the blade, the rest from around it
                    blade = (on_blade[n] if f is grids[n] else on_blade[n][:, ::-1]).ravel()
                    picks = [(0, np.concatenate([
                        rng.permutation(np.flatnonzero(blade))[:CELLS * 2 // 3],
                        rng.permutation(np.flatnonzero(~blade))[:CELLS // 3]]))]
                else:
                    picks = [(v, rng.permutation(np.flatnonzero(lab == v))[:CELLS]) for v in (0, 1)]
                for value, i in picks:
                    xs.append(f[i])
                    ys.append(np.full(len(i), value, np.float32))
        return np.concatenate(xs), np.concatenate(ys)

    def of(part, which):
        return [n for n in parts[part] if source[n] in which and damage(n)]

    def photo_score(head, use, level):
        s = {n: score_cells(grids[n].astype(np.float32), head) for n in use}
        r = t.score(use, lambda n: [tuple(v / 1000 for v in b[:4]) for b in
                                    cells_to_boxes(s[n], level, 1000, 1000)], damage)
        return {k: r[k] for k in ("defects", "defects_found", "alarms_on_real_damage", "f1")}

    out = {"network": args.network, "facts": facts, "runs": []}
    for which in (("old",), ("new",), ("old", "new"), ("old", "new", "healthy")):
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            head = t.train_head(*cells([n for n in parts["train"] if source[n] in which], rng), rng)
            best = max((photo_score(head, of("val", which), v)["f1"], v)
                       for v in np.arange(0.3, 0.96, 0.05))
            head["threshold"] = np.float32(best[1])
            row = {"trained_on": "+".join(which), "seed": seed, "threshold": round(float(best[1]), 2)}
            for name in ("old", "new"):
                row[f"test_{name}"] = photo_score(head, of("test", (name,)), best[1])
            alarms = [bool(cells_to_boxes(score_cells(grids[n].astype(np.float32), head),
                                          best[1], 1000, 1000)) for n in healthy_test if n in names]
            row["healthy_frames_with_alarm"] = f"{sum(alarms)} of {len(alarms)}"
            for side in (640, 1024):
                row[f"nordtank_{side}"] = on_nordtank(head, tiles, side)
            out["runs"].append(row)
            print(json.dumps(row), flush=True)
            if seed == 0:
                np.savez_compressed(args.out / f"head_{'_'.join(which)}.npz", **head,
                                    center=center, axes=axes)
    (args.out / "many_turbines.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
