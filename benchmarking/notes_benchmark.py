"""Does reading free-text maintenance notes with Jev beat free ways of setting priority?

The notes in benchmarking/data are SYNTHETIC: written by us, not taken from a wind farm.

    python -m benchmarking.notes_benchmark dev             keyword reader only, free
    python -m benchmarking.notes_benchmark dev --jev       paid for notes not yet in the cache
    python -m benchmarking.notes_benchmark test --jev      held-out notes: accuracy and flights

Fixed before the held-out notes were scored:
  * Main result: share of serious defects looked at closely, Jev minus keyword reader.
  * Each random farm has 12 turbines and one battery. A turbine is truly urgent as in
    missions/wind_farm.py, and carries a note of the matching kind. All engines fly the same
    farms with the same camera noise.
  * The plain label is ASSUMED right for 80% of turbines; other values are shown too, because
    the value of any note reader depends on how good the labels already are.
  * Intervals resample the notes as well as the farms: there are far fewer notes than farms.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

from benchmarking.flight_runner import run_flight_scenario
from decision_engine.note_reader import InformedPlanner, JevNoteReader, keyword_reader
from missions.wind_farm import random_wind_farm_mission

DATA = Path(__file__).parent / "data"
CACHE = DATA / "jev_note_replies.json"
MAX_CALLS = 300                  # for the whole project, counted in the cache file
LABEL_RIGHT = 0.80
LABEL_LEVELS = (0.6, 0.7, 0.8, 0.9, 1.0)
ROUNDS, FARMS_PER_ROUND = 200, 60


def load(split):
    """[(kind, note, truly urgent)]"""
    rows = []
    for line in (DATA / f"notes_{split}.txt").read_text(encoding="utf8").splitlines():
        if line and not line.startswith("#"):
            kind, note = line.split("|", 1)
            rows.append((kind, note, kind.startswith("urgent")))
    return rows


def accuracy(rows, said):
    hit = [s for (_, _, u), s in zip(rows, said) if u]
    calm = [s for (_, _, u), s in zip(rows, said) if not u]
    kinds = {}
    for (kind, _, u), s in zip(rows, said):
        k = kinds.setdefault(kind, [0, 0])
        k[0] += s == u
        k[1] += 1
    return {"correct": round(statistics.mean(s == r[2] for r, s in zip(rows, said)), 3),
            "urgent_caught": round(statistics.mean(hit), 3),
            "calm_flagged": round(statistics.mean(calm), 3),
            "correct_by_kind": {k: f"{a}/{b}" for k, (a, b) in sorted(kinds.items())}}


def interval(values):
    v = sorted(values)
    return [round(v[int(0.025 * len(v))], 3), round(v[int(0.975 * len(v)) - 1], 3)]


def fly_round(job):
    """One bootstrap round: resample the notes, then fly fresh farms with every engine."""
    seed, rows, model, levels = job
    rng = random.Random(f"round-{seed}")
    pool = {u: [r for r in rows if r["urgent"] == u] for u in (True, False)}
    pool = {u: rng.choices(p, k=len(p)) for u, p in pool.items()}
    names = [f"label_{v}" for v in levels] + ["keywords", "jev", "oracle"]
    caught, looks, present = dict.fromkeys(names, 0), dict.fromkeys(names, 0), 0
    for k in range(FARMS_PER_ROUND):
        farm_seed = 100_000 + seed * FARMS_PER_ROUND + k
        mission = random_wind_farm_mission(farm_seed)
        route = [p["id"] for p in mission["points"]]
        truth = {p["id"]: p["priority"] == "high" for p in mission["points"]}
        notes = {t: rng.choice(pool[u]) for t, u in truth.items()}
        luck = {t: rng.random() for t in route}
        beliefs = {f"label_{v}": {t: u if luck[t] < v else not u for t, u in truth.items()}
                   for v in levels}
        beliefs["keywords"] = {t: n["keywords"] for t, n in notes.items()}
        beliefs["jev"] = {t: n["jev"] for t, n in notes.items()}
        beliefs["oracle"] = truth
        for name in names:
            s = run_flight_scenario(InformedPlanner(beliefs[name], route), mission, model,
                                    seed=farm_seed).summary()
            caught[name] += s["high_priority_caught"]
            looks[name] += s["correct_investigations"]
        present += s["high_priority_present"]
    return {n: (caught[n] / present, looks[n] / FARMS_PER_ROUND) for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("--jev", action="store_true", help="paid calls for notes not in the cache")
    ap.add_argument("--errors", action="store_true", help="list wrong answers (dev only)")
    args = ap.parse_args()
    rows = load(args.split)
    notes = [n for _, n, _ in rows]
    said = {"keywords": [keyword_reader(n) for n in notes]}
    out = {"split": args.split, "notes": len(rows)}
    if args.jev:
        reader = JevNoteReader(CACHE, MAX_CALLS)
        with ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(reader.ask, notes))
        said["jev"] = [keyword_reader(n) if r is None else r["choice"] == "URGENT"
                       for n, r in zip(notes, replies)]
        times = sorted(r["seconds"] for r in replies if r)
        out["jev_calls"] = {"used_in_total": reader.data["calls"], "cap": MAX_CALLS,
                            "failed_attempts_in_total": reader.data["failed_attempts"],
                            "unanswered_notes": sum(r is None for r in replies),
                            "median_s": times[len(times) // 2], "slowest_s": times[-1]}
    out["reading"] = {k: accuracy(rows, v) for k, v in said.items()}
    if args.errors and args.split == "dev":
        for name, v in said.items():
            for (kind, note, u), s in zip(rows, v):
                if s != u:
                    print(name, "WRONG", kind, "|", note)
    if args.split == "test" and args.jev:
        right = {k: [s == u for (_, _, u), s in zip(rows, v)] for k, v in said.items()}
        rng = random.Random(0)
        lead = []
        for _ in range(4000):
            pick = rng.choices(range(len(rows)), k=len(rows))
            lead.append(statistics.mean(right["jev"][i] - right["keywords"][i] for i in pick))
        out["reading"]["jev_minus_keywords_95"] = interval(lead)
        from dynamics.energy import FlightEnergyModel
        model = FlightEnergyModel.calibrate()
        table = [{"urgent": u, "keywords": k, "jev": j}
                 for (_, _, u), k, j in zip(rows, said["keywords"], said["jev"])]
        with Pool(4) as pool:
            rounds = pool.map(fly_round, [(s, table, model, LABEL_LEVELS) for s in range(ROUNDS)])
        main_label = f"label_{LABEL_RIGHT}"
        out["flights"] = {
            "farms": ROUNDS * FARMS_PER_ROUND, "main_label_assumed_right": LABEL_RIGHT,
            "serious_defects_caught": {n: round(statistics.mean(r[n][0] for r in rounds), 3)
                                       for n in rounds[0]},
            "all_defects_caught_per_flight": {n: round(statistics.mean(r[n][1] for r in rounds), 2)
                                              for n in rounds[0]},
            "jev_minus": {n: [round(statistics.mean(r["jev"][0] - r[n][0] for r in rounds), 3),
                              interval([r["jev"][0] - r[n][0] for r in rounds])]
                          for n in ["keywords"] + [f"label_{v}" for v in LABEL_LEVELS] + ["oracle"]},
            "main_result": f"jev_minus keywords; label baseline is {main_label}"}
        (DATA / "notes_result.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
