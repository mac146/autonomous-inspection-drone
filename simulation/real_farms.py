"""Real wind farms: true turbine positions in local metres, and three years of hourly wind.

    from simulation.real_farms import FARMS, turbines_m, wind_hours, to_site

Axes match the cockpit: x north, y west, metres. Data and licences: real_farm_data/README.md.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import random
from pathlib import Path

DATA = Path(__file__).parent / "real_farm_data"
FARMS = json.loads((DATA / "farms.json").read_text(encoding="utf-8"))
M_PER_DEG = 111_195.0            # on a sphere; fine over a few kilometres


def turbines_m(key):
    """[(id, x north, y west)] in metres from the first turbine."""
    rows = FARMS[key]["turbines"]
    _, lat0, lon0 = rows[0]
    k = math.cos(math.radians(lat0))
    return [(str(i), (lat - lat0) * M_PER_DEG, -(lon - lon0) * M_PER_DEG * k)
            for i, lat, lon in rows]


def spacing_m(points):
    """Distance from each turbine to its nearest neighbour."""
    return [min(math.dist(p[1:], q[1:]) for q in points if q is not p) for p in points]


def wind_hours(key):
    """Hourly rows with numbers: speeds in m/s, direction the wind comes FROM in degrees."""
    with gzip.open(DATA / f"{key}_wind.csv.gz", "rt", encoding="utf-8") as fh:
        return [{k: v if k == "time" else float(v) for k, v in row.items()}
                for row in csv.DictReader(fh)]


def speed_at(hour, height):
    """Mean wind at `height`, from the 10 m and 100 m values by the power law."""
    low, high = hour["wind_speed_10m"], hour["wind_speed_100m"]
    if low < 0.1 or high < 0.1:
        return low + (high - low) * min(1.0, height / 100.0)
    return high * (height / 100.0) ** math.log10(high / low)


def nearest_order(points, start, count=None):
    """Turbines in a simple nearest-next order from index `start`."""
    left = list(points)
    route = [left.pop(start)]
    while left and (count is None or len(route) < count):
        here = route[-1]
        route.append(left.pop(min(range(len(left)),
                                  key=lambda i: math.dist(here[1:], left[i][1:]))))
    return route


def to_site(key, count=12, start=0, seed=0):
    """A cockpit Site with real spacing: up to `count` turbines, the first 18 m from the pad.

    Spacing is real; the simulator still draws its own small towers. Real defects are not
    public, so priorities and defects are random, as in layout.farm_site(seed).
    """
    from simulation.cockpit.layout import Mark, Site, Turbine
    rng = random.Random(f"{key}-{seed}")
    route = nearest_order(turbines_m(key), start, count)
    _, x0, y0 = route[0]
    out = []
    for name, x, y in route:
        priority = rng.choices(["high", "normal", "low"], weights=[3, 5, 4])[0]
        defect = rng.random() < (0.7 if priority == "high" else 0.35)
        kind = rng.choice(["rust", "faint_rust"] if defect else ["label", "mud", "red_band"])
        out.append(Turbine(name, x - x0 + 18.0, y - y0, priority,
                           [Mark(kind, round(rng.uniform(5.0, 12.0), 1), 0.9)]))
    xs, ys = [t.x for t in out] + [0.0], [t.y for t in out] + [0.0]
    return Site(out, (min(xs) - 30.0, max(xs) + 30.0), (min(ys) - 30.0, max(ys) + 30.0),
                close_look_s=150.0)
