"""Offshore wind-farm inspection mission (the use case the research points to).

Why this mission. The literature on drone inspection of prioritised assets under an
energy budget (offshore wind, power lines) is where an adaptive DECISION layer earns
its keep: a prior screening (SCADA alarms, last year's report) flags some turbines as
high-value and likely-defective and others as recently serviced, defects are
uncertain, and a single battery sortie cannot thoroughly inspect everything. A fixed
coverage pattern inspects greedily in route order and strands before it reaches the
far, high-value turbines; an engine that budgets energy -- skipping low-value assets
to keep enough charge -- reaches them. See RESEARCH.md.

Geometry is in real metres. The drone is the 0.5 kg RotorPy "Hummingbird" (a
validated micro-quad), so distances are a compact nearshore array scaled to its
~18-minute endurance rather than full 1 km turbine spacing -- the DECISION pressure
(budget vs. priority) is identical, and the energy charged is real (dynamics/energy.py).

    mission = wind_farm_mission()
    mission["points"]          # ordered inspection route (snake through the grid)
    mission["base"]            # service-vessel launch/recovery point
"""
from __future__ import annotations

# Per route-order layout: (priority, has_anomaly). Low-value anomalies sit EARLY
# and near the base (tempting to over-inspect); high-value, clearly-visible defects
# sit LATE and far (only a battery-budgeting engine still reaches them). Mirrors the
# tight_battery decision pressure, now on real geometry with real energy.
_ROUTE_LAYOUT = [
    ("low", True), ("normal", False), ("low", True), ("normal", False),
    ("normal", False), ("normal", False), ("normal", True), ("normal", False),
    ("high", True), ("normal", False), ("high", True), ("high", True),
]


def _snake_order(rows: int, cols: int):
    """Boustrophedon turbine order: a drone flies up one column and down the next,
    never criss-crossing the field."""
    order = []
    for c in range(cols):
        col_rows = range(rows) if c % 2 == 0 else range(rows - 1, -1, -1)
        for r in col_rows:
            order.append((r, c))
    return order


def wind_farm_mission(rows: int = 3, cols: int = 4, spacing_m: float = 45.0,
                      alt: float = 25.0, standoff_m: float = 6.0,
                      start_battery_pct: float = 100.0) -> dict:
    """Build an offshore wind-farm inspection mission.

    A `rows` x `cols` grid of turbines spaced `spacing_m` apart, inspected at `alt`
    metres from a standoff of `standoff_m`. Launch/recovery is a service vessel at
    one edge. Returns a mission dict consumed by benchmarking.flight_runner.
    """
    order = _snake_order(rows, cols)
    base = (-spacing_m, (rows - 1) * spacing_m / 2.0, alt)

    points = []
    for idx, (r, c) in enumerate(order):
        priority, anomaly = _ROUTE_LAYOUT[idx % len(_ROUTE_LAYOUT)]
        tx, ty = c * spacing_m, r * spacing_m
        points.append({
            "id": f"turbine_r{r}c{c}",
            "object": "wind_turbine",
            "position": [round(tx, 1), round(ty, 1), alt],
            "anomaly": anomaly,
            "anomaly_type": "blade_edge_erosion" if anomaly else None,
            "priority": priority,
            # High-value defects were flagged by a prior SCADA screen -> clearly
            # visible on approach; isolates the DECISION from detection noise.
            "reliable": (priority == "high"),
            "distance": standoff_m,
        })

    xs = [p["position"][0] for p in points] + [base[0]]
    ys = [p["position"][1] for p in points] + [base[1]]
    return {
        "name": "wind_farm",
        "points": points,
        "base": list(base),
        "start_battery_pct": start_battery_pct,
        # A thorough blade+tower inspection is minutes of close manoeuvring, so hover
        # energy -- not travel -- is the binding budget: 12 turbines * 150 s each far
        # exceeds the ~18 min pack, forcing the drone to choose which to inspect well.
        "inspect_seconds": 150.0,    # full close-up blade/tower orbit of a turbine
        "glance_seconds": 15.0,      # standoff look while continuing past
        "revisit_extra_m": 20.0,     # extra travel to loop back for a revisit
        "bounds": ((min(xs) - 10.0, max(xs) + 10.0),
                   (min(ys) - 10.0, max(ys) + 10.0),
                   (0.0, alt + 15.0)),
    }
