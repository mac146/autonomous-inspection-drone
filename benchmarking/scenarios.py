"""Repeatable inspection scenarios (PRD section 5).

A scenario is a fixed route of inspection points with ground-truth anomalies plus a
per-action battery model and mission bounds. The same scenario + seed is replayed for
every decision engine so they are compared under identical conditions.
"""
from __future__ import annotations


def pipeline_inspection_scenario(n_points: int = 20, anomaly_every: int = 4) -> dict:
    """A fixed pipeline route; every `anomaly_every`-th section has a real anomaly."""
    points = []
    for i in range(n_points):
        points.append({
            "id": f"pipeline_section_{i:02d}",
            "object": "pipeline",
            "anomaly": (i % anomaly_every == 0 and i != 0),
            "anomaly_type": "surface_corrosion",
            "distance": 3.0,
            "position": [round(i * 2.0, 1), 5.0, 3.0],
        })
    return {
        "name": "pipeline_inspection",
        "points": points,
        "start_battery": 100.0,
        "battery_cost": {   # battery drain (%) per executed action
            "CONTINUE_INSPECTION": 2.0,
            "INVESTIGATE_ANOMALY": 5.0,
            "REVISIT_LOCATION": 4.0,
            "SKIP_LOW_PRIORITY_TARGET": 1.5,
            "PAUSE_INSPECTION": 0.5,
            "RETURN_TO_BASE": 0.0,
        },
        "bounds": ((-5.0, n_points * 2.0 + 5.0), (-5.0, 15.0), (0.0, 20.0)),
    }


def tight_battery_scenario() -> dict:
    """Limited battery, with LOW-priority anomalies early and HIGH-priority ones
    late. An engine that investigates greedily strands before reaching the
    high-priority defects; one that skips low-value targets to budget battery can
    still reach them. Headline metric: high_priority_caught_rate (+ stranded)."""
    # (anomaly, priority)
    layout = [
        (False, "normal"), (False, "normal"), (True, "low"), (False, "normal"),
        (True, "low"), (False, "normal"), (True, "low"), (False, "normal"),
        (False, "normal"), (False, "normal"), (False, "normal"), (False, "normal"),
        (True, "high"), (False, "normal"), (True, "high"), (False, "normal"),
        (True, "high"), (False, "normal"),
    ]
    points = []
    for i, (anom, prio) in enumerate(layout):
        points.append({
            "id": f"asset_{i:02d}", "object": "tower",
            "anomaly": anom, "anomaly_type": "corrosion" if anom else None,
            "priority": prio, "distance": 3.0,
            "reliable": (prio == "high"),   # high-priority defects are clearly visible
            "position": [round(i * 2.0, 1), 4.0, 3.0],
        })
    return {
        "name": "tight_battery",
        "points": points,
        "start_battery": 56.0,
        "battery_cost": {
            "CONTINUE_INSPECTION": 2.0, "INVESTIGATE_ANOMALY": 6.0,
            "REVISIT_LOCATION": 4.0, "SKIP_LOW_PRIORITY_TARGET": 1.0,
            "PAUSE_INSPECTION": 0.5, "RETURN_TO_BASE": 0.0,
        },
        "bounds": ((-5.0, len(layout) * 2.0 + 5.0), (-5.0, 15.0), (0.0, 20.0)),
    }


def revisit_memory_scenario() -> dict:
    """The route passes the same assets twice (same target IDs). An engine that
    reads previous_inspection_results won't re-inspect a defect it already
    confirmed; one that ignores history re-investigates it, wasting battery.
    Headline metric: redundant_reinvestigations (+ battery used)."""
    base = [("A", True, "high"), ("B", False, "normal"), ("C", True, "normal"),
            ("D", False, "normal"), ("E", True, "normal")]
    points = []
    for _pass in range(2):
        for tag, anom, prio in base:
            points.append({
                "id": f"section_{tag}",            # same ID on both passes
                "object": "pipeline", "anomaly": anom,
                "anomaly_type": "crack" if anom else None, "priority": prio,
                "distance": 3.0, "position": [float(ord(tag) - 65), 5.0, 3.0],
            })
    return {
        "name": "revisit_memory",
        "points": points,
        "start_battery": 100.0,
        "battery_cost": {
            "CONTINUE_INSPECTION": 2.0, "INVESTIGATE_ANOMALY": 5.0,
            "REVISIT_LOCATION": 4.0, "SKIP_LOW_PRIORITY_TARGET": 1.5,
            "PAUSE_INSPECTION": 0.5, "RETURN_TO_BASE": 0.0,
        },
        "bounds": ((-5.0, 10.0), (-5.0, 15.0), (0.0, 20.0)),
    }
