"""Simulated perception source (PRD section 3.1, "simulated detection source").

Turns a ground-truth inspection point into a *noisy* observation, modelling a
detector with imperfect precision/recall. This lets the decision engine be tested
against uncertainty without a trained vision model. Deterministic given its RNG.
"""
from __future__ import annotations

import random

from perception.observation import Observation


def observe(point: dict, rng: random.Random,
            false_pos: float = 0.10, false_neg: float = 0.15) -> Observation:
    """Produce a noisy Observation for a ground-truth inspection point.

    `point` carries the ground truth (`anomaly`: bool); the returned observation may
    disagree with it, at the configured false-positive / false-negative rates.
    """
    truth = point["anomaly"]
    if truth and point.get("reliable"):
        # A clearly-visible defect the sensor does not miss (isolates the DECISION
        # from detection noise): always detected, high confidence.
        detected = True
        confidence = rng.uniform(0.82, 0.95)
    elif truth:
        detected = rng.random() > false_neg
        confidence = rng.uniform(0.60, 0.95) if detected else rng.uniform(0.20, 0.50)
    else:
        detected = rng.random() < false_pos
        confidence = rng.uniform(0.50, 0.80) if detected else rng.uniform(0.00, 0.40)

    return Observation(
        object=point.get("object", "pipeline"),
        anomaly_detected=detected,
        anomaly_type=point.get("anomaly_type", "surface_corrosion") if detected else None,
        confidence=round(confidence, 2),
        distance=point.get("distance", 3.0),
        position=tuple(point.get("position", [0.0, 0.0, 0.0])),
        target_id=point["id"],
        priority=point.get("priority", "normal"),
    )
