"""Benchmark metrics (PRD section 6).

Accumulates per-tick outcomes and derives the comparison metrics used to judge a
decision engine against the baseline.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field, asdict


@dataclass
class RunMetrics:
    engine: str
    scenario: str
    points: int = 0
    anomalies_present: int = 0
    correct_investigations: int = 0
    false_investigations: int = 0
    missed_anomalies: int = 0
    unnecessary_revisits: int = 0
    completed: bool = False
    returned_early: bool = False
    stranded: bool = False                      # battery hit 0 with route unfinished
    ticks: int = 0
    battery_used: float = 0.0
    energy_wh: float = 0.0                       # real energy spent (flight_runner)
    distance_m: float = 0.0                      # metres actually flown
    flight_time_s: float = 0.0                   # seconds of flight + inspection
    invalid_decisions: int = 0
    safe_fallbacks: int = 0
    redundant_reinvestigations: int = 0         # re-investigated an already-found defect
    high_priority_present: int = 0
    high_priority_caught: int = 0
    decision_latencies_ms: list = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        lat = self.decision_latencies_ms
        d["avg_decision_latency_ms"] = round(statistics.mean(lat), 4) if lat else 0.0
        d["correct_investigation_rate"] = (
            round(self.correct_investigations / self.anomalies_present, 3)
            if self.anomalies_present else None)
        d["missed_anomaly_rate"] = (
            round(self.missed_anomalies / self.anomalies_present, 3)
            if self.anomalies_present else None)
        d["invalid_decision_rate"] = round(self.invalid_decisions / self.ticks, 3) if self.ticks else 0.0
        d["safe_fallback_rate"] = round(self.safe_fallbacks / self.ticks, 3) if self.ticks else 0.0
        d["high_priority_caught_rate"] = (
            round(self.high_priority_caught / self.high_priority_present, 3)
            if self.high_priority_present else None)
        # Literature metric: energy spent per genuinely useful (correct) inspection.
        d["wh_per_useful_inspection"] = (
            round(self.energy_wh / self.correct_investigations, 3)
            if self.correct_investigations else None)
        del d["decision_latencies_ms"]
        return d
