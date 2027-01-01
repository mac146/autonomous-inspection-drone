"""Note readers and the planner that uses them. No network: the hosted service is faked."""
import io
import urllib.error

import pytest

from benchmarking.flight_runner import run_flight_scenario
from benchmarking.notes_benchmark import load
from decision_engine.budget_planner import BudgetPlannerEngine
from decision_engine.note_reader import (
    CallBudgetExceeded, InformedPlanner, JevNoteReader, ServiceRefused, keyword_reader)
from dynamics.energy import FlightEnergyModel
from missions.wind_farm import random_wind_farm_mission

MODEL = FlightEnergyModel(0.0025, 0.016568, 0.0265, 18.0, 7.6)


def reply(choice):
    return {"answers": {"urgency": {"choice": choice, "confidence": 0.9}}}


def test_keyword_reader_handles_negation_repair_and_open_damage():
    assert keyword_reader("Crack on blade A, not repaired yet.")
    assert not keyword_reader("No cracks found.")
    assert not keyword_reader("Crack on blade A repaired and signed off.")


def test_held_out_notes_do_not_repeat_development_notes():
    dev, test = ({n.lower() for _, n, _ in load(s)} for s in ("dev", "test"))
    assert len(dev) == 50 and len(test) == 170 and not dev & test


def test_replies_are_cached_and_the_cap_survives_a_restart(tmp_path):
    sent = []
    def send(body):
        sent.append(body)
        return reply("URGENT")
    path = tmp_path / "c.json"
    first = JevNoteReader(path, max_calls=2, send=send)
    assert first("a") and first("a") and first("b")
    again = JevNoteReader(path, max_calls=2, send=send)
    assert again("a") and len(sent) == 2
    with pytest.raises(CallBudgetExceeded):
        again("c")
    assert len(sent) == 2


def test_failed_attempts_count_and_fall_back_to_keywords(tmp_path):
    def send(body):
        raise OSError("offline")
    r = JevNoteReader(tmp_path / "c.json", max_calls=10, send=send)
    assert r("Crack on blade A, open.") is True
    assert r.data["calls"] == 2 and r.data["failed_attempts"] == 2


def test_quota_or_billing_trouble_stops_at_once(tmp_path):
    def send(body):
        raise urllib.error.HTTPError("u", 429, "quota", {}, io.BytesIO())
    r = JevNoteReader(tmp_path / "c.json", max_calls=10, send=send)
    with pytest.raises(ServiceRefused):
        r("a")
    assert r.data["calls"] == 1


def test_true_urgency_flies_exactly_like_the_planner_with_true_labels():
    for seed in range(20):
        m = random_wind_farm_mission(seed)
        urgent = {p["id"]: p["priority"] == "high" for p in m["points"]}
        a = run_flight_scenario(InformedPlanner(urgent, [p["id"] for p in m["points"]]),
                                m, MODEL, seed=seed).summary()
        b = run_flight_scenario(BudgetPlannerEngine(), m, MODEL, seed=seed).summary()
        for key in ("high_priority_caught", "correct_investigations", "energy_wh"):
            assert a[key] == b[key]
