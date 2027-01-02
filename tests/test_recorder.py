"""Flight recorder: what is saved, what the report says, and that it cannot hurt the flight."""
import csv
import json
import time

from simulation.cockpit.recorder import Recorder, compare, severity

TURBINES = [{"id": f"T{i}", "x": 18.0, "y": 18.0 * i, "priority": p}
            for i, p in enumerate(["normal", "high", "low", "normal"])]
T0 = 1_800_000_000.0


def snap(mode="AUTO", index=0, battery=90.0, looking=True, judged=(), **extra):
    return {"mode": mode, "pos": (1.0, 2.0, 3.0), "battery": battery, "speed": 1.0, "wind": None,
            "true_pos": None, "flown_by": "simple drone", "turbines": TURBINES,
            "auto": {"index": index, "looking": looking, "judged": list(judged)}, **extra}


def finding(target="T1", height=8.0, confidence=0.8, **extra):
    return {"target_id": target, "height": height, "confidence": confidence,
            "anomaly_type": "corrosion", **extra}


def fly(root, findings, start=T0, last_index=3, judged=()):
    r = Recorder(root, "small", "budget", None)
    r.tick(snap(index=0), start)
    for f in findings:
        r.event("finding", "found it", f, b"jpeg")
    r.tick(snap(index=last_index, battery=40.0, judged=judged), start + 50)
    r.event("info", "Landed and recharged")
    r.tick(snap("LANDED", battery=100.0, auto=None), start + 60)
    folder = sorted(root.iterdir())[-1]
    return folder, json.loads((folder / "flight.json").read_text()), \
        (folder / "report.html").read_text(encoding="utf-8")


def test_flight_is_saved_with_photo_events_and_every_turbine_accounted_for(tmp_path):
    folder, data, page = fly(tmp_path, [finding()], last_index=2, judged=[{"target_id": "T1", "height": 8.2},
                                                                {"target_id": "T0", "height": 5.0}])
    assert data["landed"] and data["checked"] == ["T0", "T1"] and "T2" in data["partly_checked"]
    assert data["unconfirmed"] == [{"target_id": "T0", "height": 5.0}]
    assert (folder / data["findings"][0]["photo"]).read_bytes() == b"jpeg"
    assert data["events"][-1]["text"] == "Landed and recharged"
    assert "Not checked</th><td>T3<" in page and "nothing found</th><td>none<" in page
    assert "expert review" in page and "data:image/jpeg;base64," in page
    rows = list(csv.DictReader(open(folder / "track.csv")))
    assert len(rows) == 3 and rows[-1]["battery_pct"] == "40.0"     # not the recharged 100


def test_closing_mid_flight_keeps_what_was_recorded(tmp_path):
    state = snap()
    r = Recorder(tmp_path, "small", "budget", lambda: state).start()
    r.event("finding", "found it", finding(), b"jpeg")
    deadline = time.time() + 5
    while not r.latest_report and time.time() < deadline:
        time.sleep(0.05)
    before_closing = r.latest_report.read_text(encoding="utf-8")
    r.close()
    assert "T1: corrosion" in before_closing and "stops before the drone landed" in before_closing
    assert not json.loads((r.latest_report.parent / "flight.json").read_text())["landed"]


def test_report_compares_with_the_last_flight_of_the_same_site(tmp_path):
    fly(tmp_path, [finding("T1", 8.0), finding("T2", 5.0), finding("T3", 5.0)], last_index=4)
    _, _, page = fly(tmp_path, [finding("T1", 8.9), finding("T0", 4.0)], T0 + 900)
    assert "New: 1. Seen before: 1. Not seen this time: 2." in page
    assert "T2, 5 m above the ground: not seen, although" in page
    assert "T3, 5 m above the ground: the turbine was not fully checked" in page


def test_blade_details_are_shown_and_kept_apart(tmp_path):
    a, b = finding(blade=1, side="front", radius_m=3.5), finding(blade=2, side="front", radius_m=3.5)
    _, _, page = fly(tmp_path, [a])
    assert "blade 1, front side, 3.5 m from the hub" in page
    assert compare({"findings": [b], "checked": ["T1"]}, {"findings": [a]})[0] == ["new"]


def test_text_in_the_report_is_escaped(tmp_path):
    assert "<script>" not in fly(tmp_path, [finding("<script>")])[2]


def test_growth_since_the_last_flight_is_pointed_out():
    def flight(size):
        f = finding()
        if size:
            f["size_cm"] = size
        return {"findings": [f], "checked": []}
    assert compare(flight(30), flight(12))[0] == ["GROWN from about 12 cm to 30 cm"]
    assert compare(flight(14), flight(12))[0][0].startswith("seen before, about the same size")
    assert compare(flight(None), flight(12))[0] == ["seen before"]


def test_cracks_and_big_damage_come_first():
    assert severity(finding(damage_type="crack"), "normal") == "High"
    assert severity(finding(size_cm=45), "low") == "Medium"
    assert severity(finding(damage_type="corrosion", size_cm=5), "normal") == "Medium"


def test_provisional_severity_follows_priority_and_doubt():
    assert severity(finding(), "high") == "High" and severity(finding(), "low") == "Low"
    assert severity(finding(confidence=0.5), "normal") == "Low"


def test_a_broken_disk_or_flood_of_events_never_reaches_the_flight(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    r = Recorder(blocked, "small", "budget", snap).start()
    start = time.time()
    for _ in range(5000):
        r.event("info", "x")
    assert time.time() - start < 1.0
    time.sleep(0.5)
    assert r.thread.is_alive()
    r.close()


def test_turbine_the_drone_had_to_skip_is_not_reported_as_healthy(tmp_path):
    r = Recorder(tmp_path, "blades", "budget", None)
    r.tick(snap(index=0), T0)
    skipped = snap(index=2)
    skipped["auto"]["not_inspected"] = [("T1", "blades", "their angle could not be seen")]
    r.tick(skipped, T0 + 5)
    r.tick(snap("LANDED", auto=None), T0 + 9)
    folder = next(tmp_path.iterdir())
    assert "T1" not in json.loads((folder / "flight.json").read_text())["checked"]
    assert "T1, blades: their angle could not be seen" in (folder / "report.html").read_text(
        encoding="utf-8")
