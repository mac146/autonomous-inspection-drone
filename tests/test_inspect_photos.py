"""The photo report, with a stand-in detector. Needs OpenCV."""
import csv

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
from perception.blade_detector import cells_to_boxes
from perception.camera_detector import Detection
from perception.inspect_photos import inspect, write_report


def test_report_lists_every_photo_worst_first(tmp_path):
    photos, out = tmp_path / "in", tmp_path / "in" / "report"
    photos.mkdir()
    cv2.imwrite(str(photos / "clean.jpg"), np.full((60, 80, 3), 255, np.uint8))
    cv2.imwrite(str(photos / "<bad>.jpg".replace("<", "a").replace(">", "b")),
                np.zeros((60, 80, 3), np.uint8))
    (photos / "broken.jpg").write_bytes(b"not a photo")

    def detector(rgb):
        return [] if rgb.mean() > 100 else [Detection((5, 6, 20, 10), 0.9, (80, 60), 1.2)]
    for _ in range(2):                      # a second run must not inspect its own report
        rows = inspect(photos, out, detector)
    write_report(rows, photos, out, "73%")
    table = list(csv.DictReader(open(out / "findings.csv")))
    assert [r["photo"] for r in table][0] == "abadb.jpg" and len(table) == 3
    assert {r["status"] for r in table} == {"possible damage", "nothing found", "unreadable"}
    assert "Possible damage in 1 of 3 photos" in (out / "index.html").read_text()


def test_neighbouring_cells_become_one_box():
    heat = np.zeros((40, 40))
    heat[10:14, 20:22] = 0.9
    heat[30, 30] = 0.9                      # a lone cell is noise
    boxes = cells_to_boxes(heat.ravel(), 0.5, 400, 400)
    assert len(boxes) == 1 and boxes[0][:4] == (200, 100, 20, 40)
