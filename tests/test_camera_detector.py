"""Detector on synthetic pixels. Needs OpenCV (installed with the simulator)."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
from perception.camera_detector import detect_corrosion


def _tower(patch):
    img = np.full((480, 640, 3), (190, 190, 185), np.uint8)
    img[200:280, 300:380] = patch
    return img


@pytest.mark.parametrize("rgb", [(120, 60, 28), (160, 120, 92)])
def test_finds_strong_and_faint_rust(rgb):
    found = detect_corrosion(_tower(rgb))
    assert len(found) == 1
    height, left = found[0].locate(camera_z=10.0, distance=5.0)
    assert abs(height - 10.0) < 0.1 and abs(left + 0.21) < 0.1


@pytest.mark.parametrize("rgb", [(190, 18, 15), (215, 180, 25), (107, 97, 80), (190, 190, 185)])
def test_ignores_paint_labels_and_dirt(rgb):
    assert detect_corrosion(_tower(rgb)) == []


def test_height_is_corrected_for_camera_tilt():
    level = detect_corrosion(_tower((120, 60, 28)))[0]
    tilted = detect_corrosion(_tower((120, 60, 28)))[0]
    tilted.pitch = 0.1
    rise = tilted.locate(10.0, 5.0)[0] - level.locate(10.0, 5.0)[0]
    assert abs(rise - 0.5) < 0.02
