"""Cutting photos into squares and joining what was cut. The network itself is not needed."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
from perception import careful_detector as c


def detector():
    """A stand-in that marks the cells where the picture is red."""
    made = object.__new__(c.CarefulDetector)
    made.threshold, made.looks = 0.9, []

    def scores(rgb):
        made.looks.append(rgb.shape[:2])
        ys = (np.arange(40) + 0.5) / 40 * rgb.shape[0]
        xs = (np.arange(40) + 0.5) / 40 * rgb.shape[1]
        return (rgb[ys.astype(int)][:, xs.astype(int), 0] > 200).astype(float).ravel()
    made.scores = scores
    return made


def test_damage_across_the_edge_of_two_squares_is_reported_once():
    photo = np.zeros((1500, 2000, 3), np.uint8)
    photo[300:400, 560:720] = 255            # the squares meet at 640
    photo[1300:1400, 1800:1900] = 255
    found = detector()
    boxes = sorted(d.box for d in found(photo))
    assert len(boxes) == 2 and set(found.looks) == {(640, 640)}
    for (x, y, w, h), want in zip(boxes, ((560, 300, 160, 100), (1800, 1300, 100, 100))):
        assert max(abs(a - b) for a, b in zip((x, y, w, h), want)) <= 20


def test_a_small_photo_is_seen_whole():
    found = detector()
    assert found(np.zeros((480, 800, 3), np.uint8)) == [] and found.looks == [(480, 800)]


def test_squares_cover_everything():
    for width, height in ((5280, 2970), (700, 2000), (500, 1200)):
        seen = np.zeros((height, width), bool)
        for x, y in c.squares(width, height, 640):
            assert x >= 0 and y >= 0
            seen[y:y + 640, x:x + 640] = True
        assert seen.all()
