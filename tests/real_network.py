"""Needs the downloaded network, so only the "real drone photos" workflow runs it:

    python -m pytest tests/real_network.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from perception.blade_detector import HEAD, Backbone, BladeDetector

PHOTOS = Path(__file__).resolve().parents[1] / "simulation" / "assets" / "blade_photos"


def test_both_engines_give_the_same_answer():
    head = dict(np.load(HEAD))
    squeeze = {"center": head["center"], "axes": head["axes"]}
    plain, fast, slow = Backbone(fast=False), Backbone(**squeeze), Backbone(fast=False, **squeeze)
    assert fast.compresses and not slow.compresses
    detector, photos = BladeDetector(), sorted(PHOTOS.rglob("*.jpg"))[:12]
    assert photos
    for photo in photos:
        rgb = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
        right = (plain(rgb) - head["center"]) @ head["axes"]
        assert np.abs(Backbone()(rgb) - plain(rgb)).max() < 1e-3
        assert np.abs(fast(rgb) - right).max() < 1e-3 and np.abs(slow(rgb) - right).max() < 1e-3
        answers = []
        for detector.backbone in (fast, slow):
            answers.append([(d.box, d.confidence, d.kind) for d in detector(rgb)])
        assert answers[0] == answers[1]
