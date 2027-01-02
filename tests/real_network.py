"""Needs the downloaded network, so only the "real drone photos" workflow runs it:

    python -m pytest tests/real_network.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from perception.blade_detector import Backbone, BladeDetector

PHOTOS = Path(__file__).resolve().parents[1] / "simulation" / "assets" / "blade_photos"


def test_both_engines_give_the_same_answer():
    fast, slow = Backbone(), Backbone(fast=False)
    assert fast.run != fast._opencv and slow.run == slow._opencv
    detector, photos = BladeDetector(), sorted(PHOTOS.rglob("*.jpg"))[:12]
    assert photos
    for photo in photos:
        rgb = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
        assert np.abs(fast(rgb) - slow(rgb)).max() < 1e-3
        answers = []
        for detector.backbone in (fast, slow):
            answers.append([(d.box, d.confidence, d.kind) for d in detector(rgb)])
        assert answers[0] == answers[1]
