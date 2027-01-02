"""Needs downloads and PyTorch, so only the "careful photo check" workflow runs it:

    python -m pytest tests/careful_network.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception.blade_detector import score_cells
from perception.careful_detector import CarefulDetector
from perception.train_many_turbines import DinoV2


def test_the_prepared_file_gives_what_the_training_saw():
    careful, trained = CarefulDetector(), DinoV2()
    for photo in sorted((ROOT / "simulation/assets/blade_photos").glob("*.jpg"))[:8]:
        rgb = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
        h = careful.head
        right = score_cells((trained(rgb) - h["center"]) @ h["axes"], h)
        assert np.abs(careful.scores(rgb) - right).max() < 0.01
