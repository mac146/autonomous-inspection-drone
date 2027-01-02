"""Turn DINOv2 small (Apache 2.0) into one file for ONNX Runtime, so that checking photos needs no PyTorch.

    python perception/export_dinov2.py OUT.onnx      (needs torch, transformers, onnx, onnxruntime)

The file takes a 560 x 560 picture and gives the two layers of train_many_turbines.DinoV2 on a
40 x 40 grid, already compressed for the head in models/careful_head.npz. It also writes a version
with 8-bit weights, a quarter of the size, and compares both with the original.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import onnxruntime
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel

from perception.blade_detector import MEAN, STD, score_cells

SIDE = 560
HEAD = Path(__file__).parent / "models" / "careful_head.npz"


class Compressed(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.net = AutoModel.from_pretrained("facebook/dinov2-small", attn_implementation="eager").eval()
        self.register_buffer("center", torch.from_numpy(head["center"]))
        self.register_buffer("axes", torch.from_numpy(head["axes"]))

    def forward(self, x):
        layers = self.net(x, output_hidden_states=True).hidden_states
        return (torch.cat([layers[8][0, 1:], layers[12][0, 1:]], 1) - self.center) @ self.axes


def main(out):
    head = dict(np.load(HEAD))
    model = Compressed(head).eval()
    small = out.with_name(out.stem + "_int8.onnx")
    with torch.inference_mode():
        torch.onnx.export(model, torch.zeros(1, 3, SIDE, SIDE), str(out), input_names=["picture"],
                          output_names=["cells"], opset_version=17, dynamo=False)
    quantize_dynamic(str(out), str(small), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
    photos = []
    for p in sorted((ROOT / "simulation" / "assets" / "blade_photos").glob("*.jpg")):
        x = cv2.resize(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), (SIDE, SIDE),
                       interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        photos.append(((x - MEAN) / STD).transpose(2, 0, 1)[None])
    with torch.inference_mode():
        right = [score_cells(model(torch.from_numpy(x)).numpy(), head) for x in photos]
    for path in (out, small):
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        took, off, flips = [], [], []
        for x, r in zip(photos, right):
            start = time.perf_counter()
            cells = session.run(None, {"picture": x})[0]
            took.append(time.perf_counter() - start)
            s = score_cells(cells, head)
            off.append(np.abs(s - r).mean())
            flips.append(((s > 0.9) != (r > 0.9)).mean())
        print(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB, {1000 * np.median(took):.0f} ms, "
              f"score off by {np.mean(off):.4f} on average, {np.mean(flips):.2%} of cells change sides at 0.9")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
