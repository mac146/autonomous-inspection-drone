"""Blade-damage detector trained on real photographs.

A pretrained MobileNetV2 (ImageNet, frozen) turns the image into a grid of features and
a small network trained by perception/train_blade_detector.py scores each grid cell as
damaged or not. Neighbouring damaged cells become one detection. Runs on a CPU, no PyTorch:
through ONNX Runtime when it is installed (faster, same numbers; see 03_install_px4.sh),
otherwise through OpenCV 4.

Accuracy on held-out photos is in perception/models/blade_head.json. Read it first.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from perception.camera_detector import Detection

BACKBONE = Path(os.environ.get("BLADE_BACKBONE", Path.home() / "data" / "mobilenetv2-7.onnx"))
HEAD = Path(__file__).parent / "models" / "blade_head.npz"
TYPES = HEAD.with_name("damage_types.npz")
SIDE = 640                       # network input; the grid is SIDE / 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def onnx_runtime(path, layers, center=None, axes=None):
    """A function from network input to those layers' values, or None if it is not installed.

    With center and axes the values come out compressed: each layer's share of
    (values - center) @ axes, for the caller to add up.
    """
    try:
        import onnx
        import onnxruntime
    except ImportError:
        return None
    model = onnx.load(str(path))
    graph = model.graph
    names = list(layers)
    if axes is not None:             # as 1 x 1 convolutions: plain NumPy can be very slow at this
        first = 0
        for k, (name, size) in enumerate(zip(layers, Backbone.SIZES)):
            part = slice(first, first + size)
            first += size
            graph.initializer.extend([
                onnx.numpy_helper.from_array(axes[part].T[:, :, None, None].astype(np.float32), f"axes{k}"),
                onnx.numpy_helper.from_array((-center[part] @ axes[part]).astype(np.float32), f"bias{k}")])
            names[k] = f"compressed{k}"
            graph.node.append(onnx.helper.make_node("Conv", [name, f"axes{k}", f"bias{k}"], [names[k]]))
    del graph.output[:]
    graph.output.extend(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None)
                        for n in names)
    weights = {w.name for w in graph.initializer}
    picture = next(i for i in graph.input if i.name not in weights)
    for dim, size in zip(picture.type.tensor_type.shape.dim, (1, 3, SIDE, SIDE)):
        dim.dim_value = size
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = cv2.getNumThreads()
    # Waiting threads would otherwise keep a core busy that the simulator needs.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = onnxruntime.InferenceSession(model.SerializeToString(), options,
                                           providers=["CPUExecutionProvider"])
    return lambda x: session.run(names, {picture.name: x})


class Backbone:
    """MobileNetV2 features on a 40 x 40 grid: fine detail plus wider context."""

    LAYERS = ["mobilenetv20_features_linearbottleneck13_relu0_fwd",    # 576 values, 40 x 40
              "mobilenetv20_features_relu1_fwd"]                       # 1280 values, 20 x 20
    SIZES = (576, 1280)

    def __init__(self, path=BACKBONE, fast=True, center=None, axes=None):
        """With center and axes it returns (features - center) @ axes."""
        self.center, self.axes, self.compresses = center, axes, False
        self.run = onnx_runtime(path, self.LAYERS, center, axes) if fast else None
        if self.run is None:
            self.net = cv2.dnn.readNetFromONNX(str(path))
            self.run = self._opencv
        else:
            self.compresses = axes is not None

    def _opencv(self, x):
        self.net.setInput(x)
        return self.net.forward(["onnx_node!" + n for n in self.LAYERS])

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """Return (cells, features), row by row."""
        x = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        fine, coarse = (o[0].transpose(1, 2, 0) for o in self.run(x))
        if self.axes is not None:
            if not self.compresses:
                n = self.SIZES[0]
                # einsum has its own loops; without a tuned BLAS, @ takes five times as long
                fine = np.einsum("yxi,ij->yxj", fine - self.center[:n], self.axes[:n])
                coarse = np.einsum("yxi,ij->yxj", coarse - self.center[n:], self.axes[n:])
            both = fine + coarse.repeat(2, axis=0).repeat(2, axis=1)
        else:
            both = np.concatenate([fine, coarse.repeat(2, axis=0).repeat(2, axis=1)], axis=2)
        return both.reshape(-1, both.shape[2])


def score_cells(features, head) -> np.ndarray:
    hidden = np.maximum(0, (features - head["mean"]) / head["std"] @ head["w1"] + head["b1"])
    return 1 / (1 + np.exp(-(hidden @ head["w2"] + head["b2"]).ravel()))


def cells_to_boxes(scores, threshold, width, height, min_cells=2):
    """Group damaged cells. Returns [(x, y, w, h, confidence)] in pixels."""
    grid = int(round(len(scores) ** 0.5))
    heat = scores.reshape(grid, grid).astype(np.float32)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (heat >= threshold).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= min_cells:
            top = np.sort(heat[labels == i])[-4:].mean()
            out.append((int(x * width / grid), int(y * height / grid),
                        int(w * width / grid), int(h * height / grid), float(top)))
    return sorted(out, key=lambda b: -b[4])


def pooled(features, box):
    """Average of the grid cells under a box, given as shares (x0, y0, x1, y1) of the picture."""
    grid = int(round(len(features) ** 0.5))
    x0, y0, x1, y1 = box
    cols = slice(min(grid - 1, int(x0 * grid)), max(int(x0 * grid) + 1, int(np.ceil(x1 * grid))))
    rows = slice(min(grid - 1, int(y0 * grid)), max(int(y0 * grid) + 1, int(np.ceil(y1 * grid))))
    return features.reshape(grid, grid, -1)[rows, cols].mean((0, 1))


class DamageTypes:
    """Crack, corrosion or something else, from train_damage_types.py. None: not sure."""

    def __init__(self, path=TYPES):
        with np.load(path) as z:
            self.model = dict(z)
        self.names = [str(n) for n in self.model["classes"]]

    def __call__(self, features, box):
        m = self.model
        z = (pooled(features, box) - m["mean"]) / m["std"] @ m["w"][:-1] + m["w"][-1]
        p = np.exp(z - z.max())
        p /= p.sum()
        return self.names[int(p.argmax())] if p.max() >= m["sure"] else None


class BladeDetector:
    def __init__(self, backbone=BACKBONE, head=HEAD, zoom=False):
        """zoom: for the drone's zoom camera, whose sightings are confirmed by more pictures."""
        self.head = dict(np.load(head))
        self.backbone = Backbone(backbone, center=self.head["center"], axes=self.head["axes"])
        self.types = DamageTypes() if TYPES.exists() else None
        self.threshold = float(self.head["zoom_threshold" if zoom else "threshold"])

    def __call__(self, rgb: np.ndarray, hfov: float = 1.2) -> list:
        h, w = rgb.shape[:2]
        features = self.backbone(rgb)
        out = []
        for x, y, bw, bh, sure in cells_to_boxes(score_cells(features, self.head),
                                                 self.threshold, w, h):
            found = Detection((x, y, bw, bh), round(sure, 2), (w, h), hfov)
            if self.types:
                found.kind = self.types(features, (x / w, y / h, (x + bw) / w, (y + bh) / h))
            out.append(found)
        return out
