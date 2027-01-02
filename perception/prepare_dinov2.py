"""Prepare the public DINOv2 small file for the careful photo check.

    python perception/prepare_dinov2.py DOWNLOADED.onnx OUT.onnx

The download (huggingface.co/onnx-community/dinov2-small, Apache 2.0) only gives its last layer. The
detector was trained on layers 8 and 12, compressed. This changes what the file puts out; the
network itself stays as it is. 04_blade_detector_data.sh --careful does all of it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from perception.careful_detector import HEAD, SIDE

LAYERS = (7, 11)                 # counted from 0


def layer_output(graph, k):
    """What encoder layer k hands on: the result of its last addition."""
    sums = [n for n in graph.node if n.op_type == "Add" and re.search(rf"layer\.{k}/", n.name)]
    if not sums:
        raise SystemExit(f"Layer {k} not found: is this the DINOv2 small file?")
    outside = [n for n in sums if re.search(rf"layer\.{k}/Add(_\d+)?$", n.name)]
    return (outside or sums)[-1].output[0]


def main(source, out):
    model, head = onnx.load(str(source)), dict(np.load(HEAD))
    graph = model.graph
    names = [layer_output(graph, k) for k in LAYERS]
    graph.initializer.extend(numpy_helper.from_array(v, n) for n, v in (
        ("careful_center", head["center"]), ("careful_axes", head["axes"]),
        ("careful_from", np.array([1])), ("careful_to", np.array([2 ** 31 - 1])),
        ("careful_dim", np.array([1])), ("careful_first", np.array([0]))))
    graph.node.extend([
        helper.make_node("Concat", names, ["careful_both"], axis=2),
        # the first value of each layer describes the whole picture, not a cell
        helper.make_node("Slice", ["careful_both", "careful_from", "careful_to", "careful_dim"],
                         ["careful_cells"]),
        helper.make_node("Sub", ["careful_cells", "careful_center"], ["careful_level"]),
        helper.make_node("MatMul", ["careful_level", "careful_axes"], ["careful_batch"]),
        helper.make_node("Squeeze", ["careful_batch", "careful_first"], ["cells"])])
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("cells", TensorProto.FLOAT, None))
    picture = graph.input[0]
    for dim, size in zip(picture.type.tensor_type.shape.dim, (1, 3, SIDE, SIDE)):
        dim.dim_value = size
    onnx.save(model, str(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
