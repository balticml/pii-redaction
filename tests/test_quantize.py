from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from pii_redaction.quantize import quantize_weight_only_int8, symmetric_int8


def test_int8_round_trip_error_is_within_half_a_step_per_column() -> None:
    w = np.random.default_rng(0).normal(size=(16, 8)).astype(np.float32)
    q, scale = symmetric_int8(w, axis=0)
    assert q.dtype == np.int8
    assert scale.shape == (8,)
    assert np.all(np.abs(q.astype(np.float32) * scale - w) <= scale / 2 + 1e-6)


def test_an_all_zero_column_quantises_without_dividing_by_zero() -> None:
    q, scale = symmetric_int8(np.zeros((4, 2), dtype=np.float32), axis=0)
    assert np.all(q == 0)
    assert np.all(scale > 0)


def run(path: Path, ids: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out: np.ndarray = session.run(["out"], {"ids": ids})[0]
    return out


def test_weight_only_int8_uses_standard_ops_and_stays_close_to_fp32(tmp_path: Path) -> None:
    """An embedding lookup and a linear layer, the two shapes the quantiser rewrites."""
    rng = np.random.default_rng(0)
    table = rng.normal(size=(50, 16)).astype(np.float32)
    weight = rng.normal(size=(16, 8)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["table", "ids"], ["rows"], axis=0),
            helper.make_node("MatMul", ["rows", "weight"], ["out"]),
        ],
        "g",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [None])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [None, 8])],
        [numpy_helper.from_array(table, "table"), numpy_helper.from_array(weight, "weight")],
    )
    fp32, int8 = tmp_path / "m.onnx", tmp_path / "q.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10),
        str(fp32),
    )

    assert quantize_weight_only_int8(fp32, int8) == {"matmul": 1, "gather": 1}
    quantized = onnx.load(str(int8)).graph
    assert "DequantizeLinear" in {n.op_type for n in quantized.node}
    assert all(t.data_type != TensorProto.FLOAT or len(t.dims) < 2 for t in quantized.initializer)
    assert int8.stat().st_size < fp32.stat().st_size
    ids = np.arange(50, dtype=np.int64)
    ref, got = run(fp32, ids), run(int8, ids)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 0.05 * np.abs(ref).max()
