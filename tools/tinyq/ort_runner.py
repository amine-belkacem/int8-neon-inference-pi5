"""Thin wrapper around ONNX Runtime so every script runs it the same way."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

LEVELS = {
    "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def session(path: Path, optimization: str = "all", threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = LEVELS[optimization]
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def logits(sess: ort.InferenceSession, tiles_nhwc: np.ndarray, batch: int = 256) -> np.ndarray:
    """float logits for uint8 NHWC tiles (the ONNX models take NCHW)."""
    out = []
    for i in range(0, len(tiles_nhwc), batch):
        x = np.ascontiguousarray(tiles_nhwc[i:i + batch].transpose(0, 3, 1, 2))
        out.append(sess.run(None, {sess.get_inputs()[0].name: x})[0])
    return np.concatenate(out)


def to_int8_logits(float_logits: np.ndarray, scale: float, zp_int8: int) -> np.ndarray:
    """Recover the int8 codes behind the dequantized logits of the int8 model.

    The graph ends with Q -> DQ, so each float logit is exactly scale * (q - zp);
    dividing back and rounding gives q without ambiguity (the error is far
    below half a step).
    """
    q = np.rint(float_logits.astype(np.float64) / scale).astype(np.int64) + zp_int8
    return q.astype(np.int8)
