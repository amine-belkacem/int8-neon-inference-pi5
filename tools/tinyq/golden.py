"""Integer reference model: the definition the C engine must match bit for bit.

Everything here is integer arithmetic, with one implementation trick: the
convolution sums are computed as a float64 matrix product, because NumPy has
no fast integer matmul. That is still exact. Each product of two int8 values
is at most 128 * 128 = 2^14 in magnitude, and the longest sum (last conv,
K = 9 * 256 = 2304 terms) stays below 2304 * 2^14 < 2^26, far under the 2^53
up to which float64 represents every integer. _exact_matmul checks it anyway.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tinyq import quant
from tinyq.ops import Op, OpType

_FLOAT64_EXACT_LIMIT = 2**53


def _exact_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b for small integer matrices, through float64 BLAS, returned as int64."""
    k = a.shape[-1]
    bound = k * int(np.abs(a).max(initial=0)) * int(np.abs(b).max(initial=0))
    if bound >= _FLOAT64_EXACT_LIMIT:
        raise OverflowError(f"sum of {k} products may exceed 2^53, float64 would round")
    return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)


def im2col_3x3(x: np.ndarray, pad_value: int) -> np.ndarray:
    """(N, H, W, C) int8 -> (N*H*W, 9*C) with taps ordered (kh, kw, c), padding = pad_value.

    The order matches weights stored as (Cout, kh, kw, Cin), so row i of the
    result times the flattened weights of one output channel is that channel's
    accumulator at position i.
    """
    n, h, w, c = x.shape
    padded = np.full((n, h + 2, w + 2, c), pad_value, dtype=x.dtype)
    padded[:, 1:-1, 1:-1, :] = x
    taps = [padded[:, dy:dy + h, dx:dx + w, :] for dy in range(3) for dx in range(3)]
    return np.stack(taps, axis=3).reshape(n * h * w, 9 * c)


def conv3x3_acc(op: Op, x: np.ndarray) -> np.ndarray:
    """int32 accumulators (N, H, W, Cout) before requantization, bias included."""
    n, h, w, _ = x.shape
    cout = op.weights.shape[0]
    cols = im2col_3x3(x, op.zp_in)
    acc = _exact_matmul(cols, op.weights.reshape(cout, -1).T) + op.bias.astype(np.int64)
    return acc.reshape(n, h, w, cout)


INT16_MIN, INT16_MAX = -(1 << 15), (1 << 15) - 1


def conv3x3_acc_pair_saturated(op: Op, x: np.ndarray) -> np.ndarray:
    """Accumulators as ONNX Runtime computes them on x86 AVX2 without VNNI. Diagnostic only.

    There, the u8 x s8 product uses VPMADDUBSW: activations as uint8 (my int8
    value + 128), weights as int8, two neighbouring products along K added and
    *saturated to int16*, then widened to int32. 255 * 127 * 2 = 64,770 does
    not fit in int16, so large activations get clipped. The zero-point
    correction (128 * sum(w), folded here like the bias) is exact.

    This is not what the engine computes and not what the Pi's ARM build of
    ONNX Runtime computes; it exists to explain the x86 numbers.

    Speed trick: a pair can only saturate if 255 * (|w0| + |w1|) > 32,767, i.e.
    |w0| + |w1| > 128 (1 % to 36 % of the weight pairs depending on the layer).
    So I take the exact accumulator and add clip(pair) - pair for those pairs only.
    """
    n, h, w, _ = x.shape
    cout = op.weights.shape[0]
    acc = conv3x3_acc(op, x).reshape(-1, cout)

    a = im2col_3x3(x, op.zp_in).astype(np.int64) + 128
    wt = op.weights.reshape(cout, -1).astype(np.int64)
    if a.shape[1] % 2:  # odd K: the missing partner is a zero
        a = np.pad(a, ((0, 0), (0, 1)))
        wt = np.pad(wt, ((0, 0), (0, 1)))
    w0, w1 = wt[:, 0::2], wt[:, 1::2]
    ch, pr = np.nonzero(np.abs(w0) + np.abs(w1) > 128)
    a0, a1 = a[:, 0::2], a[:, 1::2]
    chunk = 512  # risky (channel, pair) entries per step, bounds the temporary
    for s in range(0, len(ch), chunk):
        c, p = ch[s:s + chunk], pr[s:s + chunk]
        pair = a0[:, p] * w0[c, p] + a1[:, p] * w1[c, p]  # (positions, entries)
        correction = np.clip(pair, INT16_MIN, INT16_MAX) - pair
        np.add.at(acc.T, c, correction.T)
    return acc.reshape(n, h, w, cout)


def run_op(op: Op, x: np.ndarray, pair_saturation: bool = False) -> np.ndarray:
    """Apply one op to a batch. Input and output are int8 NHWC, except INPUT_LUT (uint8 in).

    pair_saturation=True swaps in the x86 AVX2 accumulation of ONNX Runtime
    for the convolutions (see conv3x3_acc_pair_saturated); keep it False for
    the reference.
    """
    if op.type == OpType.INPUT_LUT:
        if x.dtype != np.uint8:
            raise TypeError("INPUT_LUT expects uint8 tiles")
        return op.lut[np.arange(x.shape[-1]), x]  # lut[c, x[..., c]] for every channel

    if x.dtype != np.int8:
        raise TypeError(f"{op.name} expects int8 input, got {x.dtype}")

    if op.type == OpType.CONV3X3:
        acc = conv3x3_acc_pair_saturated(op, x) if pair_saturation else conv3x3_acc(op, x)
        y = quant.requantize(acc, op.m0_per_channel, op.shift_per_channel) + op.zp_out
        return quant.saturate_int8(y)

    if op.type == OpType.RELU_REQUANT:
        d = np.maximum(x.astype(np.int64) - op.zp_in, 0)
        return quant.saturate_int8(quant.requantize(d, op.m0, op.shift) + op.zp_out)

    if op.type == OpType.MAXPOOL2X2:
        n, h, w, c = x.shape
        return x.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))

    if op.type == OpType.RELU_GAP_REQUANT:
        d = np.maximum(x.astype(np.int64) - op.zp_in, 0).sum(axis=(1, 2), keepdims=True)
        return quant.saturate_int8(quant.requantize(d, op.m0, op.shift) + op.zp_out)

    if op.type == OpType.LINEAR:
        acc = linear_acc(op, x)
        y = quant.requantize(acc, op.m0_per_channel, op.shift_per_channel) + op.zp_out
        return quant.saturate_int8(y).reshape(x.shape[0], 1, 1, -1)

    raise ValueError(f"unknown op type {op.type!r}")


def linear_acc(op: Op, x: np.ndarray) -> np.ndarray:
    """int32 accumulators (N, Cout) of the head, bias included."""
    flat = x.reshape(x.shape[0], -1)
    return _exact_matmul(flat, op.weights.T) + op.bias.astype(np.int64)


def run(ops: Sequence[Op], tiles: np.ndarray, keep_all: bool = False):
    """Run the whole network on uint8 tiles (N, 64, 64, 3).

    Returns the int8 logits (N, n_classes) or, with keep_all, the list of every
    op output (the input to the C engine's per-layer test vectors).
    """
    outputs = []
    x = tiles
    for op in ops:
        x = run_op(op, x)
        if keep_all:
            outputs.append(x)
    return outputs if keep_all else x.reshape(x.shape[0], -1)


def run_batched(ops: Sequence[Op], tiles: np.ndarray, batch: int = 16,
                pair_saturation: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """int8 logits and int32 head accumulators for many tiles, batch by batch to bound memory."""
    logits, accs = [], []
    for i in range(0, len(tiles), batch):
        x = tiles[i:i + batch]
        for op in ops[:-1]:
            x = run_op(op, x, pair_saturation)
        head = ops[-1]
        accs.append(linear_acc(head, x))
        logits.append(run_op(head, x).reshape(len(x), -1))
    return np.concatenate(logits), np.concatenate(accs)
