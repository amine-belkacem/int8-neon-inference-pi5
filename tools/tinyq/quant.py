"""Integer requantization, the one piece of arithmetic every layer shares.

A real multiplier M (for example s_x * s_w / s_y) is stored as a pair
(m0, shift) with m0 an int32 in [2^30, 2^31) and

    M ~= m0 / 2^shift

Requantizing an int32 accumulator x then costs one 64-bit multiply and one
rounding right shift:

    rq(x) = (x * m0 + 2^(shift-1)) >> shift      (arithmetic shift = floor)

which is x * M rounded once, ties going towards +infinity. This exact rule is
what the C engine (scalar and NEON) must reproduce bit for bit.

Why a single rounding: gemmlowp/TFLite classically do it in two steps
(SQRDMULH, then a rounding shift), which rounds twice. With M = 0.25 and
x = 5 the two-step version gives 2 while 5 * 0.25 = 1.25 rounds to 1, so the
error can reach 0.75 LSB. NEON can do the single-rounding version with
SMULL + SRSHL on 64-bit lanes; it costs a few more instructions per output,
which is noise next to the 288 to 2304 MACs that produce each output.

Ties: ONNX Runtime rounds half to even, this rounds half up. They can only
disagree when x * M lands exactly on .5, which needs the 31-bit m0 to hit a
tie; the comparison scripts count how often it happens.
"""

from __future__ import annotations

import math

import numpy as np

INT8_MIN = -128
INT8_MAX = 127
M0_MIN = 1 << 30
M0_MAX = (1 << 31) - 1
SHIFT_MIN = 1
SHIFT_MAX = 62


def quantize_multiplier(m: float) -> tuple[int, int]:
    """Return (m0, shift) with m0 in [2^30, 2^31) and m0 / 2^shift closest to m."""
    if not (m > 0.0 and math.isfinite(m)):
        raise ValueError(f"multiplier must be positive and finite, got {m!r}")
    frac, exp = math.frexp(m)  # m = frac * 2^exp, frac in [0.5, 1)
    m0 = round(frac * (1 << 31))
    if m0 == 1 << 31:  # frac rounded up to 1.0: renormalise
        m0 = 1 << 30
        exp += 1
    shift = 31 - exp
    if not SHIFT_MIN <= shift <= SHIFT_MAX:
        raise ValueError(f"multiplier {m!r} needs shift {shift}, outside [{SHIFT_MIN}, {SHIFT_MAX}]")
    return m0, shift


def requantize(x: np.ndarray, m0, shift) -> np.ndarray:
    """rq(x) = (x*m0 + 2^(shift-1)) >> shift, element-wise, as int64.

    m0 and shift may be scalars or arrays broadcastable against x (one value
    per output channel on the last axis). |x| must stay below 2^31 so that the
    product fits in int64; this is checked, not assumed.
    """
    x = np.asarray(x, dtype=np.int64)
    m0 = np.asarray(m0, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    if x.size and np.abs(x).max() >= 1 << 31:
        raise OverflowError("requantize input does not fit in int32")
    return (x * m0 + (np.int64(1) << (shift - 1))) >> shift


def saturate_int8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, INT8_MIN, INT8_MAX).astype(np.int8)
