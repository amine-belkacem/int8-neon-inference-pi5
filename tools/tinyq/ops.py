"""The integer operations the engine knows, as plain data.

Activations are int8 in NHWC order. ONNX Runtime stores them as uint8 with a
zero-point; subtracting 128 from both the values and the zero-point gives the
same real numbers (s * (q - zp) is unchanged), and lets the NEON code use
signed SDOT. Every zero-point below is already in that int8 domain.

Each op mirrors one quantization point of the QDQ graph, so the reference
output of each op can be compared with ONNX Runtime's tensor at the same place.
The C engine is free to fuse consecutive ops in registers, but not to change
their arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np


class OpType(IntEnum):
    INPUT_LUT = 1  # uint8 tile -> int8, per channel lookup table
    CONV3X3 = 2  # stride 1, padding 1, per output channel requantization
    RELU_REQUANT = 3  # y = rq(max(x - zp_in, 0)) + zp_out
    MAXPOOL2X2 = 4  # stride 2, no arithmetic
    RELU_GAP_REQUANT = 5  # y = rq(sum_hw max(x - zp_in, 0)) + zp_out
    LINEAR = 6  # fully connected, per output channel requantization


@dataclass
class Op:
    type: OpType
    name: str
    in_shape: tuple[int, int, int]  # (H, W, C) of the input; (1, 1, C) for LINEAR
    out_shape: tuple[int, int, int]
    zp_in: int = 0
    zp_out: int = 0
    # Scalar requantization (RELU_REQUANT, RELU_GAP_REQUANT)
    m0: int = 0
    shift: int = 0
    # Per channel data (CONV3X3, LINEAR, INPUT_LUT)
    weights: np.ndarray | None = None  # int8, conv: (Cout, 3, 3, Cin); linear: (Cout, Cin)
    bias: np.ndarray | None = None  # int32 (Cout,), already includes -zp_in * sum(w)
    m0_per_channel: np.ndarray | None = None  # int32 (Cout,)
    shift_per_channel: np.ndarray | None = None  # int32 (Cout,)
    lut: np.ndarray | None = None  # int8 (C, 256)
    # Real-valued scales kept for reports only; the engine never reads them.
    info: dict = field(default_factory=dict)
