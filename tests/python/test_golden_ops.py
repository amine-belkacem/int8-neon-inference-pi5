"""Each integer op on inputs small enough to check by hand."""

import numpy as np

from tinyq import golden, quant
from tinyq.ops import Op, OpType

HALF = quant.quantize_multiplier(0.5)  # (2^30, 31)
ONE = quant.quantize_multiplier(1.0)  # (2^30, 30)
QUARTER = quant.quantize_multiplier(0.25)  # (2^30, 32)


def conv_op(weights, bias, zp_in, zp_out, mult, shape):
    w = np.asarray(weights, dtype=np.int8)
    raw_bias = np.asarray(bias, dtype=np.int64)
    folded = raw_bias - zp_in * w.reshape(w.shape[0], -1).astype(np.int64).sum(axis=1)
    cout = w.shape[0]
    return Op(OpType.CONV3X3, "t", shape, (shape[0], shape[1], cout), zp_in=zp_in, zp_out=zp_out,
              weights=w, bias=folded.astype(np.int32),
              m0_per_channel=np.full(cout, mult[0], np.int32), shift_per_channel=np.full(cout, mult[1], np.int32))


def check(name, got, expected):
    got = np.asarray(got).tolist()
    assert got == expected, f"ECHEC {name}: obtenu={got} attendu={expected}"


def test_conv_padding_uses_input_zero_point():
    # 1x1 input, one channel, x = 10, zp_in = -3. Weights: 2 at the centre, 1 elsewhere.
    # The 8 neighbours are padding. Padding is the real value 0, i.e. the code zp_in = -3,
    # so they contribute nothing and acc = (10 - (-3)) * 2 = 26.
    # Folded bias: 0 - (-3) * (8 * 1 + 2) = 30; sum x*w = 10*2 + 8*(-3)*1 = -4; acc = 26.
    # M = 0.5 -> 13, plus zp_out = 5 -> 18.
    # A padding of code 0 would give 20 + 30 = 50 -> 25 + 5 = 30: this test catches it.
    w = np.ones((1, 3, 3, 1)); w[0, 1, 1, 0] = 2
    op = conv_op(w, [0], zp_in=-3, zp_out=5, mult=HALF, shape=(1, 1, 1))
    check("conv padding zp", golden.run_op(op, np.array([[[[10]]]], np.int8)).ravel(), [18])


def test_conv_window_positions():
    # 2x2 input [[1, 2], [3, 4]], zp 0, all weights 1, M = 1. Every 3x3 window
    # centred on a pixel of a 2x2 image covers all four pixels: each output is 10.
    op = conv_op(np.ones((1, 3, 3, 1)), [0], zp_in=0, zp_out=0, mult=ONE, shape=(2, 2, 1))
    x = np.array([1, 2, 3, 4], np.int8).reshape(1, 2, 2, 1)
    check("conv fenetres", golden.run_op(op, x).ravel(), [10, 10, 10, 10])


def test_conv_tap_order_matches_weight_layout():
    # One-hot weight at (kh=0, kw=2): output(y, x) = input(y - 1, x + 1), padding 0 outside.
    # Input 2x2 [[1, 2], [3, 4]]: out(0,0) = in(-1,1) = pad 0, out(0,1) = in(-1,2) = 0,
    # out(1,0) = in(0,1) = 2, out(1,1) = in(0,2) = pad 0.
    w = np.zeros((1, 3, 3, 1)); w[0, 0, 2, 0] = 1
    op = conv_op(w, [0], zp_in=0, zp_out=0, mult=ONE, shape=(2, 2, 1))
    x = np.array([1, 2, 3, 4], np.int8).reshape(1, 2, 2, 1)
    check("conv ordre des taps", golden.run_op(op, x).ravel(), [0, 0, 2, 0])


def test_conv_saturates_output():
    # Weights all 127 on one channel, input 127 everywhere (1x1): acc = 127 * 127 = 16,129
    # (only the centre tap is not padding with zp 0). M = 1 -> 16,129, saturated to 127.
    op = conv_op(np.full((1, 3, 3, 1), 127), [0], zp_in=0, zp_out=0, mult=ONE, shape=(1, 1, 1))
    check("conv saturation", golden.run_op(op, np.array([[[[127]]]], np.int8)).ravel(), [127])


def test_relu_requant():
    # zp_in = 9: x - 9 = [-14, 0, 11] -> ReLU [0, 0, 11] -> M = 0.5 -> [0, 0, 5.5 -> 6]
    # -> + zp_out -128 -> [-128, -128, -122]
    op = Op(OpType.RELU_REQUANT, "t", (1, 1, 3), (1, 1, 3), zp_in=9, zp_out=-128, m0=HALF[0], shift=HALF[1])
    check("relu requant", golden.run_op(op, np.array([-5, 9, 20], np.int8).reshape(1, 1, 1, 3)).ravel(),
          [-128, -128, -122])


def test_maxpool():
    # 4x4 single channel, values 0..15 row by row. Each 2x2 block's max is its
    # bottom-right value: 5, 7, 13, 15.
    op = Op(OpType.MAXPOOL2X2, "t", (4, 4, 1), (2, 2, 1))
    x = np.arange(16, dtype=np.int8).reshape(1, 4, 4, 1)
    check("maxpool", golden.run_op(op, x).ravel(), [5, 7, 13, 15])


def test_relu_gap_requant():
    # 2x2, one channel, [10, 20, 30, 40], zp_in = 20 -> [0, 0, 10, 20], sum 30.
    # M = 1 / (4 * 1) = 0.25 -> 7.5 -> 8 (tie up) -> + zp_out -128 -> -120
    op = Op(OpType.RELU_GAP_REQUANT, "t", (2, 2, 1), (1, 1, 1), zp_in=20, zp_out=-128,
            m0=QUARTER[0], shift=QUARTER[1])
    check("relu gap", golden.run_op(op, np.array([10, 20, 30, 40], np.int8).reshape(1, 2, 2, 1)).ravel(), [-120])


def test_linear():
    # x = [1, 2, 3], zp 0. Row 0 = [1, 0, -1], bias 0 -> 1 - 3 = -2.
    # Row 1 = [2, 2, 2], bias 1 -> 12 + 1 = 13. M = 1, zp_out 0.
    op = Op(OpType.LINEAR, "t", (1, 1, 3), (1, 1, 2), weights=np.array([[1, 0, -1], [2, 2, 2]], np.int8),
            bias=np.array([0, 1], np.int32), m0_per_channel=np.full(2, ONE[0], np.int32),
            shift_per_channel=np.full(2, ONE[1], np.int32))
    check("linear", golden.run_op(op, np.array([1, 2, 3], np.int8).reshape(1, 1, 1, 3)).ravel(), [-2, 13])


def test_x86_pair_saturation_emulation():
    # Two input channels, both 127 (uint8 255), zp_in = -128 so padding is uint8 0.
    # Centre weights 127 on both channels. Exact accumulator: (127 + 128) * 127 * 2 = 64,770.
    # VPMADDUBSW adds the two centre products in int16: 64,770 saturates to 32,767;
    # the padded taps are 0 * w = 0. So the x86 accumulator is 32,767.
    w = np.zeros((1, 3, 3, 2)); w[0, 1, 1, :] = 127
    op = conv_op(w, [0], zp_in=-128, zp_out=0, mult=ONE, shape=(1, 1, 2))
    x = np.full((1, 1, 1, 2), 127, np.int8)
    check("acc exact", golden.conv3x3_acc(op, x).ravel(), [64770])
    check("acc x86 sature", golden.conv3x3_acc_pair_saturated(op, x).ravel(), [32767])
