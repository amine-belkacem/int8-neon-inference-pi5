"""Requantization: every expected value is worked out by hand in the comment above it."""

import numpy as np
import pytest

from tinyq import quant


@pytest.mark.parametrize("m, expected", [
    # frexp(0.5) = (0.5, 0): m0 = 0.5 * 2^31 = 2^30, shift = 31 - 0 = 31 -> 2^30 / 2^31 = 0.5
    (0.5, (1 << 30, 31)),
    # frexp(0.75) = (0.75, 0): m0 = 0.75 * 2^31 = 1,610,612,736, shift 31
    (0.75, (1_610_612_736, 31)),
    # frexp(1.0) = (0.5, 1): m0 = 2^30, shift = 30 -> 2^30 / 2^30 = 1
    (1.0, (1 << 30, 30)),
    # frexp(0.25) = (0.5, -1): m0 = 2^30, shift = 32
    (0.25, (1 << 30, 32)),
    # 1 - 2^-40: frac * 2^31 = 2^31 - 2^-9 rounds to 2^31, which does not fit:
    # renormalise to m0 = 2^30 and exponent 1, i.e. shift 30 (the value 1.0)
    (1.0 - 2.0**-40, (1 << 30, 30)),
])
def test_quantize_multiplier(m, expected):
    got = quant.quantize_multiplier(m)
    assert got == expected, f"ECHEC quantize_multiplier({m!r}): obtenu={got} attendu={expected}"


@pytest.mark.parametrize("m", [0.0, -0.5, float("inf"), float("nan"), 2.0**-40])
def test_quantize_multiplier_rejects(m):
    # 2^-40 would need shift 31 + 40 = 71 > 62: the 64-bit product could not hold it.
    with pytest.raises(ValueError):
        quant.quantize_multiplier(m)


@pytest.mark.parametrize("x, m, expected", [
    # M = 0.5 (m0 = 2^30, shift 31). 3 * 0.5 = 1.5, tie, rounds up:
    # (3 * 2^30 + 2^30) >> 31 = 4 * 2^30 / 2^31 = 2
    (3, 0.5, 2),
    # -3 * 0.5 = -1.5, tie, rounds towards +inf (ONNX Runtime would give -2):
    # (-3 * 2^30 + 2^30) >> 31 = -2^31 >> 31 = -1
    (-3, 0.5, -1),
    # M = 0.25 (m0 = 2^30, shift 32). 5 * 0.25 = 1.25 -> 1:
    # (5 * 2^30 + 2^31) >> 32 = 7 * 2^30 / 2^32 = 1.75 -> floor 1.
    # The two-step SQRDMULH + rounding shift gives 2 here (2.5 -> 3, then 1.5 -> 2).
    (5, 0.25, 1),
    # -5 * 0.25 = -1.25 -> -1: (-5 * 2^30 + 2^31) >> 32 = -0.75 -> floor -1
    (-5, 0.25, -1),
    # M = 0.75, x = 100: 75 exactly. (100 * 1,610,612,736 + 2^30) >> 31
    # = (161,061,273,600 + 1,073,741,824) / 2,147,483,648 = 75.5 -> floor 75
    (100, 0.75, 75),
    (0, 0.75, 0),
])
def test_requantize_scalar(x, m, expected):
    m0, shift = quant.quantize_multiplier(m)
    got = int(quant.requantize(np.array([x]), m0, shift)[0])
    assert got == expected, f"ECHEC rq({x}, M={m}): obtenu={got} attendu={expected}"


def test_requantize_per_channel_broadcast():
    # Same x on two channels, M = 0.5 and M = 0.25: 10 -> 5 and 10 -> 2.5 -> 3 (tie up)
    m0 = np.array([1 << 30, 1 << 30])
    shift = np.array([31, 32])
    got = quant.requantize(np.array([[10, 10]]), m0, shift)
    assert got.tolist() == [[5, 3]], f"ECHEC rq par canal: obtenu={got.tolist()} attendu=[[5, 3]]"


def test_requantize_rejects_values_outside_int32():
    with pytest.raises(OverflowError):
        quant.requantize(np.array([1 << 31]), 1 << 30, 31)


def test_saturate_int8():
    got = quant.saturate_int8(np.array([-500, -129, -128, 0, 127, 128, 900])).tolist()
    expected = [-128, -128, -128, 0, 127, 127, 127]
    assert got == expected, f"ECHEC saturation int8: obtenu={got} attendu={expected}"
