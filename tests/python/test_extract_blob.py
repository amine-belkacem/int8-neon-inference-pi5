"""Extraction from the real ONNX model, and the model.tq round trip."""

import numpy as np
import pytest

from tinyq import blob, extract, golden
from tinyq.model_files import MODELS_DIR, verify_model
from tinyq.ops import OpType

pytest.importorskip("onnx")


@pytest.fixture(scope="module")
def ops():
    return extract.extract(verify_model("cnn_scratch_int8.onnx"))


def test_op_sequence(ops):
    # input LUT, then per block: conv, relu, conv, pool, relu (GAP for the last block), then the head.
    per_block = ["CONV3X3", "RELU_REQUANT", "CONV3X3", "MAXPOOL2X2"]
    expected = ["INPUT_LUT"]
    for b in range(4):
        expected += per_block + ["RELU_GAP_REQUANT" if b == 3 else "RELU_REQUANT"]
    expected += ["LINEAR"]
    got = [op.type.name for op in ops]
    assert got == expected, f"ECHEC sequence d'ops: obtenu={got} attendu={expected}"


def test_parameter_count(ops):
    # Conv weights: 864 + 9,216 + 18,432 + 36,864 + 73,728 + 147,456 + 294,912 + 589,824 = 1,171,296,
    # plus 960 conv biases (BatchNorm folded in), plus 2,560 + 10 for the head: 1,174,826,
    # the onnx_params count recorded in the EuroSAT manifest.
    n = sum(op.weights.size + op.bias.size for op in ops if op.weights is not None)
    assert n == 1_174_826, f"ECHEC nombre de parametres: obtenu={n} attendu=1174826"


def test_input_lut_hand_values(ops):
    # Graph: x / 255 - mean[c], / std[c], quantized with scale 0.01744964 and zero-point 104 (uint8).
    # R, pixel 128: 0.5019608 - 0.485 = 0.0169608; / 0.229 = 0.0740647; / 0.01744964 = 4.2445
    #   -> 4, + 104 = 108 (uint8) -> -20 (int8)
    # R, pixel 0: -0.485 / 0.229 = -2.1179; / 0.01744964 = -121.37 -> -121 + 104 = -17
    #   -> saturates to 0 (uint8) -> -128. The calibration clipped the darkest red values.
    # B, pixel 255: (1 - 0.406) / 0.225 = 2.64; / 0.01744964 = 151.29 -> 151 + 104 = 255 -> 127
    lut = ops[0].lut
    got = [int(lut[0, 128]), int(lut[0, 0]), int(lut[2, 255])]
    assert got == [-20, -128, 127], f"ECHEC LUT d'entree: obtenu={got} attendu=[-20, -128, 127]"


def test_blob_round_trip(ops):
    parsed = blob.parse(blob.serialize(ops))
    assert [o.type for o in parsed] == [o.type for o in ops]
    for a, b in zip(ops, parsed):
        for field in ("in_shape", "out_shape", "zp_in", "zp_out", "m0", "shift"):
            assert getattr(a, field) == getattr(b, field), f"ECHEC {a.name}.{field}: obtenu={getattr(b, field)} attendu={getattr(a, field)}"
        for field in ("weights", "bias", "m0_per_channel", "shift_per_channel", "lut"):
            x, y = getattr(a, field), getattr(b, field)
            assert (x is None) == (y is None) and (x is None or np.array_equal(x, y)), f"ECHEC {a.name}.{field} differe"


def test_committed_blob_is_reproducible(ops):
    # models/cnn_scratch.tq must be exactly what extraction produces today.
    committed = (MODELS_DIR / "cnn_scratch.tq").read_bytes()
    assert committed == blob.serialize(ops), "ECHEC models/cnn_scratch.tq ne correspond plus a l'extraction"


def test_blob_alignment(ops):
    # Every array offset must be a multiple of 16 for aligned SIMD loads.
    data = blob.serialize(ops)
    _, _, n_ops, *_ = blob.HEADER.unpack_from(data)
    for i in range(n_ops):
        fields = blob.OP_ENTRY.unpack_from(data, blob.HEADER.size + i * blob.OP_ENTRY.size)
        for off in fields[11:16]:
            assert off == blob.NO_ARRAY or off % 16 == 0, f"ECHEC alignement op{i}: offset={off}"


def test_blob_rejects_corruption(ops):
    data = bytearray(blob.serialize(ops))
    data[1000] ^= 0x01
    with pytest.raises(blob.BlobError, match="CRC"):
        blob.parse(bytes(data))


def test_blob_rejects_truncation(ops):
    with pytest.raises(blob.BlobError):
        blob.parse(blob.serialize(ops)[:-100])


def test_parsed_blob_runs_like_extracted_ops(ops):
    tiles = np.load(MODELS_DIR.parent / "tests" / "data" / "test_tiles_32.npz")["tiles"][:4]
    a = golden.run(ops, tiles)
    b = golden.run(blob.parse(blob.serialize(ops)), tiles)
    assert np.array_equal(a, b), "ECHEC le blob relu ne donne pas les memes logits"


def test_every_conv_accumulator_fits_int32(ops):
    for op in ops:
        if op.type == OpType.CONV3X3:
            worst = op.weights[0].size * 128 * 128 + int(np.abs(op.bias).max())
            assert worst < 2**31, f"ECHEC {op.name}: pire accumulateur={worst} >= 2^31"
