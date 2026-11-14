"""The golden model against ONNX Runtime, on 32 real test tiles committed in tests/data.

Thresholds come from the full 4,050-tile run of milestone 1
(results/pc/m1_reference.json), not from these 32 tiles.
"""

import platform

import numpy as np
import pytest

from tinyq import extract, golden
from tinyq.model_files import MODELS_DIR, verify_model

ort_runner = pytest.importorskip("tinyq.ort_runner")


@pytest.fixture(scope="module")
def setup():
    path = verify_model("cnn_scratch_int8.onnx")
    ops = extract.extract(path)
    with np.load(MODELS_DIR.parent / "tests" / "data" / "test_tiles_32.npz") as z:
        tiles = z["tiles"]
    head = ops[-1]

    def ort_int8(level):
        raw = ort_runner.logits(ort_runner.session(path, level), tiles)
        return ort_runner.to_int8_logits(raw, head.info["scale_out"], head.zp_out).astype(np.int64)

    return ops, tiles, ort_int8


def test_golden_matches_unoptimised_ort_within_one_lsb(setup):
    # With graph optimisations off, ORT evaluates the QDQ graph in float32. The
    # golden model only differs by rounding ties and float error: at most 1 LSB.
    ops, tiles, ort_int8 = setup
    gold = golden.run(ops, tiles).astype(np.int64)
    ref = ort_int8("none")
    worst = int(np.abs(gold - ref).max())
    assert worst <= 1, f"ECHEC ecart max golden vs ORT sans optimisation: obtenu={worst} LSB attendu<=1"
    agree = int(np.sum(gold.argmax(1) == ref.argmax(1)))
    assert agree == len(tiles), f"ECHEC top-1 identiques: obtenu={agree} attendu={len(tiles)}"


@pytest.mark.skipif(platform.machine().lower() not in ("amd64", "x86_64"), reason="x86-only behaviour")
def test_optimised_ort_on_x86_is_explained(setup):
    # Optimised ORT on x86 runs QLinearConv. Without AVX-VNNI it saturates pairs of
    # u8 x s8 products to int16 and matches the pair-saturated golden model exactly;
    # with VNNI there is no saturation and it stays within 1 LSB of the plain golden.
    ops, tiles, ort_int8 = setup
    ref = ort_int8("all")
    gold = golden.run(ops, tiles).astype(np.int64)
    gold_sat = np.concatenate([golden.run_batched(ops, tiles, pair_saturation=True)[0]]).astype(np.int64)
    sat_identical = np.array_equal(gold_sat, ref)
    plain_close = int(np.abs(gold - ref).max()) <= 1
    assert sat_identical or plain_close, (
        f"ECHEC ORT optimise inexplique: ecart max vs golden={int(np.abs(gold - ref).max())} LSB, "
        f"vs golden sature={int(np.abs(gold_sat - ref).max())} LSB; attendu 0 (sature) ou <=1 (exact)")
