"""Benchmark helpers: statistics, throttling decoding and run validation, by hand."""

import numpy as np
import pytest

from tinyq import ctypes_engine, golden, hw
from tinyq.model_files import MODELS_DIR, REPO_ROOT


def test_latency_stats_by_hand():
    # 1, 2, 3, 4, 5 ms: mean 3, sample std sqrt(10 / 4) = 1.5811,
    # p50 = 3, p95: rank 0.95 * (5 - 1) = 3.8, between index 3 (4 ms) and 4 (5 ms),
    # linear interpolation 4 + 0.8 * (5 - 4) = 4.8
    s = hw.latency_stats([1, 2, 3, 4, 5])
    got = (s["mean_ms"], round(s["std_ms"], 4), s["p50_ms"], round(s["p95_ms"], 6))
    assert got == (3.0, 1.5811, 3.0, 4.8), f"ECHEC stats: obtenu={got} attendu=(3.0, 1.5811, 3.0, 4.8)"


def test_parse_throttled():
    # 0x50005: bits 0, 2, 16, 18 -> under-voltage now, throttled now, and both "occurred" bits
    v = hw.parse_throttled("throttled=0x50005\n")
    flags = hw.decode_throttled(v)
    on = sorted(k for k, b in flags.items() if b)
    expected = ["throttled_now", "throttled_occurred", "under_voltage_now", "under_voltage_occurred"]
    assert on == expected, f"ECHEC decodage 0x50005: obtenu={on} attendu={expected}"


@pytest.mark.parametrize("freqs, temps, before, after, valid", [
    ([2400.0, 2400.0], [50.0, 55.0], 0, 0, True),          # steady clock, cool, no event
    ([2400.0, 1500.0], [50.0, 55.0], 0, 0, False),         # clock dropped
    ([2400.0, 2400.0], [50.0, 81.0], 0, 0, False),         # above 80 C
    ([2400.0, 2400.0], [50.0, 55.0], 0, 0x40000, False),   # throttling occurred during the run
    ([2400.0, 2400.0], [50.0, 55.0], 0x40000, 0x40000, True),  # old event, nothing new
    ([None, None], [None, None], None, None, False),       # PC dry run: nothing measured
])
def test_run_is_valid(freqs, temps, before, after, valid):
    got, reasons = hw.run_is_valid(freqs, temps, before, after)
    assert got == valid, f"ECHEC validite: obtenu={got} attendu={valid} ({reasons})"


def _built_library():
    for build in ("build", "build-o3", "build-novec"):
        lib = REPO_ROOT / build / ctypes_engine.library_name()
        if lib.is_file():
            return lib
    return None


@pytest.mark.skipif(_built_library() is None, reason="libtinyq not built")
def test_ctypes_engine_matches_golden():
    from tinyq import blob

    ops = blob.parse((MODELS_DIR / "cnn_scratch.tq").read_bytes())
    tiles = np.load(REPO_ROOT / "tests" / "data" / "test_tiles_32.npz")["tiles"][:4]
    engine = ctypes_engine.Engine(_built_library(), MODELS_DIR / "cnn_scratch.tq")
    got = np.stack([engine.run(np.ascontiguousarray(t)).copy() for t in tiles])
    want = golden.run(ops, tiles)
    engine.close()
    assert np.array_equal(got, want), f"ECHEC ctypes vs golden: obtenu={got[0].tolist()} attendu={want[0].tolist()}"
