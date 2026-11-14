"""One latency measurement in a fresh process (called by scripts/bench_pi.py).

    python -m tinyq.bench_worker --runtime ort_int8 --threads 1 --warmup 20 --runs 1000 --out x.json

Runtimes: torch_fp32, ort_fp32, ort_int8, tinyq_ctypes, and "empty" variants
that time the Python call path on a trivial graph, to size the harness
overhead. Batch 1, real test tiles cycled through, each call timed alone with
perf_counter_ns. Temperature and clock are sampled every SAMPLE_EVERY runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from tinyq import hw
from tinyq.model_files import MODELS_DIR, verify_model

SAMPLE_EVERY = 25
DISTINCT_TILES = 64


def make_runner(runtime: str, threads: int, lib: Path | None):
    """Return (call(tile_nhwc_uint8) -> None, version string)."""
    if runtime == "torch_fp32" or runtime == "torch_empty":
        import torch

        from tinyq import torch_model

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        model = torch_model.load(MODELS_DIR / "cnn_scratch_pct100_seed0.pt") if runtime == "torch_fp32" \
            else torch.nn.Identity()

        def call(tile):
            with torch.inference_mode():
                model(torch.from_numpy(tile.transpose(2, 0, 1)[None]))
        return call, f"torch {torch.__version__}"

    if runtime in ("ort_fp32", "ort_int8", "ort_empty"):
        import onnxruntime as ort

        from tinyq import ort_runner

        if runtime == "ort_empty":
            path = _identity_model()
        else:
            path = verify_model("cnn_scratch_fp32.onnx" if runtime == "ort_fp32" else "cnn_scratch_int8.onnx")
        sess = ort_runner.session(path, "all", threads)
        name = sess.get_inputs()[0].name

        def call(tile):
            sess.run(None, {name: np.ascontiguousarray(tile.transpose(2, 0, 1)[None])})
        return call, f"onnxruntime {ort.__version__}"

    if runtime == "tinyq_ctypes":
        if threads != 1:
            raise ValueError("the engine is single-threaded until milestone 6")
        from tinyq.ctypes_engine import Engine

        engine = Engine(lib, MODELS_DIR / "cnn_scratch.tq")
        return engine.run, f"tinyq via ctypes ({lib.name})"

    if runtime == "ctypes_empty":
        import ctypes

        lib_handle = ctypes.CDLL(str(lib))
        sizes = (ctypes.c_size_t * 3)()

        def call(tile):
            lib_handle.tq_abi_sizes(sizes)  # a C call that does nothing measurable
        return call, f"ctypes call into {lib.name}"

    raise ValueError(f"unknown runtime {runtime!r}")


def _identity_model() -> Path:
    """A one-node uint8 Identity graph with the same input shape, for the overhead measurement."""
    import tempfile

    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("tiles", TensorProto.UINT8, [1, 3, 64, 64])
    y = helper.make_tensor_value_info("out", TensorProto.UINT8, [1, 3, 64, 64])
    graph = helper.make_graph([helper.make_node("Identity", ["tiles"], ["out"])], "identity", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path = Path(tempfile.gettempdir()) / f"tinyq_identity_{os.getpid()}.onnx"
    onnx.save(model, str(path))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--tiles", type=Path, required=True, help="raw uint8 tiles (N x 64 x 64 x 3)")
    parser.add_argument("--lib", type=Path, default=None, help="libtinyq for tinyq_ctypes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    raw = np.fromfile(args.tiles, dtype=np.uint8, count=DISTINCT_TILES * 64 * 64 * 3)
    tiles = [np.ascontiguousarray(t) for t in raw.reshape(-1, 64, 64, 3)]
    rss_start = hw.peak_rss_mb()
    t0 = time.perf_counter()
    call, version = make_runner(args.runtime, args.threads, args.lib)
    load_s = time.perf_counter() - t0

    for i in range(args.warmup):
        call(tiles[i % len(tiles)])
    temps, freqs, lat = [], [], []
    for i in range(args.runs):
        if i % SAMPLE_EVERY == 0:
            temps.append(hw.read_temperature_c())
            freqs.append(hw.read_cpu_freq_mhz())
        tile = tiles[i % len(tiles)]
        t = time.perf_counter_ns()
        call(tile)
        lat.append((time.perf_counter_ns() - t) / 1e6)
    temps.append(hw.read_temperature_c())
    freqs.append(hw.read_cpu_freq_mhz())

    result = {
        "runtime": args.runtime, "version": version, "threads": args.threads,
        "warmup_runs": args.warmup, "runs": args.runs, "distinct_tiles": len(tiles),
        "load_s": load_s, "rss_before_load_mb": rss_start, "rss_peak_mb": hw.peak_rss_mb(),
        "temperature_c": temps, "cpu_freq_mhz": freqs, "latencies_ms": [round(v, 5) for v in lat],
    }
    args.out.write_text(json.dumps(result) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
