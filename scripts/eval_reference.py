"""Accuracy and agreement of the integer reference against ONNX Runtime (milestone 1).

Runs on the 4,050 test tiles of data/test_tiles.npz and writes one JSON file:

* accuracy of ORT FP32, ORT int8 (graph optimisations off and on), the golden
  model (argmax of the int8 logits and of the int32 head accumulators);
* how often two int8 logits tie for the maximum (argmax then takes the first);
* logit differences in LSB between the golden model and each ORT variant;
* the same for the golden model with x86 pair saturation (diagnostic).

No timing here: these runs are about numbers being right, not fast.

Usage:
    python scripts/eval_reference.py --out results/pc/m1_reference.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import onnxruntime

from tinyq import data, extract, golden, ort_runner
from tinyq.model_files import sha256_of, verify_model


def accuracy(pred: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(pred == labels))


def lsb_histogram(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a.astype(np.int64) - b.astype(np.int64)).ravel()
    values, counts = np.unique(d, return_counts=True)
    return {"max_lsb": int(d.max()), "identical_fraction": float(np.mean(d == 0)),
            "histogram": {str(int(v)): int(c) for v, c in zip(values, counts)}, "n_values": int(d.size)}


def n_ties(logits: np.ndarray) -> int:
    top = logits.max(axis=1, keepdims=True)
    return int(np.sum((logits == top).sum(axis=1) > 1))


def cpu_name() -> str:
    if platform.system() == "Windows":
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, check=False)
        return out.stdout.strip() or platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=Path, default=data.DEFAULT_TILES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tiles, labels, tiles_sha = data.load_tiles(args.tiles)
    int8_path = verify_model("cnn_scratch_int8.onnx")
    fp32_path = verify_model("cnn_scratch_fp32.onnx")
    ops = extract.extract(int8_path)
    head = ops[-1]
    scale, zp = head.info["scale_out"], head.zp_out

    print("ORT FP32 ...", flush=True)
    fp32 = ort_runner.logits(ort_runner.session(fp32_path), tiles)
    print("ORT int8, optimisations off / on ...", flush=True)
    ort_none = ort_runner.to_int8_logits(ort_runner.logits(ort_runner.session(int8_path, "none"), tiles), scale, zp)
    ort_all = ort_runner.to_int8_logits(ort_runner.logits(ort_runner.session(int8_path, "all"), tiles), scale, zp)
    print("golden ...", flush=True)
    gold, gold_acc32 = golden.run_batched(ops, tiles)
    print("golden with x86 pair saturation ...", flush=True)
    gold_sat, _ = golden.run_batched(ops, tiles, pair_saturation=True)

    result = {
        "milestone": 1,
        "n_tiles": int(len(tiles)),
        "tiles_sha256": tiles_sha,
        "models": {"int8": sha256_of(int8_path), "fp32": sha256_of(fp32_path)},
        "environment": {
            "cpu": cpu_name(), "machine": platform.machine(), "os": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
        "accuracy": {
            "ort_fp32": accuracy(fp32.argmax(1), labels),
            "ort_int8_no_optimisation": accuracy(ort_none.argmax(1), labels),
            "ort_int8_default": accuracy(ort_all.argmax(1), labels),
            "golden_int8_logits": accuracy(gold.argmax(1), labels),
            "golden_int32_head": accuracy(gold_acc32.argmax(1), labels),
            "golden_x86_pair_saturation": accuracy(gold_sat.argmax(1), labels),
        },
        "argmax_ties": {"golden_int8_logits": n_ties(gold), "ort_int8_default": n_ties(ort_all)},
        "top1_agreement": {
            "golden_vs_ort_no_optimisation": float(np.mean(gold.argmax(1) == ort_none.argmax(1))),
            "golden_vs_ort_default": float(np.mean(gold.argmax(1) == ort_all.argmax(1))),
            "golden_vs_fp32": float(np.mean(gold.argmax(1) == fp32.argmax(1))),
        },
        "logit_lsb_difference": {
            "golden_vs_ort_no_optimisation": lsb_histogram(gold, ort_none),
            "golden_vs_ort_default": lsb_histogram(gold, ort_all),
            "golden_x86_pair_saturation_vs_ort_default": lsb_histogram(gold_sat, ort_all),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("accuracy", "argmax_ties", "top1_agreement")}, indent=2))
    for k, v in result["logit_lsb_difference"].items():
        print(f"{k}: max {v['max_lsb']} LSB, identical {v['identical_fraction']:.4%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
