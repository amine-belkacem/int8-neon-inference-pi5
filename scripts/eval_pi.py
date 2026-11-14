"""Accuracy of every runtime on the Pi, and requirement E4 (ORT int8 on ARM vs my reference).

Runs on the 4,050 test tiles. The reference logits are not recomputed here
(golden.py is slow on the Pi): they are read from results/pc/golden_reference.npz,
which is valid because the reference is pure integer arithmetic and gives the
same bytes on any machine. The C engine's own check on the Pi is done by
check_bitexact.py against the same file.

    python scripts/eval_pi.py --out results/pi/m3_accuracy.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime

from tinyq import data, extract, hw, ort_runner
from tinyq.model_files import MODELS_DIR, REPO_ROOT, sha256_of, verify_model

REFERENCE = REPO_ROOT / "results" / "pc" / "golden_reference.npz"


def lsb_histogram(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a.astype(np.int64) - b.astype(np.int64)).ravel()
    values, counts = np.unique(d, return_counts=True)
    return {"max_lsb": int(d.max()), "identical_fraction": float(np.mean(d == 0)),
            "histogram": {str(int(v)): int(c) for v, c in zip(values, counts)}, "n_values": int(d.size)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=Path, default=data.DEFAULT_TILES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tiles, labels, tiles_sha = data.load_tiles(args.tiles)
    with np.load(REFERENCE) as z:
        if str(z["tiles_sha256"]) != tiles_sha:
            print("ECHEC: data/test_tiles.npz is not the file the reference was computed on")
            return 1
        gold = z["logits"].astype(np.int64)
        gold_acc32 = z["head_acc"]

    int8_path = verify_model("cnn_scratch_int8.onnx")
    head = extract.extract(int8_path)[-1]
    scale, zp = head.info["scale_out"], head.zp_out
    acc = {}
    print("ORT FP32 / int8 ...", flush=True)
    fp32 = ort_runner.logits(ort_runner.session(verify_model("cnn_scratch_fp32.onnx"), "all", 4), tiles)
    ort8 = ort_runner.to_int8_logits(ort_runner.logits(ort_runner.session(int8_path, "all", 4), tiles), scale, zp)
    ort8_none = ort_runner.to_int8_logits(ort_runner.logits(ort_runner.session(int8_path, "none", 4), tiles),
                                          scale, zp)
    acc["ort_fp32"] = float(np.mean(fp32.argmax(1) == labels))
    acc["ort_int8_default"] = float(np.mean(ort8.argmax(1) == labels))
    acc["ort_int8_no_optimisation"] = float(np.mean(ort8_none.argmax(1) == labels))
    acc["golden_int8_logits"] = float(np.mean(gold.argmax(1) == labels))
    acc["golden_int32_head"] = float(np.mean(gold_acc32.argmax(1) == labels))

    torch_version = None
    try:
        import torch

        from tinyq import torch_model

        print("PyTorch FP32 ...", flush=True)
        torch.set_num_threads(4)
        model = torch_model.load(MODELS_DIR / "cnn_scratch_pct100_seed0.pt")
        with torch.inference_mode():
            out = [model(torch.from_numpy(np.ascontiguousarray(tiles[i:i + 256].transpose(0, 3, 1, 2)))).numpy()
                   for i in range(0, len(tiles), 256)]
        torch_logits = np.concatenate(out)
        acc["torch_fp32"] = float(np.mean(torch_logits.argmax(1) == labels))
        acc_torch_vs_ort = float(np.mean(torch_logits.argmax(1) == fp32.argmax(1)))
        torch_version = torch.__version__
    except ImportError:
        acc_torch_vs_ort = None

    result = {
        "milestone": 3,
        "n_tiles": int(len(tiles)), "tiles_sha256": tiles_sha,
        "board": hw.board_info(), "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
        "torch": torch_version,
        "accuracy": acc,
        "torch_vs_ort_fp32_top1_agreement": acc_torch_vs_ort,
        "E4": {
            "criterion": "same top-1 as ORT int8 (default optimisations, on the Pi) on >= 99.5 % of tiles",
            "top1_agreement": float(np.mean(gold.argmax(1) == ort8.argmax(1))),
            "logit_lsb_difference": lsb_histogram(gold, ort8),
        },
        "golden_vs_ort_no_optimisation": lsb_histogram(gold, ort8_none),
        "models": {"int8": sha256_of(int8_path), "tq": sha256_of(MODELS_DIR / "cnn_scratch.tq")},
    }
    result["E4"]["passed"] = result["E4"]["top1_agreement"] >= 0.995
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("accuracy", "E4")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
