"""Requirement E1: the C engine against the Python reference, every layer of every tile.

The C runner (build/tq_run) writes, per tile, the CRC-32 of each op output
plus the logits and int32 head accumulators. This script computes the same
CRCs from golden.py and compares everything. A CRC match on a 131,072-byte
activation is not a proof of equality, but two different tensors collide
with probability about 2^-32 per comparison; with 89,100 comparisons the
chance of a false "identical" anywhere is about 2e-5. The first tiles are
also compared byte for byte by the ctest test_vectors.

Usage:
    python scripts/check_bitexact.py --runner build/tq_run --out results/pc/m2_bitexact.json
"""

from __future__ import annotations

import argparse
import json
import platform
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

from tinyq import blob, data, golden
from tinyq.model_files import MODELS_DIR, sha256_of


def golden_records(ops, tiles: np.ndarray, batch: int = 16):
    """Per tile: list of op-output CRCs, int8 logits, int32 head accumulators."""
    crcs = np.empty((len(tiles), len(ops)), dtype=np.uint32)
    logits = np.empty((len(tiles), ops[-1].out_shape[2]), dtype=np.int8)
    accs = np.empty_like(logits, dtype=np.int64)
    for start in range(0, len(tiles), batch):
        x = tiles[start:start + batch]
        for k, op in enumerate(ops):
            if k == len(ops) - 1:
                accs[start:start + len(x)] = golden.linear_acc(op, x)
            x = golden.run_op(op, x)
            for i in range(len(x)):
                crcs[start + i, k] = zlib.crc32(np.ascontiguousarray(x[i]).tobytes())
        logits[start:start + len(x)] = x.reshape(len(x), -1)
    return crcs, logits, accs


def read_engine_output(path: Path, n_tiles: int, n_ops: int, n_classes: int):
    raw = path.read_bytes()
    rec = n_ops * 4 + n_classes * 5
    if len(raw) != n_tiles * rec:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {n_tiles} x {rec}")
    crcs = np.empty((n_tiles, n_ops), dtype=np.uint32)
    logits = np.empty((n_tiles, n_classes), dtype=np.int8)
    accs = np.empty((n_tiles, n_classes), dtype=np.int64)
    for t in range(n_tiles):
        r = raw[t * rec:(t + 1) * rec]
        crcs[t] = struct.unpack_from(f"<{n_ops}I", r, 0)
        logits[t] = np.frombuffer(r, dtype=np.int8, count=n_classes, offset=n_ops * 4)
        accs[t] = struct.unpack_from(f"<{n_classes}i", r, n_ops * 4 + n_classes)
    return crcs, logits, accs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runner", type=Path, required=True, help="path to the tq_run executable")
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "cnn_scratch.tq")
    parser.add_argument("--tiles", type=Path, default=data.DEFAULT_TILES)
    parser.add_argument("--build-label", default="", help="free text recorded in the result (compiler flags...)")
    parser.add_argument("--reference", type=Path, default=None,
                        help="precomputed golden records (.npz) instead of running golden.py (slow on the Pi)")
    parser.add_argument("--save-reference", type=Path, default=None,
                        help="write the golden records computed here to this .npz")
    parser.add_argument("--threads", type=int, default=1, help="threads of the C engine (1 to 4)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tiles, labels, tiles_sha = data.load_tiles(args.tiles)
    ops = blob.parse(args.model.read_bytes())
    n_ops, n_classes = len(ops), ops[-1].out_shape[2]

    with tempfile.TemporaryDirectory() as tmp:
        tiles_bin, out_bin = Path(tmp) / "tiles.bin", Path(tmp) / "out.bin"
        tiles_bin.write_bytes(np.ascontiguousarray(tiles).tobytes())
        print("C engine ...", flush=True)
        run = subprocess.run([str(args.runner), str(args.model), str(tiles_bin), str(out_bin), str(args.threads)],
                             capture_output=True, text=True, check=False)
        if run.returncode != 0:
            print(run.stdout, run.stderr)
            return 1
        print(run.stdout.strip())
        c_crc, c_logits, c_acc = read_engine_output(out_bin, len(tiles), n_ops, n_classes)

    if args.reference is not None:
        with np.load(args.reference) as z:
            if str(z["tiles_sha256"]) != tiles_sha or str(z["model_sha256"]) != sha256_of(args.model):
                print("ECHEC: the reference file was computed on other tiles or another model")
                return 1
            g_crc, g_logits, g_acc = z["crc"], z["logits"], z["head_acc"]
        print(f"Python reference loaded from {args.reference}")
    else:
        print("Python reference ...", flush=True)
        g_crc, g_logits, g_acc = golden_records(ops, tiles)
        if args.save_reference is not None:
            np.savez(args.save_reference, crc=g_crc, logits=g_logits, head_acc=g_acc,
                     tiles_sha256=tiles_sha, model_sha256=sha256_of(args.model))

    per_op = (c_crc == g_crc)
    tiles_all_layers_identical = int(np.all(per_op, axis=1).sum())
    result = {
        "milestone": 2,
        "requirement": "E1",
        "n_tiles": int(len(tiles)),
        "n_ops": n_ops,
        "tiles_sha256": tiles_sha,
        "model_sha256": sha256_of(args.model),
        "engine_build": run.stdout.strip(),
        "build_label": args.build_label,
        "environment": {"machine": platform.machine(), "os": platform.platform()},
        "op_outputs_compared": int(per_op.size),
        "op_outputs_identical": int(per_op.sum()),
        "tiles_with_all_layers_identical": tiles_all_layers_identical,
        "logits_identical_tiles": int(np.all(c_logits == g_logits, axis=1).sum()),
        "head_acc_identical_tiles": int(np.all(c_acc == g_acc, axis=1).sum()),
        "first_mismatch": None,
        "accuracy_engine_int8_logits": float(np.mean(c_logits.argmax(1) == labels)),
    }
    if not per_op.all():
        t, k = map(int, np.argwhere(~per_op)[0])
        result["first_mismatch"] = {"tile": t, "op": k, "op_type": ops[k].type.name}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("environment",)}, indent=2))
    ok = (result["op_outputs_identical"] == result["op_outputs_compared"]
          and result["logits_identical_tiles"] == len(tiles) and result["head_acc_identical_tiles"] == len(tiles))
    print("BIT-EXACT" if ok else "ECHEC: the engine differs from the reference")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
