"""Write per-layer golden vectors for the C test (tests/c/test_vectors.c).

Only NumPy is needed: the ops are read back from models/cnn_scratch.tq, not
from the ONNX file, so the vectors also check that the blob carries everything
the reference needs.

Usage:
    python scripts/gen_vectors.py --tiles tests/data/test_tiles_32.npz --count 8 --out build/vectors.bin
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

from tinyq import blob, golden
from tinyq.model_files import MODELS_DIR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=MODELS_DIR / "cnn_scratch.tq")
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--count", type=int, default=0, help="first N tiles only (0 = all)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ops = blob.parse(args.model.read_bytes())
    with np.load(args.tiles) as z:
        tiles = z["tiles"]
    if args.count:
        tiles = tiles[:args.count]

    outputs = golden.run(ops, tiles, keep_all=True)
    op_bytes = [int(np.prod(o.shape[1:])) for o in outputs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(b"TQV1" + struct.pack("<III", len(tiles), len(ops), int(np.prod(tiles.shape[1:]))))
        f.write(struct.pack(f"<{len(ops)}I", *op_bytes))
        for t in range(len(tiles)):
            f.write(np.ascontiguousarray(tiles[t]).tobytes())
            for o in outputs:
                f.write(np.ascontiguousarray(o[t]).astype(np.int8).tobytes())
    # The same tiles as raw bytes, for tq_run / tq_bench (bench_smoke test).
    tiles_bin = args.out.with_name(args.out.name + ".tiles.bin")
    tiles_bin.write_bytes(np.ascontiguousarray(tiles).tobytes())
    print(f"{len(tiles)} tiles x {len(ops)} ops -> {args.out} ({args.out.stat().st_size} bytes), {tiles_bin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
