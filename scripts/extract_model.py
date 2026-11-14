"""Convert the QDQ ONNX model into models/cnn_scratch.tq and print the op list.

Usage:
    python scripts/extract_model.py
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

from tinyq import blob, extract
from tinyq.model_files import MODELS_DIR, verify_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=MODELS_DIR / "cnn_scratch.tq")
    args = parser.parse_args()

    ops = extract.extract(verify_model("cnn_scratch_int8.onnx"))
    data = blob.write(ops, args.out)
    for op in ops:
        scal = f"m0={op.m0} shift={op.shift}" if op.m0 else ""
        print(f"{op.name:18s} {op.type.name:17s} {str(op.in_shape):15s} -> {str(op.out_shape):15s} "
              f"zp {op.zp_in:5d} -> {op.zp_out:5d}  {scal}")
    print(f"{len(ops)} ops, {len(data)} bytes, crc32 0x{zlib.crc32(data[:-4]):08X} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
