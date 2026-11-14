"""Decode the 4,050 EuroSAT test tiles into data/test_tiles.npz (about 50 MB).

Usage:
    python scripts/build_test_tiles.py --image-root <EuroSAT_RGB folder>

The image root is the folder holding AnnualCrop/, Forest/, ... Get it with
scripts/download_eurosat.py (it lands in data/EuroSAT_RGB/EuroSAT_RGB).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from tinyq import data
from tinyq.model_files import sha256_of


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-root", type=Path, default=Path("data/EuroSAT_RGB/EuroSAT_RGB"))
    parser.add_argument("--out", type=Path, default=data.DEFAULT_TILES)
    args = parser.parse_args()

    rows = data.read_test_split()
    tiles, labels = data.decode_tiles(args.image_root, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Uncompressed on purpose: np.savez_compressed output can depend on the zlib build.
    np.savez(args.out, tiles=tiles, labels=labels)
    print(f"{len(tiles)} tiles -> {args.out}  sha256={sha256_of(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
