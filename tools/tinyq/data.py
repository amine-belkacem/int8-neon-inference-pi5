"""EuroSAT test tiles as one uint8 array, identical on the PC and on the Pi.

The 4,050 test tiles are JPEG files. JPEG decoding is not guaranteed to give
the same bytes with every libjpeg build, so I decode them once on the PC into
data/test_tiles.npz and copy that file to the Pi. Its SHA-256 is written next
to every result, so two results can only be compared if they saw the same
input bytes.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from tinyq.model_files import REPO_ROOT, sha256_of

# Class order of the training code (eot.splits.CLASSES in eurosat-onboard-transfer).
CLASSES = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)
TILE_SIZE = 64
TEST_SPLIT_CSV = REPO_ROOT / "splits" / "test.csv"
DEFAULT_TILES = REPO_ROOT / "data" / "test_tiles.npz"


def read_test_split(path: Path = TEST_SPLIT_CSV) -> list[tuple[str, int]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [(r["path"], CLASSES.index(r["label"])) for r in csv.DictReader(f)]
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def decode_tiles(image_root: Path, rows: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """JPEG files -> uint8 (N, 64, 64, 3) RGB, plus int64 labels."""
    from PIL import Image

    tiles = np.empty((len(rows), TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
    for i, (rel, _) in enumerate(rows):
        with Image.open(image_root / rel) as img:
            arr = np.asarray(img.convert("RGB"))
        if arr.shape != (TILE_SIZE, TILE_SIZE, 3):
            raise ValueError(f"{rel}: expected 64x64 RGB, got {arr.shape}")
        tiles[i] = arr
    labels = np.array([label for _, label in rows], dtype=np.int64)
    return tiles, labels


def load_tiles(path: Path = DEFAULT_TILES) -> tuple[np.ndarray, np.ndarray, str]:
    """(tiles uint8 NHWC, labels, sha256 of the file)."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run scripts/build_test_tiles.py first")
    with np.load(path) as z:
        tiles, labels = z["tiles"], z["labels"]
    if tiles.dtype != np.uint8 or tiles.shape[1:] != (TILE_SIZE, TILE_SIZE, 3):
        raise ValueError(f"{path}: unexpected tiles array {tiles.dtype} {tiles.shape}")
    return tiles, labels, sha256_of(path)
