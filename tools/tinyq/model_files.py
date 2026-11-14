"""Locate the model files and check them against models/manifest.json.

Every script that reads the ONNX model goes through verify_model() first. If
someone (me, later) regenerates the model in the EuroSAT repository and copies
it here without updating the manifest, the scripts stop instead of producing
numbers for a model that is not the one the README describes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"
DEFAULT_MODEL = "cnn_scratch_int8.onnx"

_CHUNK_BYTES = 1 << 20


class ModelMismatchError(RuntimeError):
    """The file on disk is not the one recorded in the manifest."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def verify_model(name: str = DEFAULT_MODEL, models_dir: Path = MODELS_DIR,
                 manifest: dict | None = None) -> Path:
    """Return the model path after checking its size and SHA-256 against the manifest."""
    manifest = load_manifest() if manifest is None else manifest
    if name not in manifest:
        raise ModelMismatchError(f"{name} is not listed in the manifest")
    entry = manifest[name]
    path = models_dir / name
    if not path.is_file():
        raise ModelMismatchError(f"{path} does not exist")

    size = path.stat().st_size
    if size != entry["bytes"]:
        raise ModelMismatchError(f"{name}: {size} bytes on disk, manifest says {entry['bytes']}")
    digest = sha256_of(path)
    if digest != entry["sha256"]:
        raise ModelMismatchError(f"{name}: sha256 {digest} on disk, manifest says {entry['sha256']}")
    return path
