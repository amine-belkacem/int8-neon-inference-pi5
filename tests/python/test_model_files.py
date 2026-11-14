"""The committed model must be the one the manifest describes."""

import hashlib
import json

import pytest

from tinyq import model_files


def test_committed_model_matches_manifest():
    path = model_files.verify_model()
    assert path.name == "cnn_scratch_int8.onnx", (
        f"ECHEC nom du modele: obtenu={path.name} attendu=cnn_scratch_int8.onnx")


def test_manifest_hash_is_the_one_from_eurosat_repo():
    # Value copied from results/onnx_manifest.json of eurosat-onboard-transfer
    # at commit 368415c, where the model was exported. If this changes, the
    # model changed and every result in this repository has to be redone.
    expected = "d2daa4c68730b73e51a0411e0fcbc8a7353f87d30a53048b204d625df9f8e5e8"
    got = model_files.load_manifest()["cnn_scratch_int8.onnx"]["sha256"]
    assert got == expected, f"ECHEC sha256 manifeste: obtenu={got} attendu={expected}"


def test_sha256_of_known_content(tmp_path):
    # SHA-256("abc") is the first test vector of FIPS 180-2, appendix B.1.
    f = tmp_path / "abc.bin"
    f.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    got = model_files.sha256_of(f)
    assert got == expected, f"ECHEC sha256('abc'): obtenu={got} attendu={expected}"


def _fake_models(tmp_path, content: bytes, recorded: bytes):
    (tmp_path / "m.onnx").write_bytes(content)
    return {"m.onnx": {"bytes": len(recorded), "sha256": hashlib.sha256(recorded).hexdigest()}}


def test_verify_rejects_same_size_different_content(tmp_path):
    # Same length, one byte different: only the hash can catch it.
    manifest = _fake_models(tmp_path, b"model-B", b"model-A")
    with pytest.raises(model_files.ModelMismatchError, match="sha256"):
        model_files.verify_model("m.onnx", tmp_path, manifest)


def test_verify_rejects_truncated_file(tmp_path):
    manifest = _fake_models(tmp_path, b"model", b"model-A")
    with pytest.raises(model_files.ModelMismatchError, match="bytes"):
        model_files.verify_model("m.onnx", tmp_path, manifest)


def test_verify_rejects_unlisted_model(tmp_path):
    with pytest.raises(model_files.ModelMismatchError, match="not listed"):
        model_files.verify_model("other.onnx", tmp_path, json.loads("{}"))
