"""Exercise attestation requirements without Docker or real model weights."""

import hashlib
import json
import socket

import pytest
from ascend_eager_attestation import load_inputs, owner_proof, verify_mounted_inputs
from run_ascend_eager import compare_inputs


def test_docker_and_model_attestation_rechecks_local_bytes(tmp_path, monkeypatch):
    filenames = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
    model = tmp_path / "model"
    model.mkdir()
    payload = {name: name.encode("ascii") for name in filenames}
    for name, data in payload.items():
        (model / name).write_bytes(data)
    raw = {
        "image_id": "sha256:" + "1" * 64,
        "oci_manifest": ["registry.example.com/engine@sha256:" + "2" * 64],
        "model_revision": "3" * 40,
        "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in payload.items()
        },
    }
    attestation_path = tmp_path / "input.json"
    raw_bytes = json.dumps(raw, sort_keys=True).encode("ascii")
    attestation_path.write_bytes(raw_bytes)
    pinned = hashlib.sha256(raw_bytes).hexdigest()
    with pytest.raises(ValueError, match="attestation digest differs"):
        load_inputs(attestation_path, "0" * 64)
    inputs = load_inputs(attestation_path, pinned)
    container_id = "4" * 64
    image = {"Id": raw["image_id"], "RepoDigests": raw["oci_manifest"]}
    container = {
        "Id": container_id,
        "Config": {"Hostname": container_id[:12]},
        "State": {"Status": "created"},
        "Image": raw["image_id"],
        "Mounts": [{"Type": "bind", "RW": False, "Source": str(model), "Destination": str(model)}],
    }
    with pytest.raises(ValueError, match="different OCI manifests"):
        owner_proof(inputs, container, {**image, "RepoDigests": []}, str(model))
    container["Mounts"][0]["RW"] = True
    with pytest.raises(ValueError, match="read-only bind mount"):
        owner_proof(inputs, container, image, str(model))
    container["Mounts"][0]["RW"] = False
    proof = owner_proof(inputs, container, image, str(model))
    proof_path = tmp_path / "owner.json"
    proof_path.write_text(json.dumps(proof), encoding="utf-8")
    monkeypatch.setattr(socket, "gethostname", lambda: "somewhere-else")
    with pytest.raises(ValueError, match="inspected container"):
        verify_mounted_inputs(inputs, proof_path, model)
    monkeypatch.setattr(socket, "gethostname", lambda: container_id[:12])
    assert verify_mounted_inputs(inputs, proof_path, model)["container_id"] == container_id
    (model / "model.safetensors").write_bytes(b"0" * len(payload["model.safetensors"]))
    with pytest.raises(ValueError, match="model digest mismatch"):
        verify_mounted_inputs(inputs, proof_path, model)


def test_independent_arms_require_identical_input_pins_and_distinct_container_id():
    common = {"inputs": {"opaque": "pin"}, "lease_id": "lease", "prompt": "prompt", "versions": {}}
    hot = {**common, "arm": "hot", "owner": {"container_id": "hot"}}
    cold = {**common, "arm": "cold", "owner": {"container_id": "cold"}}
    compare_inputs(hot, cold)
    with pytest.raises(RuntimeError, match="differ on inputs"):
        compare_inputs(hot, {**cold, "inputs": {"opaque": "another"}})
    with pytest.raises(RuntimeError, match="reuses the hot container"):
        compare_inputs(hot, {**cold, "owner": hot["owner"]})


@pytest.mark.parametrize("revision", ["A" * 40, "a" * 39, "sha256:" + "c" * 64])
def test_stage_one_still_requires_lowercase_git_revision(tmp_path, revision):
    raw = json.dumps(
        {
            "image_id": "sha256:" + "1" * 64,
            "oci_manifest": ["registry.example.com/engine@sha256:" + "2" * 64],
            "model_revision": revision,
            "files": {
                name: {"size": 1, "sha256": "0" * 64}
                for name in (
                    "config.json",
                    "model.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                )
            },
        }
    ).encode("ascii")
    path = tmp_path / "legacy.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="immutable image ID"):
        load_inputs(path, hashlib.sha256(raw).hexdigest())
