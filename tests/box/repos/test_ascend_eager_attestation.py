"""Exercise external attestation, 6-Arm CLI parsing, and AST candidate transforms on CPU."""

from __future__ import annotations

import hashlib
import json
import socket

import pytest
from ascend_eager_attestation import load_inputs, owner_proof, verify_mounted_inputs
from run_ascend_eager import (
    build_parser,
    compare_inputs,
    equivalent_noop_variant,
    sample_variant,
)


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
    common = {
        "inputs": {"opaque": "pin"},
        "lease_id": "lease",
        "prompt": "prompt",
        "max_tokens": 8,
        "versions": {},
    }
    hot = {**common, "arm": "hot", "owner": {"container_id": "hot"}}
    cold = {**common, "arm": "cold", "owner": {"container_id": "cold"}}
    compare_inputs(hot, cold)
    with pytest.raises(RuntimeError, match="differ on inputs"):
        compare_inputs(hot, {**cold, "inputs": {"opaque": "another"}})
    with pytest.raises(RuntimeError, match="differ on max_tokens"):
        compare_inputs(hot, {**cold, "max_tokens": 1})
    with pytest.raises(RuntimeError, match="reuses the hot container"):
        compare_inputs(hot, {**cold, "owner": hot["owner"]})


@pytest.mark.parametrize("revision", ["A" * 40, "a" * 39, "sha256:" + "c" * 64])
def test_stage_one_requires_lowercase_git_revision(tmp_path, revision):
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


def test_six_arm_parser_and_candidate_source_transforms():
    parser = build_parser()
    for arm in ("hot", "cold", "zero-witness", "config-variety", "graph-refusal", "fault-recovery"):
        parsed = parser.parse_args(
            [
                "--arm",
                arm,
                "--output",
                "/tmp/out",
                "--model",
                "/model",
                "--vllm-root",
                "/vllm",
                "--ascend-root",
                "/ascend",
                "--version",
                "vllm",
                "0.1",
                "--version",
                "vllm-ascend",
                "0.1",
                "--version",
                "torch",
                "2.6",
                "--version",
                "torch-npu",
                "2.6",
                "--lease",
                "lease-1",
                "--timeout",
                "120",
                "--input-attestation",
                "/tmp/input.json",
                "--attestation-sha256",
                "0" * 64,
                "--owner-proof",
                "/tmp/owner.json",
            ]
        )
        assert parsed.arm == arm

    sample_src = """\
class NPUModelRunner:
    def sample(self, hidden_states, input_batch, grammar_output):
        return super().sample(hidden_states, input_batch, grammar_output)
"""
    equiv = sample_variant(sample_src, zero_sample_input=False)
    visible = sample_variant(sample_src, zero_sample_input=True)
    assert "result = super().sample(hidden_states, input_batch, grammar_output)" in equiv
    assert "result = super().sample(hidden_states * 0, input_batch, grammar_output)" in visible

    secondary_src = '''\
class Qwen3ForCausalLM:
    def forward(self, input_ids, positions):
        """Forward pass."""
        return input_ids
'''
    sec_equiv = equivalent_noop_variant(secondary_src, "Qwen3ForCausalLM.forward", marker=7)
    expected_sec = '"""Forward pass."""\n        _box_equiv_marker = 7\n        return input_ids'
    assert expected_sec in sec_equiv
