"""Exercise external attestation, 6-Arm CLI parsing, and AST candidate transforms on CPU."""

from __future__ import annotations

import hashlib
import json
import socket
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import run_ascend_eager
from ascend_eager_attestation import load_inputs, owner_proof, verify_mounted_inputs
from run_ascend_eager import (
    PRIMARY_MODULE,
    PRIMARY_WITNESS,
    arm_fault_recovery,
    build_parser,
    compare_inputs,
    equivalent_noop_variant,
    run_check,
    sample_variant,
)

from inferrsi.box.protocol import Identity, source_hash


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


def test_after_respawn_check_binds_new_startup_and_preserves_old_evidence(monkeypatch):
    old_startup = {"pid": 100, "worker": {"pid": 101, "rank": 0, "device": "npu:0"}}
    new_startup = {"pid": 200, "worker": {"pid": 202, "rank": 0, "device": "npu:0"}}

    def make_check_receipt(worker_pid: int) -> dict:
        return {
            "operation": "check",
            "code": "ok",
            "details": {
                "completed": True,
                "output": {"token_ids": [12, 34], "text": "ok"},
                "witnesses": {
                    PRIMARY_WITNESS: {
                        "hit": True,
                        "calls": 1,
                        "pid": worker_pid,
                        "rank": 0,
                        "device": "npu:0",
                    }
                },
            },
        }

    class StubBox:
        def __init__(self, worker_pid: int):
            self.worker_pid = worker_pid

        def check(self, workload, payload):
            return make_check_receipt(self.worker_pid)

        def accept_evidence(self, receipt):
            return True

    # Direct run_check regression: accepts new worker witness, rejects old worker witness,
    # and preserves evidence["startup"] untouched.
    evidence = {"startup": old_startup, "startup_after_respawn": new_startup, "checks": {}}
    details = run_check(
        StubBox(202),
        evidence,
        "after_respawn",
        observe_targets=[PRIMARY_WITNESS],
        startup=evidence["startup_after_respawn"],
    )
    assert details["witnesses"][PRIMARY_WITNESS]["pid"] == 202
    assert evidence["startup"] == old_startup
    assert evidence["startup_after_respawn"] == new_startup

    with pytest.raises(RuntimeError, match="after_respawn witness crossed worker identity"):
        run_check(
            StubBox(101),
            evidence,
            "after_respawn",
            observe_targets=[PRIMARY_WITNESS],
            startup=evidence["startup_after_respawn"],
        )
    assert evidence["startup"] == old_startup

    # End-to-end arm_fault_recovery regression verifying the real respawn call site.
    base_source = (
        "class NPUModelRunner:\n"
        "    def sample(self, hidden_states, input_batch, grammar_output):\n"
        "        return super().sample(hidden_states, input_batch, grammar_output)\n"
    )
    base_hash = source_hash(base_source)

    def run_fault_arm(*, stale_after_respawn_pid: bool) -> dict:
        old_id = Identity("inst-1", "lease-1", "npu-0", 0, "act-1")
        new_id = Identity("inst-2", "lease-1", "npu-0", 0, "act-2")
        lab = NS(startup=old_startup, delay_reply=False, cleanup_proof=None)

        class FaultStubBox:
            def __init__(self):
                self.identity = old_id
                self.isolated = False
                self.diagnostics = []
                self.respawned = False

            def source(self, module):
                if self.isolated:
                    return {"operation": "source", "code": "in_doubt", "details": {}}
                return {
                    "operation": "source",
                    "code": "ok",
                    "details": {"source": base_source, "source_hash": base_hash},
                }

            def check(self, workload, payload):
                pid = 101 if (not self.respawned or stale_after_respawn_pid) else 202
                receipt = make_check_receipt(pid)
                receipt["identity_instance"] = self.identity.instance_id
                return receipt

            def accept_evidence(self, receipt):
                return not self.isolated and receipt.get("identity_instance") == (
                    self.identity.instance_id
                )

            def install(self, patch):
                if patch.patch_id == "bad-syntax":
                    return {"operation": "install", "code": "restart_required", "details": {}}
                if patch.patch_id == "stale-base":
                    return {"operation": "install", "code": "base_mismatch", "details": {}}
                if patch.patch_id == "late-install":
                    self.isolated = True
                    self.diagnostics.append({"reason": "late_receipt", "phase": "committed"})
                    return {"operation": "install", "code": "in_doubt", "details": {}}
                return {"operation": "install", "code": "ok", "details": {}}

            def uninstall(self):
                return {"operation": "uninstall", "code": "ok", "details": {}}

            def reset(self, kind):
                assert kind == "respawn"
                self.isolated = False
                self.respawned = True
                self.identity = new_id
                lab.cleanup_proof = {"domain_empty": True}
                lab.startup = new_startup
                return {"operation": "reset_respawn", "code": "ok", "details": {}}

        @contextmanager
        def fake_session(args, ev, **kwargs):
            ev["startup"] = lab.startup
            yield FaultStubBox(), lab

        monkeypatch.setattr(run_ascend_eager, "session", fake_session)
        ev = {"checks": {}}
        args = NS(hot_evidence={"parent_source_hashes": {PRIMARY_MODULE: base_hash}})
        arm_fault_recovery(args, ev)
        return ev

    ev = run_fault_arm(stale_after_respawn_pid=False)
    assert ev["startup"] == old_startup
    assert ev["startup_after_respawn"] == new_startup
    assert ev["checks"]["parent"]["details"]["witnesses"][PRIMARY_WITNESS]["pid"] == 101
    assert ev["checks"]["after_respawn"]["details"]["witnesses"][PRIMARY_WITNESS]["pid"] == 202

    with pytest.raises(RuntimeError, match="after_respawn witness crossed worker identity"):
        run_fault_arm(stale_after_respawn_pid=True)
