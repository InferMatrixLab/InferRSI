"""CPU checks for evidence admission, native inputs, and ordinary request collection."""

import json
import subprocess
import sys
from hashlib import sha256
from socketserver import StreamRequestHandler, TCPServer
from threading import Thread
from types import SimpleNamespace

import pytest
from ascend_eager_harness_protocol import RUNNER_MODULE, WITNESS, client, precheck
from run_ascend_eager_harness import (
    PROOF_CANDIDATES,
    PROOFS,
    check_native_inventory,
    freeze_protocol,
    qualified_inputs,
)

from inferrsi.box.repos.vllm_ascend.config import DEFAULT_DISTRIBUTIONS
from inferrsi.harness.evaluator import aggregate_service_measurements
from inferrsi.harness.executor import runtime_environment
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.fixtures.service_reuse import settings as service_settings

INPUTS = {"model_revision": "synthetic"}
LEASE = "fixture-lease"


def successful_receipt(source, token):
    return {
        "code": "ok",
        "identity": {"lease_id": LEASE},
        "details": {
            "completed": True,
            "source_hashes": {RUNNER_MODULE: source},
            "witnesses": {WITNESS: {"hit": True}},
            "output": {"token_ids": [token], "text": str(token)},
        },
    }


def proof_fixture(root, *, fault=None):
    hashes = {"parent": "a" * 64, "equivalent": "b" * 64, "zeroed": "c" * 64}
    checks = {
        PROOF_CANDIDATES[name]: successful_receipt(source, 1 if name != "zeroed" else 2)
        for name, source in hashes.items()
    }
    hot = {
        "checks": {**checks, "restored": checks["parent"]},
        "parent_source_hashes": {RUNNER_MODULE: hashes["parent"]},
        "candidate_sources": {
            "sample_equivalent": hashes["equivalent"], "sample_visible": hashes["zeroed"],
        },
        **dict.fromkeys(
            ("install_sample_equivalent", "install_sample_visible", "uninstall_secondary",
             "uninstall_primary_all", "reset_state"),
            {"code": "ok"},
        ),
    }
    documents = {
        "hot": hot,
        **{
            "cold-" + name: {
                "compared_source_hash": source, "compared_candidate": checked,
                "checks": {checked: checks[checked]},
            }
            for name, source in hashes.items() for checked in [PROOF_CANDIDATES[name]]
        },
        "fault-recovery": {
            "recoverable_stale_base": {"code": "base_mismatch"},
            "expired": {"code": "in_doubt"},
            "old_cleanup": {"domain_empty": True},
            "respawn": {"code": "ok"},
            "diagnostics": [{"reason": "late_receipt", "phase": "committed"}],
        },
        "graph-refusal": {
            "refused": {"code": "restart_required", "reason": "graph or compilation path"},
        },
    }
    pins = {}
    for index, name in enumerate(PROOFS):
        row = {
            **documents[name],
            "arm": "cold" if name.startswith("cold-") else name,
            "startup": {"worker": {"identity": {"instance_id": str(index)}}},
            "inputs": INPUTS,
            "prompt": "The capital of France is",
            "max_tokens": 1,
            "versions": dict.fromkeys(DEFAULT_DISTRIBUTIONS, "fixture"),
            "lease_id": "other-lease" if fault == name else LEASE,
            "owner": {"container_id": str(index)},
            "final_cleanup": {"domain_empty": True},
        }
        path = root / name / "evidence.json"
        path.parent.mkdir(parents=True)
        atomic_write_json(path, row)
        pins[name] = sha256(path.read_bytes()).hexdigest()
    return pins


def test_admit_independent_eager_inputs_and_reject_changed_evidence(tmp_path):
    pins = proof_fixture(tmp_path)
    _, _, expected, owners = qualified_inputs(tmp_path, pins, INPUTS, LEASE)
    assert len(owners) == 6 and expected["equivalent"] == expected["parent"]
    with pytest.raises(ValueError, match="mismatched inputs, lease"):
        qualified_inputs(tmp_path, pins, {**INPUTS, "model_revision": "other"}, LEASE)
    (tmp_path / "cold-zeroed" / "evidence.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        qualified_inputs(tmp_path, pins, INPUTS, LEASE)


def test_one_cold_arm_on_another_lease_is_refused(tmp_path):
    pins = proof_fixture(tmp_path, fault="cold-equivalent")
    with pytest.raises(ValueError, match="mismatched inputs, lease"):
        qualified_inputs(tmp_path, pins, INPUTS, LEASE)


@pytest.fixture
def native_input(tmp_path):
    origin = tmp_path / "input"
    native = {}
    for file in (
        "_build_info.py",
        "vllm_ascend_C.test.so",
        "libengram_hixl.so",
        "_cann_ops_custom/config/fixture.ini",
        "_cann_ops_custom/config/.gitkeep",
    ):
        name = "vllm_ascend/" + file
        artifact = origin / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        content = file.encode()
        artifact.write_bytes(content)
        native[name] = {"size": len(content), "sha256": sha256(content).hexdigest()}
    return origin, native


def test_native_overlay_is_complete_and_never_replaces_retained_source(tmp_path, native_input):
    origin, native = native_input
    parent = tmp_path / "workspace"
    placeholder = "vllm_ascend/_cann_ops_custom/.gitkeep"
    (origin / placeholder).touch()
    (parent / placeholder).parent.mkdir(parents=True)
    (parent / placeholder).touch()
    check_native_inventory(origin, parent, native)
    with pytest.raises(ValueError, match="inventory differs"):
        check_native_inventory(origin, parent, {**native, placeholder: {}})
    with pytest.raises(ValueError, match="inventory differs"):
        check_native_inventory(origin, parent, dict(list(native.items())[:-1]))
    duplicate = "vllm_ascend/libengram_hixl.so"
    (parent / duplicate).write_bytes((origin / duplicate).read_bytes())
    with pytest.raises(ValueError, match="cannot replace a retained file"):
        check_native_inventory(origin, parent, native)
    (parent / duplicate).unlink()
    precheck(parent, {"native_root": str(origin), "native_files": native})
    assert (parent / placeholder).read_bytes() == b""
    assert all((parent / name).read_bytes() == (origin / name).read_bytes() for name in native)
    with pytest.raises(ValueError, match="cannot replace retained source"):
        precheck(parent, {"native_root": str(origin), "native_files": native})


def test_frozen_protocol_entry_prechecks_native_hashes(tmp_path, native_input):
    origin, native = native_input
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    settings = service_settings()
    settings.pop("commands")
    settings["reference_guard"] = {"max_rounds_without_refresh": 2}
    settings["conditions"].update(
        model=INPUTS["model_revision"], effective_config={"lease_id": LEASE}
    )
    settings["scenarios"] = settings["scenarios"][:1]
    settings["objectives"] = [{**settings["objectives"][0], "key": "latency_ms"}]
    settings["ranking"] = [settings["objectives"][0]["id"]]
    settings["quality"]["key"] = "exact"
    profile = SimpleNamespace(
        native_root=origin,
        parent=workspace,
        output=tmp_path,
        model=tmp_path / "model",
        vllm_root=tmp_path / "engine",
    )
    protocol = freeze_protocol(
        profile,
        {"lease_id": LEASE, "native_files": native},
        settings,
        {"inputs": INPUTS, "versions": dict.fromkeys(DEFAULT_DISTRIBUTIONS, "fixture"),
         "max_tokens": 1},
        {"parent": {"token_ids": [1], "text": "1"}},
    )
    attempt = tmp_path / "attempt.json"
    result = tmp_path / "result.json"
    atomic_write_json(attempt, {"service_id": "fixture"})
    command = [
        sys.executable,
        str(protocol / "service.py"),
        "precheck",
        str(workspace),
        str(tmp_path / "endpoint.json"),
        str(result),
    ]
    env = runtime_environment()
    env.update(INFERRSI_ATTEMPT_REQUEST=str(attempt), HF_HUB_OFFLINE="1")
    env.pop("VLLM_MODEL_REDIRECT_PATH", None)
    completed = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert service_io.read(result) == {"status": "completed", "passed": True}
    assert all((workspace / name).read_bytes() == (origin / name).read_bytes() for name in native)

    bad = next(iter(native))
    (origin / bad).write_bytes(b"x" * native[bad]["size"])
    empty_workspace = tmp_path / "different-workspace"
    empty_workspace.mkdir()
    command[3] = str(empty_workspace)
    result.unlink()
    refused = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert refused.returncode != 0 and "differs from the frozen artifact" in refused.stderr
    assert not result.exists()


class Response(StreamRequestHandler):
    seen = []

    def handle(self):
        message = json.loads(self.rfile.readline())
        assert message["action"] == "generate"
        stage = message["stage_id"]
        self.seen.append(stage)
        self.wfile.write(
            json.dumps(
                {
                    "token_ids": [1],
                    "text": "1",
                    "lineage": {"stage_id": stage, "request_id": stage},
                }
            ).encode()
            + b"\n"
        )


def test_stale_control_sends_a_new_ordinary_request_then_replays_old_lineage(tmp_path, monkeypatch):
    scenario = {"id": "single", "workload": "eager", "requests": 1, "required_successes": 1}
    settings = {
        "quality": {"samples": 1},
        "scenario": scenario,
        "objective": "latency",
        "sampling": {"stage_timeout_seconds": 2, "candidate": {"repetitions": 1}},
        "scenarios": [scenario],
        "objectives": [
            {
                "id": "latency",
                "scenario": "single",
                "key": "latency_ms",
                "unit": "ms",
                "domain": {"min": 0, "max": 10000},
                "aggregate": "mean",
            }
        ],
    }
    receipt = tmp_path / "service.json"
    Response.seen.clear()
    with TCPServer(("127.0.0.1", 0), Response) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            atomic_write_json(receipt, {"port": server.server_address[1]})
            results = []
            for number in (1, 2, 3):
                stage = f"activation-{number}"
                path = (
                    tmp_path
                    / f"candidate-{number:03d}"
                    / "execution"
                    / "measure-001"
                    / "result.json"
                )
                path.parent.mkdir(parents=True)
                monkeypatch.setenv("INFERRSI_BOX_STAGE", stage)
                client("measure", receipt, path, {"attempt_id": stage}, settings)
                results.append(service_io.read(path))
        finally:
            server.shutdown()
            worker.join()
    assert Response.seen == [f"activation-{value}" for value in (1, 2, 3)]
    assert results[2]["box_requests"] == results[0]["box_requests"]
    assert results[1]["box_requests"] != results[0]["box_requests"]
    for row in results:
        measured = aggregate_service_measurements(settings, [row], "candidate")
        assert measured["values"]["latency"] > 0
