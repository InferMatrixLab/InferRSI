"""Offline CPU tests for packaged 1P1D PD Decode Box hot-patching, fallback, and replay."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from inferrsi.benchmark.registry import describe_task, task_resources
from inferrsi.harness.executor import _profile_child
from inferrsi.harness.executor.serving import ascend_profile as ascend
from inferrsi.harness.executor.serving import box_resident as resident
from inferrsi.harness.executor.serving import packaged
from inferrsi.harness.executor.serving import packaged_ascend as native
from inferrsi.harness.executor.serving.pd_search import ManagedPDSearch
from inferrsi.harness.records.artifact_primitives import sha256
from inferrsi.harness.records.box_transactions import (
    AttemptTransactions,
    receipt_evidence,
    response_digest,
)

TASK = "qwen4-35b-pd-decode-npu"
TASK_DIR = Path(str(task_resources(TASK)))
PROFILE = describe_task(TASK)["manifest"]["hardware_profiles"]["a2-box"]
BASE = "def decode_step(x):\n    return x + 1\n"
EDIT = BASE.replace("x + 1", "1 + x")


def _git(root, *args):
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        text=True,
    ).strip()


def _pd_workers():
    return [
        {
            "side": "prefill",
            "rank": i,
            "pid": 100 + i,
            "device": f"npu:{i}",
            "prefix_cache_enabled": True,
            "graphs_enabled": False,
        }
        for i in range(2)
    ] + [
        {
            "side": "decode",
            "rank": i,
            "pid": 200 + i,
            "device": f"npu:{i}",
            "prefix_cache_enabled": False,
            "graphs_enabled": True,
        }
        for i in range(2)
    ]


def _pd_record(ledger, stage, operation, *, identity=None):
    command = SimpleNamespace(
        operation=operation, operation_id=uuid4().hex, transaction_id=uuid4().hex
    )
    ledger("dispatch", command, None)
    ident = identity or {"instance_id": "inst-1", "generation": 1, "activation_id": "active"}
    graphs = {
        "captured_sizes": [1, 2, 4],
        "eager_sizes": [],
        "release_old": True,
        "freed_graphs_count": 3,
        "managed_graphs": {
            "speculator_prefill": {"captured_sizes": [1, 2], "eager_sizes": []},
            "speculator_decode": {"captured_sizes": [1, 2], "eager_sizes": []},
        },
    }
    participants = {}
    for w in _pd_workers():
        key = f"{w['side']}/workers/rank0:{w['rank']}"
        row = {
            "side": w["side"],
            "rank": w["rank"],
            "pid": w["pid"],
            "code": "ok",
            "phase": "observed" if operation == "check" else "committed",
            "operation_id": command.operation_id,
            "transaction_id": command.transaction_id,
            "abstain": False,
        }
        if operation in ("install", "uninstall") and w["side"] == "decode":
            row["graphs"] = graphs
        participants[key] = row
    details = {
        "participants": participants,
        "source_hashes": {"vllm_ascend.operations": "a" * 64}
        if operation != "reset_state"
        else {},
        "patch_stack": [] if operation in ("uninstall", "reset_state") else ["p1"],
    }
    if operation in ("install", "uninstall"):
        details["graphs"] = graphs
    if operation == "check":
        details["witness_policy"] = "all_ranks"
        details["witnesses"] = {
            "vllm_ascend.operations:decode_step": {
                "hit": True,
                "policy_satisfied": True,
                "calls": 4,
            }
        }
        details["kv_handoff_witness"] = [
            {"tp_rank": i, "failed": False, "bytes_transferred": 131072, "num_blocks": 1}
            for i in range(2)
        ]
    event = {
        **vars(command),
        "code": "ok",
        "identity": ident,
        "phase": "observed" if operation == "check" else "committed",
        "details": details,
    }
    ledger("settled", command, event)
    projection = receipt_evidence(event, formal=True)
    return {stage: {**projection, "response_sha256": response_digest(event)}}


def _build_pd_launch_spec(
    tmp_path,
    engine,
    *,
    prefill_kv_port: int = 34610,
    decode_kv_port: int = 34630,
    base_env: dict[str, str] | None = None,
    prefill_devices: str | None = None,
    decode_devices: str | None = None,
):
    launcher = runpy.run_path(str(TASK_DIR / "baseline.py"))
    proxy_script = engine / PROFILE["proxy"]["script_relpath"]
    proxy_script.parent.mkdir(parents=True, exist_ok=True)
    proxy_script.write_text("# fake proxy\n", encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    commands, envs, identity = launcher["build_launch_spec"](
        task_root=TASK_DIR,
        model_path=str(model_dir),
        host="127.0.0.1",
        proxy_port=19510,
        prefill_port=19511,
        decode_port=19513,
        prefill_kv_port=prefill_kv_port,
        decode_kv_port=decode_kv_port,
        profile_name="a2-box",
        vllm_ascend_dir=engine,
        verify_mode="none",
        allow_remote_model=False,
        prefill_extra_serve_args=[],
        decode_extra_serve_args=[],
        base_env=(
            base_env
            if base_env is not None
            else {"ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7", "PATH": "/usr/bin:/bin"}
        ),
        image_digest="sha256:" + "0" * 64,
        proxy_workers=2,
        local_ip="127.0.0.1",
        prefill_devices=prefill_devices,
        decode_devices=decode_devices,
    )
    return commands, envs, identity


@pytest.fixture
def pd_target(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "discover_ascend_container_devices", lambda: (4, 5, 6, 7))
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "locks"))
    (tmp_path / "locks").mkdir(mode=0o700)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")

    engine = tmp_path / "engine"
    package = engine / "vllm_ascend"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "operations.py").write_text(BASE)
    kv_dir = package / "distributed/kv_transfer"
    kv_dir.mkdir(parents=True)
    (kv_dir / "mooncake.py").write_text("VALUE = 1\n")
    proxy_script = engine / PROFILE["proxy"]["script_relpath"]
    proxy_script.parent.mkdir(parents=True, exist_ok=True)
    proxy_script.write_text("# proxy\n")
    _git(engine, "init", "-q")
    _git(engine, "add", ".")
    _git(engine, "commit", "-qm", "base")
    commit = _git(engine, "rev-parse", "HEAD")

    (package / "operations.py").write_text(EDIT)
    _git(engine, "add", ".")
    tree = _git(engine, "write-tree")

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    task_json = (TASK_DIR / "task.json").read_bytes()
    (prepared / "task.json").write_bytes(task_json)
    policy_json = json.dumps({"profile": "a2-box"}).encode()
    (prepared / "policy.json").write_bytes(policy_json)

    task_root = tmp_path / "session"
    aid = uuid4().hex
    path = f"rounds/round-01/attempt-{aid}"
    directory = task_root / path
    (directory / "measurement").mkdir(parents=True)
    (directory / "candidate.py").write_text(repr(_git(engine, "diff", "--cached")))

    policy = describe_task(TASK)["manifest"]["round_execution"]
    plan = {
        "round_execution": dict(policy),
        "evaluation_timeout_seconds": 60,
        "frozen_files": {},
        "evaluation_settings": {
            "prepared": str(prepared),
            "prepared_files": {
                "task.json": sha256(prepared / "task.json"),
                "policy.json": sha256(prepared / "policy.json"),
            },
        },
    }
    pending = {
        "attempt_id": aid,
        "path": path,
        "kind": "round",
        "evaluation_deadline": time.time() + 60,
        "async_round": True,
        "candidate_sha256": sha256(directory / "candidate.py"),
    }
    commands, envs, identity = _build_pd_launch_spec(tmp_path, engine)
    launch = dict(
        commands=commands,
        envs=envs,
        identity=identity,
        parent=lambda base: _git(tmp_path, "clone", "-q", str(engine), str(base)),
        engine=engine,
        tree=tree,
        commit=commit,
        requests=26,
    )
    trial = SimpleNamespace(
        root=task_root,
        directory=directory,
        path=path,
        plan=plan,
        pending=pending,
        launch=launch,
        ledger=AttemptTransactions(task_root, path, aid, record_checks=True),
        routes=[],
        closures=[],
        measures=[],
        retire_ok=True,
        reject=False,
        unsafe=False,
        unresolved=False,
        reuse=False,
        cleanup=True,
    )

    class Proxy:
        def __init__(self, loaded):
            self.loaded = loaded
            self.service_id = uuid4().hex
            self.directory = task_root / self.service_id
            self.reused = trial.reuse and loaded["revision"] == commit
            self.service_receipt = self.directory / "service.json"
            (self.directory / "service").mkdir(parents=True)
            (self.directory / "service-decode").mkdir(parents=True)
            self.log = self.directory / "service-decode/stderr.log"
            self.log.write_text("prior decode log\n")

        def open(
            self,
            workspace,
            argv,
            env,
            expected,
            pending_req,
            end,
            close,
            evidence,
            *,
            launch,
            attempt,
            on_launch_rejected,
        ):
            assert attempt == (task_root, path)
            trial.routes.append(launch)
            trial.service_log = self.log
            if launch["cold"]:
                assert pending_req["box_delta"] is None
                evidence["cold_loaded"] = True
            elif pending_req["role"] == "reference":
                assert pending_req["box_delta"] is None and self.loaded["revision"] == commit
                evidence.update(_pd_record(trial.ledger, "evaluation_reset", "reset_state"))
            else:
                assert pending_req["box_delta"]["base_hashes"].keys() == {
                    "vllm_ascend.operations"
                }
                if trial.unresolved:
                    cmd = SimpleNamespace(
                        operation="install", operation_id=uuid4().hex, transaction_id=uuid4().hex
                    )
                    trial.ledger("dispatch", cmd, None)
                if trial.reject or trial.unsafe or trial.unresolved:
                    evidence.update(
                        restart_required=not trial.unsafe, fallback_reason="install_rejected"
                    )
                    raise native.BoxSearchError("rejected")
                evidence.update(_pd_record(trial.ledger, "install", "install"))
                evidence.update(_pd_record(trial.ledger, "evaluation_reset", "reset_state"))
                evidence.update(_pd_record(trial.ledger, "check", "check"))
                evidence["measurement_instrumentation"] = [
                    {
                        "side": w["side"],
                        "rank": w["rank"],
                        "pid": w["pid"],
                        "enabled": False,
                    }
                    for w in _pd_workers()
                ]
            workers = _pd_workers()
            trial.ledger.retain_witness(
                workers,
                evidence,
                restart={
                    "pid": 99,
                    "tree": self.loaded["revision"],
                    "launch_route": {},
                    "zygote": {},
                }
                if launch["cold"]
                else None,
            )
            self.service_receipt.write_text(
                json.dumps(
                    {
                        "owner_pid": 99,
                        "loaded_revision": self.loaded["revision"],
                        "loaded_root": self.loaded["source_repo"],
                        "endpoint": "http://127.0.0.1:21000",
                        "pd_side_urls": {
                            "prefill": "http://127.0.0.1:21001",
                            "decode": "http://127.0.0.1:21002",
                        },
                        "pd_pids": {"prefill": 99, "decode": 199, "proxy": 299},
                        "pd_proxy": {
                            "mode": "box_pd_proxy",
                            "implementation": "inferrsi.box.repos.vllm_common.pd_proxy.PDProxy",
                            "sha256": "c" * 64,
                            "concurrency_model": "threading_http_server_backlog_128",
                        },
                        "pd_kv_ports": {"prefill": 34610, "decode": 34630},
                        "boot_workers": workers,
                    }
                )
            )
            return SimpleNamespace(pid=99, poll=lambda: None), {}

        def begin_stage(self, stage, deadline, *, requests):
            trial.measures.append((stage, requests))
            return ("scope",)

        def finish_stage(self, scope, outcome, deadline, definition):
            assert scope == ("scope",)
            definition["box_request_audit"] = {"verified": outcome["status"] == "completed"}

        def settle_round(self, evidence, *, keep):
            assert keep is False
            if "install" in evidence:
                evidence.update(_pd_record(trial.ledger, "uninstall", "uninstall"))
            evidence.update(_pd_record(trial.ledger, "idle_reset", "reset_state"))

    def acquire(
        root, plan_arg, loaded, profile, lease, formal, caller_lock_path, idle_timeout_seconds
    ):
        assert formal
        assert profile.lease_devices == ("npu-4", "npu-5", "npu-6", "npu-7")
        assert caller_lock_path == path + "/.runtime-worker.lock"
        assert plan_arg["evaluation_settings"]["box_zygote"] == {"enabled": False}
        assert resident._reconstruct_spec("packaged_pd_graph", asdict(profile)) == profile
        return Proxy(loaded), {}

    def finish(root, proxy, owner, *, keep_alive):
        trial.closures.append(keep_alive)
        return {
            "state": "idle_ready" if keep_alive else "absent",
            "cleanup_verified": trial.cleanup,
        }

    monkeypatch.setattr(resident, "verify_and_acquire_resident", acquire)
    monkeypatch.setattr(resident, "finish_resident_batch", finish)
    monkeypatch.setattr(resident, "retire_resident_box", lambda *a, **kw: trial.retire_ok)
    return trial


def test_pd_graph_profile_validation_and_resident_roundtrip(pd_target):
    launch = pd_target.launch
    spec = native.pd_graph_profile(
        launch["commands"],
        launch["envs"],
        launch["identity"],
        policy_digest="a" * 64,
        protocol_digest="b" * 64,
    )
    assert spec.lease_devices == ("npu-4", "npu-5", "npu-6", "npu-7")
    assert spec.device == "npu-4"
    assert spec.rebuild == ("recapture",)
    assert spec.release_old is True
    assert spec.native_serve["pd"]["prefill"]["devices"] == [4, 5]
    assert spec.native_serve["pd"]["decode"]["devices"] == [6, 7]
    assert spec.native_serve["pd"]["prefill"]["prefix_caching"] is True
    assert spec.native_serve["pd"]["decode"]["prefix_caching"] is False
    assert spec.native_serve["pd"]["decode"]["enforce_eager"] is False
    assert spec.native_serve["pd"]["idle_hbm_tolerance_mb"] == int(
        native.DEFAULT_HBM_TOLERANCE_MB
    )
    assert len(spec.workload_input["prompt"].split()) > 1024
    assert resident._reconstruct_spec("packaged_pd_graph", asdict(spec)) == spec

    bad_decode_args = list(launch["identity"]["decode_serve_args"])
    bad_decode_args.remove("--no-enable-prefix-caching")
    bad_cmds = {
        **launch["commands"],
        "decode": launch["commands"]["decode"][:7] + bad_decode_args,
    }
    with pytest.raises(ValueError, match="non-eager mode without prefix caching"):
        native.pd_graph_profile(
            bad_cmds,
            launch["envs"],
            {**launch["identity"], "decode_serve_args": bad_decode_args},
            policy_digest="a" * 64,
            protocol_digest="b" * 64,
        )


@pytest.mark.parametrize("reuse", [False, True])
def test_native_pd_round_hot_patch_reuse_and_tx_verification(pd_target, reuse):
    pd_target.reuse = reuse
    with ExitStack() as stack:
        box = native.NativePDRound(
            pd_target.root, pd_target.directory, pd_target.plan, pd_target.pending,
            trial_stack=stack,
        )
        with box.open(**pd_target.launch) as live:
            assert live["endpoint"] == "http://127.0.0.1:21000"
            assert live["pd_side_urls"] == {
                "prefill": "http://127.0.0.1:21001",
                "decode": "http://127.0.0.1:21002",
            }
            assert live["pd_pids"] == {"prefill": 99, "decode": 199, "proxy": 299}
            assert "receipt" not in live
    proof = live["receipt"]
    assert proof["mode"] == "hot_patch"
    assert proof["adapter"] == "ascend_pd_decode"
    assert proof["routes"][0]["resident_reused"] is reuse
    assert pd_target.measures == [("measure-benchmark", 26)]
    assert pd_target.closures == [True]
    files = packaged.verify_transactions(pd_target.root, pd_target.directory, proof)
    assert len(files) == 11 and "box-witness.json" in files
    tampered = pd_target.directory / next(iter(files))
    tampered.write_bytes(tampered.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        packaged.verify_transactions(pd_target.root, pd_target.directory, proof)


def test_native_pd_round_kv_transfer_edit_falls_back_to_cold_under_auto(pd_target):
    engine = pd_target.launch["engine"]
    (engine / "vllm_ascend/distributed/kv_transfer/mooncake.py").write_text("VALUE = 2\n")
    _git(engine, "add", ".")
    pd_target.launch["tree"] = _git(engine, "write-tree")

    with ExitStack() as stack:
        box = native.NativePDRound(
            pd_target.root, pd_target.directory, pd_target.plan, pd_target.pending,
            trial_stack=stack,
        )
        with box.open(**pd_target.launch) as live:
            assert live is None
    proof = json.loads((pd_target.directory / "box-execution.json").read_bytes())
    assert proof["mode"] == "cold"
    assert proof["cleanup_verified"] is True
    assert proof["lease_devices"] == ["npu-4", "npu-5", "npu-6", "npu-7"]
    assert pd_target.routes == []


@pytest.mark.parametrize("box_mode", ["auto", "on"])
def test_native_pd_round_rejected_hot_patch_routes_by_policy(pd_target, box_mode):
    pd_target.reject = True
    pd_target.plan["round_execution"]["box"] = box_mode
    with ExitStack() as stack:
        box = native.NativePDRound(
            pd_target.root, pd_target.directory, pd_target.plan, pd_target.pending,
            trial_stack=stack,
        )
        with box.open(**pd_target.launch) as live:
            if box_mode == "auto":
                assert live is None
            else:
                assert live is not None
                assert live["process"].pid == 99
    proof = json.loads((pd_target.directory / "box-execution.json").read_bytes())
    if box_mode == "auto":
        assert proof["mode"] == "cold"
        assert proof["reason"] == "install_rejected"
        assert proof["cleanup_verified"] is True
        assert len(pd_target.routes) == 1
    else:
        assert proof["mode"] == "cold_restart"
        assert proof["cleanup_verified"] is True
        assert len(pd_target.routes) == 2
        assert "box-witness.json" in packaged.verify_transactions(
            pd_target.root, pd_target.directory, proof
        )


@pytest.mark.parametrize("box_mode", ["auto", "on"])
def test_native_pd_round_retire_for_cold_for_native_cpp(pd_target, box_mode):
    pd_target.plan["round_execution"]["box"] = box_mode
    with ExitStack() as stack:
        box = native.NativePDRound(
            pd_target.root, pd_target.directory, pd_target.plan, pd_target.pending,
            trial_stack=stack,
        )
        if box_mode == "on":
            with pytest.raises(native.BoxSearchError, match="native_rebuild_required"):
                box.retire_for_cold(reason="native_rebuild_required")
            return
        box.retire_for_cold(reason="native_rebuild_required")
    proof = json.loads((pd_target.directory / "box-execution.json").read_bytes())
    assert proof["mode"] == "cold"
    assert proof["reason"] == "native_rebuild_required"
    assert proof["cleanup_verified"] is True


@pytest.mark.parametrize("field", ["unsafe", "unresolved", "cleanup", "retire_ok"])
def test_native_pd_round_uncertain_state_fails_closed(pd_target, field):
    pd_target.reject = True
    setattr(pd_target, field, not getattr(pd_target, field))
    with ExitStack() as stack:
        box = native.NativePDRound(
            pd_target.root, pd_target.directory, pd_target.plan, pd_target.pending,
            trial_stack=stack,
        )
        with pytest.raises(native.BoxSearchError), box.open(**pd_target.launch):
            pytest.fail("unsafe PD admission must fail closed")
    assert pd_target.measures == []


def test_managed_pd_search_activate_reference_and_receipt_fields(pd_target):
    launch = pd_target.launch
    spec = native.pd_graph_profile(
        launch["commands"],
        launch["envs"],
        launch["identity"],
        policy_digest="a" * 64,
        protocol_digest="b" * 64,
    )
    service = ManagedPDSearch(
        pd_target.directory, spec, {"sampling": {"stage_timeout_seconds": 30}}, None
    )
    service.formal = True
    service.end = time.monotonic() + 30
    service._load_parent(launch["engine"], launch["commit"])
    p_workers = [{"pid": 100 + i, "rank": i, "device": f"npu:{i}"} for i in range(2)]
    d_workers = [{"pid": 200 + i, "rank": i, "device": f"npu:{i}"} for i in range(2)]
    serving_calls = []
    service._lab = SimpleNamespace(
        sides={
            "prefill": SimpleNamespace(
                _process=SimpleNamespace(pid=900),
                startup={"workers": p_workers},
                config=SimpleNamespace(engine_args={"kv_transfer_config": {"kv_port": 34610}}),
            ),
            "decode": SimpleNamespace(
                _process=SimpleNamespace(pid=901),
                startup={"workers": d_workers},
                config=SimpleNamespace(engine_args={"kv_transfer_config": {"kv_port": 34630}}),
            ),
        },
        side_urls={"prefill": "http://127.0.0.1:22001", "decode": "http://127.0.0.1:22002"},
        open_cold_serving=lambda deadline, *, open_stage=True: serving_calls.append(open_stage),
    )
    participants = {
        f"prefill/workers/rank0:{w['rank']}": dict(w) for w in p_workers
    } | {
        f"decode/workers/rank0:{w['rank']}": dict(w) for w in d_workers
    }
    reset = {
        "identity": asdict(service.start_identity),
        "operation_id": uuid4().hex,
        "transaction_id": uuid4().hex,
        "phase": "committed",
        "code": "ok",
        "operation": "reset_state",
        "details": {"source_hashes": {}, "patch_stack": [], "participants": participants},
    }
    service.box = SimpleNamespace(
        identity=service.start_identity, isolated=False, reset=lambda _: reset
    )
    pending = {"parent": {"revision": launch["commit"]}, "box_delta": None}
    evidence = {}
    service._activate_reference(pending, evidence)
    assert serving_calls == [False]
    assert len(evidence["workers"]) == 4
    extra_receipt = service._extra_service_receipt()
    assert extra_receipt["pd_side_urls"] == service._lab.side_urls
    assert extra_receipt["pd_pids"]["prefill"] == 900
    assert extra_receipt["pd_pids"]["decode"] == 901
    assert extra_receipt["pd_proxy"]["mode"] == "box_pd_proxy"
    assert len(extra_receipt["pd_proxy"]["sha256"]) == 64
    assert extra_receipt["pd_proxy"]["concurrency_model"] == "threading_http_server_backlog_128"
    assert extra_receipt["pd_kv_ports"] == {"prefill": 34610, "decode": 34630}
    assert len(service._boot_workers()) == 4

    participants["decode/workers/rank0:1"]["pid"] += 1
    with pytest.raises(native.BoxSearchError, match="worker ranks"):
        service._activate_reference(pending, {})
    service._scratch.cleanup()


def test_pd_decode_profile_predicate_worker_matching_and_reference_stage(pd_target):
    policy = {"adapter": "ascend_pd_decode", "box": "auto"}
    plan = {
        "task_source": "benchmark",
        "round_execution": policy,
        "evaluation_settings": {
            "decode_profile": "pd-decode-span-v1",
            "decode_device_count": 2,
        },
    }
    assert _profile_child.resident_pd_decode(plan)
    assert not _profile_child.resident_pd_decode({**plan, "evaluation_settings": {}})
    assert not _profile_child.resident_pd_decode({**plan, "task_source": "project"})
    for update in ({"box": "off"}, {"ineligible_reason": "lease"}, {"adapter": "ascend_ttft"}):
        assert not _profile_child.resident_pd_decode(
            {**plan, "round_execution": {**policy, **update}}
        )

    workers = _pd_workers()
    assert ascend._matches_pd_decode_workers(
        {"a": (0, 200), "b": (1, 201)}, workers, [6, 7]
    )
    assert ascend._matches_pd_decode_workers(
        {"a": (6, 200), "b": (7, 201)}, workers, [6, 7]
    )
    assert ascend._matches_pd_decode_workers(
        {"a": (6, 200), "b": (7, 201)},
        workers,
        [2, 3],
        env={"ASCEND_VISIBLE_DEVICES": "4,5,6,7"},
    )
    assert not ascend._matches_pd_decode_workers(
        {"a": (6, 201), "b": (7, 200)},
        workers,
        [2, 3],
        env={"ASCEND_VISIBLE_DEVICES": "4,5,6,7"},
    )
    assert not ascend._matches_pd_decode_workers(
        {"a": (0, 201), "b": (1, 200)}, workers, [6, 7]
    )
    assert not ascend._matches_pd_decode_workers(
        {"a": (6, 100), "b": (7, 101)}, workers, [6, 7]
    )

    events = []

    @contextmanager
    def capture(proxy, stage, end):
        assert stage == "scope"
        events.append("start")
        yield
        events.append("stop")

    pd_target.launch["tree"] = _git(pd_target.launch["engine"], "rev-parse", "HEAD^{tree}")
    with ExitStack() as stack:
        box = native.NativePDRound(
            pd_target.root,
            pd_target.directory,
            pd_target.plan,
            pd_target.pending,
            trial_stack=stack,
            capture=capture,
        )
        with box.open(**{**pd_target.launch, "requests": 17}) as live:
            with live["profile_capture"]:
                events.append("cohort")
    proof = live["receipt"]
    assert proof["mode"] == "reference"
    assert events == ["start", "cohort", "stop"]
    assert pd_target.measures == [("profile-active", 17)]
    assert len(packaged.verify_transactions(pd_target.root, pd_target.directory, proof)) == 5


def test_qwen4_pd_decode_verify_box_and_tamper_rejection(tmp_path):
    opt = runpy.run_path(str(TASK_DIR / "optimization.py"))
    output = tmp_path / "measurement"
    (output / "candidate").mkdir(parents=True)
    candidate = tmp_path / "candidate.py"
    candidate.write_text("'diff --git a/vllm_ascend/op.py b/vllm_ascend/op.py\\n'\n")
    (output / "candidate/result.json").write_text(
        json.dumps(
            {
                "warmups": [{} for _ in range(4)],
                "quality_probe": {"requests": [{} for _ in range(6)]},
                "cohorts": [{"requests": [{} for _ in range(16)]}],
            }
        )
    )
    workers = _pd_workers()
    active_ident = {"instance_id": "inst-1", "generation": 3, "activation_id": "act-1"}
    handoff_ident = {"instance_id": "inst-1", "generation": 5, "activation_id": "act-5"}
    (tmp_path / "attempt-1").mkdir()
    ledger = AttemptTransactions(tmp_path, "attempt-1", uuid4().hex, record_checks=True)
    evidence = {
        **_pd_record(ledger, "install", "install", identity=active_ident),
        **_pd_record(ledger, "evaluation_reset", "reset_state", identity=active_ident),
        **_pd_record(ledger, "check", "check", identity=active_ident),
        **_pd_record(ledger, "uninstall", "uninstall", identity=handoff_ident),
        **_pd_record(ledger, "idle_reset", "reset_state", identity=handoff_ident),
        "activation": {
            "revision": "b" * 40,
            "loaded_revision": "a" * 40,
            "identity": active_ident,
            "modules": {"vllm_ascend.operations": "a" * 64},
        },
        "runtime_targets": {"vllm_ascend.operations": ["decode_step"]},
        "measurement_instrumentation": [
            {
                "side": w["side"],
                "rank": w["rank"],
                "pid": w["pid"],
                "enabled": False,
                "identity": active_ident,
            }
            for w in workers
        ],
        "source_before": {},
        "source_after": {},
        "handoff": {
            "retained": False,
            "revision": "a" * 40,
            "patch_stack": [],
            "identity": handoff_ident,
        },
    }
    proof = {
        "version": 1,
        "adapter": "ascend_pd_decode",
        "mode": "hot_patch",
        "cleanup_verified": True,
        "pid": 900,
        "candidate_sha256": sha256(candidate),
        "tree": "b" * 40,
        "commit": "a" * 40,
        "requests": 26,
        "routes": [
            {
                "mode": "hot_patch",
                "pid": 900,
                "cleanup_verified": True,
                "disposition": "idle_ready",
                "workers": workers,
                "audit": {
                    "verified": True,
                    "requests_required": 26,
                    "completed_requests_delta": 26,
                    "activation_id": "act-1",
                    "metrics_delta": None,
                },
                "evidence": evidence,
            }
        ],
    }
    box_path = output / "box-receipt.json"
    box_path.write_text(json.dumps(proof))
    identity = {
        "service_lifetime": "box",
        "proxy_mode": "box_pd_proxy",
        "proxy_implementation": "inferrsi.box.repos.vllm_common.pd_proxy.PDProxy",
        "box_proxy_sha256": "c" * 64,
        "proxy_concurrency_model": "threading_http_server_backlog_128",
        "proxy_workers": None,
        "devices": 4,
        "prefill_devices": 2,
        "decode_devices": 2,
        "launch_pids": {"prefill": 900, "decode": 901, "proxy": 902},
    }
    policy = {
        "profile": "a2-box",
        "baseline_vllm_ascend_commit": "a" * 40,
        "concurrencies": [16],
    }
    receipt = {"schema_version": 2, "box_sha256": sha256(box_path)}

    opt["_verify_box"](output, proof, receipt, candidate, identity, policy, "b" * 40)

    bad_proof = json.loads(json.dumps(proof))
    bad_proof["routes"][0]["evidence"]["check"]["details"]["kv_handoff_witness"] = []
    box_path.write_text(json.dumps(bad_proof))
    receipt["box_sha256"] = sha256(box_path)
    with pytest.raises(ValueError, match="activation and rollback"):
        opt["_verify_box"](output, bad_proof, receipt, candidate, identity, policy, "b" * 40)

    bad_instr = json.loads(json.dumps(proof))
    bad_instr["routes"][0]["evidence"]["measurement_instrumentation"][0]["enabled"] = True
    box_path.write_text(json.dumps(bad_instr))
    receipt["box_sha256"] = sha256(box_path)
    with pytest.raises(ValueError, match="activation and rollback"):
        opt["_verify_box"](output, bad_instr, receipt, candidate, identity, policy, "b" * 40)

    bad_graphs = json.loads(json.dumps(proof))
    del bad_graphs["routes"][0]["evidence"]["install"]["details"]["participants"][
        "decode/workers/rank0:0"
    ]["graphs"]["managed_graphs"]["speculator_decode"]
    box_path.write_text(json.dumps(bad_graphs))
    receipt["box_sha256"] = sha256(box_path)
    with pytest.raises(ValueError, match="MTP graph recapture"):
        opt["_verify_box"](output, bad_graphs, receipt, candidate, identity, policy, "b" * 40)


def test_cold_and_diagnostic_device_lease_rejects_mismatched_explicit_role_devices(
    pd_target, tmp_path, monkeypatch
):
    pd_target.plan["evaluation_settings"]["prefill_devices"] = "0,1"
    pd_target.plan["evaluation_settings"]["decode_devices"] = "2,3"

    with pytest.raises(ValueError, match="do not map cleanly"):
        native._cold_devices(pd_target.plan["evaluation_settings"])

    with ExitStack() as stack:
        box = native.NativePDRound(
            pd_target.root, pd_target.directory, pd_target.plan, pd_target.pending,
            trial_stack=stack,
        )
        with pytest.raises(ValueError, match="do not map cleanly"):
            box.retire_for_cold(
                reason="native_rebuild_required",
                prefill_devices="0,1",
                decode_devices="2,3",
            )

    with pytest.raises(ValueError, match="do not map cleanly"):
        with native.cold_launch(
            pd_target.directory, pd_target.plan, pd_target.pending, mode="independent_final"
        ):
            pytest.fail("cold_launch must reject mismatched explicit role devices")

    launcher = runpy.run_path(str(TASK_DIR / "baseline.py"))
    with pytest.raises(ValueError, match="partition ASCEND_RT_VISIBLE_DEVICES"):
        launcher["resolve_pd_visible_devices"](
            2,
            2,
            {"ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7"},
            prefill_devices="0,1",
            decode_devices="2,3",
        )

    pd_target.plan["evaluation_settings"]["prefill_devices"] = "6,7"
    pd_target.plan["evaluation_settings"]["decode_devices"] = "4,5"
    assert native._cold_devices(pd_target.plan["evaluation_settings"]) == (
        "npu-6",
        "npu-7",
        "npu-4",
        "npu-5",
    )
    cmds, envs, ident = _build_pd_launch_spec(
        tmp_path,
        pd_target.launch["engine"],
        prefill_devices="6,7",
        decode_devices="4,5",
    )
    profile = native.pd_graph_profile(
        cmds, envs, ident, policy_digest="a" * 64, protocol_digest="b" * 64
    )
    assert profile.lease_devices == ("npu-6", "npu-7", "npu-4", "npu-5")

    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "4,5,6,7")
    pd_target.plan["evaluation_settings"]["prefill_devices"] = "0,1"
    pd_target.plan["evaluation_settings"]["decode_devices"] = "2,3"

    monkeypatch.setattr(
        native, "discover_ascend_container_devices", lambda: (0, 1, 2, 3, 4, 5, 6, 7)
    )
    with pytest.raises(ValueError, match="do not map cleanly"):
        native._cold_devices(pd_target.plan["evaluation_settings"])
    with pytest.raises(ValueError, match="do not map cleanly"):
        with native.cold_launch(
            pd_target.directory, pd_target.plan, pd_target.pending, mode="independent_final"
        ):
            pytest.fail("8-card host with ASCEND_VISIBLE_DEVICES=4..7 and P=0,1/D=2,3 must reject")

    monkeypatch.setattr(native, "discover_ascend_container_devices", lambda: (4, 5, 6, 7))
    assert native._cold_devices(pd_target.plan["evaluation_settings"]) == (
        "npu-4",
        "npu-5",
        "npu-6",
        "npu-7",
    )
    with native.cold_launch(
        pd_target.directory, pd_target.plan, pd_target.pending, mode="independent_final"
    ):
        pass
    final_proof = json.loads((pd_target.directory / "box-execution.json").read_bytes())
    assert final_proof["mode"] == "independent_final"
    assert final_proof["lease_devices"] == ["npu-4", "npu-5", "npu-6", "npu-7"]


@pytest.mark.parametrize(
    "scenario", ["success", "startup_failed", "audit_mismatch", "cleanup_unconfirmed"]
)
def test_measure_pd_box_baseline_cli_lifecycle_and_lease_cleanup(
    pd_target, tmp_path, monkeypatch, capsys, scenario
):
    from inferrsi.harness.executor.device_lease import DeviceLease
    from inferrsi.harness.executor.serving import pd_search as pd_search_mod

    prepared = tmp_path / "prep-box-cli"
    prepared.mkdir()
    repo = pd_target.launch["engine"]
    commit = pd_target.launch["commit"]
    model = tmp_path / "model-box-cli"
    model.mkdir()
    out_trial = tmp_path / f"trial-{scenario}"
    out_ident = tmp_path / f"ident-{scenario}.json"
    cmds, envs, base_ident = _build_pd_launch_spec(tmp_path, repo)

    (prepared / "task.json").write_bytes((TASK_DIR / "task.json").read_bytes())
    (prepared / "policy.json").write_text(
        json.dumps({"profile": "a2-box", "baseline_vllm_ascend_commit": commit}),
        encoding="utf-8",
    )
    (prepared / "baseline.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        f"_CMDS = {cmds!r}\n"
        f"_ENVS = {envs!r}\n"
        f"_IDENT = {base_ident!r}\n"
        "def build_launch_spec(**kwargs):\n"
        "    return dict(_CMDS), dict(_ENVS), dict(_IDENT)\n"
        "def probe_models_endpoint(url, model, timeout=10.0):\n"
        "    return {'models_url': url, 'http_status': 200, 'served_model_id': model,\n"
        "            'reported_max_model_len': 524288, 'models_response_sha256': '1' * 64}\n"
        "def probe_proxy_healthcheck(url, timeout=10.0):\n"
        "    return {'healthcheck_url': url, 'http_status': 200, 'status': 'ok',\n"
        "            'prefill_instances': 1, 'decode_instances': 1,\n"
        "            'healthcheck_response_sha256': '2' * 64}\n"
        "class _Srv:\n"
        "    def shutdown(self): pass\n"
        "    def server_close(self): pass\n"
        "class _Thr:\n"
        "    def join(self, timeout=5.0): pass\n"
        "def _start_session_attestation_server(**kwargs):\n"
        "    return _Srv(), _Thr(), 'http://127.0.0.1:29999/session'\n"
        "def _utc_now():\n"
        "    return '2027-01-01T00:00:01Z'\n"
        "def _write_json_atomic_new(path, payload):\n"
        "    Path(path).write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (prepared / "benchmark.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        f"_COMMIT = {commit!r}\n"
        "def load_prepared(p):\n"
        "    return ({'profile': 'a2-box', 'baseline_vllm_ascend_commit': _COMMIT,\n"
        "             'image_digest': 'sha256:' + '0' * 64, 'warmup_requests': 1,\n"
        "             'concurrencies': [2], 'requests_per_concurrency': 2},\n"
        "            [{'id': 'q0'}], 'a' * 64)\n"
        "def _checkout_and_patch(repo, commit, patch, dst):\n"
        "    Path(dst).mkdir(parents=True, exist_ok=True)\n"
        "    return 'b' * 40, ''\n"
        "def _stage_gitignored_build_artifacts(repo, dst):\n"
        "    return 'c' * 64, ()\n"
        "def _pick_distinct_ports(host, req):\n"
        "    return {'proxy_port': 19510, 'prefill_port': 19511, 'decode_port': 19513,\n"
        "            'prefill_kv_port': 34610, 'decode_kv_port': 34630}\n"
        "def collect(prepared, output, **kwargs):\n"
        "    Path(output).mkdir(parents=True, exist_ok=True)\n"
        "    (Path(output) / 'result.json').write_text(json.dumps({'status': 'collected'}))\n"
        "    return {'status': 'collected'}\n"
        "def verify_baseline(prepared, trial, identity):\n"
        "    ident = json.loads(Path(identity).read_bytes())\n"
        "    return {'status': 'verified', 'proxy_mode': ident['proxy_mode'],\n"
        "            'service_lifetime': ident['service_lifetime'],\n"
        "            'proxy_workers': ident['proxy_workers']}\n",
        encoding="utf-8",
    )

    events = {"closed": 0, "close_external_called": False, "verify_called": 0}

    class FakeManagedPD:
        def __init__(self, directory, profile, settings, manager, **kwargs):
            self.directory = Path(directory)
            self.service_receipt = self.directory / "service-endpoint.json"
            self.service_id = None
            self.formal = False
            self.cleanup_verified = None
            self.cleanup_error = None
            self._close_external = None
            self._started = False

        def open(
            self, workspace, argv, env, expected, pending, deadline, close_external,
            evidence, *, on_launch_rejected, launch, attempt,
        ):
            assert callable(close_external)
            self._close_external = close_external
            if scenario == "startup_failed":
                raise native.BoxSearchError("simulated boot failure")
            self._started = True
            self.service_receipt.write_text(
                json.dumps(
                    {
                        "endpoint": "http://127.0.0.1:21000",
                        "pd_side_urls": {
                            "prefill": "http://127.0.0.1:21001",
                            "decode": "http://127.0.0.1:21002",
                        },
                        "pd_pids": {
                            "prefill": os.getpid(),
                            "decode": os.getpid(),
                            "proxy": os.getpid(),
                        },
                        "pd_proxy": {
                            "mode": "box_pd_proxy",
                            "implementation": "inferrsi.box.repos.vllm_common.pd_proxy.PDProxy",
                            "sha256": "d" * 64,
                            "concurrency_model": "threading_http_server_backlog_128",
                        },
                        "pd_kv_ports": {"prefill": 34610, "decode": 34630},
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(pid=os.getpid(), poll=lambda: None), {
                "started_at": time.time()
            }

        def begin_stage(self, stage, deadline, *, requests):
            assert stage == "measure-baseline" and requests == 4
            return ("scope",)

        def finish_stage(self, scope, outcome, deadline, definition):
            assert scope == ("scope",) and outcome["status"] == "completed"
            completed_count = 3 if scenario == "audit_mismatch" else 4
            definition["box_request_audit"] = {
                "verified": completed_count == 4,
                "requests_required": 4,
                "completed_requests_delta": completed_count,
                "metrics_delta": None,
            }

        def close(self):
            events["closed"] += 1
            if self.formal and self._started:
                events["close_external_called"] = self._close_external() is True
            if scenario == "cleanup_unconfirmed":
                self.cleanup_verified = False
                self.cleanup_error = "simulated domain_empty failure"
                return False
            self.cleanup_verified = True
            return True

    monkeypatch.setattr(pd_search_mod, "ManagedPDSearch", FakeManagedPD)
    argv = [
        "measure-pd-box-baseline",
        "--prepared", str(prepared),
        "--repo", str(repo),
        "--model-path", str(model),
        "--output-trial", str(out_trial),
        "--output-identity", str(out_ident),
    ]
    lease = DeviceLease(tmp_path / "locks")
    if scenario == "success":
        assert native._cli_main(argv) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "verified"
        assert payload["proxy_mode"] == "box_pd_proxy"
        assert payload["service_lifetime"] == "box"
        assert payload["proxy_workers"] is None
        assert out_trial.is_dir() and out_ident.is_file()
        assert events["closed"] == 1
        assert events["close_external_called"] is True
        for dev in ("npu-4", "npu-5", "npu-6", "npu-7"):
            assert not lease._marker(dev).exists()
    elif scenario == "startup_failed":
        with pytest.raises(native.BoxSearchError, match="simulated boot failure"):
            native._cli_main(argv)
        assert not out_trial.exists() and not out_ident.exists()
        assert events["closed"] == 1
        for dev in ("npu-4", "npu-5", "npu-6", "npu-7"):
            assert not lease._marker(dev).exists()
    elif scenario == "audit_mismatch":
        with pytest.raises(native.BoxSearchError, match="request audit"):
            native._cli_main(argv)
        assert not out_trial.exists() and not out_ident.exists()
        assert events["closed"] == 1
        assert events["close_external_called"] is True
        for dev in ("npu-4", "npu-5", "npu-6", "npu-7"):
            assert not lease._marker(dev).exists()
    else:
        with pytest.raises(native.BoxSearchError, match="simulated domain_empty failure"):
            native._cli_main(argv)
        assert not out_trial.exists() and not out_ident.exists()
        assert events["closed"] == 1
        assert events["close_external_called"] is True
        for dev in ("npu-4", "npu-5", "npu-6", "npu-7"):
            assert lease._marker(dev).exists()


@pytest.mark.parametrize(
    "conflict", ["both_published", "shared_identity", "shared_trial", "lock_held"]
)
def test_measure_pd_box_baseline_publish_conflict_preserves_existing_baseline(
    pd_target, tmp_path, monkeypatch, conflict
):
    from inferrsi.harness.executor.serving import pd_search as pd_search_mod
    from inferrsi.harness.records.artifact_primitives import file_lock

    prepared = tmp_path / f"prep-conflict-{conflict}"
    prepared.mkdir()
    repo = pd_target.launch["engine"]
    commit = pd_target.launch["commit"]
    model = tmp_path / f"model-conflict-{conflict}"
    model.mkdir()
    out_trial = tmp_path / f"trial-{conflict}"
    out_ident = tmp_path / f"ident-{conflict}.json"
    cmds, envs, base_ident = _build_pd_launch_spec(tmp_path, repo)

    (prepared / "task.json").write_bytes((TASK_DIR / "task.json").read_bytes())
    (prepared / "policy.json").write_text(
        json.dumps({"profile": "a2-box", "baseline_vllm_ascend_commit": commit}),
        encoding="utf-8",
    )
    (prepared / "baseline.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        f"_CMDS = {cmds!r}\n"
        f"_ENVS = {envs!r}\n"
        f"_IDENT = {base_ident!r}\n"
        "def build_launch_spec(**kwargs):\n"
        "    return dict(_CMDS), dict(_ENVS), dict(_IDENT)\n"
        "def probe_models_endpoint(url, model, timeout=10.0):\n"
        "    return {'models_url': url, 'http_status': 200, 'served_model_id': model,\n"
        "            'reported_max_model_len': 524288, 'models_response_sha256': '1' * 64}\n"
        "def probe_proxy_healthcheck(url, timeout=10.0):\n"
        "    return {'healthcheck_url': url, 'http_status': 200, 'status': 'ok',\n"
        "            'prefill_instances': 1, 'decode_instances': 1,\n"
        "            'healthcheck_response_sha256': '2' * 64}\n"
        "class _Srv:\n"
        "    def shutdown(self): pass\n"
        "    def server_close(self): pass\n"
        "class _Thr:\n"
        "    def join(self, timeout=5.0): pass\n"
        "def _start_session_attestation_server(**kwargs):\n"
        "    return _Srv(), _Thr(), 'http://127.0.0.1:29999/session'\n"
        "def _utc_now():\n"
        "    return '2027-01-01T00:00:01Z'\n"
        "def _write_json_atomic_new(path, payload):\n"
        "    Path(path).write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (prepared / "benchmark.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        f"_COMMIT = {commit!r}\n"
        f"_CONFLICT = {conflict!r}\n"
        f"_OUT_TRIAL = {str(out_trial)!r}\n"
        f"_OUT_IDENT = {str(out_ident)!r}\n"
        "def load_prepared(p):\n"
        "    return ({'profile': 'a2-box', 'baseline_vllm_ascend_commit': _COMMIT,\n"
        "             'image_digest': 'sha256:' + '0' * 64, 'warmup_requests': 1,\n"
        "             'concurrencies': [2], 'requests_per_concurrency': 2},\n"
        "            [{'id': 'q0'}], 'a' * 64)\n"
        "def _checkout_and_patch(repo, commit, patch, dst):\n"
        "    Path(dst).mkdir(parents=True, exist_ok=True)\n"
        "    return 'b' * 40, ''\n"
        "def _stage_gitignored_build_artifacts(repo, dst):\n"
        "    return 'c' * 64, ()\n"
        "def _pick_distinct_ports(host, req):\n"
        "    return {'proxy_port': 19510, 'prefill_port': 19511, 'decode_port': 19513,\n"
        "            'prefill_kv_port': 34610, 'decode_kv_port': 34630}\n"
        "def collect(prepared, output, **kwargs):\n"
        "    Path(output).mkdir(parents=True, exist_ok=True)\n"
        "    (Path(output) / 'result.json').write_text(json.dumps({'status': 'collected'}))\n"
        "    return {'status': 'collected'}\n"
        "def verify_baseline(prepared, trial, identity):\n"
        "    if _CONFLICT in ('both_published', 'shared_trial'):\n"
        "        Path(_OUT_TRIAL).mkdir(parents=True, exist_ok=True)\n"
        "        (Path(_OUT_TRIAL) / 'result.json').write_text('winner-trial', encoding='utf-8')\n"
        "    if _CONFLICT in ('both_published', 'shared_identity'):\n"
        "        Path(_OUT_IDENT).write_text('winner-ident', encoding='utf-8')\n"
        "    return {'status': 'verified'}\n",
        encoding="utf-8",
    )

    class FakeManagedPD:
        def __init__(self, directory, profile, settings, manager, **kwargs):
            self.directory = Path(directory)
            self.service_receipt = self.directory / "service-endpoint.json"
            self.service_id = None
            self.formal = False
            self.cleanup_verified = True
            self.cleanup_error = None

        def open(
            self, workspace, argv, env, expected, pending, deadline, close_external,
            evidence, *, on_launch_rejected, launch, attempt,
        ):
            self.service_receipt.write_text(
                json.dumps(
                    {
                        "endpoint": "http://127.0.0.1:21000",
                        "pd_side_urls": {
                            "prefill": "http://127.0.0.1:21001",
                            "decode": "http://127.0.0.1:21002",
                        },
                        "pd_pids": {
                            "prefill": os.getpid(),
                            "decode": os.getpid(),
                            "proxy": os.getpid(),
                        },
                        "pd_proxy": {
                            "mode": "box_pd_proxy",
                            "implementation": "inferrsi.box.repos.vllm_common.pd_proxy.PDProxy",
                            "sha256": "d" * 64,
                            "concurrency_model": "threading_http_server_backlog_128",
                        },
                        "pd_kv_ports": {"prefill": 34610, "decode": 34630},
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(pid=os.getpid(), poll=lambda: None), {
                "started_at": time.time()
            }

        def begin_stage(self, stage, deadline, *, requests):
            return ("scope",)

        def finish_stage(self, scope, outcome, deadline, definition):
            definition["box_request_audit"] = {
                "verified": True,
                "requests_required": 4,
                "completed_requests_delta": 4,
                "metrics_delta": None,
            }

        def close(self):
            return True

    monkeypatch.setattr(pd_search_mod, "ManagedPDSearch", FakeManagedPD)
    with ExitStack() as held:
        if conflict == "lock_held":
            held.enter_context(file_lock(out_ident.parent / f".{out_ident.name}.publish.lock"))
        with pytest.raises(FileExistsError):
            native.measure_pd_box_baseline(
                prepared=prepared,
                repo=repo,
                model_path=model,
                output_trial=out_trial,
                output_identity=out_ident,
            )

    if conflict in ("both_published", "shared_trial"):
        assert (out_trial / "result.json").read_text(encoding="utf-8") == "winner-trial"
    else:
        assert not out_trial.exists()
    if conflict in ("both_published", "shared_identity"):
        assert out_ident.read_text(encoding="utf-8") == "winner-ident"
    else:
        assert not out_ident.exists()


def test_two_round_real_resident_binding_reuses_despite_new_ephemeral_kv_ports(
    pd_target, tmp_path, monkeypatch
):
    from inferrsi.harness.executor.device_lease import DeviceLease

    engine = pd_target.launch["engine"]
    commit = pd_target.launch["commit"]
    base = {"revision": commit, "reference_epoch": 0, "source_repo": str(engine)}
    plan_for_resident = {
        **pd_target.plan,
        "python": "python3",
        "evaluation_prefix": [],
        "evaluation_settings": {
            "sampling": {"stage_timeout_seconds": 60},
            "box_zygote": {"enabled": False},
        },
    }

    cmds1, envs1, ident1 = _build_pd_launch_spec(
        tmp_path, engine, prefill_kv_port=34610, decode_kv_port=34630
    )
    policy_digest1 = native.digest(
        [
            pd_target.plan["round_execution"],
            native._strip_kv_ports_from_serve_args(ident1["prefill_serve_args"]),
            native._strip_kv_ports_from_serve_args(ident1["decode_serve_args"]),
        ]
    )
    protocol_digest = native.digest(
        [pd_target.plan["frozen_files"], pd_target.plan["evaluation_settings"]]
    )
    profile1 = native.pd_graph_profile(
        cmds1, envs1, ident1, policy_digest=policy_digest1, protocol_digest=protocol_digest
    )
    binding1 = resident.resident_binding(pd_target.root, plan_for_resident, base, profile1)
    binding1["purpose"] = "round"

    lease = DeviceLease(tmp_path / "locks")
    resident_dir = pd_target.root / "search/resident-round1"
    resident_dir.mkdir(parents=True)
    receipt_path = resident_dir / "service-endpoint.json"
    receipt_path.write_text("{}", encoding="utf-8")
    owner = {
        "schema_version": resident.RESIDENT_SCHEMA_VERSION,
        "mode": resident.RESIDENT_MODE,
        "state": "idle_ready",
        "path": "search/resident-round1",
        "supervisor_nonce": "nonce-1",
        "supervisor_socket": str(tmp_path / "sup.sock"),
        "service_id": "svc-1",
        "instance_id": "inst-1",
        "lease_id": "lease-1",
        "service_pid": 900,
        "service_pgid": 900,
        "lease_dir": str(lease.directory.resolve()),
        "device": profile1.device,
        "lease_devices": list(profile1.lease_devices),
        "pd_devices": {"prefill": [4, 5], "decode": [6, 7]},
        "pd_kv_ports": {"prefill": 34610, "decode": 34630},
        "patch_stack": [],
        "enrollment_mode": profile1.enrollment_mode,
        "profile_registration": profile1.registration,
        "binding": binding1,
    }
    resident.write_owner_record(pd_target.root, owner)

    cmds2, envs2, ident2 = _build_pd_launch_spec(
        tmp_path, engine, prefill_kv_port=45110, decode_kv_port=45130
    )
    reused_ports = native._reusable_pd_kv_ports(pd_target.root)
    assert reused_ports == {"prefill": 34610, "decode": 34630}
    policy_digest2 = native.digest(
        [
            pd_target.plan["round_execution"],
            native._strip_kv_ports_from_serve_args(ident2["prefill_serve_args"]),
            native._strip_kv_ports_from_serve_args(ident2["decode_serve_args"]),
        ]
    )
    profile2 = native.pd_graph_profile(
        cmds2,
        envs2,
        ident2,
        policy_digest=policy_digest2,
        protocol_digest=protocol_digest,
        reuse_kv_ports=reused_ports,
    )
    binding2 = resident.resident_binding(pd_target.root, plan_for_resident, base, profile2)
    binding2["purpose"] = "round"
    assert policy_digest2 == policy_digest1
    assert profile2.registration == profile1.registration
    assert binding2 == binding1

    monkeypatch.undo()
    monkeypatch.setattr(native, "discover_ascend_container_devices", lambda: (4, 5, 6, 7))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")

    def fake_rpc(_sock, payload, timeout=15.0):
        assert payload["action"] == "verify_and_acquire"
        matched = payload["expected_binding"] == binding1
        return {
            "ok": True,
            "identity_ok": True,
            "nonce": "nonce-1",
            "service_live": True,
            "service_pid": 900,
            "service_pgid": 900,
            "instance_id": "inst-1",
            "lease_id": "lease-1",
            "parent_restored": True,
            "patch_stack": [],
            "binding": binding1,
            "isolated": False,
            "acquired": matched,
            "service_receipt": str(receipt_path),
        }

    monkeypatch.setattr(resident, "_rpc", fake_rpc)
    proxy, busy = resident.verify_and_acquire_resident(
        pd_target.root,
        plan_for_resident,
        base,
        profile2,
        lease,
        idle_timeout_seconds=60.0,
        formal=True,
    )
    assert proxy is not None
    assert proxy.reused is True
    assert busy["state"] == "busy"
    assert busy["pd_kv_ports"] == {"prefill": 34610, "decode": 34630}


def test_pd_proxy_mode_mismatch_fails_closed_in_assess_and_validate_arguments(tmp_path):
    bench = runpy.run_path(str(TASK_DIR / "benchmark.py"))
    opt = runpy.run_path(str(TASK_DIR / "optimization.py"))
    launcher = runpy.run_path(str(TASK_DIR / "baseline.py"))

    repo = tmp_path / "repo"
    (repo / "vllm_ascend").mkdir(parents=True)
    (repo / "vllm_ascend/__init__.py").write_text("", encoding="utf-8")
    proxy_script = repo / PROFILE["proxy"]["script_relpath"]
    proxy_script.parent.mkdir(parents=True, exist_ok=True)
    proxy_script.write_text("# proxy\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    commit = _git(repo, "rev-parse", "HEAD")

    model = tmp_path / "model"
    model.mkdir()
    manifest = json.loads((TASK_DIR / "model-assets.json").read_bytes())
    model_files = []
    for entry in manifest["files"][:1]:
        p = model / entry["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ok")
        model_files.append({"path": entry["path"], "bytes": 2, "sha256": sha256(p)})
    prepared = tmp_path / "prepared"
    bench["prepare"](
        prepared,
        concurrencies=[2],
        requests_per_concurrency=2,
        warmup_requests=1,
        warmup_output_tokens=8,
        profile="a2-box",
        image_digest="sha256:" + "0" * 64,
        baseline_vllm_ascend_commit=commit,
        target_prompt_tokens=256,
        prompt_token_tolerance=64,
        target_output_tokens=16,
        output_token_tolerance=4,
        max_cached_prefix_tokens=32,
        min_external_kv_hit_ratio=0.9,
        tokenizer_mode="whitespace",
        gates={
            "min_improvement_pct": 10.0,
            "max_tpot_regression_pct": 20.0,
            "max_tpot_p95_ms": None,
            "max_ttft_regression_pct": 20.0,
            "min_needle_recall": 1.0,
            "max_repetition_ratio": 0.8,
        },
    )
    _, _, cold_ident = launcher["build_launch_spec"](
        task_root=prepared,
        model_path=str(model),
        host="127.0.0.1",
        proxy_port=19510,
        prefill_port=19511,
        decode_port=19513,
        prefill_kv_port=34610,
        decode_kv_port=34630,
        profile_name="a2-box",
        vllm_ascend_dir=repo,
        verify_mode="none",
        allow_remote_model=False,
        prefill_extra_serve_args=[],
        decode_extra_serve_args=[],
        base_env={"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3", "PATH": "/usr/bin:/bin"},
        image_digest="sha256:" + "0" * 64,
        proxy_workers=2,
        local_ip="127.0.0.1",
    )
    assert cold_ident["proxy_mode"] == "external_script"
    assert cold_ident["proxy_implementation"] == PROFILE["proxy"]["script_relpath"]

    policy, _, _ = bench["load_prepared"](prepared)
    profile_spec = json.loads((prepared / "task.json").read_bytes())["hardware_profiles"]["a2-box"]
    live_base = {
        **cold_ident,
        "launch_mode": "live",
        "launch_session_id": "a" * 32,
        "session_attestation_url": "http://127.0.0.1:29999/session",
        "launch_pids": {"prefill": 11, "decode": 12, "proxy": 13},
        "launch_started_utc": "2027-01-01T00:00:00Z",
        "ready_at_utc": "2027-01-01T00:00:01Z",
        "readiness": {
            "prefill": {
                "models_url": "http://127.0.0.1:19511/v1/models",
                "http_status": 200,
                "served_model_id": "Qwen4-35B-A3B",
                "reported_max_model_len": 524288,
                "models_response_sha256": "1" * 64,
            },
            "decode": {
                "models_url": "http://127.0.0.1:19513/v1/models",
                "http_status": 200,
                "served_model_id": "Qwen4-35B-A3B",
                "reported_max_model_len": 524288,
                "models_response_sha256": "2" * 64,
            },
            "proxy": {
                "models_url": "http://127.0.0.1:19510/v1/models",
                "http_status": 200,
                "served_model_id": "Qwen4-35B-A3B",
                "reported_max_model_len": 524288,
                "models_response_sha256": "3" * 64,
                "healthcheck": {
                    "healthcheck_url": "http://127.0.0.1:19510/healthcheck",
                    "http_status": 200,
                    "status": "ok",
                    "prefill_instances": 1,
                    "decode_instances": 1,
                    "healthcheck_response_sha256": "4" * 64,
                },
            },
        },
    }
    ext_path = tmp_path / "ext-ident.json"
    ext_path.write_text(json.dumps(live_base), encoding="utf-8")
    v_ext = bench["_verify_identity"](ext_path, policy, profile_spec, "Qwen4-35B-A3B")
    assert v_ext["proxy_mode"] == "external_script"
    assert v_ext["proxy_workers"] == 2

    box_ident = {
        **live_base,
        "launch_session_id": "b" * 32,
        "service_lifetime": "box",
        "proxy_mode": "box_pd_proxy",
        "proxy_implementation": "inferrsi.box.repos.vllm_common.pd_proxy.PDProxy",
        "box_proxy_sha256": "c" * 64,
        "proxy_concurrency_model": "threading_http_server_backlog_128",
        "proxy_workers": None,
    }
    box_path = tmp_path / "box-ident.json"
    box_path.write_text(json.dumps(box_ident), encoding="utf-8")
    v_box = bench["_verify_identity"](box_path, policy, profile_spec, "Qwen4-35B-A3B")
    assert v_box["proxy_mode"] == "box_pd_proxy"
    assert v_box["proxy_workers"] is None

    spoofed_box = {**live_base, "service_lifetime": "box"}
    spoof_path = tmp_path / "spoof-ident.json"
    spoof_path.write_text(json.dumps(spoofed_box), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot declare proxy_mode='external_script'"):
        bench["_verify_identity"](spoof_path, policy, profile_spec, "Qwen4-35B-A3B")
    assert opt["_check_inputs"] is not None


def test_pd_http_side_argv_rejects_non_0700_receipt_dir(tmp_path):
    from inferrsi.box.protocol import BoxError
    from inferrsi.box.repos.vllm_ascend.pd import PDConfig, PDHttpSide

    bad_dir = tmp_path / "world-readable"
    bad_dir.mkdir(mode=0o755)
    bad_dir.chmod(0o755)
    cfg = PDConfig(
        model="m",
        env={},
        engine_args={
            "kv_transfer_config": {
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {},
            }
        },
    )
    side = PDHttpSide(cfg, "lease-p", lambda argv, n: None)
    with pytest.raises(BoxError, match="private 0700"):
        side._argv(bad_dir / "env.json", bad_dir / "serve.sock")


def test_pd_decode_hash_source_tree_ignores_egg_info_directories(tmp_path):
    launcher = runpy.run_path(str(TASK_DIR / "baseline.py"))
    repo = tmp_path / "engine"
    (repo / "vllm_ascend").mkdir(parents=True)
    (repo / "vllm_ascend/__init__.py").write_text("x = 1\n", encoding="utf-8")
    clean = launcher["hash_source_tree"](repo)

    egg_info = repo / "vllm_ascend.egg-info"
    egg_info.mkdir()
    (egg_info / "PKG-INFO").write_text("Name: vllm-ascend\n", encoding="utf-8")
    (egg_info / "SOURCES.txt").write_text("vllm_ascend/__init__.py\n", encoding="utf-8")
    with_egg = launcher["hash_source_tree"](repo)

    assert with_egg["source_tree_sha256"] == clean["source_tree_sha256"]
    assert with_egg["file_count"] == clean["file_count"]
    assert with_egg["total_bytes"] == clean["total_bytes"]


def test_pd_graph_capture_proved_witness_verified_and_fail_closed():
    from copy import deepcopy

    from inferrsi.harness.executor.serving.box_search import ManagedBoxSearch
    from inferrsi.harness.executor.serving.pd_search import ManagedPDSearch

    opt = runpy.run_path(str(TASK_DIR / "optimization.py"))
    target = "vllm_ascend.ops.triton.qwen4_exp.hc:_hc_combine_norm_fused4_kernel"
    workers = _pd_workers()

    def build_evidence():
        install_parts = {}
        check_parts = {}
        for w in workers:
            label = f"{w['side']}/workers/rank0:{w['rank']}"
            inst_row = {
                "side": w["side"],
                "rank": w["rank"],
                "pid": w["pid"],
                "source_hashes": {"vllm_ascend.ops.triton.qwen4_exp.hc": "a" * 64},
            }
            chk_row = {
                "side": w["side"],
                "rank": w["rank"],
                "pid": w["pid"],
                "witnesses": {target: 0},
            }
            if w["side"] == "decode":
                inst_row["triton"] = {
                    target: {"triton_launches": 0, "compiled_cache_entries": 5}
                }
                inst_row["graphs"] = {
                    "captured_sizes": [4, 16, 32],
                    "eager_sizes": [],
                    "recorded_capture_calls": {target: 2879},
                    "triton": {
                        target: {"triton_launches": 2879, "compiled_cache_entries": 5}
                    },
                }
                chk_row["replay_buckets"] = {"4": 5}
                chk_row["triton_witnesses"] = {
                    target: {"triton_launches": 0, "compiled_cache_entries": 5}
                }
            else:
                inst_row["triton"] = {
                    target: {"triton_launches": 0, "compiled_cache_entries": 0}
                }
                chk_row["triton_witnesses"] = {
                    target: {"triton_launches": 0, "compiled_cache_entries": 0}
                }
            install_parts[label] = inst_row
            check_parts[label] = chk_row
        check_details = {
            "witness_policy": "all_ranks",
            "witnesses": {
                target: {
                    "calls": 0,
                    "hit": False,
                    "policy_satisfied": True,
                    "graph_capture_proved": True,
                    "witness_uneven": False,
                    "triton_launches": 0,
                    "compiled_cache_entries": 10,
                }
            },
            "participants": check_parts,
        }
        return {
            "install": {
                "code": "ok",
                "phase": "committed",
                "details": {"participants": install_parts},
            },
            "check": {"code": "ok", "phase": "observed", "details": check_details},
        }

    ev = build_evidence()
    proved = ManagedPDSearch._graph_capture_proved_targets(
        ev, ev["check"]["details"], require_pd_flag=True
    )
    assert target in proved
    assert ManagedBoxSearch._hits(
        ev["check"]["details"]["witnesses"],
        [{target}],
        all_ranks=True,
        graph_captured=proved,
    )
    assert opt["_pd_target_witness_proved"](
        target, ev["check"]["details"]["witnesses"][target], ev, workers
    )

    for mutate in (
        lambda e: e["install"]["details"]["participants"]["decode/workers/rank0:1"]["graphs"][
            "recorded_capture_calls"
        ].__setitem__(target, 0),
        lambda e: e["install"]["details"]["participants"]["decode/workers/rank0:0"]["graphs"][
            "triton"
        ][target].__setitem__("compiled_cache_entries", 0),
        lambda e: e["check"]["details"]["participants"]["decode/workers/rank0:1"].__setitem__(
            "replay_buckets", {}
        ),
        lambda e: e["check"]["details"]["participants"]["decode/workers/rank0:1"].__setitem__(
            "replay_buckets", {"9999": 3}
        ),
        lambda e: e["check"]["details"]["participants"]["decode/workers/rank0:1"][
            "witnesses"
        ].__setitem__(target, 1),
        lambda e: e["check"]["details"]["participants"]["decode/workers/rank0:1"][
            "witnesses"
        ].pop(target),
        lambda e: e["check"]["details"]["participants"]["decode/workers/rank0:1"][
            "witnesses"
        ].__setitem__(target, False),
        lambda e: e["check"]["details"]["participants"]["decode/workers/rank0:1"][
            "triton_witnesses"
        ][target].__setitem__("compiled_cache_entries", 0),
        lambda e: e["check"]["details"]["participants"]["prefill/workers/rank0:0"][
            "witnesses"
        ].__setitem__(target, 1),
        lambda e: e["check"]["details"]["participants"]["prefill/workers/rank0:0"][
            "witnesses"
        ].pop(target),
        lambda e: e["check"]["details"]["witnesses"][target].__setitem__(
            "graph_capture_proved", False
        ),
        lambda e: e["check"]["details"]["witnesses"][target].__setitem__("calls", False),
    ):
        bad = deepcopy(ev)
        mutate(bad)
        bad_proved = ManagedPDSearch._graph_capture_proved_targets(
            bad, bad["check"]["details"], require_pd_flag=True
        )
        assert target not in bad_proved
        assert not ManagedBoxSearch._hits(
            bad["check"]["details"]["witnesses"],
            [{target}],
            all_ranks=True,
            graph_captured=bad_proved,
        )
        assert not opt["_pd_target_witness_proved"](
            target, bad["check"]["details"]["witnesses"][target], bad, workers
        )
