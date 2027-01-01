"""Offline CPU tests for packaged 1P1D PD Decode Box hot-patching, fallback, and replay."""

from __future__ import annotations

import json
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


def _build_pd_launch_spec(tmp_path, engine):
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
        prefill_kv_port=34610,
        decode_kv_port=34630,
        profile_name="a2-box",
        vllm_ascend_dir=engine,
        verify_mode="none",
        allow_remote_model=False,
        prefill_extra_serve_args=[],
        decode_extra_serve_args=[],
        base_env={"ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7", "PATH": "/usr/bin:/bin"},
        image_digest="sha256:" + "0" * 64,
        proxy_workers=2,
        local_ip="127.0.0.1",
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
                _process=SimpleNamespace(pid=900), startup={"workers": p_workers}
            ),
            "decode": SimpleNamespace(
                _process=SimpleNamespace(pid=901), startup={"workers": d_workers}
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
    assert service._extra_service_receipt()["pd_side_urls"] == service._lab.side_urls
    assert service._extra_service_receipt()["pd_pids"]["prefill"] == 900
    assert service._extra_service_receipt()["pd_pids"]["decode"] == 901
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
