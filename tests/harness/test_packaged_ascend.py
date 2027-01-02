"""Packaged Box control flow uses real Git trees and the real per-attempt journal."""

import json
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from types import SimpleNamespace
from uuid import uuid4

import pytest

from inferrsi.benchmark.registry import describe_task
from inferrsi.harness.executor.serving import box_resident as resident
from inferrsi.harness.executor.serving import packaged
from inferrsi.harness.executor.serving import packaged_ascend as native
from inferrsi.harness.executor.serving.box_search import NativeVllmBoxSearch
from inferrsi.harness.records.artifact_primitives import sha256
from inferrsi.harness.records.box_transactions import (
    AttemptTransactions,
    receipt_evidence,
    response_digest,
)

TASK = "qwen4-35b-ttft-npu"
PROFILE = describe_task(TASK)["manifest"]["hardware_profiles"]["a2-box"]
BASE = "def compute(x):\n    return x + 1\n"
EDIT = BASE.replace("x + 1", "1 + x")


def _git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), "-c", "user.name=Test", "-c",
         "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args], text=True,
    ).strip()


def _record(ledger, stage, operation):
    command = SimpleNamespace(operation=operation, operation_id=uuid4().hex,
                              transaction_id=uuid4().hex)
    ledger("dispatch", command, None)
    details = {
        "participants": {f"workers/rank{i}": {
            "rank": i, "pid": 100 + i, "graphs": {"captured_sizes": [1, 2]},
            "witnesses": {"test:compute": 2},
        } for i in range(2)},
        "graphs": {"captured_sizes": [1, 2]},
        "output": "private test response", "text_sha256": "f" * 64,
    }
    event = {**vars(command), "code": "ok", "identity": {"activation_id": "active"},
             "phase": "observed" if operation == "check" else "committed", "details": details}
    ledger("settled", command, event)
    projection = receipt_evidence(event, formal=True)
    return {stage: {**projection, "response_sha256": response_digest(event)}}


@pytest.fixture
def target(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "discover_ascend_container_devices", lambda: (2, 3))
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "locks"))
    (tmp_path / "locks").mkdir(mode=0o700)
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "2,3")
    engine = tmp_path / "engine"
    package = engine / "vllm_ascend"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "operations.py").write_text(BASE)
    _git(engine, "init", "-q")
    _git(engine, "add", ".")
    _git(engine, "commit", "-qm", "base")
    commit = _git(engine, "rev-parse", "HEAD")
    (package / "operations.py").write_text(EDIT)
    _git(engine, "add", ".")
    tree = _git(engine, "write-tree")
    task = tmp_path / "task"
    aid = uuid4().hex
    path = f"rounds/round-01/attempt-{aid}"
    directory = task / path
    (directory / "measurement").mkdir(parents=True)
    (directory / "candidate.py").write_text(repr(_git(engine, "diff", "--cached")))
    policy = describe_task(TASK)["manifest"]["round_execution"]
    plan = {"round_execution": policy, "evaluation_timeout_seconds": 60,
            "frozen_files": {}, "evaluation_settings": {}}
    pending = {"attempt_id": aid, "path": path, "kind": "round",
               "evaluation_deadline": time.time() + 60, "async_round": True,
               "candidate_sha256": sha256(directory / "candidate.py")}
    session = native.NativeRound(task, directory, plan, pending)
    launch = dict(
        command=["vllm", "serve", "model", "--host", "127.0.0.1", "--port", "1234",
                 *PROFILE["serve_args"]],
        env={**PROFILE["env"], "ASCEND_RT_VISIBLE_DEVICES": "0,1"},
        identity=PROFILE, parent=lambda base: _git(tmp_path, "clone", "-q", str(engine), str(base)),
        engine=engine, tree=tree, commit=commit, requests=7,
    )
    trial = SimpleNamespace(
        box=session, launch=launch, root=task, directory=directory, path=path,
        ledger=AttemptTransactions(task, path, aid, record_checks=True),
        routes=[], closures=[], measures=[],
        retire_ok=True, reject=False, unsafe=False, unresolved=False, reuse=False, warm=True,
        cleanup=True, startup_error=False, equivocation=False,
    )

    class Proxy:
        def __init__(self, loaded):
            self.loaded = loaded
            self.service_id = uuid4().hex
            self.directory = task / self.service_id
            self.reused = trial.reuse and loaded["revision"] == commit
            self.service_receipt = self.directory / "service.json"
            (self.directory / "service").mkdir(parents=True)
            self.log = self.directory / "service/stderr.log"
            self.log.write_text("old handled traceback\n")

        def open(self, workspace, argv, env, expected, pending, end, close, evidence,
                 *, launch, attempt, on_launch_rejected):
            assert attempt == (task, path) and expected["revision"] == trial.launch["tree"]
            assert launch["expected"]["revision"] == self.loaded["revision"]
            assert pending["parent"]["revision"] == commit
            assert pending["attempt_id"] == aid
            trial.routes.append(launch)
            trial.service_log = self.log
            if launch["cold"]:
                assert pending["box_delta"] is None
                evidence["cold_loaded"] = True
                if trial.startup_error:
                    raise native.BoxSearchError("service failed to start")
            elif pending["role"] == "reference":
                assert pending["box_delta"] is None and self.loaded["revision"] == commit
                evidence.update(_record(trial.ledger, "evaluation_reset", "reset_state"))
            else:
                assert pending["box_delta"]["base_hashes"].keys() == {"vllm_ascend.operations"}
                if trial.unresolved:
                    command = SimpleNamespace(operation="install", operation_id=uuid4().hex,
                                              transaction_id=uuid4().hex)
                    trial.ledger("dispatch", command, None)
                if trial.reject or trial.unsafe or trial.unresolved:
                    evidence.update(restart_required=not trial.unsafe,
                                    fallback_reason="install_rejected")
                    raise native.BoxSearchError("rejected")
                evidence.update(_record(trial.ledger, "install", "install"))
                evidence.update(_record(trial.ledger, "evaluation_reset", "reset_state"))
                evidence.update(_record(trial.ledger, "check", "check"))
                evidence["measurement_instrumentation"] = [
                    {"rank": i, "pid": 100 + i, "enabled": False} for i in range(2)
                ]
            workers = [{"rank": i, "pid": i + 100, "prefix_cache_enabled": False}
                       for i in range(2)]
            zygote = {}
            if trial.warm:
                zygote = {"active": True, "generation": "gen-a", "reused": self.reused}
            route = {"mode": "zygote" if trial.warm else "cold"}
            trial.ledger.retain_witness(workers, evidence, restart={
                "pid": 99, "tree": self.loaded["revision"], "launch_route": route, "zygote": zygote,
            } if launch["cold"] else None)
            self.service_receipt.write_text(json.dumps({
                "owner_pid": 99, "loaded_revision": self.loaded["revision"],
                "loaded_root": self.loaded["source_repo"], "endpoint": "http://127.0.0.1:1234",
                "boot_workers": workers,
                "zygote": zygote,
            }))
            proc = SimpleNamespace(pid=98 if trial.equivocation else 99, poll=lambda: None)
            return proc, {"zygote_route": route}

        def begin_stage(self, stage, deadline, *, requests):
            trial.measures.append((stage, requests))
            return ("scope",)

        def finish_stage(self, scope, outcome, deadline, definition):
            assert scope == ("scope",)
            definition["box_request_audit"] = {"verified": outcome["status"] == "completed"}

        def settle_round(self, evidence, *, keep):
            assert keep is False
            if "install" in evidence:
                evidence.update(_record(trial.ledger, "uninstall", "uninstall"))
            evidence.update(_record(trial.ledger, "idle_reset", "reset_state"))

    def acquire(root, plan, loaded, profile, lease, formal, caller_lock_path,
                idle_timeout_seconds):
        assert formal and profile.lease_devices == ("npu-2", "npu-3")
        assert caller_lock_path == path + "/.runtime-worker.lock"
        assert resident._reconstruct_spec("packaged_graph", asdict(profile)) == profile
        return Proxy(loaded), {}

    def finish(root, proxy, owner, *, keep_alive):
        trial.closures.append(keep_alive)
        return {"state": "idle_ready" if keep_alive else "absent",
                "cleanup_verified": trial.cleanup}

    monkeypatch.setattr(resident, "verify_and_acquire_resident", acquire)
    monkeypatch.setattr(resident, "finish_resident_batch", finish)
    monkeypatch.setattr(resident, "retire_resident_box", lambda *a, **kw: trial.retire_ok)
    return trial


@pytest.mark.parametrize("reuse", [False, True])
def test_hot_round_verifies_the_tree_and_restores_the_parent(target, reuse):
    target.reuse = reuse
    with target.box.open(**target.launch) as live:
        assert "receipt" not in live
    proof = live["receipt"]
    assert proof["mode"] == "hot_patch"
    assert proof["routes"][0]["resident_reused"] is reuse
    assert target.measures == [("measure-benchmark", 7)]
    assert target.closures == [True]
    files = packaged.verify_transactions(target.root, target.directory, proof)
    assert len(files) == 11 and "box-witness.json" in files
    path = target.directory / next(iter(files))
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        packaged.verify_transactions(target.root, target.directory, proof)


def test_reference_binds_unpatched_launch_and_all_rank_resets(target):
    launch = target.launch
    spec = native.graph_profile(
        launch["command"], launch["env"], PROFILE, policy_digest="a" * 64,
        protocol_digest="b" * 64,
    )
    service = NativeVllmBoxSearch(target.directory, spec, target.box.settings, None)
    service.formal = True
    service._load_parent(launch["engine"], launch["commit"])
    workers = [{"pid": 100 + i, "rank": i, "device": f"npu:{i}"} for i in range(2)]
    service._lab = SimpleNamespace(startup={"workers": workers})
    participants = {f"workers/rank{w['rank']}": dict(w) for w in workers}
    reset = {
        "identity": asdict(service.start_identity), "operation_id": uuid4().hex,
        "transaction_id": uuid4().hex, "phase": "committed", "code": "ok",
        "operation": "reset_state",
        "details": {"source_hashes": {}, "patch_stack": [], "participants": participants},
    }
    service.box = SimpleNamespace(
        identity=service.start_identity, isolated=False, reset=lambda _: reset,
    )
    pending = {"parent": {"revision": launch["commit"]}, "box_delta": None}
    evidence = {}
    service._activate_reference(pending, evidence)
    assert evidence["workers"] == workers
    assert evidence["activation"]["revision"] == launch["commit"]
    assert evidence["activation"]["modules"] == {} and "check" not in evidence
    participants["workers/rank1"]["pid"] += 1
    with pytest.raises(native.BoxSearchError, match="worker ranks"):
        service._activate_reference(pending, {})
    service.parent_stack.append("unexpected")
    with pytest.raises(native.BoxSearchError, match="unmodified"):
        service._activate_reference(pending, {})


@pytest.mark.parametrize("reference", [True, False])
@pytest.mark.parametrize("fail_stop", [True, False])
def test_profile_uses_a_separate_one_request_stage(target, reference, fail_stop):
    events = []

    @contextmanager
    def capture(proxy, stage, end):
        assert stage == "scope"
        events.append("start")
        yield
        events.append("stop")
        if fail_stop:
            raise RuntimeError("stop failed")

    if reference:
        target.launch["tree"] = _git(target.launch["engine"], "rev-parse", "HEAD^{tree}")
    old = target.box
    box = native.NativeRound(old.root, old.directory, old.plan, old.pending, capture=capture)

    def run():
        with box.open(**{**target.launch, "requests": 1}) as live:
            with live["profile_capture"]:
                events.append("request")
        return live["receipt"]

    if fail_stop:
        with pytest.raises(RuntimeError, match="stop failed"):
            run()
        proof = json.loads((target.directory / "box-execution.json").read_bytes())
        assert proof["mode"] == "failed" and proof["cleanup_verified"]
        assert target.closures == [False]
    else:
        proof = run()
        assert proof["mode"] == ("reference" if reference else "hot_patch")
        assert target.closures == [True]
        files = packaged.verify_transactions(target.root, target.directory, proof)
        assert len(files) == (5 if reference else 11)
    assert target.measures == [("profile-active", 1)]
    assert events == ["start", "request", "stop"]


@pytest.mark.parametrize("warm", [True, False])
def test_rejected_patch_tries_one_restart_before_measurement(target, warm):
    target.reject = True
    target.warm = warm
    with target.box.open(**target.launch) as live:
        assert live["process"].pid == 99
    proof = live["receipt"]
    assert proof["mode"] == ("warm_restart" if warm else "cold_restart")
    assert proof["routes"][-1]["reason"] == "install_rejected"
    assert "box-witness.json" in packaged.verify_transactions(target.root, target.directory, proof)
    (target.directory / "box-witness.json").write_bytes(b"{")
    with pytest.raises(ValueError, match="serving witness"):
        packaged.verify_transactions(target.root, target.directory, proof)
    assert target.closures == [False, False]
    assert target.measures == [("measure-benchmark", 7)]
    assert [s["changed_files"] for s in target.routes] == [[], ["vllm_ascend/operations.py"]]


@pytest.mark.parametrize("change", ["route", "generation", "pid", "tree", "reuse", "mode"])
def test_restart_cannot_relabel_the_supervisors_launch(target, change):
    target.reject = True
    with target.box.open(**target.launch) as live:
        assert live["process"].pid == 99
    proof = live["receipt"]
    route = proof["routes"][-1]
    assert proof["mode"] == "warm_restart"
    packaged.verify_transactions(target.root, target.directory, proof)
    if change == "route":
        proof["mode"] = route["mode"] = "cold_restart"
        route["launch_route"]["mode"] = "cold"
    elif change == "generation":
        route["zygote"]["generation"] = "other-generation"
    elif change == "pid":
        proof["pid"] = route["pid"] = 199
    elif change == "tree":
        proof["tree"] = "d" * 40
    elif change == "reuse":
        route["zygote"]["reused"] = True
    else:
        proof["mode"] = route["mode"] = "cold_restart"
    with pytest.raises(ValueError, match="serving witness|restart mode"):
        packaged.verify_transactions(target.root, target.directory, proof)


@pytest.mark.parametrize("route", ["zygote", "cold", None])
def test_restart_supervisor_seals_actual_launcher_before_sampling(target, route, monkeypatch):
    from inferrsi.harness.executor.serving import box_search as search

    data = target.launch
    spec = native.graph_profile(
        data["command"], data["env"], data["identity"],
        policy_digest="a" * 64, protocol_digest="b" * 64,
    )
    control = search.NativeVllmBoxSearch(
        target.root / "service", spec, target.box.settings, None, session_root=target.root,
    )
    control.directory.mkdir()
    control.formal = True
    launch_route = {"mode": route, "reason": "admission"} if route else {}
    owner = {"zygote_route": launch_route} if route else {}
    if route:
        control._zygote_state.update(active=True, generation="gen-a", reused=True,
                                     last_route=launch_route)
    workers = [{"pid": 100 + i, "rank": i, "device": i} for i in (0, 1)]
    lab = SimpleNamespace(_process=SimpleNamespace(pid=99), _owner=owner,
                          base_url="localhost", startup={"workers": workers}, isolated=False)
    monkeypatch.setattr(control, "_build_lab", lambda *a, **kw: lab)
    monkeypatch.setattr(control, "require_owner", lambda: None)
    monkeypatch.setattr(search, "Box", lambda *a, **kw: SimpleNamespace(identity="test"))
    revision = data["tree"]
    launch = {"workspace": str(data["engine"]), "expected": {"revision": revision},
              "cold": True, "environment": {}}
    evidence = {}
    try:
        process, original = control.open(
            data["engine"], [], {}, {}, {"attempt_id": target.ledger.attempt_id},
            time.monotonic() + 20, None, evidence, launch=launch,
            attempt=(target.root, target.path), on_launch_rejected=lambda: None,
        )
        endpoint = json.loads(control.service_receipt.read_bytes())
        restart = {"pid": process.pid, "tree": endpoint["loaded_revision"],
                   "launch_route": original.get("zygote_route", {}),
                   "zygote": endpoint.get("zygote", {})}
        assert restart["zygote"].get("generation") == ("gen-a" if route else None)
        target.ledger.verify_witness(workers, evidence, restart=restart)
    finally:
        control._scratch.cleanup()


def test_all_cumulative_paths_reach_warm_start_even_if_unpatchable(target):
    engine = target.launch["engine"]
    (engine / "vllm_ascend/config.ini").write_text("value=1\n")
    _git(engine, "add", ".")
    target.launch["tree"] = _git(engine, "write-tree")
    with target.box.open(**target.launch) as live:
        assert live
    assert live["receipt"]["mode"] == "warm_restart"
    assert len(target.routes) == 1
    assert target.routes[0]["changed_files"] == [
        "vllm_ascend/config.ini", "vllm_ascend/operations.py",
    ]


@pytest.mark.parametrize("field", ["unsafe", "unresolved", "cleanup", "retire_ok", "equivocation"])
def test_uncertain_receipt_prevents_a_second_launch(target, field):
    target.reject = field != "equivocation"
    setattr(target, field, not getattr(target, field))
    with pytest.raises(native.BoxSearchError), target.box.open(**target.launch):
        pytest.fail("unsafe admission")
    assert len(target.routes) == 1 and target.measures == []


def test_failed_sample_never_retries_and_excludes_earlier_tracebacks(target):
    with pytest.raises(RuntimeError, match="request failed"), target.box.open(**target.launch):
        with target.service_log.open("a") as stream:
            stream.write("current worker error\n")
        raise RuntimeError("request failed")
    proof = json.loads((target.directory / "box-execution.json").read_bytes())
    assert proof["mode"] == "failed" and proof["cleanup_verified"] is True
    assert (target.directory / "measurement/server.log").read_text() == "current worker error\n"
    assert len(target.routes) == 1 and target.closures == [False]
    assert len(target.measures) == 1


@pytest.mark.parametrize("feature", ["prefix", "graph", "compile", "parallel"])
def test_adapter_requires_the_frozen_graph_configuration(target, feature):
    args = list(PROFILE["serve_args"])
    if feature == "prefix":
        args.remove("--no-enable-prefix-caching")
    if feature == "parallel":
        args[args.index("--tensor-parallel-size") + 1] = "1"
    if feature in ("graph", "compile"):
        pos = args.index("--compilation-config") + 1
        cfg = json.loads(args[pos])
        cfg.update({"mode": 3} if feature == "compile" else {"cudagraph_mode": "NONE"})
        args[pos] = json.dumps(cfg)
    with pytest.raises(ValueError):
        native.graph_profile(target.launch["command"][:7] + args, target.launch["env"],
                             {**PROFILE, "serve_args": args}, policy_digest="a" * 64,
                             protocol_digest="b" * 64)


def test_retirement_acquires_and_quarantines_both_cards(tmp_path, monkeypatch):
    from inferrsi.box.repos import vllm_ascend
    from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError

    campaign = tmp_path / "zygote"
    campaign.mkdir()
    (campaign / "campaign-owner.json").write_text(json.dumps({
        "device_id": "npu-2", "physical_devices": [2, 3], "tensor_parallel_size": 2,
        "state": "active",
    }))
    lease = DeviceLease(tmp_path / "leases")
    called = []

    def reconcile(path, hbm_probe):
        called.append(path)
        return SimpleNamespace(cleanup_complete=False, hbm_verified=False,
                               quarantine_reason="one worker remains")

    monkeypatch.setattr(vllm_ascend, "reconcile_campaign", reconcile)
    with lease.acquire("npu-3"):
        assert not resident.retire_session_zygote(
            tmp_path, lease=lease, hbm_probe=lambda _: {}, tensor_parallel_group=True,
        )
        assert not called
    assert not resident.retire_session_zygote(
        tmp_path, lease=lease, hbm_probe=lambda _: {}, tensor_parallel_group=True,
    )
    assert called == [campaign]
    for card in ("npu-2", "npu-3"):
        with pytest.raises(LeaseError), lease.acquire(card):
            pytest.fail("a rank without verified cleanup was released")


@pytest.mark.parametrize("route", ["cold", "hot", "warm"])
def test_plugin_runtime_files_cannot_dirty_a_verified_checkout(target, monkeypatch, route):
    import os
    import sys
    from contextlib import contextmanager
    from pathlib import Path

    from inferrsi.box.repos import vllm_ascend, vllm_common
    from inferrsi.box.repos.vllm_ascend.zygote_campaign import _unwrap_launch_argv
    from inferrsi.harness.executor.serving import box_search as search

    launch = target.launch
    root = target.root
    launch["parent"](target.box.base)
    workspace = target.box.base if route == "hot" else launch["engine"]
    spec = native.graph_profile(
        launch["command"], launch["env"], launch["identity"],
        policy_digest="a" * 64, protocol_digest="b" * 64,
    )
    owned = root / "resident"
    owned.mkdir()
    control = search.NativeVllmBoxSearch(
        owned, spec, target.box.settings, None, session_root=root,
    )
    control.formal = True
    control._zygote_settings["enabled"] = route != "cold"
    control._zygote_container_devices = (2, 3)
    control._zygote_hbm_probe = lambda devices: {str(d): 0 for d in devices}
    monkeypatch.setattr(vllm_ascend, "zygote_platform_capabilities", lambda: {"fork": True})
    seen = []

    def inspect_model(cwd, env):
        # vLLM model inspection starts another interpreter without supplying env or cwd.
        result = subprocess.check_output([
            sys.executable, "-c",
            "from pathlib import Path; import vllm_ascend; print(vllm_ascend.__file__); "
            "Path('runtime/config').mkdir(parents=True)",
        ], cwd=cwd, env=env, text=True)
        assert Path(result.strip()).resolve() == workspace / "vllm_ascend/__init__.py"
        assert env["PYTHONPATH"].split(os.pathsep)[:2] == [str(workspace), str(root)]
        seen.append(cwd)

    @contextmanager
    def cold(argv, cwd, env, directory, expected, **kwargs):
        inspect_model(cwd, env)
        yield SimpleNamespace(poll=lambda: 0), {}

    def fork_launch(**kwargs):
        assert kwargs["candidate_root"] == (workspace if route == "warm" else None)
        config = owned / "serve.json"
        config.write_text(json.dumps({"env": spec.native_serve["env"]}))
        argv = [sys.executable, "-m", "inferrsi.box.repos.vllm_common.http_lab",
                str(config), *launch["command"]]
        *_, env = _unwrap_launch_argv(argv, base_env=kwargs["base_env"])
        inspect_model(kwargs["cwd"], {**env, **kwargs["extra_env"]})
        return cold

    def campaign(zcfg, state, plan, *args):
        # A first warm restart must not put the candidate on the preload parent's path.
        assert plan["zygote_env"]["PYTHONPATH"] == str(root)
        return SimpleNamespace(parent_root=target.box.base, launcher=fork_launch)

    monkeypatch.setattr(search, "supervised_service", cold)
    monkeypatch.setattr(vllm_common, "NativeHttpVllmLab", lambda cfg, lease, scope, **kw: scope)
    monkeypatch.setattr(control, "_ensure_zygote_campaign", campaign)
    run = control._build_lab(
        workspace, {"PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"}, {}, lambda: None,
        launch={"paths": {"candidate": str(workspace)}, "prefix": [], "cold": route != "hot",
                "changed_files": ["vllm_ascend/operations.py"]},
    )
    if route == "cold":
        with run(["vllm"], 1):
            pass
    assert seen == [owned / "service-runtime"]
    assert (seen[0] / "runtime/config").is_dir()
    assert _git(launch["engine"], "status", "--porcelain") == "M  vllm_ascend/operations.py"
    assert not _git(target.box.base, "status", "--porcelain")
    control._scratch.cleanup()


def test_recovery_cannot_skip_an_unresolved_transaction(target):
    target.ledger("dispatch", SimpleNamespace(
        transaction_id=uuid4().hex, operation_id=uuid4().hex, operation="install",
    ), None)
    with pytest.raises(ValueError, match="Unresolved"):
        packaged.recover_attempt(target.root, target.path, target.box.policy)


def test_host_requires_managed_lease_at_freeze(monkeypatch):
    from inferrsi.harness.executor.serving.packaged_runtime import resolve_round_execution

    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR", raising=False)
    manifest = describe_task(TASK)["manifest"]
    outcome = resolve_round_execution(manifest, local_target=True)
    assert outcome["round_execution"]["ineligible_reason"] == "no_managed_resident_device_lease"
    with pytest.raises(ValueError, match="Required Box"):
        resolve_round_execution(manifest, box="on", local_target=True)


def test_warm_request_failure_does_not_include_earlier_plugin_exceptions(target):
    logs = target.root / "resident/worker-logs/launch-1"
    logs.mkdir(parents=True)
    stderr = logs / "stderr.log"
    stderr.write_text("old handled traceback\n")
    offsets = native._log_offsets(logs.parent.parent)
    with stderr.open("a") as stream:
        stream.write("RuntimeError: actual sample\n")
    assert native._retain_failure_logs(target.directory, logs.parent.parent, offsets)
    text = (target.directory / "measurement/server.log").read_text()
    assert text == "RuntimeError: actual sample\n"


@pytest.mark.parametrize("change", [
    "graphs", "participant", "witness", "identity", "instrumentation", "worker", "full_response",
])
def test_matching_reports_cannot_rewrite_worker_evidence(target, change):
    with target.box.open(**target.launch) as live:
        pass
    proof = live["receipt"]
    archived = packaged.verify_transactions(target.root, target.directory, proof)
    route = proof["routes"][0]
    evidence = route["evidence"]
    if change == "graphs":
        # Keep both ranks and the rollback entirely consistent with the modified report.
        for stage in ("install", "uninstall"):
            details = evidence[stage]["details"]
            for row in [details, *details["participants"].values()]:
                row["graphs"]["captured_sizes"] = [4, 8]
    elif change == "participant":
        evidence["evaluation_reset"]["details"]["participants"]["workers/rank1"]["pid"] += 1
    elif change == "witness":
        evidence["check"]["details"]["participants"]["workers/rank0"]["witnesses"] = {}
    elif change == "identity":
        evidence["idle_reset"]["identity"]["activation_id"] = "another"
    elif change == "instrumentation":
        evidence["measurement_instrumentation"][1]["enabled"] = True
    elif change == "worker":
        route["workers"][1]["pid"] += 1
    else:
        evidence["install"]["response_sha256"] = "e" * 64
    measurement = target.directory / "measurement"
    measurement.mkdir(exist_ok=True)
    for path in (target.directory / "box-execution.json", measurement / "box-receipt.json"):
        path.write_text(json.dumps(proof))
    from inferrsi.harness.executor.serving.packaged_runtime import assess_packaged_task

    for relative, digest in archived.items():
        assert sha256(target.directory / relative) == digest
    with pytest.raises(ValueError, match="settled worker response|serving witness"):
        assess_packaged_task(target.root, target.directory, target.box.plan, {"returncode": 0})


@pytest.mark.parametrize("cleanup", [True, False])
def test_ordinary_fallback_holds_the_pair_beyond_the_box_context(target, monkeypatch, cleanup):
    from contextlib import ExitStack, contextmanager

    from inferrsi.harness.executor.device_lease import LeaseError

    @contextmanager
    def rejected(*args, **kwargs):
        target.box.attempts.append({"cleanup_verified": True, "reason": "unsupported"})
        yield None

    monkeypatch.setattr(target.box, "_activate", rejected)
    monkeypatch.setattr(native, "_cold_devices", lambda _: ("npu-2", "npu-3"))
    output = target.directory / "measurement"
    with ExitStack() as stack:
        target.box.trial_stack = stack
        with target.box.open(**target.launch) as live:
            assert live is None
        # The ordinary benchmark starts only *after* its call to Box returned.
        for device in ("npu-2", "npu-3"):
            with pytest.raises(LeaseError), target.box.lease.acquire(device):
                pytest.fail("NPU not protected during ordinary launch")
        (output / "server.log").write_text("launched")
        (output / "candidate-identity.json").write_text("{}")
        if cleanup:
            (output / "checkout-receipt.json").write_text(json.dumps({
                "schema_version": 1, "cleanup_confirmed": True, "launcher_exit_code": 0,
                "candidate_identity_sha256": sha256(output / "candidate-identity.json"),
            }))
    proof = json.loads((target.directory / "box-execution.json").read_bytes())
    assert proof["mode"] == "cold" and len(proof["routes"]) == 2
    assert proof["cleanup_verified"] is cleanup
    for device in ("npu-2", "npu-3"):
        if cleanup:
            with target.box.lease.acquire(device):
                pass
        else:
            with pytest.raises(LeaseError, match="quarantined"):
                target.box.lease.acquire(device)


def test_diagnostic_retires_box_and_holds_the_cold_device_pair(target, monkeypatch):
    from inferrsi.harness.executor._profile_child import _lease
    from inferrsi.harness.executor.device_lease import LeaseError

    root = target.directory.parents[2]
    directory = root / "search-profiles" / "capture"
    directory.mkdir(parents=True)
    (directory / "candidate.py").write_text(BASE)
    policy = describe_task(TASK)["manifest"]["round_execution"]
    plan = {"round_execution": policy, "candidate_name": "candidate.py", "evaluation_settings": {}}
    seen = []
    monkeypatch.setattr(packaged, "retire", lambda session, mode: seen.append(session) or True)
    monkeypatch.setattr(native, "_cold_devices", lambda _: ("npu-2", "npu-3"))
    with _lease(directory, plan):
        assert (directory / "box-inflight.json").is_file()
        assert seen == [root]
        for name in ("npu-2", "npu-3"):
            with pytest.raises(LeaseError), target.box.lease.acquire(name):
                pytest.fail("Diagnostic did not reserve both devices")
    record = json.loads((directory / "box-execution.json").read_bytes())
    assert record["cleanup_verified"] and record["mode"] == "diagnostic"
    assert record["candidate_sha256"] == sha256(directory / "candidate.py")
    monkeypatch.setattr(packaged, "retire", lambda *_: False)
    assert not (directory / "box-inflight.json").exists()
    with pytest.raises(RuntimeError, match="retirement"), _lease(directory, plan):
        pytest.fail("Missing retirement must block the workload")
    assert (directory / "box-inflight.json").is_file()


def test_ordinary_fallback_cannot_change_the_visible_pair(target, monkeypatch):
    monkeypatch.setattr(native, "_cold_devices", lambda _: ("npu-1", "npu-2"))
    with pytest.raises(ValueError, match="original Box devices"), native.cold_launch(
        target.directory, target.box.plan, target.box.pending, expected=("npu-2", "npu-3"),
    ):
        pytest.fail("wrong physical pair")


def test_single_node_graph_capture_proved_witness_verified_and_fail_closed():
    import runpy
    from copy import deepcopy
    from pathlib import Path

    from inferrsi.harness.executor.serving.box_search import ManagedBoxSearch

    task_dir = (
        Path(__file__).resolve().parents[2]
        / "src/inferrsi/benchmark/tasks/qwen4-35b-ttft-npu"
    )
    opt = runpy.run_path(str(task_dir / "optimization.py"))
    target = "vllm_ascend.ops.triton.qwen4_exp.hc:_hc_gate_mix_row_block_kernel"
    pids = {0: 100, 1: 101}

    def build_evidence():
        install_parts = {}
        check_parts = {}
        for rank, pid in pids.items():
            label = f"workers/rank{rank}"
            install_parts[label] = {
                "rank": rank,
                "pid": pid,
                "triton": {target: {"triton_launches": 0, "compiled_cache_entries": 4}},
                "graphs": {
                    "captured_sizes": [4, 16, 32],
                    "eager_sizes": [],
                    "recorded_capture_calls": {target: 640},
                    "triton": {target: {"triton_launches": 640, "compiled_cache_entries": 4}},
                },
            }
            check_parts[label] = {
                "rank": rank,
                "pid": pid,
                "replay_buckets": {"4": 3},
                "witnesses": {target: 0},
                "triton_witnesses": {
                    target: {"triton_launches": 0, "compiled_cache_entries": 4}
                },
            }
        check_details = {
            "witness_policy": "all_ranks",
            "witnesses": {
                target: {
                    "calls": 0,
                    "hit": False,
                    "ranks_hit": [],
                    "expected_ranks": [0, 1],
                    "policy_satisfied": False,
                    "witness_uneven": False,
                    "triton_launches": 0,
                    "compiled_cache_entries": 8,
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
    proved = ManagedBoxSearch._graph_capture_proved_targets(
        ev, ev["check"]["details"], require_pd_flag=False
    )
    assert target in proved
    assert ManagedBoxSearch._hits(
        ev["check"]["details"]["witnesses"],
        [{target}],
        all_ranks=True,
        graph_captured=proved,
    )
    assert opt["_ttft_target_witness_proved"](
        target, ev["check"]["details"]["witnesses"][target], ev, pids
    )

    for mutate in (
        lambda e: e["install"]["details"]["participants"]["workers/rank1"]["graphs"][
            "recorded_capture_calls"
        ].__setitem__(target, 0),
        lambda e: e["install"]["details"]["participants"]["workers/rank0"]["graphs"]["triton"][
            target
        ].__setitem__("triton_launches", 0),
        lambda e: e["check"]["details"]["participants"]["workers/rank1"].__setitem__(
            "replay_buckets", {}
        ),
        lambda e: e["check"]["details"]["participants"]["workers/rank1"].__setitem__(
            "replay_buckets", {"9999": 3}
        ),
        lambda e: e["check"]["details"]["participants"]["workers/rank1"]["witnesses"].__setitem__(
            target, 1
        ),
        lambda e: e["check"]["details"]["participants"]["workers/rank1"]["witnesses"].pop(target),
        lambda e: e["check"]["details"]["participants"]["workers/rank1"]["witnesses"].__setitem__(
            target, False
        ),
        lambda e: e["check"]["details"]["participants"]["workers/rank1"]["triton_witnesses"][
            target
        ].__setitem__("compiled_cache_entries", 0),
        lambda e: e["check"]["details"]["witnesses"][target].__setitem__("ranks_hit", [0]),
        lambda e: e["check"]["details"]["witnesses"][target].__setitem__("calls", False),
    ):
        bad = deepcopy(ev)
        mutate(bad)
        bad_proved = ManagedBoxSearch._graph_capture_proved_targets(
            bad, bad["check"]["details"], require_pd_flag=False
        )
        assert target not in bad_proved
        assert not ManagedBoxSearch._hits(
            bad["check"]["details"]["witnesses"],
            [{target}],
            all_ranks=True,
            graph_captured=bad_proved,
        )
        assert not opt["_ttft_target_witness_proved"](
            target, bad["check"]["details"]["witnesses"][target], bad, pids
        )
