"""Drive Box through the owning managed session and its ordinary evaluator."""

import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.workflows.session import run
from inferrsi.box.protocol import (
    SCHEMA_VERSION,
    Identity,
    decode,
    encode,
    runtime_manifest_digest,
    source_hash,
)
from inferrsi.box.serving import ServingAdmission
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.serving import _attempt, box_search
from inferrsi.harness.executor.serving.box_search import (
    BoxSearchProfile,
    CompoundBoxSearchProfile,
    EnrolledModule,
    conditions_digest,
    protocol_digest,
)
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    FinalizeSession,
    RecoverSession,
    RefreshSessionReferences,
    ScreenServiceCandidates,
    SessionStatus,
    StartProjectSession,
)
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.fixtures.diagnosis import diagnosis_evidence
from tests.fixtures.service_reuse import settings
from tests.fixtures.target_review import service_review

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"), reason="private Unix socket fixture",
)


def git(repo, *argv):
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "user.name=Fixture",
         "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *argv],
        text=True,
    ).strip()


def commit(repo, source):
    (repo / "engine.py").write_text("def predict(value):\n    return " + source + "\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Synthetic service version")
    return git(repo, "rev-parse", "HEAD")


def compound_revisions(tmp_path, repo):
    git(repo, "config", "core.autocrlf", "false")
    engine = (
        "from scoring import ops\n\ndef predict(value):\n"
        "    result, delta = ops.adjust(value)\n    return result, {} + delta\n"
    )
    baseline_files = {
        "engine.py": engine.format(100), "scoring/__init__.py": "",
        "scoring/ops.py": "def adjust(x):\r\n    return x + 1, 0\r\n",
        "tests/check.py": "case = 'baseline'\n",
    }

    def write_version(path, files):
        for name, source in files.items():
            (path / name).parent.mkdir(exist_ok=True)
            (path / name).write_text(source, encoding="utf-8")
        git(path, "add", ".")
        git(path, "commit", "-qm", "Compound fixture")
        return git(path, "rev-parse", "HEAD")

    baseline = write_version(repo, baseline_files)
    candidates = []
    for name, files in [
        ("companion", {"engine.py": engine.format(90), "tests/check.py": "case = 'candidate'\n"}),
        ("two-edits", {
            "engine.py": engine.format(80),
            "scoring/ops.py": "def adjust(x):\r\n    return 1 + x, 0\r\n",
        }),
        ("bad-second", {
            "engine.py": engine.format(40), "scoring/ops.py": "raise RuntimeError('prepare')\n",
        }),
        ("helper", {
            "scoring/ops.py": "from .extra import shift\n\ndef adjust(x):\n    return shift(x)\n",
            "scoring/extra.py": "def shift(x):\n    return 1 + x, -30\n",
        }),
    ]:
        path = tmp_path / name
        git(repo, "worktree", "add", "--quiet", "--detach", str(path), baseline)
        candidates.append((path, write_version(path, files)))
    return baseline, candidates


def operation(request, **options):
    return run(request, project=None, **options)


def campaign(
    tmp_path, fault=None, *, static_check=False, pre_check=None, staged=False, launcher=None,
    guard=None, compound=False, resident=False, includes=None,
):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir()
    protocol.mkdir()
    git(repo, "init", "-q")
    if compound:
        baseline, candidates = compound_revisions(tmp_path, repo)
    else:
        baseline = commit(repo, "value + 1, 100")
        candidates = []
        for name, source in (("equivalent", "1 + value, 80"), ("distinct", "value + 9, 70")):
            candidate = tmp_path / name
            git(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
            candidates.append((candidate, commit(candidate, source)))
    prefix = [str(launcher)] if launcher is not None else []
    configuration = settings()
    configuration["commands"].pop("profile")
    if resident:
        configuration["box_resident"] = {"enabled": True, "idle_timeout_seconds": 60.0}
    if guard is not None:
        configuration["reference_guard"] = guard
    configuration["conditions"]["effective_config"] = {"fault": fault}
    configuration["sampling"]["stage_timeout_seconds"] = (
        1.5 if fault in ("timeout", "undrained_stream", "undrained_restore") else 10.0
    )
    configuration["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    configuration["objectives"] = [{**configuration["objectives"][0], "id": "latency"}]
    configuration["ranking"] = ["latency"]
    cpu_protocol = Path(__file__).resolve().parents[1] / "fixtures/box_serving_protocol.py"
    shutil.copyfile(cpu_protocol, protocol / "protocol.py")
    def enroll(config, config_path=None):
        if compound:
            profile_type = CompoundBoxSearchProfile
            fields = {
                "modules": (EnrolledModule("engine", "engine.py", ("predict",)),
                            EnrolledModule("scoring.ops", "scoring/ops.py")),
                "create_module_roots": (("scoring", "scoring"),),
                "companion_test_paths": ("tests/",),
            }
        else:
            profile_type = BoxSearchProfile
            fields = {"module": "engine", "module_path": "engine.py", "targets": ("predict",)}
        profile = profile_type(
            id="cpu-fixture", qualification="synthetic-cpu-conformance",
            device="cpu-fixture-device",
            conditions_digest=conditions_digest(config["conditions"]),
            protocol_digest=protocol_digest(
                protocol, config, python=sys.executable, prefix=prefix, configuration=config_path,
            ),
            **fields,
            workload="predict", workload_input=1, reset_items=("requests",),
            warmup_requests=1, participant="cpu-fixture-process",
        )
        config["box_search_profile"] = profile.registration
        return profile

    if staged:
        formal = {**configuration, "protocol_id": "formal"}
        formal_config = protocol / "formal.json"
        atomic_write_json(formal_config, formal)
        formal_profile = enroll(formal, formal_config)
        atomic_write_json(formal_config, formal)
        configuration["staged_evaluation"] = {
            "initial_stage_id": "quick", "formal_stage_id": "formal",
            "transitions": [{
                "stage_id": "formal", "after_completed_rounds": 1,
                "evaluation_config": "formal.json", "switch_timeout_seconds": 30,
                "first_round_timeout_seconds": 15,
            }],
        }
    profile = enroll(configuration)
    configuration_path = tmp_path / "evaluation.json"
    atomic_write_json(configuration_path, configuration)
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Synthetic service integration fixture.\n")
    review = service_review(root, configuration["conditions"], baseline, configuration, protocol,
                            python=sys.executable, evaluation_prefix=prefix)
    operation(StartProjectSession(
        target_review=Path(review),
        session=root, repo=repo, protocol=protocol,
        include=includes or (["engine.py", "scoring", "tests"] if compound else ["engine.py"]),
        instructions=instructions, evaluation_config=configuration_path,
        evaluation_mode="service_reuse" if guard is None else None,
        condition="CPU fixture", rounds=2, max_minutes=4,
        evaluation_timeout_seconds=15, final_reserve_seconds=30, python=sys.executable,
        candidate_static_check=static_check, candidate_pre_check=pre_check,
        evaluation_prefix=shlex.join(prefix),
    ))
    operation(BaselineSession(session=root))
    operation(DiagnoseSession(
        session=root, bottleneck="Synthetic operation", evidence=diagnosis_evidence(root)
    ))
    if staged:
        commit(repo, "value + 1, 90")
        operation(EvaluateSessionRound(session=root, candidate=repo, hypothesis="Stage parent"))
        formal_review = service_review(
            root, formal["conditions"], baseline, formal, root / "frozen/protocol",
            python=sys.executable, evaluation_prefix=prefix,
        )
        switched = operation(RefreshSessionReferences(
            target_review=Path(formal_review),
            session=root, next_stage=True, reason="Advance frozen stage",
        ))
        assert switched["reference_epoch"] == 1
        operation(DiagnoseSession(
            session=root, bottleneck="Formal workload", evidence=diagnosis_evidence(root),
        ))
        profile = formal_profile
    lease = DeviceLease(tmp_path / "leases")
    return root, baseline, candidates, profile, lease


def screen(root, candidates, profile, lease, *, cancel=None):
    profiles = {profile.registration: profile} if profile else None
    return operation(
        ScreenServiceCandidates(session=root, candidates=tuple(path for path, _ in candidates)),
        box_search_profiles=profiles, box_search_lease=lease, cancellation=cancel,
    )


def test_managed_box_search_uses_one_parent_and_keeps_round_and_final_independent(tmp_path):
    guard = {"max_rounds_without_refresh": 1}
    root, baseline, candidates, profile, lease = campaign(tmp_path, guard=guard)
    result = screen(root, candidates, profile, lease)
    assert result["status"] == "completed", result
    assert result["source"] == "box_hot_search"
    assert result["cleanup_verified"] is True
    assert result["comparison"] == {
        "protocol": "reference_then_candidate", "reference_guard": guard,
    }
    assert result["service_lifetime"] == {"scope": "attempt"}
    recorded = result["attempts"]
    executions = [row["execution"] for row in recorded]
    assert [row["revision"] for row in recorded] == [baseline, *[rev for _, rev in candidates]]
    assert [row["measurements"]["values"]["latency"] for row in executions] == [100, 80, 70]
    assert [row["quality_score"] for row in executions] == [1, 1, 0]
    assert [row["assessment"]["verdict"] for row in executions] == ["PASS", "PASS", "FAIL"]
    assert all(not row["assessment"]["eligible"] for row in executions)
    assert len({row["binding"]["service_id"] for row in executions}) == 1
    parent_workspace = str((root / recorded[0]["path"] / "workspace").resolve())
    activations, request_ids, pids = set(), set(), set()
    for row in executions:
        box = row["box"]
        assert box["parent_restored"] is True
        assert box["source_after"]["details"]["patch_stack"] == []
        activation = box["activation"]
        assert activation["loaded_root"] == parent_workspace
        assert activation["loaded_revision"] == baseline
        assert activation["profile"] == profile.registration
        assert activation["identity"]["instance_id"] == result["instance_id"]
        assert activation["identity"]["lease_id"] == result["lease_id"]
        activations.add(activation["identity"]["activation_id"])
        for step in row["steps"]:
            if step["id"] == "ready":
                assert step["result"]["loaded_root"] == parent_workspace
                assert step["result"]["loaded_revision"] == baseline
                pids.add(step["result"]["owner_pid"])
            if audit := step.get("box_request_audit"):
                for request in audit["requests"]:
                    ancestry = dict(request)
                    assert ancestry.pop("stage_id") == audit["stage_id"]
                    request_id = ancestry.pop("request_id")
                    assert request_id not in request_ids
                    request_ids.add(request_id)
                    assert ancestry == activation
    assert len(activations) == 3
    assert len(pids) == 1
    assert len(request_ids) == 3 * (1 + 2 * 2 + 2)
    assert operation(SessionStatus(session=root))["rounds"] == []

    chosen, revision = candidates[0]
    operation(EvaluateSessionRound(session=root, candidate=chosen, hypothesis="CPU source body"))
    with pytest.raises(ValueError, match="reference_rounds_exceeded"):
        screen(root, candidates, profile, lease)
    operation(FinalizeSession(session=root, reason="Independent confirmation"))
    for kind in ("rounds/round-01", "final"):
        attempted = list((root / kind).glob("attempt-*"))
        assert len(attempted) == 1
        execution = service_io.read(attempted[0] / "execution/execution.json")
        assert execution["assessment"]["verdict"] == "PASS"
        assert execution["cleanup_verified"] is True
        assert execution["binding"]["service_id"] != result["service_id"]
        ready = next(step["result"] for step in execution["steps"] if step["id"] == "ready")
        assert ready["owner_pid"] not in pids
        assert ready["loaded_revision"] == revision
        assert ready["loaded_root"] == str(attempted[0] / "workspace")
        assert "box" not in execution


def test_legacy_registration_digests():
    fields = dict(
        device="cpu", conditions_digest="conditions", protocol_digest="protocol",
        workload="work", workload_input=1, reset_items=(), warmup_requests=0,
        participant="worker", module="pkg.a", module_path="pkg/a.py", targets=("run",),
    )
    profile = BoxSearchProfile(id="fixture", qualification="cpu", **fields)
    assert profile.registration == (
        "sha256:672a5f7d4e28d298af7f0d6f4253dd13afa09a5e1602bdc5c38267698a241011"
    )
    assert box_search.LocalBoxSearchSpec(**fields).registration == (
        "sha256:ff942f144c8406d42cbd4684943dd5429245490fcf1cef5e9d6991276a2ca227"
    )


def test_runtime_box_source_scope_cannot_be_declared_as_companion_tests():
    policy = dict(
        id="fixture", qualification="cpu", round_qualification="cpu", device="cpu",
        conditions_digest="conditions", protocol_digest="protocol",
        workload="generate", workload_input={"prompt": "sample"},
        reset_items=["requests"], warmup_requests=1,
        participant="worker", native_serve={"model": "test", "source_roots": {
            "operators": "{candidate}/src/operators",
            "standalone": "{candidate}",
        }},
    )
    adapter = box_search.runtime_box_round_adapter({**policy, "companion_test_paths": ["tests/"]})
    def nominated(path, is_package=True):
        return adapter.module_for_path(path, package_exists=lambda _: is_package)

    assert nominated("src/operators/layer.py").module == "operators.layer"
    assert nominated("src/operators/operators.py").module == "operators.operators"
    assert nominated("src/operators/operators.py", is_package=False).module == "operators"
    assert nominated("standalone.py").module == "standalone"
    assert nominated("operators_extra.py") is None
    for overlap in ("src", "src/operators/layer.py", "standalone.py"):
        with pytest.raises(ValueError, match="Companion tests overlap"):
            box_search.runtime_box_round_adapter({**policy, "companion_test_paths": [overlap]})


def test_compound_profile_cli_enrollment(tmp_path):
    from inferrsi.apps.cli import box_search_profile

    payload = dict(
        id="fixture", qualification="cpu", device="cpu", conditions_digest="conditions",
        protocol_digest="protocol", workload="work", workload_input=1, reset_items=[],
        warmup_requests=0, participant="worker",
        modules=[{"module": "engine", "module_path": "engine.py", "targets": ["predict"]}],
        companion_test_paths=["tests/"], create_module_roots={"pkg": "src/pkg"},
    )
    path = tmp_path / "profile.json"
    atomic_write_json(path, payload)
    profile = box_search_profile._box_search_profile(path)
    assert profile.runtime_modules == (
        box_search.EnrolledModule("engine", "engine.py", ("predict",)),
    )
    legacy_fields = asdict(profile)
    assert legacy_fields.pop("worker_check_evidence") is False
    assert legacy_fields.pop("round_qualification") is None
    assert legacy_fields.pop("native_serve") is None
    assert legacy_fields.pop("rebuild") == ()
    assert legacy_fields.pop("sizes") is None
    assert legacy_fields.pop("release_old") is False
    assert legacy_fields.pop("drain_seconds") is None
    assert profile.registration == "sha256:" + source_hash(encode(legacy_fields).decode("ascii"))
    atomic_write_json(path, asdict(profile))
    assert box_search_profile._box_search_profile(path).registration == profile.registration
    atomic_write_json(path, {**payload, "worker_check_evidence": True})
    worker_profile = box_search_profile._box_search_profile(path)
    assert worker_profile.worker_check_evidence is True
    assert worker_profile.registration != profile.registration
    for overrides in (
        {"module": "engine"}, {"modules": []}, {"modules": payload["modules"] * 2},
        {"worker_check_evidence": "true"},
        {"companion_test_paths": ["engine.py"]}, {"companion_test_paths": ["src"]},
        {"modules": [{**payload["modules"][0], "module_path": "../engine.py"}]},
        {"modules": [{**payload["modules"][0], "role": "core"}]},
    ):
        atomic_write_json(path, {**payload, **overrides})
        with pytest.raises(ValueError):
            box_search_profile._box_search_profile(path)


def test_compound_native_serve_rejects_non_worker_roles():
    """Enforce worker-only module roles for native_serve across compound profile and local spec."""
    common = dict(
        device="cpu", conditions_digest="conditions", protocol_digest="protocol",
        workload="generate", workload_input={"prompt": "sample"},
        reset_items=("requests",), warmup_requests=0, participant="worker",
    )
    native_serve = {"model": "fixture"}
    worker_mod = EnrolledModule("engine", "engine.py", ("predict",), role="worker")
    expected_error = "native_http control_plane only supports worker role modules"

    def make_profile(modules, *, native=None, worker_check_evidence=False):
        return CompoundBoxSearchProfile(
            id="fixture", qualification="cpu", modules=modules,
            worker_check_evidence=worker_check_evidence, native_serve=native, **common,
        )

    def make_local(modules, *, native=None, worker_check_evidence=False):
        return box_search.LocalBoxSearchSpec(
            module=None, module_path=None, targets=(), modules=modules,
            adapter="native_vllm_serve" if native is not None else "attached_serving",
            worker_check_evidence=worker_check_evidence, native_serve=native, **common,
        )

    for role in ("core", "all"):
        disallowed = EnrolledModule("scoring.ops", "scoring/ops.py", ("adjust",), role=role)
        for modules in ((disallowed,), (worker_mod, disallowed)):
            with pytest.raises(ValueError, match=expected_error):
                make_profile(modules, native=native_serve)
            with pytest.raises(ValueError, match=expected_error):
                make_local(modules, native=native_serve)
            with pytest.raises(ValueError, match="invalid or overlapping enrolled module"):
                make_profile(modules, native=None)
            with pytest.raises(ValueError, match="invalid or overlapping enrolled module"):
                make_local(modules, native=None)

    native_profile = make_profile((worker_mod,), native=native_serve)
    native_local = make_local((worker_mod,), native=native_serve)
    assert native_profile.native_serve["control_plane"] == "native_http"
    assert native_profile.runtime_modules == (worker_mod,)
    assert native_local.runtime_modules == (worker_mod,)

    attached_profile = make_profile((worker_mod,), native=None, worker_check_evidence=True)
    attached_local = make_local((worker_mod,), native=None, worker_check_evidence=True)
    assert attached_profile.native_serve is None
    assert attached_profile.worker_check_evidence is True
    assert attached_local.native_serve is None
    assert attached_local.worker_check_evidence is True


@pytest.mark.parametrize("change", [
    "unknown", "delete", "rename", "mode", "symlink", "submodule", "init", "bad-name",
    "tests-only", "exact-path-descendant",
])
def test_compound_delta_rejects_ineligible_git_changes(tmp_path, change):
    repo = tmp_path
    git(repo, "init", "-q")
    parent = commit(repo, "value")
    module = box_search.EnrolledModule("engine", "engine.py", ("predict",))
    spec = box_search.CompoundBoxSearchProfile(
        id="fixture", qualification="cpu", device="cpu", conditions_digest="conditions",
        protocol_digest="protocol", modules=(module,), workload="work", workload_input=1,
        reset_items=(), warmup_requests=0, participant="worker",
        companion_test_paths=("tests",) if change == "exact-path-descendant" else ("tests/",),
        create_module_roots=(("pkg", "pkg"),),
    )
    engine = repo / "engine.py"
    (repo / "pkg").mkdir()
    (repo / "tests").mkdir()
    if change != "tests-only":
        engine.write_text("def predict(value): return value + 1\n")
    if change == "unknown":
        (repo / "tests-extra").write_text("outside enrolled paths")
    elif change == "delete":
        engine.unlink()
    elif change == "rename":
        engine.rename(repo / "pkg/moved.py")
    elif change == "mode":
        engine.chmod(0o755)
    elif change == "symlink":
        (repo / "tests/link").symlink_to(engine)
    elif change == "init":
        (repo / "pkg/__init__.py").touch()
    elif change == "bad-name":
        (repo / "pkg/has.dots.py").touch()
    elif change in ("tests-only", "exact-path-descendant"):
        (repo / "tests/test_engine.py").touch()
    git(repo, "add", ".")
    if change == "submodule":
        git(repo, "update-index", "--add", "--cacheinfo", f"160000,{parent},tests/link")
        git(repo, "config", "diff.ignoreSubmodules", "all")
    git(repo, "commit", "-qm", "fixture change")
    candidate = {"source_repo": str(repo), "revision": git(repo, "rev-parse", "HEAD")}
    delta, reason = box_search._classify_candidate_delta(
        {"revision": parent}, candidate, spec, time.time() + 10,
    )
    assert delta is None
    assert reason == (
        "candidate_delta_has_no_runtime_change" if change == "tests-only"
        else "candidate_delta_outside_enrolled_modules"
    )


@pytest.mark.parametrize("private_snapshot", [False, True])
def test_compound_companion_must_be_retained_in_candidate_workspace(tmp_path, private_snapshot):
    root, _, candidates, profile, lease = campaign(
        tmp_path, compound=True, includes=["engine.py", "scoring"],
    )
    candidate, revision = candidates[0]
    source = (root if private_snapshot else tmp_path) / "source-git"
    git(tmp_path / "repo", "worktree", "move", str(candidate), str(source))
    result = screen(root, [(source, revision)], profile, lease)
    if private_snapshot:
        assert result["source"] == "box_hot_search", result
        row = result["attempts"][1]["execution"]
        precheck = next(step for step in row["steps"] if step["id"] == "precheck")
        assert precheck["result"]["companion"] == "candidate"
    else:
        assert result["source"] == "independent_search", result
        assert result["fallback_reason"] == "candidate_delta_outside_workspace"


def test_compound_search_is_atomic_across_rejected_candidate_and_helper(tmp_path):
    root, baseline, candidates, profile, lease = campaign(tmp_path, compound=True)
    result = screen(root, candidates, profile, lease)
    assert result["source"] == "box_hot_search" and result["cleanup_verified"] is True, result
    rows = [row["execution"] for row in result["attempts"]]
    assert [r["assessment"]["verdict"] for r in rows] == [
        "PASS", "PASS", "PASS", "INCONCLUSIVE", "PASS",
    ], [(r["assessment"], r.get("box")) for r in rows]
    assert len({r["binding"]["service_id"] for r in rows}) == 1
    parent_source = rows[0]["box"]["parent_source"]
    assert rows[0]["box"]["source_before"] == parent_source
    assert all(
        receipt["operation_id"] != parent_source[key]["operation_id"]
        for row in rows[1:] for key, receipt in row["box"]["source_before"].items()
    )
    parent_modules = rows[0]["box"]["activation"]["modules"]
    precheck = next(step for step in rows[1]["steps"] if step["id"] == "precheck")
    assert precheck["result"]["companion"] == "candidate"
    retained = service_io.read(root / result["attempts"][1]["path"] / "execution/execution.json")
    assert retained["box"]["delta"]["companion_tests"] == ["tests/check.py"]
    assert [e["module"] for e in rows[1]["box"]["install"]["details"]["edits"]] == ["engine"]
    failed = rows[3]["box"]
    assert failed["install"]["phase"] == "rejected" and failed["parent_restored"] is True
    assert {
        key: r["details"]["source_hash"] for key, r in failed["source_after"].items()
    } == parent_modules
    seen = set()
    for i in (0, 1, 2, 4):
        box = rows[i]["box"]
        activation = box["activation"]
        source = tmp_path / "repo" if i == 0 else candidates[i - 1][0]
        enrolled = {"engine": "engine.py", "scoring.ops": "scoring/ops.py"}
        if i == 4:
            enrolled["scoring.extra"] = "scoring/extra.py"
        modules = {key: source_hash((source / path).read_text()) for key, path in enrolled.items()}
        assert activation["modules"] == modules
        assert activation["revision"] == (baseline if i == 0 else candidates[i - 1][1])
        assert activation["artifact_id"] == "sha256:" + runtime_manifest_digest(modules)
        if i:
            assert box["install"]["details"]["source_hashes"] == modules
            assert box["uninstall"]["details"]["source_hashes"] == parent_modules
        assert box["parent_restored"] is True
        assert {
            key: r["details"]["source_hash"] for key, r in box["source_after"].items()
        } == parent_modules
        assert all(v["details"]["patch_stack"] == [] for v in box["source_after"].values())
        targets = {"engine:predict", "scoring.ops:adjust"}
        if i == 4:
            targets.add("scoring.extra:shift")
        audits = [step["box_request_audit"] for step in rows[i]["steps"]
                  if "box_request_audit" in step]
        assert audits
        for stage in audits:
            for request in stage["requests"]:
                request_id = request["request_id"]
                assert request_id not in seen
                seen.add(request_id)
                assert request == {
                    **activation, "stage_id": stage["stage_id"], "request_id": request_id,
                    "witnesses": {target: {"hit": True, "calls": 1} for target in targets},
                }
    batch = (root / result["attempts"][0]["path"]).parent
    assert service_io.read(batch / "helper-cleanup.json") == {
        "registered": False, "imported": False, "package_attribute": False,
    }

    operation(EvaluateSessionRound(
        session=root, candidate=candidates[3][0], hypothesis="Independently run helper candidate",
    ))
    operation(FinalizeSession(session=root, reason="Independent confirmation"))
    for phase in ("rounds/round-01", "final"):
        (attempt,) = (root / phase).glob("attempt-*")
        execution = service_io.read(attempt / "execution/execution.json")
        assert execution["assessment"]["verdict"] == "PASS" and "box" not in execution
        assert execution["binding"]["service_id"] != rows[0]["binding"]["service_id"]


@pytest.mark.parametrize("boundary", ["check", "second_request"])
def test_compound_witness_must_hit_a_current_binding(tmp_path, monkeypatch, boundary):
    root, _, candidates, profile, lease = campaign(tmp_path, compound=True)
    control = box_search.ManagedBoxSearch.control

    def report_obsolete_hit(managed, message, deadline):
        reply = control(managed, message, deadline)
        if boundary == "check" and message.get("command", {}).get("operation") == "check":
            witnesses = reply["details"]["witnesses"]
            if "scoring.extra:shift" in witnesses:
                witnesses["scoring.extra:obsolete"] = witnesses["scoring.extra:shift"]
                witnesses["scoring.extra:shift"] = {"hit": False, "calls": 0}
        if boundary == "second_request" and len(reply.get("requests", [])) == 2:
            witnesses = reply["requests"][1]["witnesses"]
            if "scoring.extra:shift" in witnesses:
                witnesses["scoring.extra:obsolete"] = witnesses.pop("scoring.extra:shift")
        return reply

    monkeypatch.setattr(box_search.ManagedBoxSearch, "control", report_obsolete_hit)
    result = screen(root, candidates[3:], profile, lease)
    failed = result["attempts"][-1]["execution"]
    check = failed["box"]["check"]["details"]["witnesses"]
    if boundary == "check":
        assert check["scoring.extra:obsolete"]["hit"] is True
        assert check["scoring.extra:shift"]["hit"] is False
        assert "did not prove the current workload" in failed["assessment"]["reason"]
        return
    assert check["scoring.extra:shift"]["hit"] is True
    assert "lacks an enrolled target witness" in failed["assessment"]["reason"]
    step = next(step for step in failed["steps"] if step["id"] == failed["failed_stage"])
    first, second = step["box_request_audit"]["requests"]
    assert first["witnesses"]["scoring.extra:shift"]["hit"] is True
    assert second["witnesses"]["scoring.ops:adjust"]["hit"] is True
    assert second["witnesses"]["scoring.extra:obsolete"]["hit"] is True
    assert "scoring.extra:shift" not in second["witnesses"]


def test_unenrolled_profile_uses_independent_search(tmp_path):
    root, _, candidates, _, lease = campaign(tmp_path)
    evaluated = screen(root, candidates, None, lease)
    assert evaluated["status"] == "completed", evaluated
    assert evaluated["source"] == "independent_search"
    assert evaluated["fallback_reason"] == "profile_or_frozen_policy_not_enrolled"
    rows = [row["execution"] for row in evaluated["attempts"]]
    assert len({row["binding"]["service_id"] for row in rows}) == 3
    assert all(row["cleanup_verified"] and not row["assessment"]["eligible"] for row in rows)


@pytest.mark.parametrize(("fault", "attempt_count", "failure"), [
    ("wrong_activation", 1, "readiness did not bind"),
    ("stale_sample", 3, "stale or incompatible Box request evidence"),
    ("undrained_stream", 2, "warmup-001:"),
    ("undrained_restore", 2, "uninstall did not settle"),
    ("partial_rollback", 3, "code rolled_back"),
    ("unknown_rollback", 2, "uninstall did not settle"),
    ("timeout", 2, "install did not settle"),
    ("lost_owner", 2, "install did not settle"),
])
def test_fault_isolated_before_next_candidate(tmp_path, fault, attempt_count, failure):
    root, _, candidates, profile, lease = campaign(tmp_path, fault)
    result = screen(root, candidates, profile, lease)
    assert result["status"] == "inconclusive", result
    assert result["source"] == "box_hot_search"
    assert result["cleanup_verified"] is True
    assert len(result["attempts"]) == attempt_count
    failed = result["attempts"][-1]["execution"]
    assert failure in failed["assessment"]["reason"]
    assert failed["assessment"]["eligible"] is False
    assert not failed["box"].get("parent_restored")
    batch = (root / result["attempts"][0]["path"]).parent
    assert service_io.read(batch / "service/owner.json")["domain_empty"] is True
    with lease.acquire(profile.device):
        assert not (root / "service-search-owner.json").exists()


def test_incomplete_sample_retires_admission(tmp_path):
    identity = Identity("instance", "lease", "fixture", 0, "parent")
    admission = ServingAdmission(
        SimpleNamespace(identity=identity), profile="fixture", loaded_root=tmp_path,
        loaded_revision="parent", parent_hash="a" * 64,
    )

    def control(message):
        return decode(admission.handle(encode({"schema_version": SCHEMA_VERSION, **message})))

    with pytest.raises(BrokenPipeError), admission.request():
        raise BrokenPipeError("ordinary request disconnected")
    startup = control({"action": "startup"})["result"]
    provenance = {key: value for key, value in startup.items() if key != "pid"}
    deadline = time.monotonic() + 5

    def begin(stage_id):
        return control({"action": "begin", "stage": {
            "stage_id": stage_id, "provenance": provenance, "limit": 1, "deadline": deadline,
        }})

    assert begin("first")["result"] == {"stage_id": "first"}
    with admission.request("first"):
        pass
    finished = control({"action": "finish", "stage_id": "first", "deadline": deadline})
    assert finished["error"] == "in_doubt"
    assert "result" not in finished
    assert control({"action": "startup"})["error"] == "in_doubt"
    assert begin("second")["error"] == "stale_instance"


def test_retry_cannot_hide_a_disconnected_sample(tmp_path):
    root, _, candidates, profile, lease = campaign(tmp_path, "retry_disconnected_sample")
    result = screen(root, candidates, profile, lease)
    assert result["source"] == "box_hot_search"
    assert result["status"] == "inconclusive", result
    assert result["cleanup_verified"] is True
    assert len(result["attempts"]) == 2

    candidate = result["attempts"][1]
    execution = candidate["execution"]
    assert execution["failed_stage"] == "warmup-001"
    assert "service rejected control: in_doubt" in execution["assessment"]["reason"]
    assert execution["measurements"] is None
    assert not execution["assessment"]["eligible"]
    warmup = service_io.read(root / candidate["path"] / "execution/warmup-001/result.json")
    assert warmup["status"] == "completed" and len(warmup["box_requests"]) == 1


def _install_entered_markers(root):
    return sorted(
        path.relative_to(root).as_posix()
        for path in (root / "search").glob("*/install-entered")
    )


def _watch_install_marker(root, cancel, stop_watcher, *, timeout_seconds=15.0, poll_seconds=0.01):
    """Set cancel only after install-entered appears; never fabricate cancellation."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        if stop_watcher.is_set():
            markers = _install_entered_markers(root)
            trigger = (
                "screen_finished_before_cancel" if markers else "screen_finished_before_marker"
            )
            return {"trigger": trigger, "markers": markers}
        markers = _install_entered_markers(root)
        if markers:
            cancel.set()
            return {"trigger": "install_entered", "markers": markers}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"trigger": "watcher_timeout", "markers": []}
        stop_watcher.wait(min(poll_seconds, remaining))


def _cancellation_diagnostics(root, result, watcher_state, cancel, *, watcher_alive=False):
    attempts = []
    for index, attempt in enumerate(result.get("attempts", [])):
        execution = attempt.get("execution") or {}
        assessment = execution.get("assessment") or {}
        steps = execution.get("steps") or []
        attempts.append({
            "index": index,
            "path": attempt.get("path"),
            "failed_stage": execution.get("failed_stage"),
            "steps": [f"{step.get('id')}:{step.get('status')}" for step in steps],
            "verdict": assessment.get("verdict"),
            "reason": assessment.get("reason"),
            "cleanup_verified": execution.get("cleanup_verified"),
        })
    return {
        "watcher": dict(watcher_state),
        "watcher_alive": watcher_alive,
        "cancel_set": cancel.is_set(),
        "markers_on_disk": _install_entered_markers(root),
        "status": result.get("status"),
        "source": result.get("source"),
        "error": result.get("error"),
        "cleanup_error": result.get("cleanup_error"),
        "attempts": attempts,
        "result": result,
    }


def test_cancellation_terminates_owned_service(tmp_path):
    root, _, candidates, profile, lease = campaign(tmp_path, "cancelled")
    cancel = threading.Event()
    stop_watcher = threading.Event()
    watcher_state = {"trigger": "not_started", "markers": []}

    def request_cancel():
        watcher_state.update(_watch_install_marker(root, cancel, stop_watcher))

    thread = threading.Thread(target=request_cancel, daemon=True)
    thread.start()
    try:
        result = screen(root, candidates, profile, lease, cancel=cancel)
    finally:
        stop_watcher.set()
        thread.join(timeout=5)
    diagnostics = _cancellation_diagnostics(
        root, result, watcher_state, cancel, watcher_alive=thread.is_alive(),
    )
    assert not thread.is_alive(), diagnostics
    assert watcher_state["trigger"] == "install_entered", diagnostics
    assert cancel.is_set(), diagnostics
    assert result["status"] == "inconclusive", diagnostics
    assert result["cleanup_verified"] is True, diagnostics
    assert len(result["attempts"]) == 2, diagnostics
    last_reason = result["attempts"][-1]["execution"]["assessment"]["reason"]
    assert "install did not settle" in last_reason, diagnostics
    assert list((root / "search").glob("*/install-entered")), diagnostics


def test_cancellation_watcher_never_fabricates_cancel_without_marker(tmp_path):
    root = tmp_path / "campaign"
    batch = root / "search" / "batch-01"
    batch.mkdir(parents=True)

    timeout_cancel = threading.Event()
    timeout_stop = threading.Event()
    timed_out = _watch_install_marker(
        root, timeout_cancel, timeout_stop, timeout_seconds=0.02, poll_seconds=0.005,
    )
    assert timed_out == {"trigger": "watcher_timeout", "markers": []}
    assert not timeout_cancel.is_set()

    early_cancel = threading.Event()
    early_stop = threading.Event()
    early_stop.set()
    early = _watch_install_marker(root, early_cancel, early_stop, timeout_seconds=1.0)
    assert early == {"trigger": "screen_finished_before_marker", "markers": []}
    assert not early_cancel.is_set()

    marker = batch / "install-entered"
    marker.touch()

    late_cancel = threading.Event()
    late_stop = threading.Event()
    late_stop.set()
    late = _watch_install_marker(root, late_cancel, late_stop, timeout_seconds=1.0)
    assert late == {
        "trigger": "screen_finished_before_cancel",
        "markers": ["search/batch-01/install-entered"],
    }
    assert not late_cancel.is_set()

    matched_cancel = threading.Event()
    matched_stop = threading.Event()
    matched = _watch_install_marker(root, matched_cancel, matched_stop, timeout_seconds=1.0)
    assert matched == {
        "trigger": "install_entered",
        "markers": ["search/batch-01/install-entered"],
    }
    assert matched_cancel.is_set()

    synthetic_result = {
        "status": "inconclusive",
        "source": "box_hot_search",
        "cleanup_verified": True,
        "attempts": [{
            "path": "search/batch-01/parent",
            "execution": {
                "failed_stage": "service",
                "steps": [
                    {"id": "service", "status": "failed"},
                    {"id": "quality", "status": "skipped"},
                    {"id": "profile", "status": "skipped"},
                ],
                "assessment": {"verdict": "INCONCLUSIVE", "reason": "service: timeout"},
                "cleanup_verified": True,
            },
        }],
    }
    diagnostics = _cancellation_diagnostics(root, synthetic_result, early, early_cancel)
    assert diagnostics["watcher"]["trigger"] == "screen_finished_before_marker"
    assert diagnostics["cancel_set"] is False
    assert diagnostics["markers_on_disk"] == ["search/batch-01/install-entered"]
    assert diagnostics["status"] == "inconclusive"
    assert diagnostics["source"] == "box_hot_search"
    assert diagnostics["attempts"] == [{
        "index": 0,
        "path": "search/batch-01/parent",
        "failed_stage": "service",
        "steps": ["service:failed", "quality:skipped", "profile:skipped"],
        "verdict": "INCONCLUSIVE",
        "reason": "service: timeout",
        "cleanup_verified": True,
    }]
    assert diagnostics["result"] is synthetic_result


def test_unknown_cleanup_blocks_formal_attempt_and_device_reuse(tmp_path, monkeypatch):
    root, _, candidates, profile, lease = campaign(tmp_path, "unknown_cleanup")
    close = box_search.ManagedBoxSearch.close
    inspected = []

    def inspect_before_close(managed):
        if not managed._sealed:
            assert operation(SessionStatus(session=root))["box_search_cleanup_state"] == "running"
            for path in managed.directory.glob("*/execution/execution.json"):
                value = service_io.read(path)
                assert value["cleanup_verified"] is None
                assert value["assessment"]["reason"] == "search_batch_cleanup_pending"
                assert value["assessment"]["eligible"] is False
                if "checkpoint" in value:
                    assert value["checkpoint"]["assessment"] == value["assessment"]
                inspected.append(path)
        return close(managed)

    monkeypatch.setattr(box_search.ManagedBoxSearch, "close", inspect_before_close)
    result = screen(root, candidates, profile, lease)
    assert result["status"] == "inconclusive", result
    assert result["cleanup_verified"] is False
    assert len(inspected) == 3
    for attempt in result["attempts"]:
        retained = service_io.read(root / attempt["path"] / "execution/execution.json")
        assert retained == attempt["execution"]
        assert retained["assessment"]["verdict"] == "INCONCLUSIVE"
        assert retained["cleanup_verified"] is False
        assert retained["assessment"]["eligible"] is False
    status = operation(SessionStatus(session=root))
    assert status["box_search_cleanup_state"] == "unverified_terminal"
    assert status["next_action"] == "retire_unverified_service_search"
    assert status["box_search_owner_record"] == "service-search-owner.json"
    owner = service_io.read(root / status["box_search_owner_record"])
    assert owner["path"] == str(Path(result["attempts"][0]["path"]).parent)
    with pytest.raises(ValueError, match="This campaign cannot resume"):
        operation(RecoverSession(session=root))
    with pytest.raises(LeaseError, match="device quarantined"):
        lease.acquire(profile.device)
    with pytest.raises(ValueError, match="cleanup requires reconciliation"):
        path, _ = candidates[0]
        operation(EvaluateSessionRound(session=root, candidate=path, hypothesis="CPU body"))


def test_reactivation_of_same_revision_rejects_previous_request_receipts(tmp_path):
    root, _, candidates, profile, lease = campaign(tmp_path, "stale_sample")
    result = screen(root, [candidates[0], candidates[0]], profile, lease)
    assert result["status"] == "inconclusive", result
    assert result["cleanup_verified"] is True
    first, second = (row["execution"] for row in result["attempts"][1:])
    identity, reactivated = (row["box"]["activation"] for row in (first, second))
    assert identity["revision"] == reactivated["revision"]
    assert identity["artifact_id"] == reactivated["artifact_id"]
    assert identity["identity"]["activation_id"] != reactivated["identity"]["activation_id"]
    assert "stale or incompatible Box request evidence" in second["assessment"]["reason"]
    assert second["measurements"] is None


def test_candidate_matching_the_parent_revision_uses_independent_search(tmp_path):
    root, baseline, candidates, profile, lease = campaign(tmp_path)
    result = screen(root, [(tmp_path / "repo", baseline), candidates[0]], profile, lease)
    assert result["status"] == "completed", result
    assert result["source"] == "independent_search"
    assert result["fallback_reason"] == "candidate_matches_parent_revision"
    assert [row["revision"] for row in result["attempts"]] == [baseline, baseline, candidates[0][1]]


def test_unrelated_candidate_delta_uses_independent_search(tmp_path):
    root, _, candidates, profile, lease = campaign(tmp_path)
    other_change, _ = candidates[1]
    (other_change / "outside.py").write_text("# outside the enrolled module\n")
    git(other_change, "add", "outside.py")
    git(other_change, "commit", "-qm", "Additional path in candidate")
    result = screen(root, candidates, profile, lease)
    assert result["status"] == "completed", result
    assert result["source"] == "independent_search"
    assert result["fallback_reason"] == "candidate_delta_outside_enrolled_module"
    ids = {row["execution"]["binding"]["service_id"] for row in result["attempts"]}
    assert len(ids) == 3


@pytest.mark.parametrize("static_check,pre_check", [(True, None), (False, "l1")])
def test_opt_in_static_check_stays_on_the_independent_round_path(tmp_path, static_check, pre_check):
    root, _, candidates, profile, lease = campaign(
        tmp_path, static_check=static_check, pre_check=pre_check,
    )
    with pytest.raises(ValueError, match="session round for the frozen candidate static check"):
        screen(root, candidates, profile, lease)
    assert not (root / "search").exists()
    assert not (root / "service-search-owner.json").exists()


def test_frozen_reference_short_check_stays_on_the_independent_round_path(tmp_path):
    guard = {"max_rounds_without_refresh": 2, "short_check": {
        "command": ["{python}", "{protocol}/protocol.py", "short-check",
                    "{candidate}", "{service_receipt}", "{result}"],
        "metric_key": "seconds", "unit": "ms", "max_drift_pct": 1,
        "check_point": "before_comparison",
    }}
    root, _, candidates, profile, lease = campaign(tmp_path, guard=guard)
    with pytest.raises(ValueError, match="session round for the frozen reference short-check"):
        screen(root, candidates, profile, lease)
    assert not (root / "search").exists()
    assert not (root / "service-search-owner.json").exists()

    candidate, _ = candidates[0]
    operation(EvaluateSessionRound(session=root, candidate=candidate, hypothesis="CPU source"))
    (attempt,) = (root / "rounds/round-01").glob("attempt-*")
    execution = service_io.read(attempt / "execution/execution.json")
    assert execution["short_check"]["drift_pct"] == 0
    assert execution["assessment"]["verdict"] == "PASS"


def test_ordinary_ingress_is_excluded_during_sampled_windows(tmp_path):
    root, _, candidates, profile, lease = campaign(tmp_path, "admission_windows")
    result = screen(root, candidates, profile, lease)
    assert result["status"] == "completed", result
    batch = (root / result["attempts"][0]["path"]).parent
    assert (batch / "unscoped-accepted").is_file()
    assert (batch / "unscoped-rejected").is_file()


@pytest.mark.parametrize("hot", [False, True])
def test_staged_search_uses_the_active_reference_epoch(tmp_path, hot):
    root, _, candidates, profile, lease = campaign(tmp_path, staged=True)
    result = screen(root, candidates, profile if hot else None, lease)
    assert result["status"] == "completed", result
    assert result["source"] == ("box_hot_search" if hot else "independent_search")
    assert result["cleanup_verified"] is True
    for attempt in result["attempts"]:
        execution = attempt["execution"]
        binding = execution["binding"]
        assert binding["reference_epoch"] == 1
        assert binding["stage_id"] == binding["protocol_id"] == "formal"
        assert binding["stage_protocol"] == "frozen/protocol/formal.json"
        assert execution["assessment"]["eligible"] is False
        assert service_io.read(root / attempt["path"] / "execution/execution.json") == execution
    assert not (root / "service-search-owner.json").exists()
    status = operation(SessionStatus(session=root))
    assert status["reference_epoch"] == 1
    assert len(status["rounds"]) == 1


def test_prelaunch_exception_leaves_campaign_unblocked(tmp_path, monkeypatch):
    root, _, candidates, _, lease = campaign(tmp_path)
    write = _attempt.atomic_write_json

    def fail_request(path, value):
        if path.name == "request.json" and "search" in path.parts:
            assert not (root / "service-search-owner.json").exists()
            raise OSError("synthetic preparation failure")
        write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(_attempt, "atomic_write_json", fail_request)
        result = screen(root, candidates, None, lease)
    assert result["status"] == "inconclusive"
    assert result["cleanup_verified"] is True
    assert "synthetic preparation failure" in result["error"]
    assert not (root / "service-search-owner.json").exists()
    assert not list((root / "search").glob("**/service/owner.json"))
    assert screen(root, candidates, None, lease)["status"] == "completed"


def test_unstarted_box_construction_does_not_quarantine_device(tmp_path, monkeypatch):
    root, _, candidates, profile, lease = campaign(tmp_path)

    def fail_scratch(*args, **kwargs):
        raise OSError("synthetic scratch failure")

    with monkeypatch.context() as patch:
        patch.setattr(box_search, "TemporaryDirectory", fail_scratch)
        result = screen(root, candidates, profile, lease)
    assert result["status"] == "inconclusive"
    assert result["cleanup_verified"] is True
    assert "synthetic scratch failure" in result["error"]
    with lease.acquire(profile.device):
        assert not (root / "service-search-owner.json").exists()


@pytest.mark.parametrize("hot", [False, True])
def test_vanished_launcher_proves_no_service_and_allows_search_retry(tmp_path, hot):
    launcher = tmp_path / "synthetic-service-launcher"
    launcher.write_text('#!/bin/sh\nexec "$@"\n')
    launcher.chmod(0o755)
    root, _, candidates, profile, lease = campaign(tmp_path, launcher=launcher)
    launcher.rename(launcher.with_suffix(".held"))

    failed = screen(root, candidates, profile if hot else None, lease)
    assert failed["status"] == "inconclusive"
    assert failed["cleanup_verified"] is True
    assert failed["source"] == ("box_hot_search" if hot else "independent_search")
    assert len(failed["attempts"]) == 1
    parent = failed["attempts"][0]
    execution = parent["execution"]
    assert execution["assessment"]["verdict"] == "INCONCLUSIVE"
    assert execution["assessment"]["eligible"] is False
    assert execution["cleanup_verified"] is True
    assert "FileNotFoundError" in execution["assessment"]["reason"]
    precheck, service = execution["steps"][:2]
    assert precheck["id"] == "precheck" and precheck["cleanup_verified"] is True
    assert service["id"] == "service" and service["launch_status"] == "not_spawned"
    owner_dir = root if hot else root / parent["path"]
    proof = service_io.read(owner_dir / service["owner_path"])
    assert proof["launch_status"] == "not_spawned"
    assert proof["pid"] is proof["started_at"] is proof["process_group_id"] is None
    assert proof["ended_at"] and proof["domain_empty"] is True
    assert not (root / "service-search-owner.json").exists()
    assert operation(SessionStatus(session=root))["state"] == "active"
    with lease.acquire(profile.device):
        pass

    launcher.with_suffix(".held").rename(launcher)
    retried = screen(root, candidates, profile if hot else None, lease)
    assert retried["status"] == "completed", retried


def test_attached_lab_start_retries_connection_refused_between_bind_and_listen(tmp_path):
    """Startup polling tolerates bind()-before-listen() but fails fast on owner/protocol errors."""
    sock_path = tmp_path / "box.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    identity = Identity("inst", "act", "participant", 0, "epoch")
    provenance = {"profile": "p", "revision": "r1"}
    expected_reply = {"pid": os.getpid(), **provenance}
    refused = threading.Event()
    accepted = threading.Event()
    refused_count = 0

    class _FakeOwner:
        profile = SimpleNamespace(reset_items=("requests",))
        socket = sock_path
        end = time.monotonic() + 5.0
        process = SimpleNamespace(pid=os.getpid())
        loaded_revision = "r1"
        parent_hash = "h1"
        start_identity = identity
        cancellation = None
        owner_lost = False
        forced_error = None
        control_calls = 0

        def require_owner(self):
            if self.owner_lost:
                raise box_search.BoxSearchError("managed Box process owner was lost")

        def provenance(self, revision, artifact, ident):
            return provenance

        def control(self, message, deadline):
            nonlocal refused_count
            self.control_calls += 1
            if self.forced_error is not None:
                raise box_search.BoxSearchError("managed Box control channel failed") from (
                    self.forced_error
                )
            try:
                return box_search.ManagedBoxSearch.control(self, message, deadline)
            except box_search.BoxSearchError as error:
                if isinstance(error.__cause__, ConnectionRefusedError):
                    refused_count += 1
                    refused.set()
                raise

    def _listen_after_refusal():
        if not refused.wait(timeout=2.0):
            return
        server.listen(1)
        conn, _ = server.accept()
        with conn:
            conn.recv(4096)
            frame = encode({"schema_version": SCHEMA_VERSION, "result": expected_reply}) + b"\n"
            conn.sendall(frame)
            accepted.set()

    owner = _FakeOwner()
    lab = box_search._AttachedLab(owner)
    worker = threading.Thread(target=_listen_after_refusal, daemon=True)
    worker.start()
    try:
        assert lab.start(time.monotonic() + 2.0) == identity
        assert accepted.wait(timeout=1.0)
        assert refused_count >= 1
    finally:
        worker.join(timeout=1.0)
        server.close()

    # A bound socket that never listens expires with the last ConnectionRefusedError cause.
    hung_path = tmp_path / "hung.sock"
    hung = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    hung.bind(str(hung_path))
    owner.socket = hung_path
    try:
        with pytest.raises(
            TimeoutError, match="startup deadline expired \\(socket refused connections\\)"
        ) as exc:
            lab.start(time.monotonic() + 0.05)
        assert isinstance(exc.value.__cause__, ConnectionRefusedError)

        # A socket that never appears reports a distinct startup timeout diagnostic.
        owner.socket = tmp_path / "missing.sock"
        with pytest.raises(
            TimeoutError, match="startup deadline expired \\(socket never appeared\\)"
        ) as missing_exc:
            lab.start(time.monotonic() + 0.03)
        assert missing_exc.value.__cause__ is None

        # Non-ConnectionRefusedError control failures abort immediately without retrying.
        owner.socket = hung_path
        owner.control_calls = 0
        owner.forced_error = BrokenPipeError("peer reset")
        with pytest.raises(box_search.BoxSearchError, match="control channel failed"):
            lab.start(time.monotonic() + 2.0)
        assert owner.control_calls == 1

        # Lost process owner aborts immediately on require_owner() without calling control().
        owner.forced_error = None
        owner.control_calls = 0
        owner.owner_lost = True
        with pytest.raises(box_search.BoxSearchError, match="owner was lost"):
            lab.start(time.monotonic() + 2.0)
        assert owner.control_calls == 0
    finally:
        hung.close()


def test_single_candidate_managed_box_search_and_empty_rejection(tmp_path):
    root, baseline, candidates, profile, lease = campaign(tmp_path)
    with pytest.raises(ValueError, match="Provide at least one committed service candidate"):
        screen(root, [], profile, lease)

    result = screen(root, [candidates[0]], profile, lease)
    assert result["status"] == "completed", result
    assert result["source"] == "box_hot_search"
    assert result["qualification"] == "search_only"
    assert result["cleanup_verified"] is True
    assert [row["revision"] for row in result["attempts"]] == [baseline, candidates[0][1]]
    executions = [row["execution"] for row in result["attempts"]]
    assert [row["measurements"]["values"]["latency"] for row in executions] == [100, 80]
    assert [row["assessment"]["verdict"] for row in executions] == ["PASS", "PASS"]
    assert all(not row["assessment"]["eligible"] for row in executions)
    assert all(row["box"]["parent_restored"] is True for row in executions)
    assert all(row["box"]["source_after"]["details"]["patch_stack"] == [] for row in executions)
    assert len({row["binding"]["service_id"] for row in executions}) == 1
    assert len({
        row["box"]["activation"]["identity"]["activation_id"] for row in executions
    }) == 2
    assert not (root / "service-search-owner.json").exists()
    with lease.acquire(profile.device):
        pass


def test_cli_screen_candidates_forwards_box_profile_and_lease(tmp_path, capsys, monkeypatch):
    root, baseline, candidates, profile, _ = campaign(tmp_path)
    profile_path = tmp_path / "box-profile.json"
    profile_path.write_text(json.dumps(asdict(profile)) + "\n", encoding="utf-8")
    lease_dir = tmp_path / "cli-leases"
    lease_dir.mkdir()
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))

    # Single-candidate hot screening through CLI.
    assert cli_main([
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
        "--box-profile", str(profile_path),
        "--box-lease-dir", str(lease_dir),
    ]) == 0
    single = json.loads(capsys.readouterr().out)
    assert single["status"] == "completed", single
    assert single["source"] == "box_hot_search"
    assert single["qualification"] == "search_only"
    assert single["profile"] == profile.registration
    assert single["cleanup_verified"] is True
    assert [row["revision"] for row in single["attempts"]] == [baseline, candidates[0][1]]
    assert len({row["execution"]["binding"]["service_id"] for row in single["attempts"]}) == 1
    assert not (root / "service-search-owner.json").exists()

    # Multi-candidate hot screening through CLI.
    assert cli_main([
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
        "--candidate", str(candidates[1][0]),
        "--box-profile", str(profile_path),
        "--box-lease-dir", str(lease_dir),
    ]) == 0
    multi = json.loads(capsys.readouterr().out)
    assert multi["status"] == "completed", multi
    assert multi["source"] == "box_hot_search"
    assert multi["profile"] == profile.registration
    assert multi["cleanup_verified"] is True
    assert [row["revision"] for row in multi["attempts"]] == [
        baseline, candidates[0][1], candidates[1][1],
    ]
    assert len({row["execution"]["binding"]["service_id"] for row in multi["attempts"]}) == 1

    # Default CLI without --box-profile / --box-lease-dir preserves independent_search.
    assert cli_main([
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
    ]) == 0
    independent = json.loads(capsys.readouterr().out)
    assert independent["status"] == "completed", independent
    assert independent["source"] == "independent_search"
    assert independent["fallback_reason"] == "profile_or_frozen_policy_not_enrolled"
    assert len({row["execution"]["binding"]["service_id"] for row in independent["attempts"]}) == 2

    # Mismatched enrolled profile registration falls back cleanly to independent_search.
    other_profile = {**asdict(profile), "id": "other-profile"}
    other_path = tmp_path / "other-profile.json"
    other_path.write_text(json.dumps(other_profile) + "\n", encoding="utf-8")
    assert cli_main([
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
        "--box-profile", str(other_path),
        "--box-lease-dir", str(lease_dir),
    ]) == 0
    mismatched = json.loads(capsys.readouterr().out)
    assert mismatched["status"] == "completed", mismatched
    assert mismatched["source"] == "independent_search"
    assert mismatched["fallback_reason"] == "profile_or_frozen_policy_not_enrolled"


def test_cli_screen_candidates_rejects_invalid_box_runtime_options(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR", raising=False)
    root, _, candidates, profile, _ = campaign(tmp_path)
    profile_path = tmp_path / "box-profile.json"
    valid_payload = asdict(profile)
    profile_path.write_text(json.dumps(valid_payload) + "\n", encoding="utf-8")
    lease_dir = tmp_path / "cli-leases"
    lease_dir.mkdir()
    base = [
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
    ]

    # When INFERRSI_BOX_LEASE_DIR is unset, CLI fails closed with or without --box-lease-dir.
    with pytest.raises(SystemExit) as exc:
        cli_main([*base, "--box-profile", str(profile_path)])
    assert exc.value.code == 2
    assert "requires INFERRSI_BOX_LEASE_DIR" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        cli_main([*base, "--box-profile", str(profile_path), "--box-lease-dir", str(lease_dir)])
    assert exc.value.code == 2
    assert "requires INFERRSI_BOX_LEASE_DIR" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        cli_main([*base, "--box-lease-dir", str(lease_dir)])
    assert exc.value.code == 2
    assert "--box-lease-dir requires --box-profile" in capsys.readouterr().err

    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))

    symlink_profile = tmp_path / "symlink-profile.json"
    symlink_profile.symlink_to(profile_path)
    with pytest.raises(SystemExit) as exc:
        cli_main([
            *base, "--box-profile", str(symlink_profile), "--box-lease-dir", str(lease_dir),
        ])
    assert exc.value.code == 2
    assert "regular JSON file" in capsys.readouterr().err

    symlink_lease = tmp_path / "symlink-leases"
    symlink_lease.symlink_to(lease_dir)
    with pytest.raises(SystemExit) as exc:
        cli_main([
            *base, "--box-profile", str(profile_path), "--box-lease-dir", str(symlink_lease),
        ])
    assert exc.value.code == 2
    assert "non-symlink directory" in capsys.readouterr().err

    for name, bad_payload, expected_msg in (
        ("extra", {**valid_payload, "extra": 1}, "unexpected extra"),
        ("missing", {k: v for k, v in valid_payload.items() if k != "module"}, "missing module"),
        ("bool_warmup", {**valid_payload, "warmup_requests": True}, "nonnegative integer"),
        ("empty_targets", {**valid_payload, "targets": []}, "non-empty string list"),
    ):
        bad_path = tmp_path / f"bad-{name}.json"
        bad_path.write_text(json.dumps(bad_payload) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            cli_main([*base, "--box-profile", str(bad_path), "--box-lease-dir", str(lease_dir)])
        assert exc.value.code == 2
        assert expected_msg in capsys.readouterr().err


def test_cli_and_typed_session_share_device_lease_lock_and_quarantine(
    tmp_path, capsys, monkeypatch,
):
    root, _, candidates, profile, lease = campaign(tmp_path)
    profile_path = tmp_path / "box-profile.json"
    profile_path.write_text(json.dumps(asdict(profile)) + "\n", encoding="utf-8")
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    base = [
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
        "--box-profile", str(profile_path),
    ]

    # 1. Neither CLI nor typed session can bypass INFERRSI_BOX_LEASE_DIR with another dir.
    other_dir = tmp_path / "other-leases"
    other_dir.mkdir()
    with pytest.raises(SystemExit) as exc:
        cli_main([*base, "--box-lease-dir", str(other_dir)])
    assert exc.value.code == 2
    assert "does not match INFERRSI_BOX_LEASE_DIR" in capsys.readouterr().err

    with pytest.raises(ValueError, match="does not match INFERRSI_BOX_LEASE_DIR"):
        screen(root, [candidates[0]], profile, DeviceLease(other_dir))

    # 2. Typed session omitting explicit lease automatically binds INFERRSI_BOX_LEASE_DIR.
    typed_auto = screen(root, [candidates[0]], profile, None)
    assert typed_auto["status"] == "completed", typed_auto
    assert typed_auto["source"] == "box_hot_search"
    assert typed_auto["cleanup_verified"] is True

    # 3. A lock held by the typed session blocks CLI on the same device.
    with lease.acquire(profile.device):
        assert cli_main(base) == 0
        busy = json.loads(capsys.readouterr().out)
        assert busy["status"] == "inconclusive"
        assert "device busy" in busy["error"]

    # 4. A quarantine marker recorded by the typed session blocks CLI.
    lease.quarantine(profile.device, "typed session unverified cleanup")
    assert cli_main(base) == 0
    quarantined = json.loads(capsys.readouterr().out)
    assert quarantined["status"] == "inconclusive"
    assert "device quarantined" in quarantined["error"]
    lease._marker(profile.device).unlink()

    # 5. Once cleared, CLI using INFERRSI_BOX_LEASE_DIR succeeds without --box-lease-dir.
    assert cli_main(base) == 0
    ok = json.loads(capsys.readouterr().out)
    assert ok["status"] == "completed", ok
    assert ok["source"] == "box_hot_search"
    assert ok["cleanup_verified"] is True

    # 6. An unverified CLI cleanup quarantines the same device for typed-session callers.
    q_dir = tmp_path / "q"
    q_dir.mkdir()
    q_root, _, q_cands, q_profile, q_lease = campaign(q_dir, "unknown_cleanup")
    q_profile_path = tmp_path / "q-profile.json"
    q_profile_path.write_text(json.dumps(asdict(q_profile)) + "\n", encoding="utf-8")
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(q_lease.directory))
    assert cli_main([
        "session", "screen-candidates",
        "--session", str(q_root),
        "--candidate", str(q_cands[0][0]),
        "--box-profile", str(q_profile_path),
    ]) == 0
    cli_quarantine = json.loads(capsys.readouterr().out)
    assert cli_quarantine["status"] == "inconclusive"
    assert cli_quarantine["cleanup_verified"] is False
    with pytest.raises(LeaseError, match="device quarantined"):
        q_lease.acquire(q_profile.device)


def test_box_lease_dir_rejects_relative_env_and_shares_lock_across_cwds(
    tmp_path, capsys, monkeypatch,
):
    root, _, candidates, profile, lease = campaign(tmp_path)
    profile_path = tmp_path / "box-profile.json"
    profile_path.write_text(json.dumps(asdict(profile)) + "\n", encoding="utf-8")
    cwd_a = tmp_path / "cwd-a"
    cwd_b = tmp_path / "cwd-b"
    cwd_a.mkdir()
    cwd_b.mkdir()
    base = [
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidates[0][0]),
        "--box-profile", str(profile_path),
    ]

    # Relative INFERRSI_BOX_LEASE_DIR fails closed in both CLI and typed session.
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", "relative-leases")
    monkeypatch.chdir(cwd_a)
    with pytest.raises(SystemExit) as exc:
        cli_main(base)
    assert exc.value.code == 2
    assert "must be an absolute path" in capsys.readouterr().err

    monkeypatch.chdir(cwd_b)
    with pytest.raises(ValueError, match="must be an absolute path"):
        screen(root, [candidates[0]], profile, None)

    # Absolute INFERRSI_BOX_LEASE_DIR shares the exact lock and quarantine across different CWDs.
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    monkeypatch.chdir(cwd_a)
    with lease.acquire(profile.device):
        monkeypatch.chdir(cwd_b)
        assert cli_main(base) == 0
        busy = json.loads(capsys.readouterr().out)
        assert busy["status"] == "inconclusive"
        assert "device busy" in busy["error"]

    monkeypatch.chdir(cwd_a)
    lease.quarantine(profile.device, "cross-cwd quarantine")
    monkeypatch.chdir(cwd_b)
    assert cli_main(base) == 0
    quarantined = json.loads(capsys.readouterr().out)
    assert quarantined["status"] == "inconclusive"
    assert "device quarantined" in quarantined["error"]
    lease._marker(profile.device).unlink()

    assert cli_main(base) == 0
    ok = json.loads(capsys.readouterr().out)
    assert ok["status"] == "completed", ok
    assert ok["source"] == "box_hot_search"
    assert ok["cleanup_verified"] is True


def test_warmup_requests_zero_skips_stage_admission_and_settles_box_ready(tmp_path):
    from dataclasses import replace

    from inferrsi.box.protocol import BoxError, Identity
    from inferrsi.box.serving import ServingAdmission
    from inferrsi.harness.evaluator.service_evidence import _box_ready
    from inferrsi.harness.executor.serving.box_search import (
        BoxSearchProfile,
        ManagedBoxSearch,
        NativeVllmBoxSearch,
    )

    adm = ServingAdmission(
        endpoint=None,
        profile="sha256:" + "a" * 64,
        loaded_root=str(tmp_path),
        loaded_revision="rev0",
        parent_hash="sha256:" + "0" * 64,
    )
    adm._provenance = {
        "profile": "sha256:" + "a" * 64,
        "loaded_root": str(tmp_path),
        "loaded_revision": "rev0",
        "revision": "rev1",
        "artifact_id": "sha256:" + "b" * 64,
        "identity": asdict(Identity("i1", "l1", "w0", 1, "act1")),
    }
    with pytest.raises(BoxError) as exc:
        adm._begin({
            "stage": {
                "stage_id": "s-zero",
                "provenance": adm._provenance,
                "limit": 0,
                "deadline": time.monotonic() + 30.0,
            }
        })
    assert exc.value.code == "invalid_request"

    prof_zero = BoxSearchProfile(
        id="p-zero",
        qualification="q1",
        device="cuda:0",
        conditions_digest="sha256:" + "1" * 64,
        protocol_digest="sha256:" + "2" * 64,
        module="m",
        module_path="m.py",
        targets=("fn",),
        workload="w",
        workload_input={},
        reset_items=(),
        warmup_requests=0,
        participant="p1",
        round_qualification="rq1",
    )
    settings = {
        "sampling": {"stage_timeout_seconds": 10},
        "scenarios": [{"requests": 2}],
        "quality": {"samples": 1},
    }
    attached = ManagedBoxSearch(tmp_path, prof_zero, settings, None)
    attached.control = lambda *a, **kw: pytest.fail("warmup_requests=0 must skip admission")
    assert attached.begin_stage("warmup-001", time.monotonic() + 10.0) is None

    native = NativeVllmBoxSearch(tmp_path, prof_zero, settings, None)
    native.require_owner = lambda: None
    native._assert_admission_open = lambda: None
    ident = Identity("i1", "l1", "w0", 1, "act1")
    native.box = type("FakeBox", (), {"identity": ident, "isolated": False})()
    native._stage_identity = ident
    native._lab = type("FakeLab", (), {
        "is_paused": lambda *a, **kw: pytest.fail("warmup_requests=0 must skip native warmup"),
    })()
    assert native.begin_stage("warmup-001", time.monotonic() + 10.0) is None

    root = tmp_path / "campaign"
    (root / "search" / "res1" / "service").mkdir(parents=True)
    (root / "frozen").mkdir(parents=True)
    owner = {
        "pid": 4321,
        "cwd": str(tmp_path / "loaded"),
        "revision": "rev0",
        "service_id": "svc1",
        "conditions": {"model": "m"},
    }
    (root / "search" / "res1" / "service" / "owner.json").write_text(json.dumps(owner))
    (root / "frozen" / "box-round-profile.json").write_text(json.dumps(asdict(prof_zero)))

    reg = prof_zero.registration
    plan = {"box_round": {"registration": reg, "native_tensor_parallel_size": 1}}
    ident_dict = asdict(ident)
    activation = {
        "revision": "rev1",
        "profile": reg,
        "loaded_revision": "rev0",
        "loaded_root": owner["cwd"],
        "identity": ident_dict,
    }
    ready = {
        "ready": True,
        "ownership": "local_process_domain",
        "owner_pid": 4321,
        "loaded_root": owner["cwd"],
        "loaded_revision": "rev0",
    }
    record = {"revision": "rev1", "role": "candidate", "kind": "round"}
    good_measure = {
        "stage": "measure-001",
        "stage_id": "s-m1",
        "activation_id": "act1",
        "mode": "native_vllm_pause",
        "control_plane": "native_http",
        "counter_source": "proxy_stage",
        "requests_required": 4,
        "completed_requests_delta": 4,
        "metrics_delta": None,
        "verified": True,
    }

    def make_exec(stages, extra_steps):
        return {
            "binding": {"service_id": "svc1", "conditions": {"model": "m"}},
            "steps": [
                {
                    "id": "service",
                    "pid": 4321,
                    "owner_path": "search/res1/service/owner.json",
                    "status": "completed",
                },
                *extra_steps,
            ],
            "box": {
                "activation": activation,
                "workers": [{"rank": 0, "pid": 9999, "device": "cuda:0"}],
                "check": {
                    "code": "ok",
                    "identity": ident_dict,
                    "transaction_id": "tx1",
                    "details": {"participants": {"workers/rank0": {"pid": 9999}}},
                },
                "evaluation_reset": {"code": "ok", "identity": ident_dict},
                "install": {"code": "ok"},
                "drain_window_verification": {
                    "mode": "native_vllm_pause",
                    "control_plane": "native_http",
                    "check_transaction_id": "tx1",
                    "activation_id": "act1",
                    "verified": True,
                    "stages": stages,
                },
            },
        }

    ex_zero_warmup = make_exec(
        [good_measure],
        [
            {"id": "warmup-001", "status": "completed"},
            {"id": "measure-001", "status": "completed", "box_request_audit": good_measure},
        ],
    )
    assert _box_ready(root, plan, record, ex_zero_warmup, ready, lambda s: {"status": "completed"})

    prof_compound_zero = CompoundBoxSearchProfile(
        id="p-compound-zero",
        qualification="q1",
        device="cuda:0",
        conditions_digest="sha256:" + "1" * 64,
        protocol_digest="sha256:" + "2" * 64,
        modules=(EnrolledModule("m", "m.py", ("fn",)),),
        workload="w",
        workload_input={},
        reset_items=(),
        warmup_requests=0,
        participant="p1",
        round_qualification="rq1",
    )
    plan_compound = {
        "box_round": {
            "registration": prof_compound_zero.registration,
            "native_tensor_parallel_size": 1,
        }
    }
    (root / "frozen" / "box-round-profile.json").write_text(
        json.dumps(asdict(prof_compound_zero))
    )
    ex_compound = make_exec(
        [good_measure],
        [
            {"id": "warmup-001", "status": "completed"},
            {"id": "measure-001", "status": "completed", "box_request_audit": good_measure},
        ],
    )
    ex_compound["box"]["activation"] = {**activation, "profile": prof_compound_zero.registration}
    assert _box_ready(
        root, plan_compound, record, ex_compound, ready, lambda s: {"status": "completed"}
    )

    (root / "frozen" / "box-round-profile.json").unlink()
    assert not _box_ready(
        root, plan, record, ex_zero_warmup, ready, lambda s: {"status": "completed"}
    )

    prof_mismatched_zero = replace(prof_zero, id="p-other-zero")
    assert prof_mismatched_zero.registration != reg
    (root / "frozen" / "box-round-profile.json").write_text(
        json.dumps(asdict(prof_mismatched_zero))
    )
    assert not _box_ready(
        root, plan, record, ex_zero_warmup, ready, lambda s: {"status": "completed"}
    )

    prof_one = replace(prof_zero, warmup_requests=1)
    plan_one = {
        "box_round": {"registration": prof_one.registration, "native_tensor_parallel_size": 1}
    }
    (root / "frozen" / "box-round-profile.json").write_text(json.dumps(asdict(prof_one)))
    ex_one = make_exec(
        [good_measure],
        [
            {"id": "warmup-001", "status": "completed"},
            {"id": "measure-001", "status": "completed", "box_request_audit": good_measure},
        ],
    )
    ex_one["box"]["activation"] = {**activation, "profile": prof_one.registration}
    assert not _box_ready(
        root, plan_one, record, ex_one, ready, lambda s: {"status": "completed"}
    )

    prof_bool = replace(prof_zero, warmup_requests=False)
    plan_bool = {
        "box_round": {"registration": prof_bool.registration, "native_tensor_parallel_size": 1}
    }
    (root / "frozen" / "box-round-profile.json").write_text(json.dumps(asdict(prof_bool)))
    ex_bool = make_exec(
        [good_measure],
        [
            {"id": "warmup-001", "status": "completed"},
            {"id": "measure-001", "status": "completed", "box_request_audit": good_measure},
        ],
    )
    ex_bool["box"]["activation"] = {**activation, "profile": prof_bool.registration}
    assert not _box_ready(
        root, plan_bool, record, ex_bool, ready, lambda s: {"status": "completed"}
    )

    (root / "frozen" / "box-round-profile.json").write_text(json.dumps(asdict(prof_zero)))
    zero_measure = {**good_measure, "requests_required": 0, "completed_requests_delta": 0}
    ex_zero_measure = make_exec(
        [zero_measure],
        [{"id": "measure-001", "status": "completed", "box_request_audit": zero_measure}],
    )
    assert not _box_ready(
        root, plan, record, ex_zero_measure, ready, lambda s: {"status": "completed"}
    )
    zero_quality = {
        **good_measure,
        "stage": "quality",
        "stage_id": "s-q1",
        "requests_required": 0,
        "completed_requests_delta": 0,
    }
    ex_zero_quality = make_exec(
        [good_measure, zero_quality],
        [
            {"id": "measure-001", "status": "completed", "box_request_audit": good_measure},
            {"id": "quality", "status": "completed", "box_request_audit": zero_quality},
        ],
    )
    assert not _box_ready(
        root, plan, record, ex_zero_quality, ready, lambda s: {"status": "completed"}
    )

