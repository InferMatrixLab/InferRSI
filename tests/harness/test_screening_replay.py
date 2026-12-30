"""Verify pure read-only offline replay for retained L0 and L1 screening attempts."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from inferrsi.harness import manager
from inferrsi.harness.evaluator import _l1_gate as l1_gate
from inferrsi.harness.evaluator import screening_replay as screening_replay_module
from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence
from inferrsi.harness.manager import _l1_device as l1_device
from inferrsi.harness.manager import _l1_worker as l1_worker
from inferrsi.harness.manager import _round_worker as round_worker
from inferrsi.harness.manager import _static_round as static_round
from inferrsi.harness.records import service_io
from inferrsi.harness.records.artifact_primitives import digest, sha256
from inferrsi.harness.records.atomic_json import atomic_write_json, durable_write_json
from inferrsi.knowledge.ranking_policy import managed_ranking_policy
from tests.fixtures.l1_probe import finish_measurement
from tests.fixtures.service_reuse import (
    begin as begin_service_campaign,
)
from tests.fixtures.service_reuse import (
    call as call_service_campaign,
)
from tests.fixtures.service_reuse import (
    commit as commit_service_repo,
)
from tests.fixtures.service_reuse import (
    settings as service_settings,
)
from tests.fixtures.target_review import calibrated_request

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="L0/L1 snapshot bridge uses Git",
)


def _snapshot(directory: Path) -> dict[Path, tuple[bytes, int]]:
    return {
        path.relative_to(directory): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.rglob("*")
        if path.is_file() and not path.is_symlink()
    }


def _resign_attempt(root: Path, bucket: str, attempt_path: str, mutate) -> None:
    obs_path = root / attempt_path / "observation.json"
    obs_doc = json.loads(obs_path.read_text(encoding="utf-8"))
    mutate(obs_doc)
    atomic_write_json(obs_path, obs_doc)
    new_digest = sha256(obs_path)
    state_path = root / "state.json"
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    for index, item in enumerate(state_doc[bucket]):
        if item["path"] == attempt_path:
            state_doc[bucket][index] = {**obs_doc, "observation_sha256": new_digest}
    atomic_write_json(state_path, state_doc)


def _make_manifest(base: Path) -> Path:
    operator = base / "operator"
    operator.mkdir(parents=True, exist_ok=True)
    asset = operator / "inputs.json"
    asset.write_text('{"model": "private-op-fixture"}', encoding="utf-8")
    manifest = operator / "manifest.json"
    manifest.write_text(
        json.dumps({
            "schema_version": 1,
            "backend": "cuda",
            "device_model": "private-device-fixture",
            "probes": ["L1_A", "L1_B"],
            "assets": {
                "adapter": asset.name,
                "op_shape_corpus": asset.name,
                "layer_slice_2l": asset.name,
            },
            "thresholds": {"degradation_pct": 4.25},
        }),
        encoding="utf-8",
    )
    return manifest


def _make_harness(tmp_path: Path, *, sequential: bool) -> SimpleNamespace:
    base = tmp_path.resolve() / ("sequential" if sequential else "ordinary")
    repo = base / "source"
    protocol = base / "protocol"
    root = base / "campaign"
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    instructions = base / "TASK.md"
    instructions.write_text("Synthetic CPU screening evaluation", encoding="utf-8")
    (protocol / "evaluate.py").write_text(
        """
import json, sys
from pathlib import Path

mode, supplied_source, result = sys.argv[1:]
source = Path(supplied_source)
is_baseline = source.name == 'baseline'
if mode == 'quality':
    payload = {'correct': True, 'dataset': 'fixture'}
else:
    payload = {'metric': 10 if is_baseline else 15}
Path(result).write_text(json.dumps(payload), encoding='utf-8')
""",
        encoding="utf-8",
    )
    evidence = base / "bottleneck.txt"
    evidence.write_text(
        "Synthetic evidence measured one operation before selecting a change.",
        encoding="utf-8",
    )
    (repo / "candidate.py").write_text("def compute(x):\n    return x\n", encoding="utf-8")
    kernel_dir = repo / "kernels"
    kernel_dir.mkdir()
    (kernel_dir / "op.py").write_text("def kernel(x):\n    return x\n", encoding="utf-8")
    sched_dir = repo / "scheduler"
    sched_dir.mkdir()
    (sched_dir / "policy.py").write_text("def choose(n):\n    return n\n", encoding="utf-8")

    def run(request, **options):
        return manager.run_session(
            request(session=root, **options),
            ranking_policy_for=managed_ranking_policy,
            assess_packaged=None,
        )

    def start(**overrides):
        common = '"{python}" "{protocol}/evaluate.py"'
        options = dict(
            repo=repo,
            include=["candidate.py", "kernels", "scheduler"],
            protocol=protocol,
            instructions=instructions,
            rounds=6,
            round_mode="up_to",
            max_minutes=3,
            evaluation_timeout_seconds=20,
            condition="synthetic-cpu",
            measure_command=common + ' measure "{candidate}" "{result}"',
            quality_command=common + ' quality "{candidate}" "{result}"',
            metric_key="metric",
            metric_unit="items/second",
            quality_benchmark="fixture",
            quality_key="correct",
            scope="cpu",
            direction="maximize",
            min_improvement_pct=5,
            repetitions=1,
            warmups=0,
        )
        if sequential:
            options["comparison"] = "reference_then_candidate"
            options["reference_guard"] = overrides.pop(
                "reference_guard", {"max_age_seconds": 120},
            )
        else:
            options["comparison"] = "abba"
        return run(calibrated_request, **{**options, **overrides})

    def diagnose():
        return run(manager.DiagnoseSession, bottleneck="Measured operation", evidence=evidence)

    def submit(hypothesis: str, metric: float = 15, **options):
        return run(manager.EvaluateSessionRound, candidate=repo, hypothesis=hypothesis, **options)

    def write(rel: str, text: str) -> None:
        (repo / rel).write_text(text, encoding="utf-8")

    def latest_attempt(bucket: str | None = None) -> dict:
        state_doc = json.loads((root / "state.json").read_text(encoding="utf-8"))
        if bucket is not None:
            return state_doc[bucket][-1]
        if state_doc.get("unrun_attempts"):
            return state_doc["unrun_attempts"][-1]
        primary = "attempts" if sequential else "rounds"
        return state_doc[primary][-1]

    return SimpleNamespace(
        base=base,
        root=root,
        repo=repo,
        write=write,
        run=run,
        start=start,
        diagnose=diagnose,
        submit=submit,
        latest_attempt=latest_attempt,
    )


@pytest.fixture
def ordinary_screening(tmp_path: Path) -> SimpleNamespace:
    return _make_harness(tmp_path, sequential=False)


@pytest.fixture
def sequential_screening(tmp_path: Path) -> SimpleNamespace:
    return _make_harness(tmp_path, sequential=True)


def _accept_probe(directory, pending):
    accepted_at = time.time()
    durable_write_json(directory / l1_worker.ACCEPTED, {
        "attempt_id": pending["attempt_id"], "snapshot_id": pending["pre_check"]["snapshot_id"],
        "accepted_at": accepted_at,
    }, exclusive=True)
    return accepted_at


def _install_device_probe_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    evidence: dict,
    *,
    crashed_supervisor: bool = False,
    finished_at_offset: float = 0.05,
    finish_at_deadline: bool = False,
    force_details_split: bool = False,
    status_override: str | None = None,
    cleanup_verified: bool = True,
) -> None:
    def fake_dispatch(root: Path, pending: dict, l1_deadline: float, evaluation_deadline: float):
        directory = root / pending["path"]
        attempt_id = pending["attempt_id"]
        snapshot_id = pending["pre_check"]["snapshot_id"]
        started_at = time.time()
        finished_at = l1_deadline if finish_at_deadline else started_at + finished_at_offset
        accepted_path = directory / l1_worker.ACCEPTED
        if not accepted_path.exists():
            durable_write_json(
                accepted_path,
                {
                    "attempt_id": attempt_id,
                    "snapshot_id": snapshot_id,
                    "accepted_at": started_at,
                },
                exclusive=True,
            )
        work = root / f".private/l1-device-{attempt_id}"
        work.mkdir(parents=True, exist_ok=True)
        result_path = work / "result.json"
        if not result_path.exists():
            record = {
                "attempt_id": attempt_id,
                "snapshot_id": snapshot_id,
                "finished_at": finished_at,
                "evidence": dict(evidence),
            }
            if force_details_split:
                with monkeypatch.context() as sub:
                    sub.setattr(l1_device.service_io, "JSON_SIZE_LIMIT", 500)
                    l1_device._publish(work, record)
            else:
                l1_device._publish(work, record)
        result = l1_device.measurement(root, attempt_id, snapshot_id)
        if not crashed_supervisor:
            finished_path = directory / l1_worker.FINISHED
            if not finished_path.exists():
                status = status_override or l1_worker.SUCCEEDED
                durable_write_json(
                    finished_path,
                    {
                        "attempt_id": attempt_id,
                        "snapshot_id": snapshot_id,
                        "status": status,
                        "cleanup_verified": cleanup_verified,
                        "evidence": {"measurement_id": digest(result), "measured_at": finished_at},
                        "finished_at": finished_at,
                    },
                    exclusive=True,
                )
        return l1_worker.probe_state(
            directory,
            attempt_id,
            l1_deadline,
            evaluation_deadline,
            snapshot_id=snapshot_id,
            root=root,
        )

    monkeypatch.setattr(l1_worker, "dispatch", fake_dispatch)


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
@pytest.mark.parametrize(
    ("scenario", "expected_verdict", "expected_basis", "expected_allow"),
    [
        ("clear", "PASS", "clear", True),
        ("rejected_syntax", "FAIL", "rejected", False),
        ("timeout", "timeout", "timeout", True),
        ("cancelled", "INCONCLUSIVE", "cancelled", False),
        ("session_ended", "INCONCLUSIVE", "session_ended", False),
        ("deadline_after_clear", "PASS", "clear", True),
    ],
)
def test_l0_screening_live_vs_replay_parity(
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    session_kind: str,
    scenario: str,
    expected_verdict: str,
    expected_basis: str,
    expected_allow: bool,
):
    c = sequential_screening if session_kind == "sequential" else ordinary_screening
    c.start(candidate_pre_check="l0")
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()

    if scenario == "rejected_syntax":
        (c.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
        c.submit("l0-syntax-error", 15)
    elif scenario == "clear":
        c.write("candidate.py", "def compute(x):\n    return x + 1\n")
        c.submit("l0-clear", 15)
    elif scenario == "timeout":
        c.write("candidate.py", "def compute(x):\n    return x + 1\n")
        monkeypatch.setattr(
            static_round,
            "scan",
            lambda *args, **kwargs: {"status": "waiting", "coverage_gaps": 1},
        )
        original_outcome = static_round.outcome
        monkeypatch.setattr(
            static_round,
            "outcome",
            lambda check, now, report=None, cancel=None, **kw: (
                "timeout"
                if check["status"] == "waiting"
                else original_outcome(check, now, report, cancel, **kw)
            ),
        )
        c.submit("l0-timeout", 15)
    elif scenario == "cancelled":
        c.write("candidate.py", "def compute(x):\n    return x + 1\n")
        monkeypatch.setattr(static_round, "scan", lambda *args, **kwargs: {"cancel": True})
        c.submit("l0-cancelled", 15)
    elif scenario == "session_ended":
        c.write("candidate.py", "def compute(x):\n    return x + 1\n")
        monkeypatch.setattr(
            static_round, "scan", lambda *args, **kwargs: {"status": "session_ended"},
        )
        c.submit("l0-session-ended", 15)
    else:
        c.write("candidate.py", "def compute(x):\n    return x + 1\n")
        monkeypatch.setattr(round_worker, "dispatch", lambda *args, **kwargs: round_worker.EXPIRED)
        c.submit("l0-deadline-after-clear", 15)

    bucket = (
        "unrun_attempts"
        if scenario in ("cancelled", "session_ended", "deadline_after_clear")
        else ("attempts" if session_kind == "sequential" else "rounds")
    )
    attempt = c.latest_attempt(bucket)

    before = _snapshot(c.root)
    replayed = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert replayed["status"] == "verified"
    assert replayed["mode"] == session_kind
    assert replayed["level"] == "l0"
    assert replayed["verdict"] == expected_verdict
    assert replayed["basis"] == expected_basis
    assert replayed["allow_downstream"] is expected_allow
    assert replayed["device_executed"] is False
    assert replayed["public_report"] == l1_gate.build_public_report("l0", attempt["static_check"])
    assert _snapshot(c.root) == before

    monkeypatch.chdir(c.root)
    assert replay_screening_attempt_evidence(Path("."), attempt["path"]) == replayed
    assert _snapshot(c.root) == before


def test_l0_input_changed_ordinary_replays_and_post_clear_frozen_tamper_refuses(
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
):
    c_ord = ordinary_screening
    c_ord.start(candidate_pre_check="l0")
    c_ord.diagnose()
    c_ord.write("candidate.py", "def compute(x):\n    return x + 1\n")
    monkeypatch.setattr(
        static_round,
        "scan",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("simulated interruption")),
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        c_ord.submit("l0-input-changed", 15)
    monkeypatch.undo()
    (c_ord.root / "frozen/TASK.md").write_text("mutated-while-waiting", encoding="utf-8")
    c_ord.run(manager.RecoverSession)
    ord_attempt = c_ord.latest_attempt("rounds")
    assert ord_attempt["static_check"]["status"] == "input_changed"
    before_ord = _snapshot(c_ord.root)
    replayed = replay_screening_attempt_evidence(c_ord.root, ord_attempt["path"])
    assert replayed["status"] == "verified"
    assert replayed["level"] == "l0"
    assert replayed["verdict"] == "INCONCLUSIVE"
    assert replayed["basis"] == "input_changed"
    assert replayed["allow_downstream"] is False
    assert _snapshot(c_ord.root) == before_ord

    c_seq = sequential_screening
    c_seq.start(candidate_pre_check="l0")
    c_seq.run(manager.BaselineSession)
    c_seq.diagnose()
    c_seq.write("candidate.py", "def compute(x):\n    return x + 1\n")
    monkeypatch.setattr(
        static_round,
        "scan",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("simulated interruption")),
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        c_seq.submit("l0-post-clear-tamper", 15)
    monkeypatch.undo()
    (c_seq.root / "frozen/TASK.md").write_text("mutated-after-waiting", encoding="utf-8")
    c_seq.run(manager.RecoverSession)
    seq_attempt = c_seq.latest_attempt("attempts")
    assert seq_attempt["static_check"]["status"] == "clear"
    refused = replay_screening_attempt_evidence(c_seq.root, seq_attempt["path"])
    assert refused["status"] == "refused"
    assert "verdict" not in refused


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
@pytest.mark.parametrize(
    ("scenario", "expected_verdict", "expected_basis", "expected_allow", "expected_device"),
    [
        ("l0_reject", "FAIL", "l0_reject", False, False),
        ("static_only_pass", "PASS", "static_only", True, False),
        ("device_pass_with_full_evidence", "PASS", "device_probe", True, True),
        ("device_hard_fail", "FAIL", "device_probe", False, True),
        ("missing_assets", "INCONCLUSIVE", "missing_evidence", True, False),
        ("l0_timeout", "timeout", "l0_timeout", True, False),
        ("l1_timeout", "timeout", "l1_timeout", True, False),
        ("l0_cancelled", "INCONCLUSIVE", "cancelled", False, False),
        ("l1_cancelled", "INCONCLUSIVE", "cancelled", False, False),
        ("l0_session_ended", "INCONCLUSIVE", "session_ended", False, False),
        ("input_changed_l0", "INCONCLUSIVE", "input_changed", False, False),
        ("version_changed_l0", "INCONCLUSIVE", "version_changed", False, False),
        ("manifest_input_changed", "INCONCLUSIVE", "input_changed", False, False),
        ("l1_interrupted_cleanup", "INCONCLUSIVE", "missing_evidence", True, False),
        ("crashed_supervisor_fail", "FAIL", "device_probe", False, True),
        ("crashed_supervisor_pass", "PASS", "device_probe", True, True),
    ],
)
def test_l1_screening_live_vs_replay_parity(
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    session_kind: str,
    scenario: str,
    expected_verdict: str,
    expected_basis: str,
    expected_allow: bool,
    expected_device: bool,
):
    c = sequential_screening if session_kind == "sequential" else ordinary_screening
    uses_manifest = scenario in (
        "device_pass_with_full_evidence",
        "device_hard_fail",
        "manifest_input_changed",
        "crashed_supervisor_fail",
        "crashed_supervisor_pass",
    )
    start_kwargs: dict = {"candidate_pre_check": "l1"}
    if uses_manifest:
        start_kwargs["l1_probe_manifest"] = _make_manifest(c.base)
    if scenario == "l0_timeout":
        start_kwargs["static_check_timeout_seconds"] = 1.0
    if scenario == "l1_timeout":
        start_kwargs["l1_probe_timeout_seconds"] = 5.0
    c.start(**start_kwargs)
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()

    if scenario == "l0_reject":
        (c.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
        c.submit("l1-l0-reject", 15)
    elif scenario == "static_only_pass":
        (c.repo / "scheduler/policy.py").write_text(
            "def choose(n):\n    return n + 1\n", encoding="utf-8",
        )
        c.submit("l1-static-only", 15)
    elif scenario == "device_pass_with_full_evidence":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        _install_device_probe_dispatch(
            monkeypatch,
            {
                "status": "passed",
                "device_executed": True,
                "executed_probes": ["L1_A"],
                "probe_results": {"L1_A": {"status": "passed"}},
                "workloads": {"trace": "t" * 1000},
            },
            force_details_split=True,
        )
        c.submit("l1-device-pass", 15)
    elif scenario == "device_hard_fail":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        _install_device_probe_dispatch(
            monkeypatch,
            {
                "status": "failed",
                "device_executed": True,
                "precision_ok": False,
                "executed_probes": ["L1_A"],
                "probe_results": {"L1_A": {"status": "failed"}},
            },
        )
        c.submit("l1-device-fail", 15)
    elif scenario == "missing_assets":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        c.submit("l1-missing-assets", 15)
    elif scenario == "l0_timeout":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        monkeypatch.setattr(static_round, "scan_handoff", lambda *args, **kwargs: None)
        real_time = time.time
        monkeypatch.setattr(
            manager._state.time,
            "time",
            lambda: real_time() + 5.0 if (c.root / "state.json").exists() and json.loads(
                (c.root / "state.json").read_text(encoding="utf-8")
            ).get("pending") else real_time(),
        )
        c.submit("l1-l0-timeout", 15)
    elif scenario == "l1_timeout":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")

        def timeout_dispatch(root, pending, l1_deadline, evaluation_deadline):
            directory = root / pending["path"]
            durable_write_json(
                directory / l1_worker.FINISHED,
                {
                    "attempt_id": pending["attempt_id"],
                    "snapshot_id": pending["pre_check"]["snapshot_id"],
                    "status": l1_worker.TIMEOUT,
                    "cleanup_verified": True,
                    "evidence": {"status": "timeout", "cleanup_verified": True},
                    "finished_at": l1_deadline,
                },
                exclusive=True,
            )
            return l1_worker.probe_state(
                directory,
                pending["attempt_id"],
                l1_deadline,
                evaluation_deadline,
                snapshot_id=pending["pre_check"]["snapshot_id"],
                root=root,
            )

        monkeypatch.setattr(l1_worker, "dispatch", timeout_dispatch)
        c.submit("l1-probe-timeout", 15)
    elif scenario == "l0_cancelled":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        monkeypatch.setattr(static_round, "scan_handoff", lambda *args, **kwargs: {"cancel": True})
        c.submit("l1-l0-cancelled", 15)
    elif scenario == "l1_cancelled":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")

        def cancel_during_l1(root, pending, l1_deadline, evaluation_deadline):
            directory = root / pending["path"]
            started = _accept_probe(directory, pending)
            durable_write_json(
                directory / "static-cancellation.json",
                {
                    "reason": "operator cancelled during L1",
                    "attempt_id": pending["attempt_id"],
                    "at": started + 0.02,
                },
                exclusive=True,
            )
            finish_measurement(
                root, directory,
                {
                    "attempt_id": pending["attempt_id"],
                    "snapshot_id": pending["pre_check"]["snapshot_id"],
                    "status": l1_worker.SUCCEEDED,
                    "cleanup_verified": True,
                    "evidence": {
                        "status": "passed",
                        "device_executed": False,
                        "executed_probes": ["L1_A"],
                        "probe_results": {"L1_A": {"status": "passed"}},
                    },
                    "finished_at": started + 0.05,
                },
            )
            return l1_worker.probe_state(
                directory,
                pending["attempt_id"],
                l1_deadline,
                evaluation_deadline,
                snapshot_id=pending["pre_check"]["snapshot_id"],
                root=root,
            )

        monkeypatch.setattr(l1_worker, "dispatch", cancel_during_l1)
        c.submit("l1-cancelled-during-probe", 15)
    elif scenario == "l0_session_ended":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        monkeypatch.setattr(static_round, "scan_handoff", lambda *args, **kwargs: None)
        real_time = time.time
        monkeypatch.setattr(
            manager._state.time,
            "time",
            lambda: real_time() + 500.0 if (c.root / "state.json").exists() and json.loads(
                (c.root / "state.json").read_text(encoding="utf-8")
            ).get("pending") else real_time(),
        )
        c.submit("l1-session-ended", 15)
    elif scenario in ("input_changed_l0", "version_changed_l0"):
        marker = "input_changed" if scenario == "input_changed_l0" else "version_changed"
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        monkeypatch.setattr(
            static_round, "scan_handoff", lambda *args, **kwargs: {"status": marker},
        )
        c.submit(f"l1-{marker}", 15)
    elif scenario == "manifest_input_changed":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")

        def corrupt_manifest_and_finish(root, pending, l1_deadline, evaluation_deadline):
            (root / ".private/l1-probes/manifest.json").write_text("{}", encoding="utf-8")
            directory = root / pending["path"]
            finish_measurement(
                root, directory,
                {
                    "attempt_id": pending["attempt_id"],
                    "snapshot_id": pending["pre_check"]["snapshot_id"],
                    "status": l1_worker.SUCCEEDED,
                    "cleanup_verified": True,
                    "evidence": {"status": "passed", "device_executed": False},
                    "finished_at": _accept_probe(directory, pending) + 0.05,
                },
            )
            return l1_worker.probe_state(
                directory,
                pending["attempt_id"],
                l1_deadline,
                evaluation_deadline,
                snapshot_id=pending["pre_check"]["snapshot_id"],
                root=root,
            )

        monkeypatch.setattr(l1_worker, "dispatch", corrupt_manifest_and_finish)
        c.submit("l1-manifest-changed", 15)
    elif scenario == "l1_interrupted_cleanup":
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")

        def crash_after_accept(root, pending, l1_deadline, evaluation_deadline):
            directory = root / pending["path"]
            durable_write_json(
                directory / l1_worker.ACCEPTED,
                {
                    "attempt_id": pending["attempt_id"],
                    "snapshot_id": pending["pre_check"]["snapshot_id"],
                    "accepted_at": time.time(),
                },
                exclusive=True,
            )
            return "unconfirmed_cleanup", None

        monkeypatch.setattr(l1_worker, "dispatch", crash_after_accept)
        blocked = c.submit("l1-interrupted-cleanup", 15)
        assert blocked["cleanup_unconfirmed"]["stage"] == "l1_probe"
        c.run(manager.RecoverSession, confirm_domain_empty=True)
    elif scenario in ("crashed_supervisor_fail", "crashed_supervisor_pass"):
        c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
        ev = (
            {
                "status": "failed",
                "device_executed": True,
                "precision_ok": False,
                "workloads": {"trace": "z" * 1000},
            }
            if scenario == "crashed_supervisor_fail"
            else {
                "status": "passed",
                "device_executed": True,
                "executed_probes": ["L1_A"],
                "probe_results": {"L1_A": {"status": "passed"}},
                "workloads": {"trace": "z" * 1000},
            }
        )
        _install_device_probe_dispatch(
            monkeypatch,
            ev,
            crashed_supervisor=True,
            force_details_split=True,
            cleanup_verified=False,
        )
        blocked = c.submit(f"l1-{scenario}", 15)
        assert blocked["cleanup_unconfirmed"]["stage"] == "l1_probe"
        c.run(manager.RecoverSession, confirm_domain_empty=True)

    attempt = c.latest_attempt()
    before = _snapshot(c.root)
    replayed = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert replayed["status"] == "verified", replayed
    assert replayed["mode"] == session_kind
    assert replayed["level"] == "l1"
    assert replayed["verdict"] == expected_verdict
    assert replayed["basis"] == expected_basis
    assert replayed["allow_downstream"] is expected_allow
    assert replayed["device_executed"] is expected_device
    if expected_verdict == "FAIL" and expected_basis == "device_probe":
        assert replayed["hard_gate_reasons"] == ["precision_failed"]
    assert _snapshot(c.root) == before


def test_timely_hard_fail_beats_cancellation_in_l0_and_l1(
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
):
    c_l0 = ordinary_screening
    c_l0.start(candidate_pre_check="l0")
    c_l0.diagnose()
    (c_l0.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
    c_l0.submit("l0-timely-fail", 15)
    l0_attempt = c_l0.latest_attempt("rounds")
    durable_write_json(
        c_l0.root / l0_attempt["path"] / "static-cancellation.json",
        {
            "reason": "late cancel after rejection",
            "attempt_id": l0_attempt["attempt_id"],
            "at": float(l0_attempt["started_at"]) + 1.0,
        },
        exclusive=True,
    )
    l0_replayed = replay_screening_attempt_evidence(c_l0.root, l0_attempt["path"])
    assert l0_replayed["status"] == "verified"
    assert l0_replayed["verdict"] == "FAIL"
    assert l0_replayed["basis"] == "rejected"

    c_l1_stage_a = _make_harness(c_l0.base / "l1-stage-a", sequential=False)
    c_l1_stage_a.start(candidate_pre_check="l1")
    c_l1_stage_a.diagnose()
    (c_l1_stage_a.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
    original_scan = static_round.scan_handoff

    def scan_and_cancel_after_block(inputs, deadline, cancellation, *, options):
        handoff = original_scan(inputs, deadline, cancellation, options=options)
        durable_write_json(
            cancellation,
            {
                "reason": "late cancel after block",
                "attempt_id": options["attempt_id"],
                "at": float(handoff["completed_at"]) + 0.5,
            },
            exclusive=True,
        )
        return handoff

    monkeypatch.setattr(static_round, "scan_handoff", scan_and_cancel_after_block)
    c_l1_stage_a.submit("l1-timely-l0-block", 15)
    monkeypatch.undo()
    stage_a_attempt = c_l1_stage_a.latest_attempt("rounds")
    before_a = _snapshot(c_l1_stage_a.root)
    replayed_a = replay_screening_attempt_evidence(c_l1_stage_a.root, stage_a_attempt["path"])
    assert replayed_a["status"] == "verified"
    assert replayed_a["verdict"] == "FAIL"
    assert replayed_a["basis"] == "l0_reject"
    assert _snapshot(c_l1_stage_a.root) == before_a

    c_l1_stage_b = sequential_screening
    c_l1_stage_b.start(
        candidate_pre_check="l1", l1_probe_manifest=_make_manifest(c_l1_stage_b.base),
    )
    c_l1_stage_b.run(manager.BaselineSession)
    c_l1_stage_b.diagnose()
    (c_l1_stage_b.repo / "kernels/op.py").write_text(
        "def kernel(x):\n    return x + 1\n", encoding="utf-8",
    )

    def timely_fail_before_cancel(root, pending, l1_deadline, evaluation_deadline):
        directory = root / pending["path"]
        started = _accept_probe(directory, pending)
        work = root / f".private/l1-device-{pending['attempt_id']}"
        work.mkdir(parents=True, exist_ok=True)
        l1_device._publish(
            work,
            {
                "attempt_id": pending["attempt_id"],
                "snapshot_id": pending["pre_check"]["snapshot_id"],
                "finished_at": started + 0.05,
                "evidence": {
                    "status": "failed",
                    "device_executed": True,
                    "precision_ok": False,
                },
            },
        )
        result = l1_device.measurement(
            root, pending["attempt_id"], pending["pre_check"]["snapshot_id"],
        )
        durable_write_json(
            directory / l1_worker.FINISHED,
            {
                "attempt_id": pending["attempt_id"],
                "snapshot_id": pending["pre_check"]["snapshot_id"],
                "status": l1_worker.SUCCEEDED,
                "cleanup_verified": True,
                "evidence": {"measurement_id": digest(result), "measured_at": started + 0.05},
                "finished_at": started + 0.05,
            },
            exclusive=True,
        )
        durable_write_json(
            directory / "static-cancellation.json",
            {
                "reason": "cancel after device failure",
                "attempt_id": pending["attempt_id"],
                "at": started + 0.20,
            },
            exclusive=True,
        )
        return l1_worker.probe_state(
            directory,
            pending["attempt_id"],
            l1_deadline,
            evaluation_deadline,
            snapshot_id=pending["pre_check"]["snapshot_id"],
            root=root,
        )

    monkeypatch.setattr(l1_worker, "dispatch", timely_fail_before_cancel)
    c_l1_stage_b.submit("l1-timely-probe-fail", 15)
    stage_b_attempt = c_l1_stage_b.latest_attempt("attempts")
    before_b = _snapshot(c_l1_stage_b.root)
    replayed_b = replay_screening_attempt_evidence(c_l1_stage_b.root, stage_b_attempt["path"])
    assert replayed_b["status"] == "verified"
    assert replayed_b["verdict"] == "FAIL"
    assert replayed_b["basis"] == "device_probe"
    assert replayed_b["hard_gate_reasons"] == ["precision_failed"]
    assert _snapshot(c_l1_stage_b.root) == before_b


def test_historical_rules_version_replays_when_cross_artifact_consistent(
    monkeypatch: pytest.MonkeyPatch,
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
):
    c_l0 = ordinary_screening
    c_l0.start(candidate_pre_check="l0")
    c_l0.diagnose()
    (c_l0.repo / "candidate.py").write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
    c_l0.submit("l0-historical", 15)
    l0_attempt = c_l0.latest_attempt("rounds")

    plan = json.loads((c_l0.root / "plan.json").read_text(encoding="utf-8"))
    plan["candidate_static_check"]["rules_version"] = "historical-l0-rules-v0"
    atomic_write_json(c_l0.root / "plan.json", plan)
    new_digest = digest(plan)
    for name in ("state.json", "campaign.json"):
        doc = json.loads((c_l0.root / name).read_text(encoding="utf-8"))
        doc["plan_digest"] = new_digest
        atomic_write_json(c_l0.root / name, doc)
    _resign_attempt(
        c_l0.root,
        "rounds",
        l0_attempt["path"],
        lambda doc: doc["static_check"].__setitem__("rules_version", "historical-l0-rules-v0"),
    )
    updated_l0 = c_l0.latest_attempt("rounds")
    durable_write_json(
        c_l0.root / updated_l0["path"] / "static-check.json", updated_l0["static_check"],
    )

    replayed_l0 = replay_screening_attempt_evidence(c_l0.root, updated_l0["path"])
    assert replayed_l0["status"] == "verified"
    assert replayed_l0["verdict"] == "PASS"

    plan["candidate_static_check"]["rules_version"] = "mismatched-rules"
    atomic_write_json(c_l0.root / "plan.json", plan)
    new_digest = digest(plan)
    for name in ("state.json", "campaign.json"):
        doc = json.loads((c_l0.root / name).read_text(encoding="utf-8"))
        doc["plan_digest"] = new_digest
        atomic_write_json(c_l0.root / name, doc)
    refused_l0 = replay_screening_attempt_evidence(c_l0.root, updated_l0["path"])
    assert refused_l0["status"] == "refused"
    assert "verdict" not in refused_l0

    c_l1 = sequential_screening
    configure = static_round.configuration

    def old_configuration(*args, **kwargs):
        config = configure(*args, **kwargs)
        config.pop("timing_version")
        return config

    monkeypatch.setattr(manager._session, "configuration", old_configuration)
    c_l1.start(candidate_pre_check="l1")
    c_l1.run(manager.BaselineSession)
    c_l1.diagnose()
    (c_l1.repo / "scheduler/policy.py").write_text(
        "def choose(n):\n    return n + 2\n", encoding="utf-8",
    )
    c_l1.submit("l1-historical", 15)
    l1_attempt = c_l1.latest_attempt("attempts")
    attempt_id = l1_attempt["attempt_id"]

    plan1 = json.loads((c_l1.root / "plan.json").read_text(encoding="utf-8"))
    assert "timing_version" not in plan1["candidate_static_check"]
    plan1["candidate_static_check"]["rules_version"] = "historical-l0-v1"
    plan1["candidate_static_check"]["l1_rules_version"] = "historical-l1-v1"
    atomic_write_json(c_l1.root / "plan.json", plan1)
    new_digest1 = digest(plan1)
    for name in ("state.json", "campaign.json"):
        doc = json.loads((c_l1.root / name).read_text(encoding="utf-8"))
        doc["plan_digest"] = new_digest1
        atomic_write_json(c_l1.root / name, doc)
    for rel in (f".private/precheck-l0-{attempt_id}.json", f".private/precheck-{attempt_id}.json"):
        p = c_l1.root / rel
        doc = json.loads(p.read_text(encoding="utf-8"))
        if "rules_version" in doc:
            doc["rules_version"] = "historical-l0-v1"
        if isinstance(doc.get("handoff"), dict):
            doc["handoff"]["rules_version"] = "historical-l0-v1"
        atomic_write_json(p, doc)

    replayed_l1 = replay_screening_attempt_evidence(c_l1.root, l1_attempt["path"])
    assert replayed_l1["status"] == "verified"
    assert replayed_l1["verdict"] == "PASS"


@pytest.mark.parametrize(
    "tamper",
    [
        "pending_attempt",
        "static_check_sidecar_tampered",
        "public_report_tampered",
        "feedback_leak",
        "duplicate_bucket",
        "candidate_changed",
        "observation_tampered",
        "symlink_report",
        "path_escape",
        "recursion_error",
        "missing_session",
        "no_pre_check_session",
    ],
)
def test_l0_refuses_tampered_pending_and_invalid_artifacts(
    ordinary_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
):
    c = ordinary_screening
    if tamper == "missing_session":
        refused = replay_screening_attempt_evidence(
            c.base / "missing-session", "rounds/round-01/attempt-1",
        )
        assert refused["status"] == "refused"
        assert "verdict" not in refused
        return

    if tamper == "no_pre_check_session":
        c.start()
        c.diagnose()
        attempt = c.submit("no-precheck", 15)["latest_observation"]
        refused = replay_screening_attempt_evidence(c.root, attempt["path"])
        assert refused["status"] == "refused"
        assert "verdict" not in refused
        return

    c.start(candidate_pre_check="l0")
    c.diagnose()
    if tamper == "pending_attempt":
        c.write("candidate.py", "def compute(x):\n    return x + 1\n")
        monkeypatch.setattr(
            static_round,
            "scan",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("simulated interruption")),
        )
        with pytest.raises(RuntimeError, match="simulated interruption"):
            c.submit("pending-l0", 15)
        state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
        pending_path = state_doc["pending"]["path"]
        before = _snapshot(c.root)
        refused = replay_screening_attempt_evidence(c.root, pending_path)
        assert refused["status"] == "refused"
        assert "verdict" not in refused
        assert "pending" in refused["reason"].lower()
        assert _snapshot(c.root) == before
        return

    (c.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
    c.submit("l0-target", 15)
    attempt = c.latest_attempt("rounds")
    target_path = attempt["path"]
    attempt_dir = c.root / target_path

    if tamper == "static_check_sidecar_tampered":
        sidecar = json.loads((attempt_dir / "static-check.json").read_text(encoding="utf-8"))
        sidecar["status"] = "clear"
        atomic_write_json(attempt_dir / "static-check.json", sidecar)
    elif tamper == "public_report_tampered":
        report = json.loads((attempt_dir / "pre_check_report.json").read_text(encoding="utf-8"))
        report["status"] = "clear"
        atomic_write_json(attempt_dir / "pre_check_report.json", report)
    elif tamper == "feedback_leak":
        leaked = "leaked private rule_id PY_FORBIDDEN_DYNAMIC"
        _resign_attempt(
            c.root,
            "rounds",
            target_path,
            lambda doc: (
                doc["static_check"].__setitem__("feedback", leaked),
                doc["assessment"].__setitem__("reason", leaked),
            ),
        )
        updated = c.latest_attempt("rounds")
        atomic_write_json(attempt_dir / "static-check.json", updated["static_check"])
        atomic_write_json(
            attempt_dir / "pre_check_report.json",
            l1_gate.build_public_report("l0", updated["static_check"]),
        )
    elif tamper == "duplicate_bucket":
        state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
        state_doc["unrun_attempts"] = [dict(attempt)]
        atomic_write_json(c.root / "state.json", state_doc)
    elif tamper == "candidate_changed":
        (attempt_dir / "candidate/candidate.py").write_text("x = 1\n", encoding="utf-8")
    elif tamper == "observation_tampered":
        obs = json.loads((attempt_dir / "observation.json").read_text(encoding="utf-8"))
        obs["hypothesis"] = "tampered"
        atomic_write_json(attempt_dir / "observation.json", obs)
    elif tamper == "symlink_report":
        report_path = attempt_dir / "pre_check_report.json"
        backup = c.base / "report-copy.json"
        backup.write_bytes(report_path.read_bytes())
        report_path.unlink()
        report_path.symlink_to(backup)
    elif tamper == "path_escape":
        target_path = "../outside"
    elif tamper == "recursion_error":
        monkeypatch.setattr(
            screening_replay_module.json,
            "loads",
            lambda *args, **kwargs: (_ for _ in ()).throw(RecursionError("deep json")),
        )

    before = _snapshot(c.root)
    refused = replay_screening_attempt_evidence(c.root, target_path)
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert isinstance(refused["reason"], str) and refused["reason"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize(
    "tamper",
    [
        "manifest_digest_mismatch",
        "device_measurement_digest_mismatch",
        "full_evidence_digest_mismatch",
        "l0_receipt_deleted",
        "l0_receipt_binding_mismatch",
        "audit_basis_tampered",
        "audit_l1_plan_tampered",
        "audit_probe_receipt_tampered",
        "public_report_tampered",
        "sanitized_pre_check_tampered",
        "symlink_session_root",
    ],
)
def test_l1_refuses_tampered_private_manifest_device_and_report_artifacts(
    ordinary_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
):
    c = ordinary_screening
    c.start(candidate_pre_check="l1", l1_probe_manifest=_make_manifest(c.base))
    c.diagnose()
    (c.repo / "kernels/op.py").write_text("def kernel(x):\n    return x + 1\n", encoding="utf-8")
    _install_device_probe_dispatch(
        monkeypatch,
        {
            "status": "passed",
            "device_executed": True,
            "executed_probes": ["L1_A"],
            "probe_results": {"L1_A": {"status": "passed"}},
            "workloads": {"trace": "t" * 1000},
        },
        force_details_split=True,
    )
    c.submit("l1-tamper-target", 15)
    attempt = c.latest_attempt("rounds")
    attempt_path = attempt["path"]
    attempt_id = attempt["attempt_id"]
    attempt_dir = c.root / attempt_path
    session_arg: Path = c.root

    if tamper == "manifest_digest_mismatch":
        manifest_path = c.root / ".private/l1-probes/manifest.json"
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        doc["thresholds"]["degradation_pct"] = 99.0
        atomic_write_json(manifest_path, doc)
    elif tamper == "device_measurement_digest_mismatch":
        result_path = c.root / f".private/l1-device-{attempt_id}/result.json"
        doc = json.loads(result_path.read_text(encoding="utf-8"))
        doc["evidence"]["precision_ok"] = False
        atomic_write_json(result_path, doc)
    elif tamper == "full_evidence_digest_mismatch":
        (c.root / f".private/l1-device-{attempt_id}/full-evidence.json").write_text(
            "{}\n", encoding="utf-8",
        )
    elif tamper == "l0_receipt_deleted":
        (c.root / f".private/precheck-l0-{attempt_id}.json").unlink()
    elif tamper == "l0_receipt_binding_mismatch":
        l0_path = c.root / f".private/precheck-l0-{attempt_id}.json"
        doc = json.loads(l0_path.read_text(encoding="utf-8"))
        doc["workload_id"] = "wrong-workload"
        atomic_write_json(l0_path, doc)
    elif tamper == "audit_basis_tampered":
        audit_path = c.root / f".private/precheck-{attempt_id}.json"
        doc = json.loads(audit_path.read_text(encoding="utf-8"))
        doc["basis"] = "static_only"
        atomic_write_json(audit_path, doc)
    elif tamper == "audit_l1_plan_tampered":
        audit_path = c.root / f".private/precheck-{attempt_id}.json"
        doc = json.loads(audit_path.read_text(encoding="utf-8"))
        doc["l1_plan"]["required_probes"] = []
        atomic_write_json(audit_path, doc)
    elif tamper == "audit_probe_receipt_tampered":
        audit_path = c.root / f".private/precheck-{attempt_id}.json"
        doc = json.loads(audit_path.read_text(encoding="utf-8"))
        doc["probe_receipt"]["status"] = "timeout"
        atomic_write_json(audit_path, doc)
    elif tamper == "public_report_tampered":
        report_path = attempt_dir / "pre_check_report.json"
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        doc["verdict"] = "FAIL"
        atomic_write_json(report_path, doc)
    elif tamper == "sanitized_pre_check_tampered":
        _resign_attempt(
            c.root,
            "rounds",
            attempt_path,
            lambda doc: doc["pre_check"].__setitem__("verdict", "FAIL"),
        )
    elif tamper == "symlink_session_root":
        link = c.base / "session-symlink"
        link.symlink_to(c.root)
        session_arg = link

    before = _snapshot(c.root)
    refused = replay_screening_attempt_evidence(session_arg, attempt_path)
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert isinstance(refused["reason"], str) and refused["reason"]
    assert _snapshot(c.root) == before


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO test")
def test_screening_replay_refuses_fifo_named_pipes_without_blocking(
    ordinary_screening: SimpleNamespace,
):
    c = ordinary_screening
    c.start(candidate_pre_check="l0")
    c.diagnose()
    (c.repo / "candidate.py").write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
    c.submit("fifo-target", 15)
    attempt = c.latest_attempt("rounds")

    report_path = c.root / attempt["path"] / "pre_check_report.json"
    report_path.unlink()
    os.mkfifo(report_path)
    refused_report = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert refused_report["status"] == "refused"
    assert "verdict" not in refused_report

    state_path = c.root / "state.json"
    state_path.unlink()
    os.mkfifo(state_path)
    refused_state = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert refused_state["status"] == "refused"
    assert "verdict" not in refused_state


@pytest.mark.parametrize("level", ["l0", "l1"])
def test_screening_replay_handles_large_state_over_8mib_and_dot_root(
    ordinary_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    level: str,
):
    c = ordinary_screening
    c.start(candidate_pre_check=level)
    c.diagnose()
    if level == "l1":
        (c.repo / "scheduler/policy.py").write_text(
            "def choose(n):\n    return n + 1\n", encoding="utf-8",
        )
    else:
        (c.repo / "candidate.py").write_text(
            "def compute(x):\n    return x + 1\n", encoding="utf-8",
        )
    c.submit("round-1-pass", 15)
    round_one = c.latest_attempt("rounds")

    state_path = c.root / "state.json"
    threshold = 8 * 1024 * 1024
    assert state_path.stat().st_size < threshold

    long_text = "h" * 2_200_000
    for index in range(2, 6):
        if level == "l1":
            (c.repo / "scheduler/policy.py").write_text(
                f"def choose(n):\n    return n + {index}\n", encoding="utf-8",
            )
        else:
            (c.repo / "candidate.py").write_text(
                f"def compute(x):\n    return x + {index}\n", encoding="utf-8",
            )
        c.submit(f"round-{index}-{long_text}", 15 + index)

    assert state_path.stat().st_size > threshold
    manager.read_session_records(c.root)

    before = _snapshot(c.root)
    replayed = replay_screening_attempt_evidence(c.root, round_one["path"])
    assert replayed["status"] == "verified"
    assert replayed["level"] == level
    assert replayed["verdict"] == "PASS"

    monkeypatch.chdir(c.root)
    assert replay_screening_attempt_evidence(Path("."), round_one["path"]) == replayed
    assert _snapshot(c.root) == before

    report_path = c.root / round_one["path"] / "pre_check_report.json"
    report_path.write_text('{"tampered": true}\n', encoding="utf-8")
    after_tamper = _snapshot(c.root)
    refused = replay_screening_attempt_evidence(c.root, round_one["path"])
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert _snapshot(c.root) == after_tamper


def test_l1_untrusted_handoff_and_timely_hard_fail_downgrade_refusals(
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
):
    c_unclass = _make_harness(ordinary_screening.base / "unclassified", sequential=False)
    (c_unclass.repo / "misc.json").write_text('{"v": 0}\n', encoding="utf-8")
    c_unclass.start(
        candidate_pre_check="l1",
        include=["candidate.py", "kernels", "scheduler", "misc.json"],
    )
    c_unclass.diagnose()
    (c_unclass.repo / "misc.json").write_text('{"v": 1}\n', encoding="utf-8")
    c_unclass.submit("l1-unclassified-route", 15)
    unclass_attempt = c_unclass.latest_attempt("unrun_attempts")
    before_u = _snapshot(c_unclass.root)
    replayed_u = replay_screening_attempt_evidence(c_unclass.root, unclass_attempt["path"])
    assert replayed_u["status"] == "verified"
    assert replayed_u["verdict"] == "INCONCLUSIVE"
    assert replayed_u["basis"] == "untrusted_handoff"
    assert replayed_u["allow_downstream"] is False
    assert _snapshot(c_unclass.root) == before_u

    c_l0 = ordinary_screening
    c_l0.start(candidate_pre_check="l0")
    c_l0.diagnose()
    (c_l0.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
    c_l0.submit("l0-hard-fail-tamper", 15)
    l0_attempt = c_l0.latest_attempt("rounds")
    clear_fb = screening_replay_module._static_check.FEEDBACK["clear"]
    forged_check = {
        **l0_attempt["static_check"],
        "status": "clear",
        "feedback": clear_fb,
        "blocks": 0,
        "warnings": 0,
    }
    durable_write_json(c_l0.root / l0_attempt["path"] / "static-check.json", forged_check)
    durable_write_json(
        c_l0.root / l0_attempt["path"] / "pre_check_report.json",
        l1_gate.build_public_report("l0", forged_check),
    )
    _resign_attempt(
        c_l0.root,
        "rounds",
        l0_attempt["path"],
        lambda doc: doc.update({
            "static_check": forged_check,
            "execution": {"status": "completed"},
            "assessment": {"status": "completed", "verdict": "PASS", "score": 15.0},
        }),
    )
    refused_l0 = replay_screening_attempt_evidence(c_l0.root, l0_attempt["path"])
    assert refused_l0["status"] == "refused"
    assert "verdict" not in refused_l0

    c_l1 = sequential_screening
    c_l1.start(candidate_pre_check="l1", l1_probe_manifest=_make_manifest(c_l1.base))
    c_l1.run(manager.BaselineSession)
    c_l1.diagnose()
    c_l1.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
    _install_device_probe_dispatch(
        monkeypatch,
        {
            "status": "failed",
            "device_executed": True,
            "precision_ok": False,
        },
        finished_at_offset=0.05,
    )
    c_l1.submit("l1-hard-fail-downgrade", 15)
    l1_attempt = c_l1.latest_attempt("attempts")
    aid = l1_attempt["attempt_id"]
    audit_path = c_l1.root / f".private/precheck-{aid}.json"
    audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
    audit_doc["basis"] = "l1_timeout"
    audit_doc["private_reason"] = "l1_timeout"
    audit_doc["device_executed"] = False
    audit_doc["hard_gate_reasons"] = None
    atomic_write_json(audit_path, audit_doc)
    forged_pc = {
        "candidate_pre_check": "l1",
        "verdict": "timeout",
        "feedback": l1_gate.L1_FEEDBACK["TIMEOUT_L1"],
        "pre_check_status": "预检超时",
        "downstream_status": "未执行",
    }
    durable_write_json(
        c_l1.root / l1_attempt["path"] / "pre_check_report.json",
        l1_gate.build_public_report("l1", forged_pc),
    )
    _resign_attempt(
        c_l1.root,
        "attempts",
        l1_attempt["path"],
        lambda doc: doc.__setitem__("pre_check", forged_pc),
    )
    refused_l1 = replay_screening_attempt_evidence(c_l1.root, l1_attempt["path"])
    assert refused_l1["status"] == "refused"
    assert "verdict" not in refused_l1


def _make_service_campaign(tmp_path: Path, capsys: pytest.CaptureFixture, name: str,
                           *, multistage=False) -> dict:
    base = tmp_path / name
    repo, protocol, root = (base / part for part in ("repo", "protocol", "campaign"))
    repo.mkdir(parents=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    # The stream pool fixture copies .git immediately after setup, so keep it idle.
    for key, value in (("maintenance.auto", "false"), ("gc.auto", "0")):
        subprocess.run(["git", "-C", str(repo), "config", "--local", key, value], check=True)
    commit_service_repo(repo)
    (repo / "models").mkdir(exist_ok=True)
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'baseline', 'a': 100, 'b': 100, 'quality': 1}\n",
        encoding="utf-8",
    )
    (repo / "engine.py").write_text(
        "from models.layer import CONFIG\n", encoding="utf-8", newline="\n"
    )
    for args in (
        ("add", "engine.py", "models/layer.py"),
        (
            "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Add classified model file",
        ),
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    protocol.mkdir(parents=True)
    shutil.copyfile(
        Path(screening_replay_module.__file__).parents[4]
        / "tests/fixtures/service_reuse_protocol.py",
        protocol / "protocol.py",
    )
    instructions = base / "TASK.md"
    instructions.write_text("Synthetic service control; no model claims.", encoding="utf-8")
    configuration = base / "evaluation.json"
    settings = service_settings()
    if multistage:
        settings["sampling"]["s4_mode"] = "task"
    configuration.write_text(json.dumps(settings), encoding="utf-8")
    args = [
        "session", "start", "project",
        "--session", str(root),
        "--repo", str(repo),
        "--include", "engine.py",
        "--include", "models/layer.py",
        "--protocol", str(protocol),
        "--instructions", str(instructions),
        "--evaluation-mode", "service_reuse",
        "--evaluation-config", str(configuration),
        "--rounds", "4",
        "--max-minutes", "10",
        "--evaluation-timeout-seconds", "25",
        "--final-reserve-seconds", "30",
    ]
    if os.name == "nt":
        args.extend(["--python", sys._base_executable])
    if multistage:
        args.append("--multistage")
    return {"repo": repo, "root": root, "start": args, "config": configuration, "capsys": capsys}


def test_attempt_scoped_replay_checks_frozen_box_round_like_manager(tmp_path, capsys):
    session = _make_service_campaign(tmp_path, capsys, "box-control")
    call_service_campaign(session, "start")
    root = session["root"]
    plan_path, manifest_path = root / "plan.json", root / "campaign.json"
    plan, manifest = service_io.read(plan_path), service_io.read(manifest_path)
    assert plan["schema_version"] == service_io.ATTEMPT_PLAN_SCHEMA
    assert "box_round" not in plan and "box_round" not in manifest

    def assert_readable():
        before = _snapshot(root)
        assert manager.read_session_records(root)[0] == plan
        replayed, _, mode = screening_replay_module._load_control(root)
        assert mode == "service" and replayed == plan
        assert _snapshot(root) == before

    assert_readable()
    box_round = {"registration": "cpu-fixture", "lease_dir": str(tmp_path / "leases")}
    plan["box_round"] = manifest["box_round"] = box_round
    atomic_write_json(plan_path, plan)
    atomic_write_json(manifest_path, manifest)
    assert_readable()

    manifest["box_round"] = {**box_round, "lease_dir": str(tmp_path / "other-leases")}
    atomic_write_json(manifest_path, manifest)
    before = _snapshot(root)
    for reader in (manager.read_session_records, screening_replay_module._load_control):
        with pytest.raises(ValueError, match="Incompatible service campaign records"):
            reader(root)
    assert _snapshot(root) == before


def test_frozen_schema3_service_control_remains_readable(tmp_path):
    sample = "service-blocked-no-pending"
    archive_path = (Path(__file__).resolve().parents[1] / "fixtures"
                    / "optimization-session" / "rfc-766-freeze" / "samples.zip")
    with ZipFile(archive_path) as archive:
        archive.extractall(tmp_path, [name for name in archive.namelist()
                                      if name.startswith(sample + "/")])
    root = tmp_path / sample
    before = _snapshot(root)
    plan = json.loads(before[Path("plan.json")][0])
    assert plan["schema_version"] == service_io.LEGACY_PLAN_SCHEMA
    state = json.loads(before[Path("state.json")][0])
    replay = replay_screening_attempt_evidence(root, state["attempts"][-1]["path"])
    assert replay["status"] == "refused"
    assert replay["reason"] == "Session does not enable candidate pre-check"
    assert _snapshot(root) == before


def test_service_reuse_screening_live_vs_replay_and_refusals(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    svc_l0 = _make_service_campaign(tmp_path, capsys, "svc-l0")
    svc_l0["start"] += ["--candidate-pre-check", "l0"]
    begin_service_campaign(svc_l0)
    (svc_l0["repo"] / "models/layer.py").write_text(
        "CONFIG = {'version': 'svc-l0', 'a': 70, 'b': 70, 'quality': 1}\n",
        encoding="utf-8",
    )
    call_service_campaign(
        svc_l0, "round", "--candidate", svc_l0["repo"], "--hypothesis", "svc-l0-clear",
    )
    state_l0 = json.loads((svc_l0["root"] / "state.json").read_text(encoding="utf-8"))
    att_l0 = state_l0["attempts"][-1]
    before_l0 = _snapshot(svc_l0["root"])
    plan_l0 = json.loads(before_l0[Path("plan.json")][0])
    assert plan_l0["schema_version"] == service_io.ATTEMPT_PLAN_SCHEMA
    assert "evaluation_mode" not in plan_l0
    rep_l0 = replay_screening_attempt_evidence(svc_l0["root"], att_l0["path"])
    assert rep_l0["status"] == "verified", rep_l0
    assert rep_l0["mode"] == "service"
    assert rep_l0["level"] == "l0"
    assert rep_l0["verdict"] == "PASS"
    assert rep_l0["basis"] == "clear"
    assert _snapshot(svc_l0["root"]) == before_l0

    for name, change in (
        ("plan.json", {"schema_version": service_io.LEGACY_PLAN_SCHEMA}),
        ("campaign.json", {"evaluation_mode": "service_reuse"}),
    ):
        path = svc_l0["root"] / name
        original = path.read_bytes()
        atomic_write_json(path, {**json.loads(original), **change})
        before_mixed = _snapshot(svc_l0["root"])
        mixed = replay_screening_attempt_evidence(svc_l0["root"], att_l0["path"])
        assert mixed["status"] == "refused"
        assert mixed["reason"] == "Incompatible service campaign records"
        assert _snapshot(svc_l0["root"]) == before_mixed
        path.write_bytes(original)

    baseline_layer = svc_l0["root"] / "frozen/baseline/models/layer.py"
    baseline_layer.chmod(0o644)
    baseline_layer.write_text("CONFIG = {'tampered': True}\n", encoding="utf-8")
    ref_l0 = replay_screening_attempt_evidence(svc_l0["root"], att_l0["path"])
    assert ref_l0["status"] == "refused"
    assert "verdict" not in ref_l0

    svc_l1 = _make_service_campaign(tmp_path, capsys, "svc-l1")
    svc_l1["start"] += ["--candidate-pre-check", "l1", "--l1-probe-timeout-seconds", "5"]
    begin_service_campaign(svc_l1)
    (svc_l1["repo"] / "models/layer.py").write_text(
        "CONFIG = {'version': 'svc-l1-fail', 'a': 60, 'b': 60, 'quality': 1}\n",
        encoding="utf-8",
    )

    def timely_fail_unverified_cleanup(root_dir, pending, l1_deadline, eval_deadline):
        directory = root_dir / pending["path"]
        atomic_write_json(
            directory / l1_worker.ACCEPTED,
            {
                "attempt_id": pending["attempt_id"],
                "snapshot_id": pending["pre_check"]["snapshot_id"],
                "accepted_at": time.time(),
            },
        )
        receipt = {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["pre_check"]["snapshot_id"],
            "status": "finished",
            "cleanup_verified": False,
            "finished_at": l1_deadline - 1.0,
            "evidence": {
                "status": "completed",
                "executed_probes": ["L1_B"],
                "device_executed": True,
                "precision_ok": False,
                "cleanup_verified": False,
            },
        }
        return "finished", finish_measurement(root_dir, directory, receipt)

    with monkeypatch.context() as hook:
        hook.setattr(l1_worker, "dispatch", timely_fail_unverified_cleanup)
        blocked = call_service_campaign(
            svc_l1, "round", "--candidate", svc_l1["repo"], "--hypothesis", "svc-l1", expected=2,
        )
    pending_att = blocked["pending"]
    proof_path = svc_l1["root"] / "timely-fail-cleanup.json"
    atomic_write_json(
        proof_path,
        {
            "attempt_id": pending_att["attempt_id"],
            "observed_at": time.time(),
            "reason": "L1 probe stopped cleanly",
            "cleanup_complete": True,
            "services": [],
        },
    )
    call_service_campaign(svc_l1, "recover", "--cleanup-receipt", proof_path)
    state_l1 = json.loads((svc_l1["root"] / "state.json").read_text(encoding="utf-8"))
    att_l1 = state_l1["attempts"][-1]
    before_l1 = _snapshot(svc_l1["root"])
    rep_l1 = replay_screening_attempt_evidence(svc_l1["root"], att_l1["path"])
    assert rep_l1["status"] == "verified", rep_l1
    assert rep_l1["mode"] == "service"
    assert rep_l1["level"] == "l1"
    assert rep_l1["verdict"] == "FAIL"
    assert rep_l1["basis"] == "device_probe"
    assert rep_l1["hard_gate_reasons"] == ["precision_failed"]
    assert _snapshot(svc_l1["root"]) == before_l1

    event = next(e for e in state_l1["recovery_events"] if e["kind"] == "cleanup_inspection")
    retained_proof = svc_l1["root"] / event["path"]
    bad_proof = json.loads(retained_proof.read_text(encoding="utf-8"))
    bad_proof["cleanup_complete"] = False
    atomic_write_json(retained_proof, bad_proof)
    ref_proof = replay_screening_attempt_evidence(svc_l1["root"], att_l1["path"])
    assert ref_proof["status"] == "refused"
    assert "verdict" not in ref_proof

    svc_drift = _make_service_campaign(tmp_path, capsys, "svc-drift")
    svc_drift["start"] += ["--candidate-pre-check", "l1"]
    begin_service_campaign(svc_drift)
    (svc_drift["repo"] / "models/layer.py").write_text("CONFIG = {}\n", encoding="utf-8")

    def interrupt_after_drift(root_dir, pending, *deadlines):
        plan_doc = json.loads((root_dir / "plan.json").read_bytes())
        baseline = root_dir / plan_doc["baseline_path"]
        baseline.rename(baseline.with_name("missing-baseline"))
        l1_worker.accept(root_dir, root_dir / pending["path"], pending["path"])
        raise RuntimeError("interrupted after worker refusal")

    with monkeypatch.context() as hook:
        hook.setattr(l1_worker, "dispatch", interrupt_after_drift)
        with pytest.raises(RuntimeError, match="worker refusal"):
            call_service_campaign(
                svc_drift, "round", "--candidate", svc_drift["repo"], "--hypothesis", "svc-drift",
            )
    call_service_campaign(svc_drift, "recover", expected=2)
    state_drift = json.loads((svc_drift["root"] / "state.json").read_text(encoding="utf-8"))
    att_drift = state_drift["unrun_attempts"][-1]
    before_drift = _snapshot(svc_drift["root"])
    rep_drift = replay_screening_attempt_evidence(svc_drift["root"], att_drift["path"])
    assert rep_drift["status"] == "verified"
    assert rep_drift["mode"] == "service"
    assert rep_drift["level"] == "l1"
    assert rep_drift["verdict"] == "INCONCLUSIVE"
    assert rep_drift["basis"] == "input_changed"
    assert rep_drift["allow_downstream"] is False
    assert _snapshot(svc_drift["root"]) == before_drift


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
def test_l1_ordinary_recovery_confirmation_tamper_and_deletion_refused(
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    session_kind: str,
):
    c = sequential_screening if session_kind == "sequential" else ordinary_screening
    c.start(candidate_pre_check="l1")
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()
    c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")

    def crash_after_accept(root, pending, l1_deadline, evaluation_deadline):
        directory = root / pending["path"]
        durable_write_json(
            directory / l1_worker.ACCEPTED,
            {
                "attempt_id": pending["attempt_id"],
                "snapshot_id": pending["pre_check"]["snapshot_id"],
                "accepted_at": time.time(),
            },
            exclusive=True,
        )
        return "unconfirmed_cleanup", None

    monkeypatch.setattr(l1_worker, "dispatch", crash_after_accept)
    c.submit("l1-recovery-confirm-tamper", 15)
    c.run(manager.RecoverSession, confirm_domain_empty=True)

    bucket = "attempts" if session_kind == "sequential" else "rounds"
    attempt = c.latest_attempt(bucket)
    replayed = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert replayed["status"] == "verified"
    assert replayed["verdict"] == "INCONCLUSIVE"
    assert replayed["basis"] == "missing_evidence"

    state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
    confirm_ref = next(
        ref for ref in state_doc["recovery_confirmations"] if ref["attempt"] == attempt["path"]
    )
    confirm_file = c.root / confirm_ref["path"]
    original_bytes = confirm_file.read_bytes()

    confirm_file.write_text('{"tampered": true}\n', encoding="utf-8")
    refused_tamper = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert refused_tamper["status"] == "refused"
    assert "verdict" not in refused_tamper

    confirm_file.unlink()
    refused_deleted = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert refused_deleted["status"] == "refused"
    assert "verdict" not in refused_deleted

    confirm_file.write_bytes(original_bytes)
    assert replay_screening_attempt_evidence(c.root, attempt["path"]) == replayed


def test_l1_timely_device_timeout_preserves_device_executed_and_hard_fail_precedence(
    ordinary_screening: SimpleNamespace,
    sequential_screening: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
):
    c_timeout = ordinary_screening
    c_timeout.start(
        candidate_pre_check="l1", l1_probe_manifest=_make_manifest(c_timeout.base),
    )
    c_timeout.diagnose()
    c_timeout.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
    _install_device_probe_dispatch(
        monkeypatch,
        {"status": "timeout", "device_executed": True},
        finished_at_offset=0.05,
        status_override=l1_worker.TIMEOUT,
    )
    c_timeout.submit("l1-device-timeout-executed", 15)
    monkeypatch.undo()
    timeout_attempt = c_timeout.latest_attempt("rounds")
    before_t = _snapshot(c_timeout.root)
    replayed_t = replay_screening_attempt_evidence(c_timeout.root, timeout_attempt["path"])
    assert replayed_t["status"] == "verified"
    assert replayed_t["verdict"] == "timeout"
    assert replayed_t["basis"] == "l1_timeout"
    assert replayed_t["device_executed"] is True
    assert replayed_t["allow_downstream"] is True
    assert _snapshot(c_timeout.root) == before_t

    c_fail = sequential_screening
    c_fail.start(
        candidate_pre_check="l1", l1_probe_manifest=_make_manifest(c_fail.base),
    )
    c_fail.run(manager.BaselineSession)
    c_fail.diagnose()
    c_fail.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
    _install_device_probe_dispatch(
        monkeypatch,
        {
            "status": "timeout",
            "device_executed": True,
            "precision_ok": False,
        },
        finished_at_offset=0.05,
        status_override=l1_worker.TIMEOUT,
    )
    c_fail.submit("l1-timeout-receipt-hard-fail", 15)
    monkeypatch.undo()
    fail_attempt = c_fail.latest_attempt("attempts")
    before_f = _snapshot(c_fail.root)
    replayed_f = replay_screening_attempt_evidence(c_fail.root, fail_attempt["path"])
    assert replayed_f["status"] == "verified"
    assert replayed_f["verdict"] == "FAIL"
    assert replayed_f["basis"] == "device_probe"
    assert replayed_f["device_executed"] is True
    assert replayed_f["hard_gate_reasons"] == ["precision_failed"]
    assert _snapshot(c_fail.root) == before_f

    aid = fail_attempt["attempt_id"]
    audit_path = c_fail.root / f".private/precheck-{aid}.json"
    audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
    audit_doc["basis"] = "l1_timeout"
    audit_doc["private_reason"] = "l1_timeout"
    audit_doc["device_executed"] = False
    audit_doc["hard_gate_reasons"] = None
    atomic_write_json(audit_path, audit_doc)
    forged_pc = {
        "candidate_pre_check": "l1",
        "verdict": "timeout",
        "feedback": l1_gate.L1_FEEDBACK["TIMEOUT_L1"],
        "pre_check_status": "预检超时",
        "downstream_status": "未执行",
    }
    durable_write_json(
        c_fail.root / fail_attempt["path"] / "pre_check_report.json",
        l1_gate.build_public_report("l1", forged_pc),
    )
    obs_path = c_fail.root / fail_attempt["path"] / "observation.json"
    obs_doc = json.loads(obs_path.read_text(encoding="utf-8"))
    obs_doc["pre_check"] = forged_pc
    obs_doc["execution"] = None
    obs_doc["execution_sha256"] = None
    obs_doc["assessment"] = {
        "status": "not_started",
        "score": None,
        "reason": "Stage deadline reached before runtime evaluation",
    }
    atomic_write_json(obs_path, obs_doc)
    state_path = c_fail.root / "state.json"
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    state_doc["attempts"] = [
        item for item in state_doc["attempts"] if item["path"] != fail_attempt["path"]
    ]
    state_doc.setdefault("unrun_attempts", []).append(
        {**obs_doc, "observation_sha256": sha256(obs_path)},
    )
    atomic_write_json(state_path, state_doc)
    refused_downgrade = replay_screening_attempt_evidence(c_fail.root, fail_attempt["path"])
    assert refused_downgrade["status"] == "refused"
    assert "verdict" not in refused_downgrade
    assert "disagree" in refused_downgrade["reason"]


def test_l1_cancel_at_deadline_replays_untouched_attempt(tmp_path, monkeypatch):
    c = _make_harness(tmp_path, sequential=False)
    c.start(candidate_pre_check="l1", l1_probe_timeout_seconds=1.0,
            evaluation_timeout_seconds=120, l1_probe_manifest=_make_manifest(c.base))
    c.diagnose()
    c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")

    def dispatch(root, pending, deadline, outer):
        assert deadline < outer
        _install_device_probe_dispatch(
            monkeypatch, {"status": "failed", "device_executed": True, "precision_ok": False},
            finish_at_deadline=True,
        )
        durable_write_json(
            root / pending["path"] / "static-cancellation.json",
            {"reason": "cancel", "attempt_id": pending["attempt_id"], "at": deadline},
            exclusive=True,
        )
        return l1_worker.dispatch(root, pending, deadline, outer)

    monkeypatch.setattr(l1_worker, "dispatch", dispatch)
    c.submit("cancel at L1 deadline")
    attempt = c.latest_attempt()
    assert attempt["pre_check"]["verdict"] == "INCONCLUSIVE"
    before = _snapshot(c.root)
    result = replay_screening_attempt_evidence(c.root, attempt["path"])
    assert _snapshot(c.root) == before
    assert result["status"] == "verified", result
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["basis"] == "cancelled" and not result["allow_downstream"]
