"""Verify offline replay for retained project attempts and v1 delivery bundles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps import delivery
from inferrsi.harness import evaluator, executor, manager
from inferrsi.harness.evaluator import (
    inspect_project_step,
    replay_delivery_bundle_evidence,
    replay_project_attempt_evidence,
)
from inferrsi.harness.evaluator import project_replay as project_replay_module
from inferrsi.harness.manager import _round_worker as round_worker
from inferrsi.harness.manager import _sequential_project as sequential_manager
from inferrsi.harness.manager import _static_round as static_round
from inferrsi.harness.records import service_io
from inferrsi.harness.records.artifact_primitives import digest, sha256
from inferrsi.harness.records.atomic_json import atomic_write_json
from inferrsi.knowledge.ranking_policy import managed_ranking_policy
from tests.fixtures.target_review import calibrated_request


def _snapshot(directory: Path) -> dict[Path, tuple[bytes, int]]:
    return {
        path.relative_to(directory): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.rglob("*")
        if path.is_file() and not path.is_symlink()
    }


def _short_check() -> dict:
    return {
        "command": ["{python}", "{protocol}/evaluate.py", "short", "{baseline}", "{result}"],
        "metric_key": "metric",
        "unit": "ms",
        "max_drift_pct": 5,
        "check_point": "before_comparison",
    }


def _write_protocol_script(
    protocol: Path,
    *,
    guard_metric: Path,
    offset: Path,
    mode_control: Path,
) -> None:
    (protocol / "evaluate.py").write_text(
        f"""
import json, sys
from pathlib import Path

mode, supplied_source, result = sys.argv[1:]
source = Path(supplied_source)
data = json.loads((source / 'engine.json').read_bytes())
control = json.loads(Path({str(mode_control)!r}).read_bytes())
if mode == 'short':
    probe_path = Path({str(guard_metric)!r})
    if not probe_path.exists():
        sys.exit(0)
    Path(result).write_text(probe_path.read_text(encoding='utf-8'), encoding='utf-8')
    sys.exit(0)
if mode == 'quality':
    if control.get('omit_quality_result'):
        sys.exit(0)
    payload = {{'correct': data.get('correct', True), 'dataset': 'fixture'}}
    Path(result).write_text(json.dumps(payload), encoding='utf-8')
    sys.exit(0)
if control.get('nonzero_measure') and data.get('name') != 'baseline':
    sys.exit(1)
if control.get('omit_measure_result') and data.get('name') != 'baseline':
    sys.exit(0)
if control.get('omit_any_measure_result'):
    sys.exit(0)
values = data.get('metrics')
if isinstance(values, list):
    counter_path = Path(result).parent.parent / f"counter-{{data['name']}}.txt"
    index = int(counter_path.read_text()) if counter_path.exists() else 0
    counter_path.write_text(str(index + 1))
    metric_value = values[min(index, len(values) - 1)]
else:
    metric_value = data['metric'] + float(Path({str(offset)!r}).read_text())
Path(result).write_text(json.dumps({{'metric': metric_value}}), encoding='utf-8')
""",
        encoding="utf-8",
    )


def _make_harness(tmp_path: Path, *, sequential: bool) -> SimpleNamespace:
    base = tmp_path.resolve() / ("sequential" if sequential else "ordinary")
    repo = base / "source"
    protocol = base / "protocol"
    root = base / "campaign"
    repo.mkdir(parents=True)
    protocol.mkdir(parents=True)
    instructions = base / "TASK.md"
    instructions.write_text("Synthetic CPU evaluation", encoding="utf-8")
    guard_metric = base / "probe.json"
    guard_metric.write_text('{"status":"completed","metric":10,"unit":"ms"}', encoding="utf-8")
    offset = base / "offset.txt"
    offset.write_text("0", encoding="utf-8")
    mode_control = base / "control.json"
    mode_control.write_text("{}", encoding="utf-8")
    _write_protocol_script(
        protocol, guard_metric=guard_metric, offset=offset, mode_control=mode_control,
    )
    evidence = base / "bottleneck.txt"
    evidence.write_text(
        "Synthetic evidence measured one operation before selecting a change.",
        encoding="utf-8",
    )

    def set_source(name: str, metric: float | None = 10, **fields) -> None:
        payload = {"name": name, **fields}
        if metric is not None:
            payload["metric"] = metric
        (repo / "engine.json").write_text(json.dumps(payload), encoding="utf-8")

    def set_control(**flags) -> None:
        mode_control.write_text(json.dumps(flags), encoding="utf-8")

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
            include=["engine.json"],
            protocol=protocol,
            instructions=instructions,
            rounds=5,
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
            repetitions=2 if not sequential else 1,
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

    def submit(name: str, metric: float | None = 10, *, correct: bool = True, **options):
        set_source(name, metric, correct=correct)
        return run(manager.EvaluateSessionRound, candidate=repo, hypothesis=name, **options)

    set_source("baseline", 10, correct=True)
    return SimpleNamespace(
        base=base,
        root=root,
        repo=repo,
        guard_metric=guard_metric,
        offset=offset,
        set_source=set_source,
        set_control=set_control,
        run=run,
        start=start,
        diagnose=diagnose,
        submit=submit,
    )


@pytest.fixture
def ordinary_project(tmp_path: Path) -> SimpleNamespace:
    return _make_harness(tmp_path, sequential=False)


@pytest.fixture
def sequential_project(tmp_path: Path) -> SimpleNamespace:
    return _make_harness(tmp_path, sequential=True)


def _rewrite_bundle_file_entry(bundle_dir: Path, filename: str, raw: bytes) -> None:
    (bundle_dir / filename).write_bytes(raw)
    index_path = bundle_dir / "artifacts.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for entry in index["artifacts"]:
        if entry["location_kind"] == "bundle" and entry["location"] == filename:
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
            entry["size_bytes"] = len(raw)
    index_path.write_text(
        json.dumps(index, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def test_public_exports_match_module_symbols():
    assert "replay_project_attempt_evidence" in evaluator.__all__
    assert "replay_delivery_bundle_evidence" in evaluator.__all__
    assert (
        replay_project_attempt_evidence
        is project_replay_module.replay_project_attempt_evidence
    )
    assert (
        replay_delivery_bundle_evidence
        is project_replay_module.replay_delivery_bundle_evidence
    )


def _final_record(root: Path) -> dict:
    _, state, _ = manager.read_session_records(root)
    assert state["final"] is not None
    return state["final"]


def test_ordinary_project_replay_parity_and_read_only(ordinary_project: SimpleNamespace):
    c = ordinary_project
    c.start()
    c.diagnose()
    first = c.submit("candidate-pass", 15)["latest_observation"]
    second = c.submit("candidate-fail", 10)["latest_observation"]
    c.run(manager.FinalizeSession, reason="search_complete")
    final = _final_record(c.root)

    assert first["assessment"]["verdict"] == "PASS"
    assert second["assessment"]["verdict"] == "FAIL"
    assert final["kind"] == "final"
    assert final["assessment"]["verdict"] == "PASS"

    before = _snapshot(c.root)
    for attempt, expected_kind in ((first, "round"), (second, "round"), (final, "final")):
        replayed = replay_project_attempt_evidence(c.root, attempt["path"])
        assert replayed["status"] == "verified"
        assert replayed["mode"] == "ordinary"
        assert replayed["kind"] == expected_kind
        assert replayed["verdict"] == attempt["assessment"]["verdict"]
        assert replayed["reason"] == attempt["assessment"]["reason"]
        assert replayed["assessment"] == attempt["assessment"]
        assert replayed["verified_evidence_files"] == len(attempt["assessment"]["evidence_files"])
    assert _snapshot(c.root) == before


@pytest.mark.parametrize(
    ("mode", "expected_verdict", "expected_reason"),
    [
        ("missing_result", "INCONCLUSIVE", "missing_or_invalid_result"),
        ("nonzero_step", "INCONCLUSIVE", "failed_execution"),
        ("hard_fail_quality", "FAIL", "candidate_check_rejected"),
        ("after_performance_fail", "FAIL", "performance_gate_not_met"),
        ("paired_within_noise", "INCONCLUSIVE", "within_noise"),
    ],
)
def test_ordinary_project_authentic_incomplete_and_hard_fail_parity(
    ordinary_project: SimpleNamespace,
    mode: str,
    expected_verdict: str,
    expected_reason: str,
):
    c = ordinary_project
    if mode == "after_performance_fail":
        c.start(quality_order="after_performance")
    elif mode == "paired_within_noise":
        c.set_source("baseline", None, correct=True, metrics=[10, 10, 10, 10, 10, 10])
        c.start(decision="paired", repetitions=6, min_improvement_pct=10)
    else:
        c.start()
    c.diagnose()

    if mode == "missing_result":
        c.set_control(omit_measure_result=True)
        attempt = c.submit("incomplete-missing-result", 15)["latest_observation"]
    elif mode == "nonzero_step":
        c.set_control(nonzero_measure=True)
        attempt = c.submit("incomplete-nonzero", 15)["latest_observation"]
    elif mode == "hard_fail_quality":
        attempt = c.submit("bad-quality", 25, correct=False)["latest_observation"]
        assert len(attempt["execution"]["steps"]) == 2
    elif mode == "after_performance_fail":
        attempt = c.submit("slow-candidate", 10)["latest_observation"]
        assert attempt["execution"]["quality_skipped"] == "performance_not_passed"
    else:
        c.set_source("noisy-candidate", None, correct=True, metrics=[12, 10, 12, 10, 12, 10])
        attempt = c.run(
            manager.EvaluateSessionRound, candidate=c.repo, hypothesis="noisy-candidate",
        )["latest_observation"]

    assert attempt["assessment"]["verdict"] == expected_verdict
    assert attempt["assessment"]["reason"] == expected_reason

    before = _snapshot(c.root)
    replayed = replay_project_attempt_evidence(c.root, attempt["path"])
    assert replayed["status"] == "verified"
    assert replayed["verdict"] == expected_verdict
    assert replayed["reason"] == expected_reason
    assert replayed["assessment"] == attempt["assessment"]
    assert _snapshot(c.root) == before


def test_ordinary_project_replay_explanation_inconclusive_and_mechanism_tamper(
    ordinary_project: SimpleNamespace,
):
    c = ordinary_project
    c.start(require_explanation=True, repetitions=6)
    c.diagnose()
    mechanism_path = c.base / "mechanism.json"
    atomic_write_json(
        mechanism_path,
        {
            "mechanism": "Reduce compute time",
            "expect": [{"region": "compute", "direction": "decrease"}],
        },
    )
    attempt = c.submit(
        "missing-profile-evidence", 15, mechanism_file=mechanism_path,
    )["latest_observation"]
    assert attempt["assessment"]["verdict"] == "INCONCLUSIVE"
    assert attempt["assessment"]["reason"].startswith("explanation_")

    before = _snapshot(c.root)
    replayed = replay_project_attempt_evidence(c.root, attempt["path"])
    assert replayed["status"] == "verified"
    assert replayed["verdict"] == "INCONCLUSIVE"
    assert replayed["assessment"] == attempt["assessment"]
    assert _snapshot(c.root) == before

    atomic_write_json(
        c.root / attempt["path"] / "mechanism.json",
        {
            "mechanism": "Tampered mechanism",
            "expect": [{"region": "compute", "direction": "decrease"}],
        },
    )
    after_tamper = _snapshot(c.root)
    refused = replay_project_attempt_evidence(c.root, attempt["path"])
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert "mechanism" in refused["reason"].lower()
    assert _snapshot(c.root) == after_tamper


def _bind_sequential_gate_rule(root, *, rule=...):
    # Keep the plan digest and manifest consistent so this exercises the rule, not the digest.
    plan, state, campaign = [
        json.loads((root / f"{name}.json").read_bytes()) for name in ("plan", "state", "campaign")
    ]
    if rule is ...:
        plan["comparison"].pop("gate_rule", None)
    else:
        plan["comparison"]["gate_rule"] = rule
    campaign["comparison"] = plan["comparison"]
    state["plan_digest"] = campaign["plan_digest"] = digest(plan)
    for name, doc in (("plan", plan), ("state", state), ("campaign", campaign)):
        atomic_write_json(root / f"{name}.json", doc)


@pytest.mark.parametrize("direction, initial, candidate, unit, minimum, expected", [
    ("minimize", 10, 9.9, "s", 1, "PASS"),
    ("minimize", 9.7, 9.603, "s", 1, "PASS"),
    ("minimize", 9700, 9603, "ms", 1, "PASS"),
    ("maximize", 10, 10.1, "items/second", 1, "PASS"),
    ("minimize", 128.3, 127.017, "s", 1, "PASS"),
    ("minimize", 128.3, 127.01700000000001, "s", 1, "FAIL"),
    ("minimize", 10, 10, "s", 0, "FAIL"),
])
def test_sequential_threshold_round_and_replay(
    sequential_project, direction, initial, candidate, unit, minimum, expected,
):
    c = sequential_project
    c.set_source("baseline", initial, correct=True)
    c.start(direction=direction, metric_unit=unit, min_improvement_pct=minimum)
    c.run(manager.BaselineSession)
    c.diagnose()
    attempt = c.submit("boundary", candidate)["latest_observation"]
    assessment = attempt["assessment"]
    assert assessment["verdict"] == expected
    assert attempt["selected"] == (expected == "PASS")
    plan, state, _ = manager.read_session_records(c.root)
    assert plan["schema_version"] == 4 and plan["comparison"]["gate_rule"] == "exact_decimal"
    assert state["best"]["score"] == (candidate if expected == "PASS" else initial)
    # Only the gate changes. The existing floating-point evidence stays reproducible.
    change = (candidate - initial) / initial * (-100 if direction == "minimize" else 100)
    assert assessment["performance"]["parent_change"] == assessment["improvement_pct"] == change
    assert assessment["performance"]["initial_change"] == change
    assert assessment["speedup"] == (initial / candidate if direction == "minimize"
                                     else candidate / initial)
    proof = replay_project_attempt_evidence(c.root, attempt["path"])
    assert (proof["status"], proof["verdict"]) == ("verified", expected)


@pytest.mark.parametrize("direction, initial, measured, verdict", [
    ("minimize", 9.5, 9.595, "PASS"),
    ("minimize", 9.5, 9.595000000000002, "FAIL"),
    ("maximize", 9.5, 9.405, "PASS"),
    ("maximize", 64.1, 63.458999999999996, "FAIL"),
])
def test_sequential_threshold_final_without_parent(
    sequential_project, direction, initial, measured, verdict,
):
    c = sequential_project
    c.set_source("baseline", initial, correct=True)
    c.start(direction=direction, cumulative_regression_limit=1)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("bad-quality", initial, correct=False)
    c.offset.write_text(str(measured - initial))
    final = c.run(manager.FinalizeSession, reason="No candidate selected")["final"]
    assert final["parent"] is None
    assert final["assessment"]["score"] == measured
    assert final["assessment"]["verdict"] == verdict
    if verdict == "FAIL":
        assert final["assessment"]["reason"] == "cumulative_regression_limit_exceeded"
    proof = replay_project_attempt_evidence(c.root, final["path"])
    assert (proof["status"], proof["verdict"]) == ("verified", verdict)


@pytest.mark.parametrize("initial, candidate, verdict", [
    (10, 9.9, "FAIL"),
    (128.3, 127.01700000000001, "PASS"),
])
def test_sequential_threshold_legacy_never_retries_other_rule(
    sequential_project, initial, candidate, verdict,
):
    c = sequential_project
    c.set_source("baseline", initial, correct=True)
    c.start(direction="minimize", metric_unit="s", min_improvement_pct=1)
    _bind_sequential_gate_rule(c.root)
    c.run(manager.BaselineSession)
    c.diagnose()
    attempt = c.submit("legacy", candidate)["latest_observation"]
    assert attempt["assessment"]["verdict"] == verdict
    proof = replay_project_attempt_evidence(c.root, attempt["path"])
    assert (proof["status"], proof["verdict"]) == ("verified", verdict)
    _bind_sequential_gate_rule(c.root, rule="exact_decimal")
    before = _snapshot(c.root)
    assert replay_project_attempt_evidence(c.root, attempt["path"])["status"] == "refused"
    assert _snapshot(c.root) == before


@pytest.mark.parametrize("rule", [None, "", False, 1, [], {}, "future_v2"])
def test_sequential_threshold_rejects_unknown_rule_even_on_baseline(sequential_project, rule):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence

    c = sequential_project
    c.start()
    baseline = c.run(manager.BaselineSession)["latest_observation"]
    _bind_sequential_gate_rule(c.root, rule=rule)
    before = _snapshot(c.root)
    with pytest.raises(ValueError, match="gate rule"):
        manager.read_session_records(c.root)
    for replay in (replay_project_attempt_evidence, replay_screening_attempt_evidence):
        refused = replay(c.root, baseline["path"])
        assert refused["status"] == "refused" and "gate rule" in refused["reason"]
    output = c.base / "bad-rule"
    assert delivery.export_bundle(c.root, output)["status"] == "error"
    assert not output.exists()
    assert _snapshot(c.root) == before


def test_sequential_project_replay_parity_across_baseline_round_refresh_and_final(
    sequential_project: SimpleNamespace,
):
    c = sequential_project
    c.start(reference_guard={"max_age_seconds": 120, "short_check": _short_check()})
    baseline = c.run(manager.BaselineSession)["latest_observation"]
    c.diagnose()
    round_pass = c.submit("seq-pass", 15)["latest_observation"]
    round_hard_fail = c.submit("seq-bad-quality", 30, correct=False)["latest_observation"]
    c.guard_metric.write_text('{"status":"completed","metric":20,"unit":"ms"}', encoding="utf-8")
    round_drift = c.submit("seq-drifted", 16)["latest_observation"]
    refresh = c.run(
        manager.RefreshSessionReferences, drift=True, reason="New environment",
    )["latest_observation"]
    c.diagnose()
    round_post_refresh = c.submit("seq-post-refresh", 18)["latest_observation"]
    c.run(manager.FinalizeSession, reason="search_complete")
    final = _final_record(c.root)

    assert baseline["assessment"]["verdict"] == "PASS"
    assert round_pass["assessment"]["verdict"] == "PASS"
    assert round_hard_fail["assessment"]["verdict"] == "FAIL"
    assert len(round_hard_fail["execution"]["steps"]) == 1
    assert round_drift["assessment"]["verdict"] == "INCONCLUSIVE"
    assert round_drift["assessment"]["reason"] == "reference_drift_exceeded"
    assert refresh["assessment"]["verdict"] == "PASS"
    assert "parent_assessment" in refresh["assessment"]
    assert round_post_refresh["assessment"]["verdict"] == "PASS"
    assert final["kind"] == "final"
    assert final["assessment"]["verdict"] == "PASS"

    before = _snapshot(c.root)
    for attempt in (
        baseline,
        round_pass,
        round_hard_fail,
        round_drift,
        refresh,
        round_post_refresh,
        final,
    ):
        replayed = replay_project_attempt_evidence(c.root, attempt["path"])
        assert replayed["status"] == "verified"
        assert replayed["mode"] == "sequential"
        assert replayed["kind"] == attempt["kind"]
        assert replayed["verdict"] == attempt["assessment"]["verdict"]
        assert replayed["reason"] == attempt["assessment"]["reason"]
        assert replayed["assessment"] == attempt["assessment"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize(
    ("mode", "expected_reason"),
    [
        ("missing_baseline_measurement", "missing_or_invalid_result"),
        ("missing_round_measurement", "missing_or_invalid_result"),
        ("missing_short_check_result", "reference_check_unavailable"),
    ],
)
def test_sequential_project_authentic_incomplete_replays_inconclusive(
    sequential_project: SimpleNamespace, mode: str, expected_reason: str,
):
    c = sequential_project
    if mode == "missing_short_check_result":
        c.start(reference_guard={"max_age_seconds": 120, "short_check": _short_check()})
        c.guard_metric.unlink()
        attempt = c.run(manager.BaselineSession)["latest_observation"]
    elif mode == "missing_baseline_measurement":
        c.start()
        c.set_control(omit_any_measure_result=True)
        attempt = c.run(manager.BaselineSession)["latest_observation"]
    else:
        c.start()
        c.run(manager.BaselineSession)
        c.diagnose()
        c.set_control(omit_measure_result=True)
        attempt = c.submit("seq-incomplete-round", 15)["latest_observation"]

    assert attempt["assessment"]["verdict"] == "INCONCLUSIVE"
    assert attempt["assessment"]["reason"] == expected_reason

    before = _snapshot(c.root)
    replayed = replay_project_attempt_evidence(c.root, attempt["path"])
    assert replayed["status"] == "verified"
    assert replayed["verdict"] == "INCONCLUSIVE"
    assert replayed["reason"] == expected_reason
    assert replayed["assessment"] == attempt["assessment"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
@pytest.mark.parametrize(
    "tamper",
    [
        "evidence_sha256_mismatch",
        "evidence_deleted",
        "evidence_symlink",
        "execution_tampered",
        "observation_tampered",
        "recorded_verdict_mismatch",
        "path_escape",
        "unknown_attempt",
        "corrupt_plan",
        "deep_json",
        "frozen_changed",
    ],
)
def test_project_replay_refuses_integrity_and_contract_violations(
    ordinary_project: SimpleNamespace,
    sequential_project: SimpleNamespace,
    session_kind: str,
    tamper: str,
):
    c = sequential_project if session_kind == "sequential" else ordinary_project
    c.start()
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()
    attempt = c.submit("candidate-pass", 15)["latest_observation"]
    attempt_path = attempt["path"]
    attempt_dir = c.root / attempt_path
    first_evidence = next(iter(attempt["assessment"]["evidence_files"]))

    target_attempt_path = attempt_path
    if tamper == "evidence_sha256_mismatch":
        target = attempt_dir / first_evidence
        target.write_text('{"metric": 999}', encoding="utf-8")
    elif tamper == "evidence_deleted":
        (attempt_dir / first_evidence).unlink()
    elif tamper == "evidence_symlink":
        target = attempt_dir / first_evidence
        backup = c.base / "external-result.json"
        backup.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(backup)
    elif tamper == "execution_tampered":
        exec_path = attempt_dir / "execution/execution.json"
        payload = json.loads(exec_path.read_text(encoding="utf-8"))
        payload["elapsed_seconds"] = 9999
        atomic_write_json(exec_path, payload)
    elif tamper == "observation_tampered":
        obs_path = attempt_dir / "observation.json"
        payload = json.loads(obs_path.read_text(encoding="utf-8"))
        payload["hypothesis"] = "tampered"
        atomic_write_json(obs_path, payload)
    elif tamper == "recorded_verdict_mismatch":
        state_path = c.root / "state.json"
        state_doc = json.loads(state_path.read_text(encoding="utf-8"))
        obs_path = attempt_dir / "observation.json"
        obs_doc = json.loads(obs_path.read_text(encoding="utf-8"))
        obs_doc["assessment"]["verdict"] = "FAIL"
        atomic_write_json(obs_path, obs_doc)
        new_digest = sha256(obs_path)
        collection = state_doc["attempts"] if session_kind == "sequential" else state_doc["rounds"]
        for item in collection:
            if item["path"] == attempt_path:
                item["assessment"]["verdict"] = "FAIL"
                item["observation_sha256"] = new_digest
        atomic_write_json(state_path, state_doc)
    elif tamper == "path_escape":
        target_attempt_path = "../outside"
    elif tamper == "unknown_attempt":
        target_attempt_path = "rounds/round-99/attempt-missing"
    elif tamper == "corrupt_plan":
        (c.root / "plan.json").write_text("{invalid", encoding="utf-8")
    elif tamper == "deep_json":
        depth = 1500
        (c.root / "plan.json").write_text("[" * depth + "]" * depth, encoding="utf-8")
    elif tamper == "frozen_changed":
        (c.root / "frozen/TASK.md").write_text("tampered", encoding="utf-8")

    before = _snapshot(c.root)
    refusal = replay_project_attempt_evidence(c.root, target_attempt_path)
    assert refusal["status"] == "refused"
    assert "verdict" not in refusal
    assert isinstance(refusal["reason"], str) and refusal["reason"]
    assert _snapshot(c.root) == before


def test_project_replay_refuses_missing_symbolic_and_non_project_sessions(tmp_path: Path):
    base = tmp_path.resolve()
    missing = replay_project_attempt_evidence(base / "does-not-exist", "rounds/round-01/attempt-1")
    assert missing["status"] == "refused"
    assert "verdict" not in missing

    non_project = base / "non-project"
    attempt_dir = non_project / "rounds/round-01/attempt-1"
    attempt_dir.mkdir(parents=True)
    atomic_write_json(
        non_project / "plan.json",
        {"schema_version": 2, "task_source": "benchmark"},
    )
    atomic_write_json(non_project / "state.json", {"schema_version": 1})
    atomic_write_json(non_project / "campaign.json", {"campaign_id": "non-project"})
    refused = replay_project_attempt_evidence(non_project, "rounds/round-01/attempt-1")
    assert refused["status"] == "refused"
    assert "verdict" not in refused

    link = base / "session-link"
    link.symlink_to(non_project)
    sym_refused = replay_project_attempt_evidence(link, "rounds/round-01/attempt-1")
    assert sym_refused["status"] == "refused"
    assert "verdict" not in sym_refused


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
@pytest.mark.parametrize(
    "export_state",
    ["complete", "no_final", "no_rounds", "missing_source_measurement"],
)
def test_delivery_bundle_replay_matches_read_bundle_for_valid_exports(
    ordinary_project: SimpleNamespace,
    sequential_project: SimpleNamespace,
    tmp_path: Path,
    session_kind: str,
    export_state: str,
):
    c = sequential_project if session_kind == "sequential" else ordinary_project
    c.start()
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()
    first = None
    if export_state != "no_rounds":
        first = c.submit("candidate-pass", 15)["latest_observation"]
    if export_state not in ("no_final", "no_rounds"):
        c.run(manager.FinalizeSession, reason="search_complete")
        final = _final_record(c.root)
        if export_state == "missing_source_measurement":
            evidence_rel = next(iter(final["assessment"]["evidence_files"]))
            (c.root / final["path"] / evidence_rel).unlink()

    bundle_dir = tmp_path.resolve() / f"bundle-{session_kind}-{export_state}"
    receipt = delivery.export_bundle(c.root, bundle_dir, export_id=bundle_dir.name)
    assert receipt["status"] == "published", receipt

    expected = delivery.read_bundle(bundle_dir)
    bundle_before = _snapshot(bundle_dir)
    shutil.rmtree(c.root)

    replayed = replay_delivery_bundle_evidence(bundle_dir)
    assert replayed["bundle_verified"] is True
    assert replayed["status"] == "incomplete"
    assert replayed["replayable"] is False
    assert replayed["export_id"] == expected["export"]["id"]
    assert replayed["campaign_id"] == expected["campaign"]["id"]
    assert replayed["recorded_verdict"] == expected["acceptance"]["verdict"]
    assert replayed["delivery_accepted"] == expected["acceptance"]["delivery_accepted"]
    assert replayed["completion"] == expected["completion"]
    assert replayed["outcome"] == expected["outcome"]
    assert replayed["acceptance"] == expected["acceptance"]
    assert replayed["gaps"] == expected["gaps"]
    assert replayed["bundled_files"] == ["campaign-result.json", "report.html", "report.md"]

    missing = replayed["missing_evidence"]
    assert missing
    if export_state == "no_rounds":
        assert any(
            item["role"] == "execution" and item["reason"] == "missing_execution_evidence"
            for item in missing
        )
        assert any(
            item["role"] == "measurement" and item["reason"] == "missing_measurement_evidence"
            for item in missing
        )
        assert any(
            item["role"] == "final" and item["reason"] == "FINAL_NOT_RUN"
            for item in missing
        )
    else:
        assert any(
            item["role"] == "execution"
            and item["location_kind"] == "source"
            and first["path"] in item["location"]
            for item in missing
        )
        assert any(
            item["role"] == "measurement" and item["location_kind"] == "source"
            for item in missing
        )
        if export_state == "no_final":
            assert any(
                item["role"] == "final" and item["reason"] == "FINAL_NOT_RUN"
                for item in missing
            )
        elif export_state == "missing_source_measurement":
            assert any(
                item["role"] == "measurement" and item["reason"] == "source_artifact_missing"
                for item in missing
            )
    assert _snapshot(bundle_dir) == bundle_before


@pytest.mark.parametrize(
    "corruption",
    [
        "tampered_report_md",
        "tampered_campaign_result",
        "missing_report_html",
        "export_id_mismatch",
        "duplicate_artifact_id",
        "duplicate_bundle_location",
        "incomplete_bundle_index",
        "unsafe_source_path",
        "invalid_source_root",
        "unresolved_source_ref",
        "invalid_delivery_acceptance",
        "nonfinite_json",
        "duplicate_json_key",
        "unsupported_schema_version",
        "symlink_bundle_dir",
        "symlink_bundled_file",
    ],
)
def test_delivery_bundle_replay_rejects_same_corrupted_bundles_as_read_bundle(
    ordinary_project: SimpleNamespace,
    tmp_path: Path,
    corruption: str,
):
    c = ordinary_project
    c.start()
    c.diagnose()
    c.submit("candidate-pass", 15)
    c.run(manager.FinalizeSession, reason="search_complete")

    base = tmp_path.resolve()
    bundle_dir = base / f"corrupt-{corruption}"
    receipt = delivery.export_bundle(c.root, bundle_dir, export_id="corrupt-test")
    assert receipt["status"] == "published", receipt

    target = bundle_dir
    index_path = bundle_dir / "artifacts.json"
    result_path = bundle_dir / "campaign-result.json"
    if corruption == "tampered_report_md":
        (bundle_dir / "report.md").write_text("tampered\n", encoding="utf-8")
    elif corruption == "tampered_campaign_result":
        result_path.write_text("{}\n", encoding="utf-8")
    elif corruption == "missing_report_html":
        (bundle_dir / "report.html").unlink()
    elif corruption == "export_id_mismatch":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["export_id"] = "different-export"
        index_path.write_text(json.dumps(index), encoding="utf-8")
    elif corruption == "duplicate_artifact_id":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["artifacts"].append(dict(index["artifacts"][0]))
        index_path.write_text(json.dumps(index), encoding="utf-8")
    elif corruption == "duplicate_bundle_location":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        dup = dict(next(e for e in index["artifacts"] if e["location_kind"] == "bundle"))
        dup["id"] = "bundle:duplicate"
        index["artifacts"].append(dup)
        index_path.write_text(json.dumps(index), encoding="utf-8")
    elif corruption == "incomplete_bundle_index":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["artifacts"] = [
            e for e in index["artifacts"] if e.get("location") != "report.html"
        ]
        index_path.write_text(json.dumps(index), encoding="utf-8")
    elif corruption == "unsafe_source_path":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for entry in index["artifacts"]:
            if entry["location_kind"] == "source":
                entry["location"] = "../escape.json"
                break
        index_path.write_text(json.dumps(index), encoding="utf-8")
    elif corruption == "invalid_source_root":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for entry in index["artifacts"]:
            if entry["location_kind"] == "source":
                entry["source_root"] = "CON"
                break
        index_path.write_text(json.dumps(index), encoding="utf-8")
    elif corruption == "unresolved_source_ref":
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["sources"][0]["artifact_ref"] = "source:missing-from-index"
        raw = (
            json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        ).encode("utf-8")
        _rewrite_bundle_file_entry(bundle_dir, "campaign-result.json", raw)
    elif corruption == "invalid_delivery_acceptance":
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["acceptance"]["verdict"] = "FAIL"
        result["acceptance"]["delivery_accepted"] = True
        raw = (
            json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        ).encode("utf-8")
        _rewrite_bundle_file_entry(bundle_dir, "campaign-result.json", raw)
    elif corruption == "nonfinite_json":
        index_path.write_text(
            '{"schema_id": "inferrsi.delivery-artifacts", "x": NaN}',
            encoding="utf-8",
        )
    elif corruption == "duplicate_json_key":
        index_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    elif corruption == "unsupported_schema_version":
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["schema_version"] = 2
        index_path.write_text(json.dumps(index), encoding="utf-8")
    elif corruption == "symlink_bundle_dir":
        link = base / "bundle-link"
        link.symlink_to(bundle_dir)
        target = link
    elif corruption == "symlink_bundled_file":
        report = bundle_dir / "report.md"
        backup = base / "report-copy.md"
        backup.write_bytes(report.read_bytes())
        report.unlink()
        report.symlink_to(backup)

    before = _snapshot(bundle_dir)
    with pytest.raises((OSError, ValueError, KeyError, TypeError, AttributeError)):
        delivery.read_bundle(target)

    refusal = replay_delivery_bundle_evidence(target)
    assert refusal["status"] == "refused"
    assert refusal["bundle_verified"] is False
    assert refusal["replayable"] is False
    assert "verdict" not in refusal
    assert isinstance(refusal["reason"], str) and refusal["reason"]
    assert _snapshot(bundle_dir) == before


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
def test_project_replay_parity_for_real_interrupted_attempts_and_dot_root(
    ordinary_project: SimpleNamespace,
    sequential_project: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    session_kind: str,
):
    c = sequential_project if session_kind == "sequential" else ordinary_project
    c.start()
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()

    def abort_execution(*args, **kwargs):
        raise KeyboardInterrupt

    if session_kind == "sequential":
        monkeypatch.setattr(sequential_manager, "execute_project_single_side", abort_execution)
    else:
        monkeypatch.setattr(executor, "execute_ordinary", abort_execution)

    with pytest.raises(KeyboardInterrupt):
        c.submit("interrupted-candidate", 15)

    recovered = c.run(manager.RecoverSession)
    if recovered.get("pending") is not None:
        recovered = c.run(manager.RecoverSession, confirm_domain_empty=True)
    attempt = recovered["latest_observation"]
    assert attempt["execution"] is None
    assert attempt["assessment"]["status"] == "interrupted"
    assert attempt["assessment"]["verdict"] == "INCONCLUSIVE"

    before = _snapshot(c.root)
    replayed = replay_project_attempt_evidence(c.root, attempt["path"])
    assert replayed["status"] == "verified"
    assert replayed["assessment_status"] == "interrupted"
    assert replayed["verdict"] == "INCONCLUSIVE"
    assert replayed["assessment"] == attempt["assessment"]

    monkeypatch.chdir(c.root)
    replayed_dot = replay_project_attempt_evidence(Path("."), attempt["path"])
    assert replayed_dot == replayed
    assert _snapshot(c.root) == before

    recovery_rel = attempt["recovery"]["path"]
    (c.root / recovery_rel).write_text("{}", encoding="utf-8")
    after_tamper = _snapshot(c.root)
    refused = replay_project_attempt_evidence(c.root, attempt["path"])
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert "recovery" in refused["reason"].lower()
    assert _snapshot(c.root) == after_tamper


def test_project_replay_accepts_relative_dot_root_for_sequential_attempts(
    sequential_project: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
):
    c = sequential_project
    c.start()
    baseline = c.run(manager.BaselineSession)["latest_observation"]
    before = _snapshot(c.root)
    monkeypatch.chdir(c.root)
    replayed = replay_project_attempt_evidence(Path("."), baseline["path"])
    assert replayed["status"] == "verified"
    assert replayed["verdict"] == "PASS"
    assert replayed["assessment"] == baseline["assessment"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize(
    "case",
    [
        "null_service_lifetime",
        "null_reference_guard",
        "null_step_entry",
        "zero_initial_score",
    ],
)
def test_project_replay_refuses_null_policy_malformed_steps_and_zero_initial_score(
    ordinary_project: SimpleNamespace,
    sequential_project: SimpleNamespace,
    case: str,
):
    is_seq = case in ("null_reference_guard", "zero_initial_score")
    c = sequential_project if is_seq else ordinary_project
    c.start()
    if is_seq:
        c.run(manager.BaselineSession)
    c.diagnose()
    attempt = c.submit("candidate-pass", 15)["latest_observation"]
    attempt_path = attempt["path"]
    attempt_dir = c.root / attempt_path

    if case == "null_service_lifetime":
        plan = json.loads((c.root / "plan.json").read_text(encoding="utf-8"))
        plan["service_lifetime"] = None
        atomic_write_json(c.root / "plan.json", plan)
        new_plan_digest = digest(plan)
        for name in ("state.json", "campaign.json"):
            doc = json.loads((c.root / name).read_text(encoding="utf-8"))
            doc["plan_digest"] = new_plan_digest
            atomic_write_json(c.root / name, doc)
    elif case == "null_reference_guard":
        plan = json.loads((c.root / "plan.json").read_text(encoding="utf-8"))
        plan["comparison"] = {"protocol": "reference_then_candidate", "reference_guard": None}
        atomic_write_json(c.root / "plan.json", plan)
        new_plan_digest = digest(plan)
        state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
        state_doc["plan_digest"] = new_plan_digest
        atomic_write_json(c.root / "state.json", state_doc)
        campaign_doc = json.loads((c.root / "campaign.json").read_text(encoding="utf-8"))
        campaign_doc["plan_digest"] = new_plan_digest
        campaign_doc["comparison"] = plan["comparison"]
        atomic_write_json(c.root / "campaign.json", campaign_doc)
    elif case == "null_step_entry":
        exec_path = attempt_dir / "execution/execution.json"
        exec_doc = json.loads(exec_path.read_text(encoding="utf-8"))
        exec_doc["steps"] = [None]
        atomic_write_json(exec_path, exec_doc)
        new_exec_digest = sha256(exec_path)
        obs_path = attempt_dir / "observation.json"
        obs_doc = json.loads(obs_path.read_text(encoding="utf-8"))
        obs_doc["execution"] = exec_doc
        obs_doc["execution_sha256"] = new_exec_digest
        atomic_write_json(obs_path, obs_doc)
        new_obs_digest = sha256(obs_path)
        state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
        for item in state_doc["rounds"]:
            if item["path"] == attempt_path:
                item["execution"] = exec_doc
                item["execution_sha256"] = new_exec_digest
                item["observation_sha256"] = new_obs_digest
        atomic_write_json(c.root / "state.json", state_doc)
    else:
        obs_path = attempt_dir / "observation.json"
        obs_doc = json.loads(obs_path.read_text(encoding="utf-8"))
        obs_doc["initial"]["score"] = 0
        atomic_write_json(obs_path, obs_doc)
        new_obs_digest = sha256(obs_path)
        state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
        for item in state_doc["attempts"]:
            if item["path"] == attempt_path:
                item["initial"]["score"] = 0
                item["observation_sha256"] = new_obs_digest
        atomic_write_json(c.root / "state.json", state_doc)

    before = _snapshot(c.root)
    refusal = replay_project_attempt_evidence(c.root, attempt_path)
    assert refusal["status"] == "refused"
    assert "verdict" not in refusal
    assert isinstance(refusal["reason"], str) and refusal["reason"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize("crafted", ["bundle_summary_labeled_raw", "remote_location_kind"])
def test_delivery_bundle_replay_never_marks_crafted_v1_bundle_replayable(
    ordinary_project: SimpleNamespace, tmp_path: Path, crafted: str,
):
    c = ordinary_project
    c.start()
    c.diagnose()
    c.submit("candidate-pass", 15)
    c.run(manager.FinalizeSession, reason="search_complete")

    bundle_dir = tmp_path.resolve() / f"crafted-{crafted}"
    receipt = delivery.export_bundle(c.root, bundle_dir, export_id=bundle_dir.name)
    assert receipt["status"] == "published", receipt

    result_path = bundle_dir / "campaign-result.json"
    result_doc = json.loads(result_path.read_text(encoding="utf-8"))
    result_doc["sources"] = []
    raw_result = (
        json.dumps(result_doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    _rewrite_bundle_file_entry(bundle_dir, "campaign-result.json", raw_result)

    index_path = bundle_dir / "artifacts.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    bundle_entries = [
        entry for entry in index["artifacts"] if entry["location_kind"] == "bundle"
    ]
    if crafted == "bundle_summary_labeled_raw":
        for entry in bundle_entries:
            if entry["location"] == "report.md":
                entry["role"] = "execution"
            elif entry["location"] == "report.html":
                entry["role"] = "measurement"
        index["artifacts"] = bundle_entries
    else:
        index["artifacts"] = [
            *bundle_entries,
            {
                "id": "remote:exec",
                "role": "execution",
                "location_kind": "remote",
                "location": "https://example.invalid/execution.json",
                "availability": "available",
                "integrity": "verified",
            },
            {
                "id": "remote:meas",
                "role": "measurement",
                "location_kind": "remote",
                "location": "https://example.invalid/measurement.json",
                "availability": "available",
                "integrity": "verified",
            },
        ]
    index_path.write_text(
        json.dumps(index, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    before = _snapshot(bundle_dir)
    expected = delivery.read_bundle(bundle_dir)
    replayed = replay_delivery_bundle_evidence(bundle_dir)
    assert replayed["bundle_verified"] is True
    assert replayed["status"] == "incomplete"
    assert replayed["replayable"] is False
    assert replayed["export_id"] == expected["export"]["id"]
    assert replayed["missing_evidence"]
    if crafted == "bundle_summary_labeled_raw":
        assert any(
            item["role"] == "execution" and item["reason"] == "missing_execution_evidence"
            for item in replayed["missing_evidence"]
        )
        assert any(
            item["role"] == "measurement" and item["reason"] == "missing_measurement_evidence"
            for item in replayed["missing_evidence"]
        )
    else:
        assert any(
            item["role"] == "execution"
            and item["location_kind"] == "remote"
            and item["reason"] == "external_not_bundled"
            for item in replayed["missing_evidence"]
        )
        assert any(
            item["role"] == "measurement"
            and item["location_kind"] == "remote"
            and item["reason"] == "external_not_bundled"
            for item in replayed["missing_evidence"]
        )
    assert _snapshot(bundle_dir) == before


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


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
@pytest.mark.parametrize(
    "tamper",
    [
        None,
        "unexpected_execution_sha256",
        "non_failing_check",
        "verdict_mismatch",
        "reason_mismatch",
    ],
)
def test_project_replay_static_only_pre_check_rejection_and_refusals(
    ordinary_project: SimpleNamespace,
    sequential_project: SimpleNamespace,
    session_kind: str,
    tamper: str | None,
):
    c = sequential_project if session_kind == "sequential" else ordinary_project
    (c.repo / "candidate.py").write_text("def compute(x):\n    return x\n", encoding="utf-8")
    c.start(candidate_pre_check="l0", include=["engine.json", "candidate.py"])
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()
    (c.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
    c.submit("syntax-error-candidate", 15)

    state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
    bucket = "attempts" if session_kind == "sequential" else "rounds"
    attempt = state_doc[bucket][-1]
    assert attempt["execution"] is None
    assert attempt["execution_sha256"] is None
    assert attempt["static_check"]["status"] == "rejected"
    assert attempt["assessment"]["status"] == "candidate_failure"
    assert attempt["assessment"]["verdict"] == "FAIL"

    if tamper is None:
        before = _snapshot(c.root)
        replayed = replay_project_attempt_evidence(c.root, attempt["path"])
        assert replayed["status"] == "verified"
        assert replayed["verdict"] == "FAIL"
        assert replayed["assessment_status"] == "candidate_failure"
        assert replayed["recorded_verdict"] == "FAIL"
        assert replayed["assessment"] == attempt["assessment"]
        assert _snapshot(c.root) == before
        return

    if tamper == "unexpected_execution_sha256":
        _resign_attempt(
            c.root, bucket, attempt["path"],
            lambda doc: doc.__setitem__("execution_sha256", "0" * 64),
        )
    elif tamper == "non_failing_check":
        _resign_attempt(
            c.root, bucket, attempt["path"],
            lambda doc: doc["static_check"].__setitem__("status", "clear"),
        )
    elif tamper == "verdict_mismatch":
        _resign_attempt(
            c.root, bucket, attempt["path"],
            lambda doc: doc["assessment"].__setitem__("verdict", "PASS"),
        )
    else:
        _resign_attempt(
            c.root, bucket, attempt["path"],
            lambda doc: doc["assessment"].__setitem__("reason", "forged-reason"),
        )

    before = _snapshot(c.root)
    refused = replay_project_attempt_evidence(c.root, attempt["path"])
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert isinstance(refused["reason"], str) and refused["reason"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
@pytest.mark.parametrize("stop_mode", ["deadline_expired", "session_ended"])
def test_project_replay_authentic_unrun_attempts_replay_inconclusive(
    ordinary_project: SimpleNamespace,
    sequential_project: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    session_kind: str,
    stop_mode: str,
):
    c = sequential_project if session_kind == "sequential" else ordinary_project
    (c.repo / "candidate.py").write_text("def compute(x):\n    return x\n", encoding="utf-8")
    c.start(candidate_pre_check="l0", include=["engine.json", "candidate.py"])
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()
    (c.repo / "candidate.py").write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
    if stop_mode == "deadline_expired":
        monkeypatch.setattr(round_worker, "dispatch", lambda *args, **kwargs: round_worker.EXPIRED)
    else:
        monkeypatch.setattr(
            static_round,
            "scan",
            lambda *args, **kwargs: {"status": "session_ended"},
        )
    c.submit("unrun-candidate", 15)

    state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
    unrun, = state_doc["unrun_attempts"]
    assert unrun["execution"] is None
    assert unrun["execution_sha256"] is None
    assert unrun["assessment"]["status"] == "not_started"

    before = _snapshot(c.root)
    replayed = replay_project_attempt_evidence(c.root, unrun["path"])
    assert replayed["status"] == "verified"
    assert replayed["verdict"] == "INCONCLUSIVE"
    assert replayed["assessment_status"] == "not_started"
    assert replayed["recorded_verdict"] is None
    assert replayed["assessment"] == unrun["assessment"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize(
    "tamper",
    [
        "observation_tampered",
        "unexpected_execution_sha256",
        "reason_mismatch",
        "rejected_status_in_unrun",
        "moved_out_of_unrun",
    ],
)
def test_project_replay_refuses_tampered_or_forged_unrun_attempts(
    ordinary_project: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
):
    c = ordinary_project
    (c.repo / "candidate.py").write_text("def compute(x):\n    return x\n", encoding="utf-8")
    c.start(candidate_pre_check="l0", include=["engine.json", "candidate.py"])
    c.diagnose()
    (c.repo / "candidate.py").write_text("def compute(x):\n    return x + 1\n", encoding="utf-8")
    monkeypatch.setattr(round_worker, "dispatch", lambda *args, **kwargs: round_worker.EXPIRED)
    c.submit("unrun-candidate", 15)

    state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
    unrun, = state_doc["unrun_attempts"]
    attempt_path = unrun["path"]

    if tamper == "observation_tampered":
        obs_path = c.root / attempt_path / "observation.json"
        obs_doc = json.loads(obs_path.read_text(encoding="utf-8"))
        obs_doc["hypothesis"] = "tampered"
        atomic_write_json(obs_path, obs_doc)
    elif tamper == "unexpected_execution_sha256":
        _resign_attempt(
            c.root, "unrun_attempts", attempt_path,
            lambda doc: doc.__setitem__("execution_sha256", "0" * 64),
        )
    elif tamper == "reason_mismatch":
        _resign_attempt(
            c.root, "unrun_attempts", attempt_path,
            lambda doc: doc["assessment"].__setitem__("reason", "forged-reason"),
        )
    elif tamper == "rejected_status_in_unrun":
        _resign_attempt(
            c.root, "unrun_attempts", attempt_path,
            lambda doc: doc["static_check"].__setitem__("status", "rejected"),
        )
    else:
        state_path = c.root / "state.json"
        moved = state_doc["unrun_attempts"].pop()
        state_doc["rounds"].append(moved)
        atomic_write_json(state_path, state_doc)

    before = _snapshot(c.root)
    refused = replay_project_attempt_evidence(c.root, attempt_path)
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert isinstance(refused["reason"], str) and refused["reason"]
    assert _snapshot(c.root) == before


@pytest.mark.parametrize("case", ["l1_fail_rejection", "l1_unrun_inconclusive", "l1_forged_fail"])
def test_project_replay_l1_pre_check_no_execution_parity_and_refusal(
    ordinary_project: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
):
    c = ordinary_project
    (c.repo / "candidate.py").write_text("def compute(x):\n    return x\n", encoding="utf-8")
    c.start(candidate_pre_check="l1", include=["engine.json", "candidate.py"])
    c.diagnose()
    if case == "l1_unrun_inconclusive":
        (c.repo / "candidate.py").write_text(
            "def compute(x):\n    return x + 1\n", encoding="utf-8",
        )
        monkeypatch.setattr(round_worker, "dispatch", lambda *args, **kwargs: round_worker.EXPIRED)
        c.submit("l1-unrun", 15)
        state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
        attempt, = state_doc["unrun_attempts"]
        assert attempt["execution"] is None
        assert attempt["pre_check"]["candidate_pre_check"] == "l1"
        before = _snapshot(c.root)
        replayed = replay_project_attempt_evidence(c.root, attempt["path"])
        assert replayed["status"] == "verified"
        assert replayed["verdict"] == "INCONCLUSIVE"
        assert replayed["assessment_status"] == "not_started"
        assert replayed["assessment"] == attempt["assessment"]
        assert _snapshot(c.root) == before
        return

    (c.repo / "candidate.py").write_text("def broken(\n", encoding="utf-8")
    c.submit("l1-syntax-fail", 15)
    state_doc = json.loads((c.root / "state.json").read_text(encoding="utf-8"))
    attempt = state_doc["rounds"][-1]
    assert attempt["execution"] is None
    assert attempt["pre_check"]["verdict"] == "FAIL"
    assert attempt["assessment"]["verdict"] == "FAIL"

    if case == "l1_fail_rejection":
        before = _snapshot(c.root)
        replayed = replay_project_attempt_evidence(c.root, attempt["path"])
        assert replayed["status"] == "verified"
        assert replayed["verdict"] == "FAIL"
        assert replayed["assessment_status"] == "candidate_failure"
        assert replayed["assessment"] == attempt["assessment"]
        assert _snapshot(c.root) == before
        return

    _resign_attempt(
        c.root, "rounds", attempt["path"],
        lambda doc: doc["pre_check"].__setitem__("verdict", "PASS"),
    )
    before = _snapshot(c.root)
    refused = replay_project_attempt_evidence(c.root, attempt["path"])
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert _snapshot(c.root) == before


@pytest.mark.parametrize("session_kind", ["ordinary", "sequential"])
def test_project_replay_replays_round_one_after_state_grows_past_8mib(
    ordinary_project: SimpleNamespace,
    sequential_project: SimpleNamespace,
    session_kind: str,
):
    c = sequential_project if session_kind == "sequential" else ordinary_project
    c.start(repetitions=1)
    if session_kind == "sequential":
        c.run(manager.BaselineSession)
    c.diagnose()

    round_one = c.submit("round-1-pass", 15)["latest_observation"]
    assert round_one["assessment"]["verdict"] == "PASS"
    state_path = c.root / "state.json"
    obs_path = c.root / round_one["path"] / "observation.json"
    threshold = 8 * 1024 * 1024
    assert state_path.stat().st_size < threshold

    before_growth = replay_project_attempt_evidence(c.root, round_one["path"])
    assert before_growth["status"] == "verified"
    assert before_growth["verdict"] == "PASS"
    assert before_growth["assessment"] == round_one["assessment"]

    long_text = "h" * 2_200_000
    for index in range(2, 6):
        c.set_source(f"round-{index}", 15 + index, correct=True)
        c.run(
            manager.EvaluateSessionRound,
            candidate=c.repo,
            hypothesis=f"round-{index}-{long_text}",
        )

    assert state_path.stat().st_size > threshold
    assert obs_path.stat().st_size < 100_000
    manager.read_session_records(c.root)

    before = _snapshot(c.root)
    after_growth = replay_project_attempt_evidence(c.root, round_one["path"])
    assert after_growth["status"] == "verified"
    assert after_growth["verdict"] == "PASS"
    assert after_growth["assessment"] == round_one["assessment"]
    assert _snapshot(c.root) == before

    tampered = json.loads(obs_path.read_text(encoding="utf-8"))
    tampered["hypothesis"] = "tampered"
    atomic_write_json(obs_path, tampered)
    after_tamper = _snapshot(c.root)
    refused = replay_project_attempt_evidence(c.root, round_one["path"])
    assert refused["status"] == "refused"
    assert "verdict" not in refused
    assert _snapshot(c.root) == after_tamper


def test_inspect_project_step_retained_evidence_uses_safe_path_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    definition = {"id": "quality-candidate", "phase": "quality", "side": "candidate"}
    settings = {"quality_key": "correct", "metric_key": "metric"}
    execution = {"status": "completed"}

    attempt = tmp_path / "attempt"
    step_dir = attempt / "execution" / "quality-candidate"
    nested_dir = step_dir / "nested"
    nested_dir.mkdir(parents=True)
    nested_file = nested_dir / "details.json"
    nested_file.write_text('{"score": 1}\n', encoding="utf-8")
    nested_digest = sha256(nested_file)

    result_path = step_dir / "result.json"
    result_path.write_text(
        json.dumps({"correct": True, "retained_evidence": {"nested/details.json": nested_digest}}),
        encoding="utf-8",
    )

    ok = inspect_project_step(attempt, settings, definition, execution)
    assert ok["status"] == "completed"
    expected_key = "execution/quality-candidate/nested/details.json"
    assert ok["evidence_files"][expected_key] == nested_digest
    assert service_io.safe_path(attempt, expected_key) == nested_file

    resolved_nested = nested_file.resolve()
    result_path.write_text(
        json.dumps({"correct": True, "retained_evidence": {str(resolved_nested): nested_digest}}),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    abs_relative_dir = inspect_project_step(Path("attempt"), settings, definition, execution)
    assert abs_relative_dir["status"] == "infrastructure_failure"
    assert abs_relative_dir["reason"] == "retained_quality_evidence_changed"
    assert expected_key not in abs_relative_dir["evidence_files"]

    outside_file = tmp_path / "outside.json"
    outside_file.write_text('{"secret": true}\n', encoding="utf-8")
    outside_digest = sha256(outside_file)

    for bad_name, bad_digest in (
        ("nested/../nested/details.json", nested_digest),
        ("../../../outside.json", outside_digest),
        ("nested\\details.json", nested_digest),
        ("nested:details.json", nested_digest),
        ("", nested_digest),
        ("nested/details.json", 123),
    ):
        result_path.write_text(
            json.dumps({"correct": True, "retained_evidence": {bad_name: bad_digest}}),
            encoding="utf-8",
        )
        rejected = inspect_project_step(attempt, settings, definition, execution)
        assert rejected["status"] == "infrastructure_failure", bad_name
        assert rejected["reason"] == "retained_quality_evidence_changed", bad_name
        assert set(rejected["evidence_files"]) == {"execution/quality-candidate/result.json"}


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_inspect_project_step_retained_evidence_rejects_symlinks_under_step_root(
    tmp_path: Path,
):
    definition = {"id": "quality-candidate", "phase": "quality", "side": "candidate"}
    settings = {"quality_key": "correct", "metric_key": "metric"}
    execution = {"status": "completed"}

    attempt = tmp_path / "attempt"
    step_dir = attempt / "execution" / "quality-candidate"
    nested_dir = step_dir / "nested"
    nested_dir.mkdir(parents=True)
    nested_file = nested_dir / "details.json"
    nested_file.write_text('{"score": 1}\n', encoding="utf-8")
    nested_digest = sha256(nested_file)

    symlink_root = tmp_path / "attempt-link"
    symlink_root.symlink_to(attempt, target_is_directory=True)
    result_path = step_dir / "result.json"

    result_path.write_text(
        json.dumps({"correct": True, "retained_evidence": {"nested/details.json": nested_digest}}),
        encoding="utf-8",
    )
    ok_under_symlink_parent = inspect_project_step(symlink_root, settings, definition, execution)
    assert ok_under_symlink_parent["status"] == "completed"
    assert (
        ok_under_symlink_parent["evidence_files"]["execution/quality-candidate/nested/details.json"]
        == nested_digest
    )

    result_path.write_text(
        json.dumps(
            {"correct": True, "retained_evidence": {str(nested_file.resolve()): nested_digest}}
        ),
        encoding="utf-8",
    )
    abs_symlink_parent = inspect_project_step(symlink_root, settings, definition, execution)
    assert abs_symlink_parent["status"] == "infrastructure_failure"
    assert abs_symlink_parent["reason"] == "retained_quality_evidence_changed"

    outside_file = tmp_path / "outside.json"
    outside_file.write_text('{"secret": true}\n', encoding="utf-8")
    outside_digest = sha256(outside_file)
    link_dir = step_dir / "linkdir"
    link_dir.symlink_to(nested_dir, target_is_directory=True)
    escape_link = step_dir / "escape-link"
    escape_link.symlink_to(tmp_path, target_is_directory=True)

    for bad_name, bad_digest in (
        ("linkdir/details.json", nested_digest),
        ("escape-link/outside.json", outside_digest),
    ):
        result_path.write_text(
            json.dumps({"correct": True, "retained_evidence": {bad_name: bad_digest}}),
            encoding="utf-8",
        )
        rejected = inspect_project_step(attempt, settings, definition, execution)
        assert rejected["status"] == "infrastructure_failure", bad_name
        assert rejected["reason"] == "retained_quality_evidence_changed", bad_name
        assert set(rejected["evidence_files"]) == {"execution/quality-candidate/result.json"}
