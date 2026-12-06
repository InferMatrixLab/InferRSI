"""CPU integration of one-shot sequential measurements and their retained evidence."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from inferrsi.harness import manager
from inferrsi.harness.evaluator.project import assess_project_sequential
from inferrsi.harness.executor import _ordinary
from inferrsi.harness.manager import _sequential_project as sequential
from inferrsi.knowledge.ranking_policy import managed_ranking_policy
from tests.fixtures.diagnosis import diagnosis_evidence, diagnosis_steps
from tests.fixtures.target_review import calibrated_request


@pytest.fixture
def one_shot(tmp_path):
    repo, protocol, root = (tmp_path / name for name in ("source", "protocol", "campaign"))
    repo.mkdir()
    protocol.mkdir()
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Synthetic CPU evaluation")
    guard_metric = tmp_path / "probe.json"
    guard_metric.write_text('{"status":"completed","metric":10,"unit":"ms"}')
    offset = tmp_path / "offset.txt"
    offset.write_text("0")
    quality_delay = tmp_path / "quality-delay.txt"
    quality_delay.write_text("0")
    timeline = tmp_path / "timeline.jsonl"
    (protocol / "evaluate.py").write_text(f"""
import json, sys, time
from pathlib import Path

mode, supplied_source, result = sys.argv[1:]
source = Path(supplied_source)
assert source == Path.cwd()
data = json.loads((source / 'engine.json').read_bytes())
with Path({str(timeline)!r}).open('a') as stream:
    stream.write(json.dumps([mode, data['name']]) + '\\n')
if mode == 'short':
    data = json.loads(Path({str(guard_metric)!r}).read_bytes())
elif mode == 'quality':
    time.sleep(float(Path({str(quality_delay)!r}).read_text()))
    data = {{'correct': data.get('correct', True), 'dataset': 'fixture'}}
elif 'metric' in data:
    data['metric'] += float(Path({str(offset)!r}).read_text())
Path(result).write_text(json.dumps(data))
""")
    evidence = tmp_path / "bottleneck.txt"
    evidence.write_text("Synthetic evidence measured one operation before selecting a change.")

    def source(name, metric, **fields):
        data = {"name": name, **fields}
        if metric is not None:
            data["metric"] = metric
        (repo / "engine.json").write_text(json.dumps(data))

    def run(request, **options):
        return manager.run_session(request(session=root, **options),
                                   ranking_policy_for=managed_ranking_policy, assess_packaged=None)

    def start(guard=None, **overrides):
        common = '"{python}" "{protocol}/evaluate.py"'
        options = dict(repo=repo, include=["engine.json"], protocol=protocol,
                       instructions=instructions, rounds=5, max_minutes=3,
                       evaluation_timeout_seconds=20, condition="synthetic-cpu",
                       measure_command=common + ' measure "{candidate}" "{result}"',
                       quality_command=common + ' quality "{candidate}" "{result}"',
                       metric_key="metric", metric_unit="items/second",
                       quality_benchmark="fixture", quality_key="correct", scope="cpu",
                       direction="maximize", min_improvement_pct=1, repetitions=1, warmups=0,
                       reference_guard=(guard if guard is not None else {"max_age_seconds": 120}))
        return run(calibrated_request, **{**options, **overrides})

    def diagnose():
        return run(manager.DiagnoseSession, bottleneck="Measured operation", evidence=evidence)

    def submit(name, metric, *, correct=True, **options):
        source(name, metric, correct=correct)
        return run(manager.EvaluateSessionRound, candidate=repo, hypothesis=name, **options)

    def events(mode=None):
        rows = [json.loads(line) for line in timeline.read_text().splitlines()]
        return rows if mode is None else [name for kind, name in rows if kind == mode]

    source("A", 10)
    return SimpleNamespace(root=root, start=start, run=run, diagnose=diagnose, submit=submit,
                           events=events, guard_metric=guard_metric, offset=offset,
                           quality_delay=quality_delay)


def _short_check():
    return {"command": ["{python}", "{protocol}/evaluate.py", "short", "{baseline}", "{result}"],
            "metric_key": "metric", "unit": "ms", "max_drift_pct": 5,
            "check_point": "before_comparison"}


@pytest.mark.parametrize("timeout", [False, True], ids=["complete", "timeout"])
def test_cpu_execution_receipt_binds_phases_and_cleanup(one_shot, timeout):
    c = one_shot
    c.start(warmups=1, evaluation_timeout_seconds=3)
    if timeout:
        c.quality_delay.write_text("30")

    attempt = c.run(manager.BaselineSession)["latest_observation"]
    directory = c.root / attempt["path"]
    execution = attempt["execution"]
    receipt = execution["execution_receipt"]
    phases = ["quality"] if timeout else ["quality", "warmup", "measurement"]
    assert receipt["schema_version"] == attempt["execution_receipt_version"] == 1
    assert receipt["attempt_id"] == attempt["attempt_id"]
    assert receipt["scope"]["device_scope"] == "synthetic CPU"
    assert receipt["scope"]["measurement_scope"] == "cpu"
    _, state, _ = manager.read_session_records(c.root)
    assert receipt["scope"]["plan_sha256"] == state["plan_digest"]
    assert [row["phase"] for row in receipt["steps"]] == phases
    assert [row["id"] for row in receipt["steps"]] == [step["id"] for step in execution["steps"]]
    assert execution["status"] == ("failed" if timeout else "completed")
    assert [step["status"] for step in execution["steps"]] == (
        ["timeout"] if timeout else ["completed"] * 3
    )
    assert c.events("measure") == ([] if timeout else ["A", "A"])

    for row, step in zip(receipt["steps"], execution["steps"]):
        assert row["cleanup_observation"] == "recorded_empty"
        assert row["process"]["pid"] == step["pid"]
        launch = directory / row["launch"]["path"]
        assert row["launch"]["sha256"] == hashlib.sha256(launch.read_bytes()).hexdigest()
        result = directory / row["result"]["path"]
        expected = None if timeout else hashlib.sha256(result.read_bytes()).hexdigest()
        assert row["result"]["sha256"] == expected


def _interrupt_after_execution(monkeypatch):
    execute = sequential.execute_project_single_side

    def interrupted(*args):
        execute(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(sequential, "execute_project_single_side", interrupted)


@pytest.mark.parametrize("state", ["file_absent", "too_large"])
def test_short_check_uses_bounded_result_evidence(one_shot, monkeypatch, state):
    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()})
    if state == "file_absent":
        c.guard_metric.unlink()
    else:
        c.guard_metric.write_text(json.dumps({
            "status": "completed", "metric": 10, "unit": "ms", "payload": "x" * (1024 * 1024),
        }), encoding="utf-8")

    sha256 = _ordinary.sha256

    def reject_full_probe_hash(path):
        assert path.parent.name != "short-check"
        return sha256(path)

    monkeypatch.setattr(_ordinary, "sha256", reject_full_probe_hash)
    view = c.run(manager.BaselineSession)
    if state == "file_absent":
        assert view["pending"] is None
        attempt = view["latest_observation"]
        assert attempt["assessment"]["reason"] == "reference_check_unavailable"
        execution = attempt["execution"]
    else:
        pending = view["pending"]
        assert view["cleanup_unconfirmed"]["stages"] == ["launch-short-check"]
        execution = json.loads((c.root / pending["path"] / "execution/execution.json").read_bytes())
        assert c.run(manager.RecoverSession)["pending"]["attempt_id"] == pending["attempt_id"]
        settled = c.run(manager.RecoverSession, confirm_domain_empty=True)
        assert settled["pending"] is None
        assert settled["latest_observation"]["assessment"]["status"] == "interrupted"
    assert execution["short_check"]["receipt_sha256"] is None
    row, = execution["execution_receipt"]["steps"]
    assert row["cleanup_observation"] == "recorded_empty"
    assert row["result"] == {"path": "execution/short-check/result.json",
                             "sha256": None, "state": state}
    assert c.events("short") == ["A"] and c.events("quality") == []


@pytest.mark.parametrize(("target", "damage", "blocked_stage"), [
    ("launch-quality-baseline.json", "delete", "launch-quality-baseline"),
    ("launch-quality-baseline.json", "append", "launch-quality-baseline"),
    ("quality-baseline/result.json", "append", "launch-quality-baseline"),
    ("quality-baseline/result.json", "delete", "launch-quality-baseline"),
    ("execution.json", "other_attempt", "execution-receipt"),
    ("execution.json", "remove_receipt", "execution-receipt"),
    ("launch-short-check.json", "delete", "launch-short-check"),
    ("short-check/result.json", "oversize", "launch-short-check"),
])
def test_recovery_requires_the_bound_evidence(one_shot, monkeypatch, target, damage, blocked_stage):
    c = one_shot
    short_only = blocked_stage == "launch-short-check"
    c.start({"max_age_seconds": 120, "short_check": _short_check()} if short_only else None)
    if short_only:
        c.guard_metric.write_text("{}")
    _interrupt_after_execution(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        c.run(manager.BaselineSession)

    pending = c.run(manager.SessionStatus)["pending"]
    output = c.root / pending["path"] / "execution"
    if short_only:
        execution = json.loads((output / "execution.json").read_bytes())
        assert execution["steps"] == [] and execution["status"] == "skipped"
        probe, = execution["execution_receipt"]["steps"]
        assert probe["id"] == probe["phase"] == "short-check"
        assert probe["cleanup_observation"] == "recorded_empty"
        assert probe["result"]["state"] == "present"
        assert probe["result"]["sha256"] == execution["short_check"]["receipt_sha256"]

    path = output / target
    original = path.read_bytes()
    if damage == "delete":
        path.unlink()
    elif damage == "append":
        path.write_bytes(original + b"\n")
    elif damage == "oversize":
        path.write_bytes(b"x" * (1024 * 1024 + 1))
    else:
        execution = json.loads(original)
        if damage == "other_attempt":
            execution["execution_receipt"]["attempt_id"] = "different-attempt"
        else:
            del execution["execution_receipt"]
        path.write_text(json.dumps(execution), encoding="utf-8")
    events = c.events()
    blocked = c.run(manager.RecoverSession)
    assert blocked["pending"]["attempt_id"] == pending["attempt_id"]
    assert blocked["cleanup_unconfirmed"]["stages"] == [blocked_stage]

    if damage == "other_attempt":
        recovered = c.run(manager.RecoverSession, confirm_domain_empty=True)
        assert recovered["latest_observation"]["execution"] is None
        assert recovered["latest_observation"]["assessment"]["status"] == "interrupted"
    else:
        path.write_bytes(original)
        recovered = c.run(manager.RecoverSession)
    assert recovered["pending"] is None
    assert recovered["latest_observation"]["attempt_id"] == pending["attempt_id"]
    assert c.run(manager.RecoverSession)["latest_observation"] == recovered["latest_observation"]
    assert c.events() == events


def test_recovery_reads_pre_receipt_execution(one_shot, monkeypatch):
    c = one_shot
    c.start()
    _interrupt_after_execution(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        c.run(manager.BaselineSession)

    pending = c.run(manager.SessionStatus)["pending"]
    path = c.root / pending["path"] / "execution/execution.json"
    legacy = json.loads(path.read_bytes())
    del legacy["execution_receipt"]
    path.write_text(json.dumps(legacy), encoding="utf-8")
    state_path = c.root / "state.json"
    state = json.loads(state_path.read_bytes())
    del state["pending"]["execution_receipt_version"]
    state_path.write_text(json.dumps(state), encoding="utf-8")

    observation = c.run(manager.RecoverSession)["latest_observation"]
    assert observation["attempt_id"] == pending["attempt_id"]
    assert observation["assessment"]["verdict"] == "PASS"
    assert observation["execution"] == legacy
    manager.read_session_records(c.root)


def test_failed_review_preserves_concurrent_output_and_original_error(one_shot, monkeypatch):
    from inferrsi.harness.evaluator import project_objectives

    root = one_shot.root

    def reject(*args, **kwargs):
        root.mkdir(exist_ok=True)
        (root / "other-output").write_text("keep")
        raise ValueError("calibration rejected during freeze")

    monkeypatch.setattr(project_objectives, "review_one_shot_targets", reject)
    with pytest.raises(ValueError, match="calibration rejected during freeze"):
        one_shot.start()
    assert (root / "other-output").read_text() == "keep"
    assert list(root.iterdir()) == [root / "other-output"]


def test_sequential_round_exports_its_diagnosis_trace(one_shot, tmp_path):
    c = one_shot
    c.start()
    c.run(manager.BaselineSession)
    steps = tmp_path / "steps.json"
    steps.write_text(json.dumps(diagnosis_steps()), encoding="utf-8")
    diagnosis = c.run(manager.DiagnoseSession, bottleneck="Host",
                      evidence=diagnosis_evidence(c.root), step_results=steps)["diagnosis"]
    c.submit("B", 12)
    trace, = json.loads((c.root / "diagnosis.trace.json").read_bytes())["traceEvents"]
    assert trace["round"] == 1 and trace["diagnoses"][0]["diagnosis_id"] == diagnosis["id"]


def test_python_entry_validates_policy_before_writes(one_shot):
    c = one_shot
    for options, reason in (
        ({"comparison": "abba", "evaluation_mode": "abba"}, "Cannot combine"),
        ({"reference_guard": None}, "reference_guard"),
        ({"decision": "paired"}, "apply to AB/BA"),
        ({"comparison": "abba"}, "--reference-guard"),
    ):
        with pytest.raises(ValueError, match=reason):
            c.start(**options)
        assert not c.root.exists()
    with pytest.warns(DeprecationWarning, match="--evaluation-mode abba"):
        started = c.start(evaluation_mode="abba", reference_guard=None)
    assert started["comparison"]["protocol"] == "abba" and started["state"] == "active"


@pytest.mark.parametrize(("level", "scanner"), [("l0", "scan"), ("l1", "scan_handoff")])
def test_frozen_protocol_drift_after_precheck_preserves_round_history(
    one_shot, tmp_path, monkeypatch, level, scanner,
):
    from inferrsi.harness.manager import _static_round

    repo = tmp_path / "source"
    scheduler = repo / "scheduler/schedule.py"
    scheduler.parent.mkdir()
    scheduler.write_text("SLOTS = 1\n")
    c = one_shot
    c.start(candidate_pre_check=level, include=["engine.json", "scheduler"])
    c.run(manager.BaselineSession)
    c.diagnose()
    scheduler.write_text("SLOTS = 2\n")
    scan = getattr(_static_round, scanner)

    def scan_then_change_protocol(*args, **kwargs):
        report = scan(*args, **kwargs)
        (c.root / "frozen/protocol/evaluate.py").write_text("raise RuntimeError()\n")
        return report

    monkeypatch.setattr(_static_round, scanner, scan_then_change_protocol)
    view = c.run(manager.EvaluateSessionRound, candidate=repo, hypothesis="Change scheduler")
    assert view["state"] == "blocked" and view["integrity_error"]
    assert view["pending"] is None and c.events("measure") == ["A"]
    state = json.loads((c.root / "state.json").read_bytes())
    attempt = state["attempts"][-1]
    assert attempt["assessment"]["reason"] == "frozen_evidence_changed"
    assert state["rounds"] == [{
        "number": 1, "round_number": 1, "attempt_ids": [attempt["attempt_id"]], "terminal": False,
    }]
    assert c.run(manager.RecoverSession)["integrity_error"] == view["integrity_error"]


@pytest.mark.parametrize("marker", ["input_changed", "version_changed"])
def test_l1_integrity_refusal_blocks_sequential_recovery(one_shot, monkeypatch, marker):
    from inferrsi.harness.manager import _static_round

    c = one_shot
    c.start(candidate_pre_check="l1")
    c.run(manager.BaselineSession)
    c.diagnose()
    monkeypatch.setattr(_static_round, "scan_handoff", lambda *a, **kw: {"status": marker})
    view = c.submit("B", 12)
    assert view["state"] == "blocked" and view["integrity_error"] and view["pending"] is None
    assert c.run(manager.RecoverSession)["integrity_error"] == view["integrity_error"]
    state = json.loads((c.root / "state.json").read_bytes())
    attempt, = state["unrun_attempts"]
    assert attempt["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert not state["rounds"] and c.events("measure") == ["A"]


@pytest.mark.parametrize("record_shape", [
    "valid", "missing", "wrong_attempt", "wrong_plan",
    "missing_classification", "invalid_cache_mode", "invalid_cache_assets", "lost_at_launch",
])
def test_l1_recovery_replays_only_the_committed_probe_plan(
    one_shot, tmp_path, monkeypatch, record_shape,
):
    from inferrsi.harness.manager import _l1_worker, _static_round
    from inferrsi.harness.records.atomic_json import durable_write_json

    c = one_shot
    repo = tmp_path / "source"
    kernel = repo / "kernels" / "digest.py"
    kernel.parent.mkdir()
    kernel.write_text("def kernel(x):\n    return x\n")
    c.start(candidate_pre_check="l1", include=["engine.json", "kernels"])
    c.run(manager.BaselineSession)
    c.diagnose()
    kernel.write_text("def kernel(x):\n    return x + 1\n")

    def interrupted(*args):
        raise OSError("interrupted before L1 launch")

    with monkeypatch.context() as hooks:
        hooks.setattr(_l1_worker, "dispatch", interrupted)
        with pytest.raises(OSError, match="interrupted before L1 launch"):
            c.run(manager.EvaluateSessionRound, candidate=repo, hypothesis="Change kernel")

    state = json.loads((c.root / "state.json").read_bytes())
    pending = state["pending"]
    directory = c.root / pending["path"]
    audit_path = _static_round.private_audit_path(c.root, pending["attempt_id"])
    audit = json.loads(audit_path.read_bytes())
    assert audit["l1_plan"]["required_probes"] == ["L1_A"]
    if record_shape == "missing":
        audit_path.unlink()
    elif record_shape == "wrong_attempt":
        audit["handoff"]["attempt_id"] = "unrelated"
        durable_write_json(audit_path, audit)
    elif record_shape == "wrong_plan":
        audit["l1_plan"]["required_probes"] = []
        durable_write_json(audit_path, audit)
    elif record_shape == "missing_classification":
        del audit["handoff"]["route"]["unclassified_files"]
        durable_write_json(audit_path, audit)
    elif record_shape in ("invalid_cache_mode", "invalid_cache_assets"):
        route = audit["handoff"]["route"]
        if record_shape == "invalid_cache_mode":
            route["suggested_cache_mode"] = []
        else:
            route["suggested_invalidate_artifacts"] = [{}]
        durable_write_json(audit_path, audit)

    if record_shape == "lost_at_launch":
        dispatch = _l1_worker.dispatch

        def lose_handoff_before_launch(*args):
            audit_path.unlink()
            return dispatch(*args)

        monkeypatch.setattr(_l1_worker, "dispatch", lose_handoff_before_launch)
    elif record_shape != "valid":
        _l1_worker.accept(c.root, directory, pending["path"])
        assert not (directory / _l1_worker.ACCEPTED).exists()
        monkeypatch.setattr(_l1_worker, "dispatch", lambda *args: pytest.fail("L1 launched"))
    result = c.run(manager.RecoverSession)
    observation = result["latest_observation"]
    assert result["pending"] is None and observation["attempt_id"] == pending["attempt_id"]
    assert observation["pre_check"]["verdict"] == "INCONCLUSIVE"
    if record_shape == "valid":
        receipt = json.loads((directory / _l1_worker.FINISHED).read_bytes())
        assert receipt["evidence"]["missing_assets"] == ["op_shape_corpus.json"]
        assert c.events("measure") == ["A", "A"]
    else:
        assert not (directory / _l1_worker.ACCEPTED).exists()
        assert observation["pre_check"]["downstream_status"] == "未执行"
        assert c.events("measure") == ["A"]
    assert c.run(manager.RecoverSession)["latest_observation"] == observation


@pytest.mark.parametrize(
    ("c_metric", "c_verdict"), [(11, "FAIL"), (12, "FAIL"), (None, "INCONCLUSIVE")],
)
def test_measures_once_then_uses_retained_parent(one_shot, c_metric, c_verdict):
    c = one_shot
    started = c.start()
    assert started["next_action"] == "campaign_baseline"
    baseline = c.run(manager.BaselineSession)
    assert baseline["initial_reference"] == baseline["best"] == baseline["comparison_parent"]
    c.diagnose()
    b = c.submit("B", 12)
    assert b["best"]["score"] == 12
    after_c = c.submit("C", c_metric)
    assert after_c["latest_observation"]["assessment"]["verdict"] == c_verdict
    assert after_c["best"] == b["best"] and not after_c["latest_observation"]["selected"]
    if c_verdict == "INCONCLUSIVE":
        c.run(manager.ResumeSession, reason="Missing metric was investigated")
    after_d = c.submit("D", 15)
    d = after_d["latest_observation"]
    assert d["round_number"] == 3 and d["candidate_id"] == "candidate-003"
    assert after_d["allocated_rounds"] == 3
    assert d["parent"]["score"] == 12 and d["initial"]["score"] == 10
    assert d["assessment"]["performance"]["parent_change"] == pytest.approx(25)
    assert d["assessment"]["performance"]["initial_change"] == pytest.approx(50)
    assert c.events("measure") == ["A", "B", "C", "D"]
    final = c.run(manager.FinalizeSession, reason="Independent confirmation")["final"]
    assert final["path"] != d["path"] and final["candidate_sha256"] == d["candidate_sha256"]
    assert final["parent"] == d["parent"] and final["initial"] == d["initial"]
    assert final["assessment"]["verdict"] == "PASS"
    assert c.events("measure") == ["A", "B", "C", "D", "D"]
    plan, state, summary = manager.read_session_records(c.root)
    assert (plan["schema_version"], state["schema_version"], summary["schema_version"]) == (4, 3, 3)
    assert summary["completed_rounds"] == (3 if c_verdict == "FAIL" else 2)
    assert summary["current_final_attempt_id"] == final["attempt_id"]
    assert not summary["final_block_reason"]


def test_retained_baseline_speedup_excludes_remeasurement_noise(one_shot):
    c = one_shot
    c.start()
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 9)
    c.offset.write_text("2")
    result = c.run(manager.FinalizeSession, reason="Retest the retained baseline")
    assert not result["can_finalize"] and result["final_block_reason"] is None
    _, _, summary = manager.read_session_records(c.root)
    assert summary["final_assessment"]["speedup"] == pytest.approx(1.2)
    assert summary["optimization_speedup"] == 1.0


def test_cumulative_usage_preserves_missing_fields(one_shot, tmp_path):
    c = one_shot
    c.start()
    c.run(manager.BaselineSession)
    c.diagnose()
    exported = tmp_path / "round-usage.json"
    exported.write_text('{"input_tokens":3,"output_tokens":2,"cached_input_tokens":1}')
    c.submit("B", 12, usage_export=exported)
    exported.write_text('{"input_tokens":4,"output_tokens":5}')
    c.submit("C", 13, usage_export=exported)
    c.submit("D", 14)
    _, _, summary = manager.read_session_records(c.root)
    first, second, third = (row["cumulative_usage"] for row in summary["curve"])
    assert first["total_tokens"] == 5 and first["cached_input_tokens"] == 1
    assert second["total_tokens"] == 14 and second["cached_input_tokens"] is None
    assert all(value is None for value in third.values())
    assert summary["usage"] == third


@pytest.mark.parametrize(("limit", "verdict"), [(0, "FAIL"), (6, "PASS")])
def test_final_retests_baseline_and_applies_cumulative_limit(one_shot, limit, verdict):
    c = one_shot
    c.start(cumulative_regression_limit=limit)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 9)
    c.offset.write_text("-0.5")
    final = c.run(manager.FinalizeSession, reason="No candidate selected")["final"]
    assert final["parent"] is None and final["assessment"]["verdict"] == verdict
    assert final["assessment"]["performance"]["initial_change"] == pytest.approx(-5)
    plan, _, _ = manager.read_session_records(c.root)
    assessed = assess_project_sequential(
        c.root / final["path"], plan["evaluation_settings"], final["execution"],
        parent_value=None, initial_value=10, cumulative_regression_limit=6,
        final_target={"target_kind": "absolute", "target_value": 10},
    )
    assert assessed["reason"] == "final_performance_target_not_met"


@pytest.mark.parametrize("cause", ["age", "rounds", "drift", "missing"])
def test_guard_blocks_before_candidate(one_shot, cause, monkeypatch):
    c = one_shot
    guard = {"max_age_seconds": 15, "max_rounds_without_refresh": 1 if cause == "rounds" else 5,
             "short_check": _short_check()}
    c.start(guard)
    baseline = c.run(manager.BaselineSession)
    c.diagnose()
    b = c.submit("B", 12)
    assert b["latest_observation"]["execution"]["short_check"]["current"] == 10
    assert b["reference_guard_state"]["settled_rounds_in_epoch"] == 1
    if cause == "age":
        at = baseline["reference_guard_state"]["established_at"]
        monkeypatch.setattr(sequential, "time", SimpleNamespace(time=lambda: at + 16))
    if cause in ("drift", "missing"):
        c.guard_metric.write_text(json.dumps({"status": "completed", "metric": 11,
                                              "unit": "ms" if cause == "drift" else "other"}))
    blocked = c.submit("C", 15)
    reason = ("reference_check_unavailable" if cause == "missing"
              else f"reference_{cause}_exceeded")
    attempt = blocked["latest_observation"]
    assert blocked["state"] == "blocked" and blocked["reference_block_reason"] == reason
    assert attempt["assessment"]["reason"] == reason and not attempt["execution"]["steps"]
    assert blocked["best"] == b["best"] and blocked["completed_rounds"] == 1
    assert c.events("quality") == ["A", "B"] and c.events("measure") == ["A", "B"]
    assert c.events("short") == ["A"] * (3 if cause in ("drift", "missing") else 2)
    with pytest.raises(ValueError, match="retry|refresh"):
        c.run(manager.ResumeSession, reason="Cannot bypass a guard")
    if cause == "missing":
        c.guard_metric.write_text('{"status":"completed","metric":10,"unit":"ms"}')
        retried = c.submit("C", 15, retry_of=attempt["attempt_id"])
        assert retried["best"]["score"] == 15 and retried["completed_rounds"] == 2
        assert retried["reference_guard_state"]["settled_rounds_in_epoch"] == 2
    else:
        with pytest.raises(ValueError, match="refreshed"):
            c.submit("C", 15, retry_of=attempt["attempt_id"])
        closed = c.run(manager.FinalizeSession, end_search=True, reason="Stopped after drift")
        assert closed["state"] == "completed" and closed["terminal_inconclusive"] == reason
        assert closed["stop_reason"] == "Stopped after drift"
        assert not closed["final_attempts"]
        assert c.events("measure") == ["A", "B"]


@pytest.mark.parametrize("distinct", [False, True])
def test_drift_refresh_remeasures_references_and_requires_new_acceptance(one_shot, distinct):
    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()})
    c.run(manager.BaselineSession)
    c.diagnose()
    metric = 12 if distinct else 9
    c.submit("B", metric)
    c.guard_metric.write_text('{"status":"completed","metric":20,"unit":"ms"}')
    blocked = c.submit("C", 15)
    refreshed = c.run(manager.RefreshSessionReferences, drift=True, reason="New environment")
    assert refreshed["state"] == "active" and refreshed["reference_epoch"] == 1
    assert refreshed["requires_current_conditions_acceptance"] and refreshed["best"]
    assert refreshed["reference_guard_state"]["short_check_anchor"]["value"] == 20
    assert not refreshed["reference_block_reason"] and refreshed["best"] == (
        refreshed["comparison_parent"]
    )
    assert c.events("measure") == ["A", "B", "A"] + (["B"] if distinct else [])
    with pytest.raises(ValueError, match="missing_current_conditions_acceptance"):
        c.run(manager.FinalizeSession, reason="Cannot use earlier acceptance")
    c.diagnose()
    tied = c.submit("T", refreshed["best"]["score"])
    assert tied["best"] == refreshed["best"] and not tied["latest_observation"]["selected"]
    assert tied["latest_observation"]["round_number"] == (
        blocked["latest_observation"]["round_number"]
    )
    after_d = c.submit("D", 15)
    assert not after_d["requires_current_conditions_acceptance"]
    assert after_d["best"]["score"] == 15 and after_d["can_finalize"]


def test_failed_drift_refresh_requires_a_linked_retry(one_shot):
    c = one_shot
    c.start({"max_rounds_without_refresh": 1, "short_check": _short_check()}, rounds=2)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    blocked = c.submit("C", 13)
    assert blocked["reference_block_reason"] == "reference_rounds_exceeded"

    c.offset.write_text("invalid")
    refresh = {"drift": True, "reason": "Recheck the frozen reference"}
    failed = c.run(manager.RefreshSessionReferences, **refresh)
    attempt = failed["latest_observation"]
    assert failed["reference_epoch"] == 0 and failed["best"] == blocked["best"]
    assert attempt["assessment"]["verdict"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="--retry-of"):
        c.run(manager.RefreshSessionReferences, **refresh)
    assert c.run(manager.SessionStatus)["latest_observation"] == attempt

    c.offset.write_text("0")
    retried = c.run(manager.RefreshSessionReferences, retry_of=attempt["attempt_id"], **refresh)
    assert retried["reference_epoch"] == 1 and retried["state"] == "active"
    assert retried["latest_observation"]["retry_of"] == attempt["attempt_id"]
    assert retried["latest_observation"]["reference_epoch"] == attempt["reference_epoch"]
    c.diagnose()
    assert c.submit("D", 15)["latest_observation"]["round_number"] == 2


@pytest.mark.parametrize("steps", [None, [{}], "missing"])
def test_recover_is_read_only_until_cleanup_and_settles_once(one_shot, monkeypatch, steps):
    c = one_shot
    c.start()
    c.run(manager.BaselineSession)
    c.diagnose()
    calls = []

    def interrupted(root, directory, plan, deadline, pending):
        calls.append(pending["attempt_id"])
        (directory / "execution").mkdir()
        (directory / "execution/launch-quality-candidate.json").write_text("incomplete launch")
        if steps != "missing":
            (directory / "execution/execution.json").write_text(json.dumps({
                "status": "completed", "steps": steps, "source_checks": [{}],
            }))
        raise KeyboardInterrupt

    monkeypatch.setattr(sequential, "execute_project_single_side", interrupted)
    with pytest.raises(KeyboardInterrupt):
        c.submit("B", 12)

    def files():
        return {path.relative_to(c.root): path.read_bytes()
                for path in c.root.rglob("*") if path.is_file()}

    before = files()
    assert c.run(manager.SessionStatus)["pending"] and files() == before
    blocked = c.run(manager.RecoverSession)
    assert blocked["cleanup_unconfirmed"]["stages"] == ["launch-quality-candidate"]
    before = files()
    assert c.run(manager.RecoverSession)["pending"] and files() == before
    recovered = c.run(manager.RecoverSession, confirm_domain_empty=True)
    assert not recovered["pending"] and recovered["completed_rounds"] == 0
    assert recovered["latest_observation"]["attempt_id"] == calls[0]
    assert recovered["latest_observation"]["assessment"]["status"] == "interrupted"
    assert c.run(manager.RecoverSession)["latest_observation"] == recovered["latest_observation"]
    _, state, _ = manager.read_session_records(c.root)
    assert len(state["attempts"]) == 2 and len(calls) == 1 and c.events("measure") == ["A"]


def test_missing_baseline_anchor_prevents_activation(one_shot):
    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()})
    c.guard_metric.write_text("{}")
    baseline = c.run(manager.BaselineSession)
    unavailable = baseline["latest_observation"]
    assert baseline["state"] == "blocked" and baseline["initial_reference"] is None
    assert unavailable["assessment"]["reason"] == "reference_check_unavailable"
    assert not c.events("measure")
    c.guard_metric.write_text('{"status":"completed","metric":10,"unit":"ms"}')
    retried = c.run(manager.BaselineSession, retry_of=unavailable["attempt_id"])
    assert retried["state"] == "active" and c.events("measure") == ["A"]


def test_end_search_leaves_retained_final_evidence(one_shot):
    c = one_shot
    c.start()
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    c.offset.write_text("-12")
    failed = c.run(manager.FinalizeSession, reason="Try independent final")
    final = failed["final"]
    assert final["assessment"]["verdict"] == "INCONCLUSIVE"
    observation = c.root / final["path"] / "observation.json"
    earlier = observation.read_bytes()
    closed = c.run(manager.FinalizeSession, end_search=True, reason="No usable confirmation")
    assert closed["final"] == final and observation.read_bytes() == earlier
    assert closed["terminal_inconclusive"] == "unresolved_attempt_or_pause"
    terminal = (c.root / "state.json").read_bytes()
    c.run(manager.FinalizeSession, end_search=True, reason="Ignored after close")
    assert (c.root / "state.json").read_bytes() == terminal
    _, state, summary = manager.read_session_records(c.root)
    event, = state["recovery_events"]
    assert event["kind"] == "end_search" and event["recorded_at"] <= state["settled_at"]
    assert event["final_block_reason"] == "unresolved_attempt_or_pause"
    assert event["reason"] == summary["stop_reason"] == "No usable confirmation"
    assert summary["current_final_attempt_id"] is None and summary["final_assessment"] is None
    assert summary["retained_final_attempt_id"] == final["attempt_id"]
    assert c.events("measure") == ["A", "B", "B"]
