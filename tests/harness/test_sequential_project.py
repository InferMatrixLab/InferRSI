"""CPU integration of one-shot sequential measurements and their retained evidence."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from inferrsi.harness import manager
from inferrsi.harness.evaluator.project import assess_project_sequential
from inferrsi.harness.executor import _ordinary
from inferrsi.harness.manager import _sequential_project as sequential
from inferrsi.harness.profiler import search
from inferrsi.knowledge.ranking_policy import managed_ranking_policy
from tests.fixtures.diagnosis import diagnosis_evidence, diagnosis_steps
from tests.fixtures.search_profiler import fake_msprof as fake_msprof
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
@pytest.mark.parametrize("legacy", [False, True])
def test_l1_recovery_replays_only_the_committed_probe_plan(
    one_shot, tmp_path, monkeypatch, record_shape, legacy,
):
    from inferrsi.harness.evaluator import _l1_timing
    from inferrsi.harness.manager import _l1_worker, _session, _static_round
    from inferrsi.harness.records.atomic_json import durable_write_json

    if legacy:
        def old_configuration(*args, **kwargs):
            result = _static_round.configuration(*args, **kwargs)
            result.pop("timing_version")
            return result

        monkeypatch.setattr(_session, "configuration", old_configuration)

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
        if legacy:
            _l1_worker.accept(c.root, directory, pending["path"])
        else:
            with pytest.raises(_l1_timing.Refusal):
                _l1_worker.accept(c.root, directory, pending["path"])
        assert not (directory / _l1_worker.ACCEPTED).exists()
        monkeypatch.setattr(_l1_worker, "dispatch", lambda *args: pytest.fail("L1 launched"))
    result = c.run(manager.RecoverSession)
    if not legacy and record_shape != "valid":
        state = json.loads((c.root / "state.json").read_bytes())
        check = state["pending"]["pre_check"]
        assert state["state"] == "blocked" and check["timing_refusal"]
        assert check["verdict"] is None and not check["allow_downstream"]
        assert not (directory / _l1_worker.ACCEPTED).exists()
        assert c.events("measure") == ["A"]
        return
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


def test_sequential_quality_after_measurement_rejects_faster_bad_candidate(one_shot):
    c = one_shot
    c.start(quality_order="after_performance", repetitions=2)
    c.run(manager.BaselineSession)
    c.diagnose()
    rejected = c.submit("broken", 20, correct=False)
    assessment = rejected["latest_observation"]["assessment"]
    assert assessment["verdict"] == "FAIL" and assessment["quality_passed"] is False
    assert rejected["best"]["kind"] == "baseline"
    c.submit("good", 12)
    final = c.run(manager.FinalizeSession, reason="Retest selected source")["final"]
    assert final["assessment"]["verdict"] == "PASS"
    assert c.events() == [[phase, name] for name in ("A", "broken", "good", "good")
                          for phase in ("measure", "measure", "quality")]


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


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("limit", [2, 3])
def test_profile_after_unavailable_short_check(one_shot, fake_msprof, monkeypatch, refresh, limit):
    from inferrsi.harness.records.artifact_primitives import digest

    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()}, rounds=limit, profiling="each")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    probe = c.guard_metric.read_bytes()
    c.guard_metric.write_text("{}")
    blocked = c.submit("C", 14)
    assert blocked["reference_block_reason"] == "reference_check_unavailable"
    retry = {"retry_of": blocked["latest_observation"]["attempt_id"]}
    with pytest.raises(ValueError, match="eligible"):
        c.run(manager.ProfileSession, round=1)
    c.guard_metric.write_bytes(probe)
    expected = [(0, 1), (0, 2)]
    if refresh:
        c.run(manager.RefreshSessionReferences, drift=True, reason="Replace the reference")
        c.diagnose()
        with pytest.raises(ValueError, match="latest inconclusive"):
            c.submit("C", 14, **retry)
        expected.append((1, 2))
        retry = {}
    # A same-epoch retry and a refreshed resubmission both execute slot 2.
    pending = []
    execute = sequential.execute_project_single_side

    def observe(*args):
        pending.append(manager.read_session_records(c.root)[1])
        return execute(*args)

    monkeypatch.setattr(sequential, "execute_project_single_side", observe)
    view = c.submit("C", 14, **retry)
    assert view["completed_rounds"] == 2 and view["can_finalize"]
    assert view["latest_observation"].get("retry_of") == retry.get("retry_of")
    if limit == 3:
        expected.append((int(refresh), 3))
    plan, state, _ = manager.read_session_records(c.root)
    assert [a["round_number"] for a in state["attempts"] if a["kind"] == "round"] == [1, 2, 2]
    receipts = state["search_profiles"]
    assert [(p["binding"]["reference_epoch"], p["binding"]["before_round"])
            for p in receipts] == expected
    assert fake_msprof.with_suffix(".log").read_text().splitlines() == [
        p["capture_id"] for p in receipts
    ]
    (in_flight,) = pending
    assert in_flight["pending"]["round_number"] == 2
    assert in_flight["search_profiles"] == (receipts[:-1] if limit == 3 else receipts)
    assert search.verified_schedule(plan, in_flight)
    assert search.verified_schedule(plan, state)
    for update in ({"parent": {"sha256": "0" * 64}}, {"round_number": 7}):
        changed = {**in_flight["pending"], **update}
        assert not search.verified_schedule(plan, {**in_flight, "pending": changed})
    wrong = {**state["attempts"][-1], "parent": {"sha256": "0" * 64}}
    changed = {**state, "attempts": [*state["attempts"][:-1], wrong]}
    assert not search.verified_schedule(plan, changed)
    if limit == 2:
        # Neither a refresh nor an earlier-slot retry can authorize a third proposal.
        key = {**receipts[1]["binding"], "before_round": 3}
        extra = {**receipts[1], "binding": key, "capture_id": digest(key)}
        changed = {**state, "search_profiles": [*receipts[:2], extra, *receipts[2:]]}
        assert not search.verified_schedule(plan, changed)
    if refresh:
        assert receipts[1]["binding"]["source_sha256"] == receipts[2]["binding"]["source_sha256"]
        # The current epoch's baseline cannot stand in for the old epoch's each.
        missing = {**state, "search_profiles": [receipts[0], *receipts[2:]]}
        assert not search.verified_schedule(plan, missing)


@pytest.mark.parametrize(("first", "second", "available", "due"), [
    (16, 18, True, False),  # First adoption is due even below 17.
    (17, 19, True, False),
    (17, 21, True, True),
    (17, 19, False, True),  # An unavailable receipt leaves the anchor at 15.
])
def test_profile_gain_after_refresh(
    one_shot, fake_msprof, monkeypatch, first, second, available, due,
):
    c = one_shot
    c.start(rounds=4, profiling="auto")
    c.run(manager.BaselineSession)
    c.diagnose()
    assert c.submit("B", 12)["profiling"]["trigger"] == "advance"
    c.offset.write_text("3")
    fresh = c.run(manager.RefreshSessionReferences, drift=True, reason="New conditions")
    assert fresh["initial_reference"]["score"] == 13
    assert fresh["best"]["score"] == 15
    assert fresh["profiling"]["trigger"] == "baseline"
    assert fresh["profiling"]["binding"]["source_sha256"] == fresh["best"]["sha256"]
    c.diagnose()
    with monkeypatch.context() as patch:
        if not available:
            patch.setenv("PATH", str(c.root.parent / "no-collector"))
        adopted = c.submit("C", first - 3)
    assert adopted["best"]["score"] == first
    item = adopted["profiling"]
    assert item["trigger"] == "advance" and item["available"] is available
    assert bool(item.get("operators")) is available
    assert c.run(manager.ProfileSession, round=2)["profiling"] == item
    # The doubling threshold after a successful capture at 17 is 13 + 2 * (17 - 13).
    later = c.submit("D", second - 3)
    assert later["best"]["score"] == second
    assert ("profiling" in later) is due
    if due:
        assert later["profiling"]["trigger"] == "advance"
    plan, state, _ = manager.read_session_records(c.root)
    assert fake_msprof.with_suffix(".log").read_text().splitlines() == [
        p["capture_id"] for p in state["search_profiles"] if p["available"]
    ]
    assert search.verified_schedule(plan, state)


@pytest.mark.parametrize("score", [13, 14])
def test_retry_cannot_transfer_a_requested_capture_to_a_new_parent(one_shot, fake_msprof, score):
    c = one_shot
    c.start(rounds=4, profiling="auto")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    c.offset.write_text("invalid")  # Repair the measurement without changing C's source.
    failed = c.submit("C", score)["latest_observation"]
    assert failed["assessment"]["verdict"] == "INCONCLUSIVE"
    c.offset.write_text("0")
    c.run(manager.ResumeSession, reason="Repaired measurement input")
    issued = c.run(manager.ProfileSession, round=1)["profiling"]
    assert issued["trigger"] == "requested" and issued["binding"]["before_round"] == 3

    if score == 14:
        # The adopted retry is committed, but its automatic advance collides with B's receipt.
        with pytest.raises(ValueError, match="Diagnostic receipt changed"):
            c.submit("C", score, retry_of=failed["attempt_id"])
    else:
        c.submit("C", score, retry_of=failed["attempt_id"])
    status = c.run(manager.SessionStatus)
    assert status["best"]["score"] == score and "profiling" not in status
    assert status["best"]["sha256"] != issued["binding"]["source_sha256"]

    # B's score 12 remains the anchor. Treating C as captured would suppress this advance.
    next_profile = c.submit("D", score + 1)["profiling"]
    assert next_profile["trigger"] == "advance" and next_profile["binding"]["before_round"] == 4
    plan, state, _ = manager.read_session_records(c.root)
    assert state["search_profiles"][2] == issued
    # Only the 14-point retry required a fresh slot 3 capture on C.
    assert search.verified_schedule(plan, state) is (score == 13)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("refresh", ["proactive", "guarded", "interrupted"])
def test_profile_after_inconclusive_resubmission(
    one_shot, fake_msprof, monkeypatch, capsys, refresh, version,
):
    from inferrsi.apps.cli import main

    c = one_shot
    with monkeypatch.context() as patch:
        if version == 1:
            # Only the legacy writer could label a post-resubmission request as baseline.
            patch.setattr(search, "freeze", lambda mode: {
                "search_profiling": {"version": 1, "mode": mode, "stall_rounds": 3},
            })
        c.start({"max_rounds_without_refresh": 1}, rounds=3, profiling="auto")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    if refresh != "proactive":
        assert c.submit("C", 14)["reference_block_reason"] == "reference_rounds_exceeded"
    if refresh == "interrupted":
        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(sequential._search_profile, "capture", interrupt)
            with pytest.raises(KeyboardInterrupt):
                c.run(manager.RefreshSessionReferences, drift=True, reason="Replace the reference")
        fresh = c.run(manager.RecoverSession)
        assert fresh["reference_epoch"] == 1 and "profiling" not in fresh
    else:
        fresh = c.run(manager.RefreshSessionReferences, drift=True, reason="Replace the reference")
        assert fresh["profiling"]["binding"]["before_round"] == 2
    c.diagnose()
    failed = c.submit("C", None)
    assert failed["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"
    resumed = c.run(manager.ResumeSession, reason="Missing metric was investigated")
    assert resumed["completed_rounds"] == 1 and resumed["allocated_rounds"] == 2

    before_request = (c.root / "state.json").read_bytes()
    assert main(["session", "profile", "--session", str(c.root), "--round", "1"]) == 0
    first = json.loads(capsys.readouterr().out)
    repeat = c.run(manager.ProfileSession, round=1)
    status = c.run(manager.SessionStatus)
    recovered = c.run(manager.RecoverSession)
    plan, state, _ = manager.read_session_records(c.root)
    profiles = state["search_profiles"]
    expected = [(0, 1), (0, 2)]
    if refresh != "interrupted":
        expected.append((1, 2))
    assert [(p["binding"]["reference_epoch"], p["binding"]["before_round"])
            for p in profiles] == [*expected, (1, 3)]
    assert profiles[-1]["trigger"] == ("baseline" if version == 1 else "requested")
    assert plan["search_profiling"]["version"] == version
    assert fake_msprof.with_suffix(".log").read_text().splitlines() == [
        p["capture_id"] for p in profiles
    ]
    for view in first, repeat, status, recovered:
        assert view["profiling"] == profiles[-1]

    if version == 2:
        # A slot 3 request cannot repair a missing slot 2 baseline.
        assert search.verified_schedule(plan, state) is (refresh != "interrupted")
    elif refresh == "interrupted":
        _check_unpublished_receipt(c, profiles[-1], before_request, fake_msprof)
        proof = "after_observation_sha256"
        assert profiles[-1][proof] == state["attempts"][-1]["observation_sha256"]
        for invalid in (None, state["attempts"][-2]["observation_sha256"], "0" * 64):
            profiles[-1][proof] = invalid
            _write_profile(c.root, profiles[-1])
            (c.root / "state.json").write_text(json.dumps(state))
            with pytest.raises(ValueError, match="Diagnostic receipt changed"):
                c.run(manager.SessionStatus)
        # Without a witness, an old R2 diagnostic mislabelled R3 is indistinguishable.
        del profiles[-1][proof]
        _write_profile(c.root, profiles[-1])
        (c.root / "state.json").write_text(json.dumps(state))
        assert "profiling" not in c.run(manager.SessionStatus)


def _check_unpublished_receipt(c, item, before_request, fake_msprof):
    # Simulate interruption after receipt commit but before state publication.
    state_file = c.root / "state.json"
    receipt = c.root / "search-profiles" / item["capture_id"] / "receipt.json"
    original = receipt.read_bytes()
    state_file.write_bytes(before_request)
    launches = fake_msprof.with_suffix(".log")
    before_recovery = launches.read_bytes()
    missing = dict(item)
    del missing["after_observation_sha256"]
    for invalid in (missing, {**item, "capture_id": "0" * 64},
                    {**item, "formal_evidence": True},
                    {**item, "after_observation_sha256": "0" * 64}):
        changed = json.dumps(invalid).encode()
        receipt.write_bytes(changed)
        with pytest.raises(ValueError, match="Diagnostic receipt changed"):
            c.run(manager.ProfileSession, round=1)
        assert state_file.read_bytes() == before_request
        assert receipt.read_bytes() == changed
        assert launches.read_bytes() == before_recovery
    receipt.write_bytes(original)
    assert c.run(manager.ProfileSession, round=1)["profiling"] == item
    assert launches.read_bytes() == before_recovery


def _write_profile(root, item):
    from inferrsi.harness.records.artifact_primitives import digest

    item["capture_id"] = digest(item["binding"])
    path = root / "search-profiles" / item["capture_id"] / "receipt.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(item))
    return path


def test_mislabelled_baseline_does_not_become_current_feedback(one_shot, monkeypatch):
    c = one_shot
    monkeypatch.setenv("PATH", str(c.root.parent))
    c.start({"max_rounds_without_refresh": 1}, rounds=3, profiling="auto")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    assert c.submit("C", 11)["state"] == "blocked"
    c.run(manager.RefreshSessionReferences, drift=True, reason="Exhausted reference")
    c.diagnose()
    c.submit("C", 11)
    _, state, _ = manager.read_session_records(c.root)
    baseline = state["search_profiles"][-1]
    assert baseline["trigger"] == "baseline" and baseline["binding"]["before_round"] == 2
    baseline["binding"]["before_round"] = 3
    receipt = _write_profile(c.root, baseline)
    path = c.root / "state.json"
    path.write_text(json.dumps(state))
    original = path.read_bytes(), receipt.read_bytes()
    status = c.run(manager.SessionStatus)
    assert status["completed_rounds"] == 2 and "profiling" not in status
    assert (path.read_bytes(), receipt.read_bytes()) == original
    for epoch in (True, -1, 2, None):
        baseline["binding"]["reference_epoch"] = epoch
        _write_profile(c.root, baseline)
        path.write_text(json.dumps(state))
        with pytest.raises(ValueError, match="Diagnostic receipt changed"):
            c.run(manager.SessionStatus)


def test_duplicate_diagnostic_after_refresh_preserves_original_evidence(one_shot, monkeypatch):
    c = one_shot
    monkeypatch.setenv("PATH", str(c.root.parent))
    c.start({"max_rounds_without_refresh": 1}, rounds=3, profiling="auto")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    assert c.submit("C", 14)["state"] == "blocked"
    c.run(manager.RefreshSessionReferences, drift=True, reason="Exhausted reference")
    c.diagnose()
    c.submit("C", 14)
    _, state, _ = manager.read_session_records(c.root)
    profiles = state["search_profiles"]
    path = c.root / "state.json"
    for invalid in (profiles + [profiles[-1]], [*profiles[:2], *reversed(profiles[2:])]):
        path.write_text(json.dumps({**state, "search_profiles": invalid}))
        with pytest.raises(ValueError, match="Diagnostic receipt changed"):
            c.run(manager.SessionStatus)

    # Reproduce the old writer in this disposable session. Both files match their bindings.
    correct = deepcopy(profiles[-2])
    baseline = profiles[-2]
    baseline["binding"]["before_round"] = 3
    receipt = _write_profile(c.root, baseline)
    interleaved = [profiles[i] for i in (0, 2, 1, 3)]
    extra = [*profiles[:2], correct, *profiles[2:]]
    for invalid in (interleaved, extra):
        path.write_text(json.dumps({**state, "search_profiles": invalid}))
        with pytest.raises(ValueError, match="Diagnostic receipt changed"):
            c.run(manager.SessionStatus)
    path.write_text(json.dumps(state))
    original = path.read_bytes(), receipt.read_bytes()
    for request in (manager.SessionStatus, manager.RecoverSession, manager.FinalizeSession):
        with pytest.raises(ValueError, match="Duplicate diagnostic slot after reference refresh"):
            c.run(request)
        assert (path.read_bytes(), receipt.read_bytes()) == original
    observation = c.root / state["best"]["observation"]
    original = observation.read_bytes()
    observation.write_text("{}")
    with pytest.raises(ValueError, match="Retained evidence changed"):
        c.run(manager.SessionStatus)
    observation.write_bytes(original)
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="Diagnostic receipt changed"):
        c.run(manager.SessionStatus)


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


@pytest.mark.parametrize("stage", ["baseline", "round", "final"])
def test_recover_repairs_summary_after_state_commit(one_shot, monkeypatch, stage):
    c = one_shot
    c.start()
    if stage != "baseline":
        c.run(manager.BaselineSession)
        c.diagnose()
    if stage == "final":
        c.submit("B", 12)

    path = c.root / "summary.json"
    previous = path.read_bytes() if path.exists() else None
    write = sequential.atomic_write_json
    publications = []

    def interrupt_once(target, value):
        if target == path:
            publications.append(value)
            if len(publications) == 1:
                raise KeyboardInterrupt
        write(target, value)

    monkeypatch.setattr(sequential, "atomic_write_json", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        if stage == "baseline":
            c.run(manager.BaselineSession)
        elif stage == "round":
            c.submit("B", 12)
        else:
            c.run(manager.FinalizeSession, reason="Independent confirmation")

    state = (c.root / "state.json").read_bytes()
    events = c.events()
    monkeypatch.setattr(sequential, "durable_write_json",
                        lambda *_: pytest.fail("Recovery committed the attempt twice"))
    assert c.run(manager.SessionStatus)["pending"] is None
    assert (path.read_bytes() if path.exists() else None) == previous
    for _ in range(2):
        assert c.run(manager.RecoverSession)["summary"] == str(path)
        repaired = json.loads(path.read_bytes())
        expected = publications[0].copy()
        if stage != "final":
            # Active sessions report elapsed time at the time of the snapshot.
            expected["wall_elapsed_seconds"] = repaired["wall_elapsed_seconds"]
        assert repaired == expected
        assert (c.root / "state.json").read_bytes() == state
        assert c.events() == events
    assert len(publications) == 2


def test_recover_validates_observation_before_rebuilding_summary(one_shot):
    c = one_shot
    c.start()
    attempt = c.run(manager.BaselineSession)["latest_observation"]
    path = c.root / "summary.json"
    path.unlink()
    (c.root / attempt["path"] / "observation.json").write_text("{}")
    with pytest.raises(ValueError, match="Retained evidence changed"):
        c.run(manager.RecoverSession)
    assert not path.exists()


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


def test_final_short_check_blocks_aa_drift_and_binds_receipt(one_shot):
    """A/A drift over limit on final returns INCONCLUSIVE; valid A/B binds receipt and passes."""
    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()}, repetitions=3)
    baseline = c.run(manager.BaselineSession)["initial_reference"]
    c.diagnose()
    c.offset.write_text("0.4")
    c.guard_metric.write_text('{"status":"completed","metric":10.4,"unit":"ms"}')
    observed = c.run(
        manager.EvaluateSessionRound, candidate=c.root.parent / "source", hypothesis="A/A"
    )["latest_observation"]
    assert observed["candidate_sha256"] == baseline["sha256"] and observed["selected"]

    c.offset.write_text("2")
    c.guard_metric.write_text('{"status":"completed","metric":12,"unit":"ms"}')
    blocked = c.run(manager.FinalizeSession, reason="Confirm the selected input")
    final = blocked["final"]
    assert blocked["state"] == "blocked"
    assert blocked["reference_block_reason"] == "reference_drift_exceeded"
    assert final["assessment"]["verdict"] == "INCONCLUSIVE"
    assert final["assessment"]["reason"] == "reference_drift_exceeded"
    assert final["reference_epoch"] == 0 and final["short_check_anchor"] == 10
    assert final["execution"]["steps"] == []
    assert final["execution"]["short_check"]["current"] == 12
    assert final["assessment"]["reference_guard"]["reason"] == "reference_drift_exceeded"
    assert "execution/short-check/result.json" in final["assessment"]["evidence_files"]
    assert c.events("measure") == ["A"] * 6
    _, _, summary = manager.read_session_records(c.root)
    assert summary["optimization_speedup"] is None
    assert summary["final_attempts"][0]["reference_epoch"] == 0
    with pytest.raises(ValueError, match="Cannot resume"):
        c.run(manager.ResumeSession, reason="Cannot bypass final drift")
    with pytest.raises(ValueError, match="Stale references must be refreshed"):
        c.run(manager.FinalizeSession, retry_of=final["attempt_id"], reason="Cannot retry drift")


def test_final_valid_ab_binds_short_check_receipt_and_passes(one_shot):
    """Positive control: valid A/B final executes short_check, binds receipt, and passes."""
    c = one_shot
    c.start(
        {"max_age_seconds": 120, "max_rounds_without_refresh": 1, "short_check": _short_check()},
        repetitions=2,
    )
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    c.guard_metric.write_text('{"status":"completed","metric":10.2,"unit":"ms"}')
    done = c.run(manager.FinalizeSession, reason="Valid A/B confirmation")
    final = done["final"]
    assert done["state"] == "completed" and done["reference_block_reason"] is None
    assert final["assessment"]["verdict"] == "PASS"
    assert final["reference_epoch"] == 0 and final["short_check_anchor"] == 10
    assert final["assessment"]["reference_guard"]["current"] == 10.2
    assert "execution/short-check/result.json" in final["assessment"]["evidence_files"]
    assert c.events("short") == ["A", "A", "A"]
    assert c.events("measure") == ["A", "A", "B", "B", "B", "B"]
    _, _, summary = manager.read_session_records(c.root)
    assert summary["optimization_speedup"] == pytest.approx(1.2)


@pytest.mark.parametrize("cause", ["age", "missing_anchor"])
def test_final_precheck_blocks_without_dispatching_measurement(one_shot, cause, monkeypatch):
    """Expired reference or missing anchor stops final pre-dispatch without running final."""
    from inferrsi.harness.records.artifact_primitives import sha256

    c = one_shot
    guard = {"max_age_seconds": 15, "short_check": _short_check()}
    c.start(guard)
    baseline = c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    shorts_before = len(c.events("short"))
    measures_before = len(c.events("measure"))

    if cause == "age":
        at = baseline["reference_guard_state"]["established_at"]
        monkeypatch.setattr(sequential, "time", SimpleNamespace(time=lambda: at + 16))
        expected = "reference_age_exceeded"
    else:
        state_path = c.root / "state.json"
        state = json.loads(state_path.read_bytes())
        base_attempt = state["attempts"][0]
        obs_path = c.root / base_attempt["path"] / "observation.json"
        obs = json.loads(obs_path.read_bytes())
        obs["assessment"].pop("reference_guard", None)
        obs_path.write_text(json.dumps(obs))
        base_attempt["assessment"].pop("reference_guard", None)
        base_attempt["observation_sha256"] = sha256(obs_path)
        state["reference_guard_state"]["short_check_anchor"] = None
        state_path.write_text(json.dumps(state))
        expected = "reference_check_unavailable"

    blocked = c.run(manager.FinalizeSession, reason="Final with invalid reference state")
    final = blocked["final"]
    assert blocked["state"] == "blocked" and blocked["reference_block_reason"] == expected
    assert final["assessment"]["verdict"] == "INCONCLUSIVE"
    assert final["assessment"]["reason"] == expected
    assert final["execution"]["steps"] == [] and "short_check" not in final["execution"]
    assert len(c.events("short")) == shorts_before
    assert len(c.events("measure")) == measures_before
    assert len(blocked["final_attempts"]) == 1
    manager.read_session_records(c.root)


def test_final_unavailable_probe_supports_explicit_retry_of(one_shot):
    """Unavailable/invalid probe on final blocks measurement and allows final --retry-of."""
    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()})
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)

    c.guard_metric.write_text('{"status":"completed","metric":10,"unit":"wrong_unit"}')
    blocked = c.run(manager.FinalizeSession, reason="Final with bad probe")
    failed = blocked["final"]
    assert blocked["state"] == "blocked"
    assert blocked["reference_block_reason"] == "reference_check_unavailable"
    assert blocked["blocked_action"] == "retry_reference_check_or_refresh"
    assert failed["assessment"]["verdict"] == "INCONCLUSIVE"
    assert failed["execution"]["steps"] == [] and c.events("measure") == ["A", "B"]

    with pytest.raises(ValueError, match="Explicitly retry"):
        c.run(manager.ResumeSession, reason="Cannot resume past unavailable probe")
    with pytest.raises(ValueError, match="Cannot combine --end-search"):
        c.run(manager.FinalizeSession, end_search=True, retry_of=failed["attempt_id"], reason="Bad")
    with pytest.raises(ValueError, match="Cannot finalize campaign"):
        c.run(manager.FinalizeSession, reason="Missing retry_of")

    from inferrsi.apps.cli import _session_request
    from inferrsi.apps.cli.arguments import parser as cli_parser

    parsed = cli_parser().parse_args(
        ["session", "final", "--session", str(c.root), "--retry-of", failed["attempt_id"]]
    )
    assert _session_request(parsed) == manager.FinalizeSession(
        session=c.root, retry_of=failed["attempt_id"]
    )

    c.guard_metric.write_text('{"status":"completed","metric":10,"unit":"ms"}')
    retried = c.run(manager.FinalizeSession, retry_of=failed["attempt_id"])
    final = retried["final"]
    assert retried["state"] == "completed" and retried["reference_block_reason"] is None
    assert final["retry_of"] == failed["attempt_id"]
    assert final["stop_reason"] == "Final with bad probe"
    assert final["assessment"]["verdict"] == "PASS"
    assert len(retried["final_attempts"]) == 2
    _, _, summary = manager.read_session_records(c.root)
    assert summary["optimization_speedup"] == pytest.approx(1.2)


def test_post_final_drift_refresh_allows_single_new_epoch_final_when_budget_spent(one_shot):
    """After final drift on an exhausted budget, explicit refresh + final retry works cleanly."""
    c = one_shot
    c.start(
        {"max_age_seconds": 120, "short_check": _short_check()},
        rounds=1,
        round_mode="exact",
    )
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 15)

    # Before final hits drift, refresh is rejected when round_limit is spent.
    with pytest.raises(ValueError, match="remaining round"):
        c.run(manager.RefreshSessionReferences, drift=True, reason="No final drift yet")

    c.offset.write_text("2")
    c.guard_metric.write_text('{"status":"completed","metric":12,"unit":"ms"}')
    blocked = c.run(manager.FinalizeSession)
    assert blocked["state"] == "blocked" and blocked["reference_epoch"] == 0
    assert blocked["reference_block_reason"] == "reference_drift_exceeded"
    assert blocked["completed_rounds"] == 1

    refreshed = c.run(manager.RefreshSessionReferences, drift=True, reason="Re-measure after drift")
    assert refreshed["state"] == "active" and refreshed["reference_epoch"] == 1
    assert not refreshed["requires_current_conditions_acceptance"]
    assert refreshed["can_finalize"]
    assert refreshed["next_action"] == "independently_retest_selected_candidate_with_final"
    assert refreshed["reference_guard_state"]["short_check_anchor"]["value"] == 12
    assert refreshed["initial_reference"]["score"] == 12
    assert refreshed["best"]["score"] == 17

    confirmed = c.run(manager.FinalizeSession)
    final = confirmed["final"]
    assert confirmed["state"] == "completed" and confirmed["completed_rounds"] == 1
    assert final["reference_epoch"] == 1 and final["short_check_anchor"] == 12
    assert final["assessment"]["verdict"] == "PASS"
    assert len(confirmed["final_attempts"]) == 2
    assert [a["reference_epoch"] for a in confirmed["final_attempts"]] == [0, 1]
    _, _, summary = manager.read_session_records(c.root)
    assert summary["optimization_speedup"] == pytest.approx(17 / 12)


def test_legacy_final_without_short_check_remains_readable(one_shot):
    """Pre-#1051 retained final records without short_check remain readable and unlabelled."""
    from inferrsi.harness.records.artifact_primitives import sha256

    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()})
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    done = c.run(manager.FinalizeSession, reason="Done")
    final = done["final"]

    # Rewrite final record to match pre-#1051 layout (no short_check / reference_guard).
    final_dir = c.root / final["path"]
    exec_path = final_dir / "execution/execution.json"
    exec_data = json.loads(exec_path.read_bytes())
    exec_data.pop("short_check", None)
    exec_path.write_text(json.dumps(exec_data))

    obs_path = final_dir / "observation.json"
    obs_data = json.loads(obs_path.read_bytes())
    obs_data.pop("short_check_anchor", None)
    obs_data["execution"].pop("short_check", None)
    obs_data["execution_sha256"] = sha256(exec_path)
    obs_data["assessment"].pop("reference_guard", None)
    obs_data["assessment"]["evidence_files"].pop("execution/short-check/result.json", None)
    obs_path.write_text(json.dumps(obs_data))

    state_path = c.root / "state.json"
    state = json.loads(state_path.read_bytes())
    obs_sha = sha256(obs_path)
    updated = {**obs_data, "observation_sha256": obs_sha}
    state["attempts"][-1] = updated
    state["final"] = updated
    state_path.write_text(json.dumps(state))

    _, loaded_state, loaded_summary = manager.read_session_records(c.root)
    assert loaded_state["final"]["assessment"]["verdict"] == "PASS"
    assert loaded_summary["optimization_speedup"] == pytest.approx(1.2)
    assert c.run(manager.SessionStatus)["state"] == "completed"


def test_abba_final_rejects_retry_options(one_shot):
    """AB/BA final rejects retry options cleanly without altering AB/BA behavior."""
    c = one_shot
    c.start(comparison="abba", reference_guard=None)
    c.diagnose()
    c.submit("B", 12)
    with pytest.raises(ValueError, match="retry operations"):
        c.run(manager.FinalizeSession, retry_of="attempt-1", reason="Not supported in AB/BA")


def test_post_final_refresh_final_keeps_min_improvement_gate(one_shot):
    """After a post-final refresh, final must still beat the refreshed initial reference."""
    c = one_shot
    c.start({"max_age_seconds": 120, "short_check": _short_check()}, rounds=1, round_mode="exact")
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 15)
    c.offset.write_text("2")
    c.guard_metric.write_text('{"status":"completed","metric":12,"unit":"ms"}')
    c.run(manager.FinalizeSession)
    refreshed = c.run(manager.RefreshSessionReferences, drift=True, reason="Re-measure after drift")
    assert refreshed["initial_reference"]["score"] == 12

    c.offset.write_text("-2.95")  # 12.05 against the refreshed 12 is below the 1% gate
    done = c.run(manager.FinalizeSession)
    final = done["final"]
    assert final["parent"]["attempt_id"] == refreshed["initial_reference"]["attempt_id"]
    assert final["assessment"]["verdict"] == "FAIL"
    assert final["assessment"]["reason"] == "performance_gate_not_met"
    _, _, summary = manager.read_session_records(c.root)
    assert summary["optimization_speedup"] is None


@pytest.mark.parametrize("round_mode", ["exact", "up_to"])
def test_post_final_refresh_exemption_is_single_use(one_shot, round_mode):
    """A second final drift cannot reuse the post-final refresh exemption."""
    c = one_shot
    rounds = 1 if round_mode == "exact" else 5
    c.start({"max_age_seconds": 120, "short_check": _short_check()},
            rounds=rounds, round_mode=round_mode)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 15)
    c.offset.write_text("2")
    c.guard_metric.write_text('{"status":"completed","metric":12,"unit":"ms"}')
    c.run(manager.FinalizeSession, reason="Stop after one round")
    first = c.run(manager.RefreshSessionReferences, drift=True, reason="First post-final refresh")
    assert not first["requires_current_conditions_acceptance"]

    c.guard_metric.write_text('{"status":"completed","metric":20,"unit":"ms"}')
    blocked = c.run(manager.FinalizeSession, reason="Stop after one round")
    assert blocked["reference_block_reason"] == "reference_drift_exceeded"
    if round_mode == "exact":
        with pytest.raises(ValueError, match="remaining round"):
            c.run(manager.RefreshSessionReferences, drift=True, reason="Second refresh")
        ended = c.run(manager.FinalizeSession, end_search=True, reason="Drift persists")
        assert ended["terminal_inconclusive"] == "reference_drift_exceeded"
    else:
        second = c.run(manager.RefreshSessionReferences, drift=True, reason="Second refresh")
        assert second["requires_current_conditions_acceptance"]
        assert not second["can_finalize"]
    manager.read_session_records(c.root)
