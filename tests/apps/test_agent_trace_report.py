"""Offline session trace fixtures mirroring ordinary and resident Box records."""

import json
import uuid
from datetime import datetime, timezone

import pytest

from inferrsi.apps.views.agent_trace import agent_trace_report

_ATTEMPT = "a" * 32
_PATH = f"rounds/round-01/attempt-{_ATTEMPT}"


def _write(path, doc):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="microseconds")


def _event(root, when, event_type, **fields):
    identifier = uuid.uuid4().hex
    event = {
        "schema_version": 1, "type": event_type, "event_id": identifier, "time": _stamp(when),
        "clock_id": "1" * 32, **fields,
    }
    with (root / "agent_trace.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(event) + "\n")


def _span(root, work_id, start, end, kind="work", actor="main"):
    span_id = "s" + uuid.uuid4().hex
    _event(root, start, "span_start", work_id=work_id, span_id=span_id, kind=kind, actor=actor)
    _event(root, end, "span_end", work_id=work_id, span_id=span_id, status="ok")


@pytest.fixture
def ordinary(tmp_path):
    _write(tmp_path / "state.json", {
        "schema_version": 1, "rounds": [{"kind": "round", "path": _PATH, "started_at": 1,
                                        "execution": {"pid": 42, "elapsed_seconds": 90}}],
        "final": None, "pending": None,
    })
    _write(tmp_path / _PATH / "execution/launch-task.json", {
        "schema_version": 1, "stage": "launch-task", "state": "ended", "spawned": True,
        "started_at": _stamp(10), "ended_at": _stamp(20), "status": "completed", "pid": 42,
    })
    return tmp_path


def test_ordinary_process_union_and_concurrent_wait(ordinary):
    for i, (action, task) in enumerate([
        ("local", "candidate"), ("delegate", "analysis"), ("wait", "other"), ("skip", "knowledge"),
    ]):
        _event(ordinary, i, "decision", work_id=action, action=action, task=task, reason="ready")
    _span(ordinary, "local", 8, 15)
    _span(ordinary, "delegate", 13, 17, actor="subagent")
    _span(ordinary, "wait", 16, 19, kind="wait")
    _span(ordinary, "wait", 18, 19.5, kind="control")
    _event(ordinary, 21, "artifact", work_id="delegate", artifact_id="result",
           outcome="discarded", reason="stale")
    report = agent_trace_report(ordinary)
    assert report["decision_counts"] == {"local": 1, "delegate": 1, "wait": 1, "skip": 1}
    assert report["artifacts"][0]["outcome"] == "discarded"
    assert report["delegations"] == [
        {"work_id": "delegate", "task": "analysis", "observed_spans": 1,
         "accepted": 0, "discarded": 1},
    ]
    assert report["issues"] == {}
    assert report["experiments"][0]["source"].endswith("execution/launch-task.json")
    assert report["experiments"][0]["attempt_id"] == _ATTEMPT
    segments = report["overlap_intervals"]
    assert [(row["work_ids"], row["seconds"]) for row in segments] == [
        (["local"], 3), (["delegate", "local"], 2), (["delegate"], 2),
    ]
    assert all(row["attempt_ids"] == [_ATTEMPT] for row in segments)
    assert datetime.fromisoformat(segments[0]["start"]).timestamp() == 10
    assert datetime.fromisoformat(segments[-1]["end"]).timestamp() == 17
    assert sum(row["seconds"] for row in segments) == report["overlap"]["work_overlap_seconds"]
    assert report["overlap"] == {
        "experiment_seconds": 10, "work_seconds": 9, "work_overlap_seconds": 7,
        "work_overlap_fraction": 0.7, "by_task_seconds": {"candidate": 5, "analysis": 4},
        "by_actor_seconds": {"main": 5, "subagent": 4}, "wait_overlap_seconds": 3,
        "wait_only_seconds": 2, "control_only_seconds": 0.5, "unobserved_seconds": 0.5,
    }


def test_recorded_cli_and_wait_cannot_become_work(ordinary):
    _span(ordinary, "edit", 10, 19)
    _span(ordinary, "edit", 11, 14, kind="wait")
    for command, start, end in [("find", 10, 11), ("benchmarks session round", 13, 17)]:
        fields = {"call_id": uuid.uuid4().hex, "work_id": "edit", "command": command}
        _event(ordinary, start, "cli_start", **fields)
        _event(ordinary, end, "cli_end", status="error", exit_code=2, **fields)
    report = agent_trace_report(ordinary)
    assert report["call_counts"] == {"find": 1, "benchmarks session round": 1}
    assert all(c["exit_code"] == 2 for c in report["calls"])
    assert report["overlap"]["work_overlap_seconds"] == 3
    assert report["overlap"]["wait_only_seconds"] == 3
    assert report["overlap"]["control_only_seconds"] == 3


def test_missing_or_incomplete_work_is_unknown_and_read_only(ordinary):
    assert agent_trace_report(ordinary)["overlap"]["work_overlap_seconds"] is None
    assert not (ordinary / "agent_trace.jsonl").exists()
    _event(ordinary, 11, "span_start", work_id="a", span_id="open", actor="main", kind="work")
    _event(ordinary, 14, "cli_start", command="read", call_id=uuid.uuid4().hex)
    _span(ordinary, "a", 15, 18, kind="wait")
    with (ordinary / "agent_trace.jsonl").open("ab") as log:
        log.write(b'{"raw":"private-text"}\n')
    report = agent_trace_report(ordinary)
    assert report["issues"] == {"unpaired_span": 1, "unpaired_cli": 1, "invalid_event_files": 1}
    assert report["calls"][0]["status"] == "incomplete"
    assert "private-text" not in json.dumps(report)
    assert report["overlap"]["work_overlap_fraction"] is None
    assert report["overlap_intervals"] == []
    assert report["overlap"]["unobserved_seconds"] == 7
    _span(ordinary, "b", 5, 10)
    assert agent_trace_report(ordinary)["overlap"]["work_overlap_seconds"] == 0


@pytest.mark.parametrize("fault", ["missing", "wrong_pid", "open", "reversed", "unsafe"])
def test_no_extrapolation_from_elapsed_or_stale_launch(ordinary, fault):
    _span(ordinary, "a", 2, 10)
    path = ordinary / _PATH / "execution/launch-task.json"
    if fault == "unsafe":
        _write(ordinary / "state.json", {"rounds": [{"path": "../" + _PATH}]})
    elif fault == "missing":
        path.unlink()
    else:
        updates = {"wrong_pid": {"pid": 12}, "open": {"state": "launched"},
                   "reversed": {"started_at": _stamp(21)}}
        _write(path, {**json.loads(path.read_text()), **updates[fault]})
    report = agent_trace_report(ordinary)
    assert report["experiments"] == []
    assert report["overlap_intervals"] == []
    assert report["overlap"]["work_overlap_seconds"] is None
    assert report["overlap"]["experiment_seconds"] is None


def test_box_requires_install_through_settlement_not_just_measure(tmp_path):
    attempt = {"kind": "round", "path": _PATH, "attempt_id": _ATTEMPT, "round_number": 1,
               "async_round": True, "started_at": 1}
    state = {"schema_version": 2, "attempts": [], "pending": attempt}
    _write(tmp_path / "state.json", state)
    _span(tmp_path, "a", 4, 16)
    progress = {
        "schema_version": 1, "clock": "time.time", "authoritative": False, "verdict": None,
        "attempt_id": "b" * 32, "round_number": 1, "stage": "measured",
        "measure": {"status": "passed", "window_started_at": 5, "window_ended_at": 18},
    }
    path = tmp_path / _PATH / "progress.json"
    _write(path, progress)
    assert agent_trace_report(tmp_path)["experiments"] == []
    _write(path, {**progress, "attempt_id": _ATTEMPT})
    assert agent_trace_report(tmp_path)["overlap"]["work_overlap_seconds"] is None
    attempt["execution"] = {"steps": [
        {"id": "service", "started_at": 1, "ended_at": 20},
        {"id": "warmup-001", "started_at": 2, "ended_at": 5},
        {"id": "measure-001", "started_at": 5, "ended_at": 8},
        {"id": "measure-002", "started_at": 7, "ended_at": 9},
        {"id": "measure", "started_at": 12, "ended_at": 18},
        {"id": "quality", "started_at": 18, "ended_at": 20},
    ]}
    _write(tmp_path / "state.json", {**state, "attempts": [attempt], "pending": None})
    assert agent_trace_report(tmp_path)["experiments"] == []
    for when, stage in [(1, "install_check"), (5, "measuring"), (18, "quality"),
                        (20, "settling"), (22, "settled")]:
        _event(tmp_path, when, "box_stage", attempt_id=_ATTEMPT, stage=stage)
    result = agent_trace_report(tmp_path)
    assert len(result["experiments"]) == 4
    assert result["overlap"]["experiment_seconds"] == 21
    assert result["overlap"]["work_overlap_seconds"] == 12
    assert [w["work_overlap_seconds"] for w in result["experiments"]] == [1, 11, 0, 0]


def test_delegation_does_not_imply_work_or_reuse(ordinary):
    for t, work in enumerate(["one", "two", "two", "three"], start=1):
        _event(ordinary, t, "decision", work_id=work, task="knowledge", action="delegate",
               reason="check")
    _event(ordinary, 0, "artifact", work_id="one", artifact_id="stale",
           outcome="accepted", reason="early")
    _event(ordinary, 6, "artifact", work_id="three", artifact_id="hit",
           outcome="accepted", reason="adopted")
    _span(ordinary, "one", 11, 13, kind="control", actor="subagent")
    result = agent_trace_report(ordinary)
    assert result["decision_counts"] == {"delegate": 4}
    assert result["delegations"] == [
        {"work_id": "one", "task": "knowledge", "observed_spans": 0,
         "accepted": 0, "discarded": 0},
        {"work_id": "three", "task": "knowledge", "observed_spans": 0,
         "accepted": 1, "discarded": 0},
    ]
    assert result["overlap"]["work_overlap_seconds"] is None


def test_draft_preview_is_neither_a_work_span_nor_adoption(ordinary):
    _event(ordinary, 9, "decision", work_id="draft", task="candidate", action="delegate",
           reason="independent")
    _event(ordinary, 12, "draft_review", work_id="draft")
    report = agent_trace_report(ordinary)
    row, = report["delegations"]
    assert row["reviewed_at"] == _stamp(12)
    assert row["reviewed_during_evaluation"] is True
    assert row["observed_spans"] == row["accepted"] == 0
    assert report["overlap"]["work_overlap_seconds"] is None
    _event(ordinary, 21, "draft_review", work_id="draft")
    assert not agent_trace_report(ordinary)["delegations"][0]["reviewed_during_evaluation"]
    (ordinary / "state.json").unlink()
    assert agent_trace_report(ordinary)["delegations"][0]["reviewed_during_evaluation"] is None


def test_wait_by_parent_preserves_delegated_work(ordinary):
    _span(ordinary, "edit", 10, 20, actor="main")
    _span(ordinary, "review", 11, 15, actor="subagent")
    _span(ordinary, "review", 11, 16, kind="wait", actor="main")
    _span(ordinary, "review", 13, 14, kind="control", actor="subagent")
    report = agent_trace_report(ordinary)
    assert [(row["work_ids"], row["seconds"]) for row in report["overlap_intervals"]] == [
        (["edit"], 1), (["review"], 2), (["review"], 1), (["edit"], 4),
    ]
    overlap = report["overlap"]
    assert overlap["by_actor_seconds"] == {"main": 5, "subagent": 3}
    assert overlap["work_overlap_seconds"] == 8
    assert overlap["wait_overlap_seconds"] == 5
    assert overlap["wait_only_seconds"] == 2
    assert overlap["control_only_seconds"] == 0


def test_duplicate_and_reversed_spans_cannot_create_work(ordinary):
    for span, times in (("duplicate", (10, 12, 14)), ("reversed", (18, 16))):
        fields = {"work_id": "edit", "span_id": span}
        for start in times[:-1]:
            _event(ordinary, start, "span_start", **fields, actor="main", kind="work")
        _event(ordinary, times[-1], "span_end", **fields, status="ok")
    report = agent_trace_report(ordinary)
    assert report["issues"] == {"unpaired_span": 2}
    assert report["overlap"]["work_overlap_seconds"] is None


def test_refresh_measures_both_references_and_excludes_quality(tmp_path):
    attempt = {"kind": "refresh", "path": f"references/epoch-1/attempt-{_ATTEMPT}",
               "execution": {"steps": [
                   {"id": "measure-001", "started_at": 1, "ended_at": 3},
                   {"id": "parent-measure-001", "started_at": 3, "ended_at": 6},
                   {"id": "parent-quality", "started_at": 6, "ended_at": 8},
               ]}}
    _write(tmp_path / "state.json", {"schema_version": 2, "attempts": [attempt]})
    report = agent_trace_report(tmp_path)
    assert report["overlap"]["experiment_seconds"] == 5
    assert report["issues"] == {}


def test_project_measure_launch_ignores_unrelated_receipts(ordinary):
    step = "measurement-001-candidate"
    attempt = {"kind": "round", "path": _PATH, "execution": {"steps": [
        {"id": "quality-candidate", "pid": 8}, {"id": step, "pid": 9},
    ]}}
    _write(ordinary / "state.json", {"schema_version": 1, "rounds": [attempt]})
    _write(ordinary / _PATH / f"execution/launch-{step}.json", {
        "schema_version": 1, "stage": f"launch-{step}", "state": "ended", "spawned": True,
        "started_at": _stamp(12), "ended_at": _stamp(14), "status": "failed", "pid": 9,
    })
    report = agent_trace_report(ordinary)
    assert report["overlap"]["experiment_seconds"] == 2
    assert report["experiments"][0]["status"] == "failed"


@pytest.mark.parametrize("action", ["wait", "skip"])
def test_work_conflicting_with_decisions_is_excluded(ordinary, action):
    _event(ordinary, 1, "decision", work_id="edit", task="candidate", action=action, reason="busy")
    _span(ordinary, "edit", 10, 15)
    _event(ordinary, 16, "decision", work_id="edit", task="candidate", action="local", reason="go")
    _span(ordinary, "edit", 17, 19)
    report = agent_trace_report(ordinary)
    assert report["issues"]["decision_conflict"] == 1
    assert report["spans"][0]["excluded_reason"] == "decision_conflict"
    assert report["overlap"]["work_overlap_seconds"] == 2
    assert report["overlap"]["wait_overlap_seconds"] is None


def test_detail_size_does_not_limit_totals(ordinary, monkeypatch):
    monkeypatch.setattr("inferrsi.apps.views.agent_trace._DETAIL_ID_BUDGET", 2)
    _span(ordinary, "a", 10, 15)
    _span(ordinary, "b", 15, 20)
    report = agent_trace_report(ordinary)
    assert report["issues"]["overlap_segments_omitted"] == 1
    assert len(report["overlap_intervals"]) == 1
    assert report["overlap"]["work_overlap_seconds"] == 10


def test_concurrent_attempts_share_one_wall_interval(tmp_path):
    second = "b" * 32
    attempts = [{
        "attempt_id": identifier,
        "path": f"rounds/round-{number:02d}/attempt-{identifier}",
        "execution": {"steps": [{"id": "measure", "started_at": start, "ended_at": end}]},
    } for number, identifier, start, end in [(1, _ATTEMPT, 1, 5), (2, second, 3, 6)]]
    _write(tmp_path / "state.json", {"schema_version": 2, "attempts": attempts})
    _span(tmp_path, "review", 1, 7)
    report = agent_trace_report(tmp_path)
    assert [(row["attempt_ids"], row["seconds"]) for row in report["overlap_intervals"]] == [
        ([_ATTEMPT], 2), ([_ATTEMPT, second], 2), ([second], 1),
    ]
    assert report["overlap"]["work_overlap_seconds"] == 5


def test_union_matches_rfc_with_partial_and_conflicting_clocks(ordinary):
    _write(ordinary / _PATH / "execution/launch-task.json", {
        "schema_version": 1, "stage": "launch-task", "state": "ended", "spawned": True,
        "started_at": _stamp(0), "ended_at": _stamp(100), "status": "completed", "pid": 42,
    })
    _span(ordinary, "edit", 10, 70, actor="main")
    _span(ordinary, "research", 40, 90, actor="subagent")
    report = agent_trace_report(ordinary)
    assert report["overlap"]["work_overlap_seconds"] == 80
    _event(ordinary, 2, "span_start", span_id="bad", actor="main", kind="work",
           work_id="drift", clock_id="e" * 32)
    result = agent_trace_report(ordinary)
    assert result["issues"]["clock_conflict"] == 1
    assert result["overlap"]["work_overlap_seconds"] is None


def test_wrong_attempt_cannot_contribute_work(ordinary):
    for when, kind, fields in [(11, "span_start", {"actor": "main", "kind": "work"}),
                               (16, "span_end", {"status": "ok"})]:
        _event(ordinary, when, kind, attempt_id="f" * 32, work_id="check", span_id="s", **fields)
    report = agent_trace_report(ordinary)
    assert report["issues"]["attempt_conflict"] == 1
    assert report["overlap"]["work_overlap_seconds"] is None


@pytest.mark.parametrize("mode", [
    "success", "early_failure", "disabled", "busy", "admitted", "resume", "resume_busy",
])
def test_worker_progress_remains_independent_of_stage_events(tmp_path, monkeypatch, mode):
    from inferrsi.harness.manager._async_round import ProgressEmitter, read_progress, reset_progress
    from inferrsi.harness.records import agent_trace

    pending = {"kind": "round", "round_number": 1, "async_round": True,
               "attempt_id": _ATTEMPT, "path": _PATH}
    (tmp_path / _PATH).mkdir(parents=True)
    state = {"schema_version": 2, "attempts": [], "pending": pending}
    _write(tmp_path / "state.json", state)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "0" if mode == "disabled" else "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    reset_progress(tmp_path, pending)
    emitter = ProgressEmitter(tmp_path, pending)
    emitter.begin_install_check()
    if mode == "admitted":
        emitter.enter("admitted")
    emitter.enter("precheck")
    emitter.enter("precheck")
    expected = ["install_check", "precheck"]
    if mode == "early_failure":
        emitter.fail_early(quality_state="skipped")
        expected.append("failed_early")
    else:
        emitter.enter("installing")
        emitter.enter("warming")
        if mode == "resume":
            emitter = ProgressEmitter(tmp_path, pending)
            emitter.begin_install_check()
            emitter.enter("warming")
        with monkeypatch.context() as during_measure:
            if mode in ("busy", "resume_busy"):
                def contend(path, line):
                    raise BlockingIOError

                during_measure.setattr(agent_trace, "_append", contend)
            emitter.enter("measuring", window_started_at=10)
        assert read_progress(tmp_path, _PATH, _ATTEMPT)["stage"] == "measuring"
        if mode == "resume_busy":
            emitter = ProgressEmitter(tmp_path, pending)
        emitter.record_measured(
            measured={"samples": {"latency": [3, 4, 5]}}, measure_status="passed",
            quality_state="not_performed", repeats=3, warmups=1,
            conditions={"id": "synthetic"}, settings={},
            window_started_at=10, window_ended_at=12,
        )
        emitter.enter_quality()
        emitter.finish_quality()
        expected.extend(["installing", "warming", "measuring", "measured", "quality"])
    emitter.enter("settling")
    assert agent_trace_report(tmp_path)["experiments"] == []
    _write(tmp_path / "state.json", {**state, "attempts": [pending], "pending": None})
    emitter.mark_settled()
    emitter.mark_settled()
    progress = read_progress(tmp_path, _PATH, _ATTEMPT)
    assert progress["stage"] == "settled"
    assert not progress["authoritative"] and progress["verdict"] is None
    events, invalid = agent_trace.read_events(tmp_path)
    assert invalid == 0
    if mode == "disabled":
        assert events == []
    elif mode in ("busy", "resume_busy"):
        assert "measuring" not in [e["stage"] for e in events]
        measured, = (e for e in events if e["stage"] == "measured")
        assert measured["previous_stage"] == "measuring"
        assert events[-1]["stage"] == "settled"
        report = agent_trace_report(tmp_path)
        assert report["issues"]["incomplete_box"] == 1
        assert report["experiments"] == []
        assert report["overlap"]["experiment_seconds"] is None
    else:
        assert [e["stage"] for e in events] == expected + ["settling", "settled"]
        assert [e.get("previous_stage") for e in events] == [None, *expected, "settling"]
        assert all(e["attempt_id"] == _ATTEMPT for e in events)
        report = agent_trace_report(tmp_path)
        assert "incomplete_box" not in report["issues"]
        assert report["overlap"]["work_overlap_seconds"] is None
        log = tmp_path / agent_trace.FILENAME
        lines = log.read_bytes().splitlines(keepends=True)
        for index in range(1, len(lines) - 2):
            log.write_bytes(b"".join(lines[:index] + lines[index + 1:]))
            incomplete = agent_trace_report(tmp_path)
            assert incomplete["issues"]["incomplete_box"] == 1, expected[index]
            assert incomplete["experiments"] == []
            assert incomplete["overlap"]["experiment_seconds"] is None


def test_admission_failure_has_no_box_execution_window(tmp_path, monkeypatch):
    from inferrsi.harness.manager._async_round import ProgressEmitter
    from inferrsi.harness.records import agent_trace

    attempt = {"kind": "round", "async_round": True, "attempt_id": _ATTEMPT, "path": _PATH,
               "admission_failure": "unavailable"}
    (tmp_path / _PATH).mkdir(parents=True)
    _write(tmp_path / "state.json", {"schema_version": 2, "attempts": [attempt]})
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    emitter = ProgressEmitter(tmp_path, attempt)
    emitter.fail_early(quality_state="skipped")
    emitter.enter("settling")
    emitter.mark_settled()
    events, invalid = agent_trace.read_events(tmp_path)
    assert invalid == 0
    assert [e["stage"] for e in events] == ["failed_early", "settling", "settled"]
    assert "previous_stage" not in events[0]
    assert agent_trace_report(tmp_path)["overlap"]["experiment_seconds"] is None


@pytest.mark.parametrize("first_link", [1, 2], ids=["current", "legacy-prefix"])
@pytest.mark.parametrize("broken_link", [None, "precheck"], ids=["missing", "wrong-stage"])
def test_box_links_cannot_disappear_mid_chain(tmp_path, first_link, broken_link):
    attempt = {"kind": "round", "async_round": True, "attempt_id": _ATTEMPT, "path": _PATH}
    _write(tmp_path / "state.json", {"schema_version": 2, "attempts": [attempt]})
    _span(tmp_path, "analysis", 1, 4)
    stages = ["install_check", "precheck", "warming", "measuring", "settling", "settled"]
    for i, stage in enumerate(stages):
        prior = {"previous_stage": stages[i - 1]} if i >= first_link else {}
        _event(tmp_path, i, "box_stage", attempt_id=_ATTEMPT, stage=stage, **prior)
    overlap = agent_trace_report(tmp_path)["overlap"]
    assert overlap["experiment_seconds"] == 5
    assert overlap["work_overlap_seconds"] == 3
    log = tmp_path / "agent_trace.jsonl"
    markers = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    measure = next(e for e in markers if e.get("stage") == "measuring")
    if broken_link is None:
        del measure["previous_stage"]
    else:
        measure["previous_stage"] = broken_link
    log.write_text("".join(json.dumps(e) + "\n" for e in markers), encoding="utf-8")
    report = agent_trace_report(tmp_path)
    assert report["issues"]["incomplete_box"] == 1
    assert report["experiments"] == []
    assert report["overlap"]["experiment_seconds"] is None
    assert report["overlap"]["work_overlap_seconds"] is None
    assert report["overlap"]["work_seconds"] == 3
