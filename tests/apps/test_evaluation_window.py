"""Time to the next decision is an estimate, never evidence or a scheduling permit."""

import json

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli.orchestration import guidance
from inferrsi.harness.records import agent_trace
from inferrsi.harness.records.artifact_primitives import digest

_PLAN = {"task_source": "benchmark", "knowledge_allowed": False}
_ID = "f" * 32
_PATH = "rounds/round-07/attempt-" + _ID


def _round(number, seconds):
    return {
        "kind": "round", "path": f"rounds/round-{number:02d}/attempt-{number:032x}",
        "assessment": {"status": "completed", "verdict": "FAIL", "target_met": False,
                       "quality_passed": True, "candidate_s": 1.3},
        "execution": {"status": "completed", "elapsed_seconds": seconds},
        "elapsed_seconds": seconds,
    }


def _write(root, rounds, pending=None):
    state = {"state": "active", "schema_version": 1, "plan_digest": digest(_PLAN),
             "rounds": rounds, "pending": pending}
    (root / "plan.json").write_text(json.dumps(_PLAN))
    (root / "state.json").write_text(json.dumps(state))
    return {"state": "active", "pending": None, "completed_rounds": len(rounds),
            "next_action": "edit_candidate_and_submit_round",
            "remaining_search_seconds": 5555, "round_limit": 60}


def test_recent_median_ignores_shortcuts_invalid_times_and_other_phases(tmp_path):
    rounds = [_round(i, s) for i, s in enumerate([875, 520, 521, 990, 519, 518], 1)]
    rounds.extend(_round(i, s) for i, s in enumerate(
        [None, False, True, -1, 0, "10", float("nan"), float("inf")], 7))
    for change in ({"kind": "baseline"}, {"kind": "final"}, {"execution": None},
                   {"reference_epoch": 1}, {"stage_id": "old"}, {"conditions": {"id": "other"}},
                   {"elapsed_seconds": 2}, {"execution": {"status": "timeout"}},
                   {"assessment": {"status": "completed", "quality_passed": False,
                                   "verdict": "FAIL"}}):
        rounds.append({**_round(len(rounds) + 1, 1), **change})
    receipt = _write(tmp_path, rounds)
    hint = guidance(tmp_path, "status", receipt, _PLAN)
    before = hint["before_wait"]
    assert before["evaluation_window"] == {
        "sample_count": 5, "typical_seconds": 520,
        "elapsed_seconds": None, "remaining_seconds": None,
    }
    assert set(before) == {"delegation_allowed", "while_evaluating", "evaluation_window"}
    assert before["delegation_allowed"] is False
    assert "state.json" in hint["sources"]
    for plan, view in ((dict(_PLAN, changed=True), receipt),
                       (_PLAN, dict(receipt, completed_rounds=0))):
        assert "evaluation_window" not in guidance(tmp_path, "round", view, plan)["before_wait"]
    (tmp_path / "state.json").write_bytes(b"{")
    before = guidance(tmp_path, "round", receipt, _PLAN)["before_wait"]
    assert set(before) == {"delegation_allowed", "while_evaluating"}


@pytest.mark.parametrize("tick", [1797905989.0066264, 1797905989.0066268])
def test_same_tick_work_and_evaluation_use_journal_precision(tmp_path, monkeypatch, tick):
    from inferrsi.apps.cli import evaluation_window

    monkeypatch.setattr(evaluation_window.time, "time", lambda: tick)
    pending = {"kind": "round", "path": _PATH, "started_at": tick}
    _write(tmp_path, [_round(1, 90)], pending)
    agent_trace.record_event(tmp_path, "evaluation_start", attempt_id=_ID)
    fields = {"work_id": "brief", "span_id": "span"}
    agent_trace.record_event(tmp_path, "span_start", actor="main", kind="work", **fields)
    end = agent_trace.record_event(tmp_path, "span_end", status="ok", **fields)
    attempt, window = evaluation_window.work_end(tmp_path, _PLAN, end)
    assert attempt == _ID and window["elapsed_seconds"] == 0
    _write(tmp_path, [_round(1, 90)], {**pending, "started_at": tick + 0.000002})
    assert evaluation_window.work_end(tmp_path, _PLAN, end) is None


def test_sequential_project_uses_current_reference_epoch(tmp_path):
    plan = {"schema_version": 4, "task_source": "project"}
    state = {"schema_version": 3, "state": "active", "plan_digest": digest(plan),
             "reference_epoch": 2, "rounds": [{"terminal": True}, {"terminal": True}],
             "attempts": [dict(_round(1, 700), reference_epoch=1),
                          dict(_round(2, 310), reference_epoch=2)]}
    (tmp_path / "state.json").write_text(json.dumps(state))
    receipt = {"state": "active", "next_action": "edit_candidate_and_submit_round",
               "remaining_search_seconds": 1000, "completed_rounds": 2,
               "round_limit": 5, "reference_epoch": 2}
    view = guidance(tmp_path, "round", receipt, plan)["before_wait"]
    assert view["evaluation_window"]["typical_seconds"] == 310
    receipt["reference_epoch"] = 1
    assert "evaluation_window" not in guidance(tmp_path, "round", receipt, plan)["before_wait"]


def _async_session(root):
    plan = {"task_source": "project", "schema_version": 5, "box_round": True,
            "evaluation_settings": {"protocol_id": "p"}}
    current = {"reference_epoch": 3, "conditions": {"id": "c1"}, "stage_id": "fast"}
    pending = {**current, "async_round": True, "attempt_id": _ID, "round_number": 7,
               "path": _PATH, "kind": "round", "started_at": 100}
    valid = {**_round(1, 540), **current}
    state = {"state": "active", "schema_version": 2, "protocol_id": "p", **current,
             "pending": pending, "attempts": [
                 valid, {**_round(2, 8), **current, "stage_id": "slow"},
                 {**_round(3, 12), **current, "reference_epoch": 2},
                 {**_round(4, 13), **current, "conditions": {"id": "old"}},
                 {**_round(5, 11), **current,
                  "assessment": {"status": "completed", "verdict": "FAIL"}},
             ]}
    (root / "plan.json").write_text(json.dumps(plan))
    (root / "state.json").write_text(json.dumps(state))
    progress = {"schema_version": 1, "attempt_id": _ID, "round_number": 7, "stage": "warming",
                "authoritative": False, "verdict": None, "updated_at": 1400, "clock": "time.time"}
    return plan, {"pending": pending, "progress": progress, "state": "active"}


def test_age_starts_at_worker_execution_never_submission_or_last_update(tmp_path, monkeypatch):
    plan, receipt = _async_session(tmp_path)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    now = 1300
    monkeypatch.setattr(agent_trace.time, "time", lambda: now)

    def window():
        hint = guidance(tmp_path, "status", receipt, plan, _ID)
        return hint["before_wait"]["evaluation_window"]

    assert window()["sample_count"] == 1
    assert "caution" in window()
    assert window()["remaining_seconds"] is None
    agent_trace.observe_stage(tmp_path, _ID, "install_check")
    now += 150
    assert window()["elapsed_seconds"] == 150
    assert window()["remaining_seconds"] == 390
    now += 400
    assert window()["past_estimate"] and window()["remaining_seconds"] is None
    now = 1100
    assert window()["elapsed_seconds"] is None
    now = 1450
    with monkeypatch.context() as patch:
        patch.setattr(agent_trace, "clock_id", lambda: "b" * 32)
        assert window()["remaining_seconds"] is None
    agent_trace.observe_stage(tmp_path, _ID, "install_check")
    assert window()["remaining_seconds"] is None
    assert "before_wait" not in guidance(tmp_path, "status", receipt, plan, "a" * 32)
    for stage in ("settling", "failed_early", "settled"):
        ending = {**receipt, "progress": {**receipt["progress"], "stage": stage}}
        final_wait = guidance(tmp_path, "status", ending, plan, _ID)
        assert "before_wait" not in final_wait and _ID in final_wait["wait"]
    receipt["next_action"] = "recover_pending_round"
    assert "before_wait" not in guidance(tmp_path, "status", receipt, plan, _ID)


@pytest.mark.parametrize("kind,attempt,enabled,offer", [
    ("work", _ID, "1", True), ("work", _ID, "0", False), ("work", None, "1", False),
    ("work", "b" * 32, "1", False), ("wait", _ID, "1", False), ("control", _ID, "1", False),
])
def test_reassess_only_matched_opted_in_work(tmp_path, monkeypatch, capsys,
                                            kind, attempt, enabled, offer):
    _async_session(tmp_path)
    before = (tmp_path / "state.json").read_bytes()
    agent_trace.record_event(tmp_path, "box_stage", attempt_id=_ID, stage="install_check")
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", enabled)
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    args = ["--session", str(tmp_path), "--work-id", "review", "--span-id", "s1"]
    if attempt:
        args.extend(["--attempt", attempt])
    assert cli.main(["trace", "span-start", *args, "--actor", "main", "--kind", kind]) == 0
    capsys.readouterr()
    assert cli.main(["trace", "span-end", *args, "--status", "ok"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert ("agent_guidance" in result) is offer
    if offer:
        view = result["agent_guidance"]
        assert view["attempt_id"] == _ID and view["device_availability"] == "unknown"
        assert 0 < view["before_wait"]["evaluation_window"]["remaining_seconds"] <= 540
        assert view["before_wait"]["while_evaluating"]["device_work"] == "blocked"
    else:
        assert result.keys() == {"event_id", "time"}
    events, invalid = agent_trace.read_events(tmp_path)
    assert not invalid and len(events) == 3 + int(offer)
    assert (tmp_path / "state.json").read_bytes() == before
