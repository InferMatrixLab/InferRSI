"""CPU regressions for optional, read-only component discovery and guidance."""

import json
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli.orchestration import guidance, present
from inferrsi.harness.records import agent_trace

_PLAN = {"task_source": "project", "knowledge_allowed": True, "diagnosis_required": True,
         "box_round": True}
_ACTIVE = {"state": "active", "pending": None, "diagnosis": {"id": "one"},
           "next_action": "edit_candidate_and_submit_round", "completed_rounds": 1,
           "round_limit": 3, "remaining_search_seconds": 60, "evaluation_mode": "service_reuse"}
_A, _B = "a" * 32, "b" * 32


@pytest.mark.parametrize("missing", [
    "INFERRSI_AGENT_TASK_DELEGATION", "INFERRSI_AGENT_ISOLATED",
    "INFERRSI_AGENT_TRACE", "INFERRSI_AGENT_GUIDANCE", None,
])
def test_benchmark_research_requires_frozen_scope_and_live_host(tmp_path, monkeypatch, missing):
    for key in ("INFERRSI_AGENT_TASK_DELEGATION", "INFERRSI_AGENT_ISOLATED",
                "INFERRSI_AGENT_TRACE", "INFERRSI_AGENT_GUIDANCE"):
        monkeypatch.setenv(key, "0" if key == missing else "1")

    def before(**settings):
        plan = {**_PLAN, "task_source": "benchmark", **settings}
        receipt = {**_ACTIVE, "evaluation_mode": "abba"}
        return guidance(tmp_path, "status", receipt, plan)["before_wait"]

    for override in ({}, {"research_subagents": 1},
                     {"research_subagents": True, "grading_job": "bound"},
                     {"research_subagents": True, "service_lifetime": {"scope": "attempt"}}):
        assert before(**override)["delegation_allowed"] is False
        assert "delegation" not in before(**override)
    for knowledge in (False, True):
        info = before(research_subagents=True, knowledge_allowed=knowledge)
        assert info["delegation_allowed"] is (missing is None)
        assert info["while_evaluating"]["device_work"] == "blocked"
        if missing:
            assert "delegation" not in info
        else:
            roles = ["performance_analysis"] + (["knowledge_research"] if knowledge else [])
            assert info["delegation"] == {
                "scope": "read_only_research", "tasks": roles, "inputs": "delivered_only",
                "may_delegate_again": False, "owner_only": ["edit", "cite", "submit", "finalize"],
            }


@pytest.mark.parametrize("source,grant,isolation,offer", [
    ("benchmark", "1", "1", False), ("project", "", "1", False),
    ("project", "1", "", False), ("project", "1", "1", True),
])
def test_only_authorized_projects_can_offer_subtasks(
    tmp_path, monkeypatch, source, grant, isolation, offer,
):
    monkeypatch.setenv("INFERRSI_AGENT_TASK_DELEGATION", grant)
    monkeypatch.setenv("INFERRSI_AGENT_ISOLATED", isolation)
    plan = {**_PLAN, "task_source": source, "knowledge_allowed": False}
    hint = guidance(tmp_path, "status", _ACTIVE, plan)
    before = hint["before_wait"]
    assert before["delegation_allowed"] is offer
    assert set(before) == {"delegation_allowed", "while_evaluating"}
    assert before["while_evaluating"]["materials"] == "target_and_run_only"
    assert before["while_evaluating"]["managed_find_read"] == "blocked"
    assert before["while_evaluating"]["new_indexer_ticket"] == "blocked"
    assert not any("find" in code for code in hint["suggestions"])
    assert "knowledge" not in hint
    assert hint["device_availability"] == "unknown"
    allowed = {**plan, "knowledge_allowed": True}
    assert "knowledge" not in guidance(tmp_path, "status", _ACTIVE, allowed)
    view = guidance(tmp_path, "status", {**_ACTIVE, "evaluation_mode": "abba"}, allowed)
    knowledge = view["knowledge"]
    assert knowledge["scope"] == "session"
    assert knowledge["actions"] == ["knowledge.directory"]
    assert set(knowledge) == {"scope", "actions"}
    assert "query" not in knowledge and "knowledge_available" in view["suggestions"]
    assert view["before_wait"]["while_evaluating"]["managed_find_read"] == "blocked"


@pytest.mark.parametrize("change", [
    {"diagnosis": None, "next_action": "record_bottleneck_diagnosis"},
    {"pending": {"kind": "round"}}, {"state": "blocked"}, {"remaining_search_seconds": 0},
    {"state": "completed"}, {"completed_rounds": 8, "round_limit": 8},
])
def test_no_knowledge_offer_outside_active_search(tmp_path, change):
    hint = guidance(tmp_path, "status", {**_ACTIVE, "evaluation_mode": "abba", **change}, _PLAN)
    assert "knowledge" not in (hint or {})
    assert "knowledge_available" not in (hint or {}).get("suggestions", [])


@pytest.mark.parametrize("progress,expected", [
    (_A, _B), (None, _B), (_B, _A), (_B, None), (None, None),
])
def test_unbound_or_stale_progress_is_unknown(tmp_path, progress, expected):
    view = {**_ACTIVE, "pending": {"async_round": True, "attempt_id": _B},
            "progress": {"attempt_id": progress, "authoritative": False, "verdict": None,
                         "clock": "time.time", "schema_version": 1}}
    hint = guidance(tmp_path, "status", view, _PLAN, expected)
    assert hint["progress"] == "unknown" and "wait" not in hint and "before_wait" not in hint
    assert hint["device_availability"] == "unknown"


def test_progress_must_match_round_and_stage(tmp_path):
    progress = {"attempt_id": _B, "round_number": 2, "stage": "measured",
                "schema_version": 1, "clock": "time.time", "authoritative": False, "verdict": None}
    view = {**_ACTIVE, "pending": {"async_round": True, "attempt_id": _B, "round_number": 2},
            "progress": progress}
    hint = guidance(tmp_path, "status", view, _PLAN, _B)
    assert hint["progress"] == "provisional" and hint["stage"] == "measured"
    assert hint["wait"] == f"session wait --attempt {_B} --until settled"
    for change in ({"stage": "bad"}, {"round_number": 1}, {"clock": "monotonic"},
                   {"authoritative": True}, {"verdict": "PASS"}):
        receipt = {**view, "progress": {**progress, **change}}
        assert guidance(tmp_path, "status", receipt, _PLAN, _B)["progress"] == "unknown"


def test_box_before_and_after_submission(tmp_path):
    assert "--async" in guidance(tmp_path, "status", _ACTIVE, _PLAN)["round"]
    multi = {**_PLAN, "candidate_static_check": True, "candidate_pre_check": "multistage"}
    hint = guidance(tmp_path, "status", _ACTIVE, multi)
    assert "--async" in hint["round"]
    assert "S4" in hint["before_wait"]["multistage"]
    for change in ({"candidate_static_check": True}, {"candidate_pre_check": "l1"},
                   {"box_round": False}):
        assert "--async" not in guidance(tmp_path, "status", _ACTIVE, {**_PLAN, **change})["round"]
    receipt = {"status": "submitted", "attempt_id": _B, "snapshot_committed": True,
               "authoritative": False, "verdict": None}
    hint = guidance(tmp_path, "round", receipt, _PLAN)
    assert hint["wait"] == f"session wait --attempt {_B} --until settled"
    assert hint["before_wait"]["while_evaluating"]["submitted_files"] == "read_only"
    assert "verdict" not in hint and "authoritative" not in hint


def test_never_guess_profile_comparability(tmp_path, monkeypatch):
    from inferrsi.harness import records
    from inferrsi.harness.analyzer import profile_diagnostics

    (tmp_path / "profile-evidence").mkdir()
    view = {**_ACTIVE, "latest_observation": {"profiling": {"capture_id": "first"}}}
    monkeypatch.setattr(records, "load_profile_receipt", lambda root, key: key)
    monkeypatch.setattr("inferrsi.harness.analyzer.replay_profile", lambda root, capture: None)
    hint = guidance(tmp_path, "status", view, _PLAN)
    assert "summarize_profile" in hint["suggestions"]
    assert "profile-evidence/receipt+raw" in hint["sources"]
    manifest = tmp_path / "profile-evidence/comparison.json"
    manifest.write_text("{}", encoding="utf-8")
    assert "compare_profiles" not in guidance(tmp_path, "status", view, _PLAN)["suggestions"]

    manifest.write_text(json.dumps({"candidate": [{"capture_id": "first"}]}))

    def replay(*args, **kwargs):
        return {"evidence": {"status": status}}

    monkeypatch.setattr(profile_diagnostics, "compare_manifest", replay)
    status = "unavailable"
    assert "compare_profiles" not in guidance(tmp_path, "status", view, _PLAN)["suggestions"]
    status = "available"
    assert "compare_profiles" in guidance(tmp_path, "status", view, _PLAN)["suggestions"]
    manifest.write_text(json.dumps({"candidate": [{"capture_id": "stale"}]}))
    assert "compare_profiles" not in guidance(tmp_path, "status", view, _PLAN)["suggestions"]
    view["pending"] = {"kind": "round"}
    assert "compare_profiles" not in guidance(tmp_path, "status", view, _PLAN)["suggestions"]


def test_guidance_and_observer_failure_never_mutate_receipts(tmp_path, monkeypatch):
    args = SimpleNamespace(session=tmp_path, session_action="status")
    (tmp_path / "plan.json").write_text(json.dumps(_PLAN))
    (tmp_path / "state.json").write_text("{}")
    receipt = dict(_ACTIVE, best={"id": 1}, remaining_search_seconds=90, verdict=None,
                   evaluation_mode="abba")
    snapshot = json.dumps(receipt)
    for value in ["", "2", "yes"]:
        monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", value)
        monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
        assert present(args, receipt) is receipt
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    assert present(args, {"state": "completed"}) == {"state": "completed"}
    result = present(args, receipt)
    assert result["receipt"] is receipt
    assert result["agent_guidance"]["schema_version"] == 1
    events, invalid = agent_trace.read_events(tmp_path)
    assert invalid == 0 and events[0]["type"] == "guidance"
    assert "knowledge_available" in events[0]["suggestions"]
    (tmp_path / agent_trace.FILENAME).write_bytes(b'{"partial":')
    assert present(args, receipt)["receipt"] is receipt

    def broken(*a, **kw):
        raise OSError("full")
    monkeypatch.setattr(agent_trace, "record_event", broken)
    assert present(args, receipt)["receipt"] is receipt
    assert json.dumps(receipt) == snapshot


def test_observer_opt_in_failure_preserves_completed_receipt(tmp_path, monkeypatch):
    from inferrsi.apps.cli.orchestration import present_work_end

    def broken():
        raise OSError("unavailable")

    monkeypatch.setattr(agent_trace, "enabled", broken)
    receipt = {"event_id": _A}
    agent_trace.observe_guidance(tmp_path, "status", {"schema_version": 1, "sources": ["plan"]})
    assert present(SimpleNamespace(session=tmp_path, session_action="status"), receipt) is receipt
    assert present_work_end(tmp_path, {}, receipt) is receipt
    assert not (tmp_path / agent_trace.FILENAME).exists()


@pytest.mark.parametrize("mode", [
    "default", "guidance_only", "trace_error", "guidance_error", "renderer_error", "closed_stderr",
])
def test_cli_status_keeps_completed_result_on_guidance_error(tmp_path, monkeypatch, capsys, mode):
    from io import StringIO

    from inferrsi.apps import cli
    from inferrsi.apps.cli import guidance, plugin

    (tmp_path / "plan.json").write_text(json.dumps(_PLAN), encoding="utf-8")
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "0" if mode == "default" else "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1" if mode == "trace_error" else "0")
    receipt = {"state": "needs_baseline", "exit_code": 0}
    calls = []

    def unavailable(*args):
        raise OSError("private error details")

    def complete(args):
        calls.append(args.session_action)
        if mode == "trace_error":
            monkeypatch.setattr(agent_trace, "enabled", unavailable)
        elif mode == "guidance_error":
            monkeypatch.setattr(plugin, "components_enabled", unavailable)
        elif mode in ("renderer_error", "closed_stderr"):
            monkeypatch.setattr(guidance, "present", unavailable)
            if mode == "closed_stderr":
                stream = StringIO()
                stream.close()
                monkeypatch.setattr(cli.sys, "stderr", stream)
        return dict(receipt)

    monkeypatch.setattr(cli, "_optimization_session", complete)
    assert cli.main(["session", "status", "--session", str(tmp_path)]) == 0
    assert calls == ["status"]
    output, errors = capsys.readouterr()
    if mode in ("trace_error", "guidance_error", "renderer_error"):
        assert errors == "InferRSI: guidance unavailable. Session outcome preserved.\n"
    else:
        assert errors == ""
    if mode == "guidance_only":
        view = json.loads(output)
        assert view["receipt"] == receipt
        assert view["agent_guidance"]["suggestions"] == ["establish_baseline"]
    else:
        assert output == json.dumps(receipt, indent=2) + "\n"
    assert not (tmp_path / agent_trace.FILENAME).exists()
