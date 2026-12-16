from subprocess import CalledProcessError, CompletedProcess

import agent_measurement
import pytest
from agent_measurement import _measurement_args
from test_agent_optimization import _turn_summary

from inferrsi.apps.cli.arguments import parser
from inferrsi.harness import manager
from inferrsi.harness.executor import candidates


def test_profile_cache_requires_same_round_reference_and_source(tmp_path, monkeypatch):
    state = {"rounds": [], "reference_epoch": 0, "comparison_parent": {"sha256": "original"}}
    monkeypatch.setattr(manager, "read_session_records", lambda _: ({}, state, {}))
    cache, calls = {}, []

    def collect(evidence_id, remaining):
        calls.append(evidence_id)
        return {"snapshot_sha256": state["comparison_parent"]["sha256"], "evidence_id": evidence_id}

    def request():
        return agent_measurement._profile_for_round(tmp_path, cache, collect, 60)["evidence_id"]

    first = request()
    assert request() == first
    state["rounds"].append({"selected": False})
    second = request()
    state["reference_epoch"] += 1
    third = request()
    state["comparison_parent"]["sha256"] = "new"
    fourth = request()
    assert calls == [first, second, third, fourth]
    assert len(set(calls)) == 4


def test_agent_restart_preserves_redacted_diagnoses_without_tool_output(tmp_path, monkeypatch):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Optimize", encoding="utf-8")
    prompts = []

    def turn(command, path, output, *args):
        prompts.append(path.read_text(encoding="utf-8"))
        output.write(b'{"type":"item.completed","item":{"type":"command_execution",'
                     b'"text":"untrusted-output"}}\n')
        output.write(b'{"type":"item.completed","item":{"type":"agent_message",'
                     b'"text":"ruled out layout change private-marker"}}\n')
        return 0

    monkeypatch.setattr(agent_measurement, "_run_agent_turn", turn)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": False, "no_candidate_selected": True, "remaining_search_seconds": 30,
        "round_limit": 4, "allocated_rounds": 0, "completed_rounds": 0,
        "latest_observation": None, "summary": None, "next_action": "round",
    })
    agent_measurement.run_agent(
        ["agent"], prompt, tmp_path / "agent.log", tmp_path, {}, {}, 60,
        ["inferrsi"], tmp_path / "campaign", summarize_turn=_turn_summary,
        private_values=["private-marker"],
    )
    assert len(prompts) == 3
    assert prompts[2].count("ruled out layout change") == 2
    assert "private-marker" not in prompts[2] and "untrusted-output" not in prompts[2]


def test_round_uses_the_checkout_selected_by_pytest(tmp_path):
    project = tmp_path / "vllm-omni checkout"
    request = {"action": "round", "hypothesis": "Remove a copy", "candidate": "/other/checkout"}
    args = parser().parse_args([
        "session", "round", "--directory", str(tmp_path / "campaign"),
        *_measurement_args(request, project),
    ])
    assert args.candidate == project
    assert args.hypothesis == request["hypothesis"]


def test_final_passes_the_search_stop_reason(tmp_path):
    request = {"action": "final", "reason": "The candidate passed the round gate"}
    args = parser().parse_args([
        "session", "final", "--directory", str(tmp_path / "campaign"),
        *_measurement_args(request, tmp_path),
    ])
    assert args.reason == request["reason"]


@pytest.mark.parametrize("request_data", [
    {"action": "round", "hypothesis": " "},
    {"action": "final"},
    {"action": "final", "reason": " "},
])
def test_relay_rejects_missing_measurement_declarations(tmp_path, request_data):
    with pytest.raises(ValueError, match="missing declaration"):
        _measurement_args(request_data, tmp_path)


def test_round_budget_exhaustion_logs_retained_baseline(tmp_path, monkeypatch, capsys):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Optimize the project", encoding="utf-8")
    monkeypatch.setattr(agent_measurement, "_run_agent_turn", lambda *args: 0)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": True, "no_candidate_selected": True,
        "round_limit": 4, "allocated_rounds": 4, "completed_rounds": 4,
        "best": {"kind": "baseline"},
    })
    summary, initiators = agent_measurement.run_agent(
        ["agent"], prompt, tmp_path / "agent.log", tmp_path,
        {}, {}, 60, ["inferrsi"], tmp_path / "campaign",
    )
    assert "round budget exhausted" in summary
    assert "4 completed, 4/4 allocated" in summary
    assert "Selected code: baseline" in summary
    assert initiators == {}
    assert summary in capsys.readouterr().out


def test_final_retest_provenance_retains_original_initiator(tmp_path, monkeypatch):
    initiators = {}
    attempts = [{"kind": "final", "attempt_id": "first"}]
    monkeypatch.setattr(manager, "read_session_records",
                        lambda _: ({}, {"attempts": attempts}, {}))
    agent_measurement._record_final_initiator(initiators, tmp_path, "agent")
    attempts.append({"kind": "final", "attempt_id": "second"})
    agent_measurement._record_final_initiator(initiators, tmp_path, "pytest_fallback")
    assert initiators == {"first": "agent", "second": "pytest_fallback"}


@pytest.mark.parametrize("exit_code", [0, 2])
def test_run_agent_binds_pytest_fallback_to_final_attempt(
    tmp_path, monkeypatch, capsys, exit_code,
):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Optimize the project", encoding="utf-8")
    monkeypatch.setattr(agent_measurement, "_run_agent_turn", lambda *args: 0)
    monkeypatch.setattr(agent_measurement, "_session_status", lambda *args: {
        "state": "active", "blocked_action": None, "remaining_seconds": 60,
        "can_finalize": True, "no_candidate_selected": False,
        "round_limit": 4, "allocated_rounds": 1,
    })
    calls = []

    def finalize(command, **kwargs):
        calls.append(command)
        return CompletedProcess(command, exit_code, "warning: non-JSON output\n", "diagnostic\n")

    monkeypatch.setattr(agent_measurement.subprocess, "run", finalize)
    attempts = [{"kind": "final", "attempt_id": "verified"}] if not exit_code else []
    monkeypatch.setattr(manager, "read_session_records",
                        lambda _: ({}, {"attempts": attempts}, {}))
    args = (
        ["agent"], prompt, tmp_path / "agent.log", tmp_path,
        {}, {}, 60, ["inferrsi"], tmp_path / "campaign",
    )
    if exit_code:
        with pytest.raises(CalledProcessError) as error:
            agent_measurement.run_agent(*args)
        assert error.value.returncode == exit_code
        assert "Pytest fallback final retest failed." in capsys.readouterr().out
    else:
        summary, initiators = agent_measurement.run_agent(*args)
        assert summary is None
        assert initiators == {"verified": "pytest_fallback"}
    assert calls[0][:3] == ["inferrsi", "session", "final"]


@pytest.mark.parametrize("parent_kind", ["baseline", "candidate"])
def test_nightly_rejects_unchanged_source_in_frozen_scope(tmp_path, monkeypatch, parent_kind):
    engine = tmp_path / "engine.py"
    engine.write_text("version = 1", encoding="utf-8")
    includes = ["engine.py"]
    parent = {"kind": parent_kind, "sha256": candidates.identity(tmp_path, includes)}
    monkeypatch.setattr(
        manager, "read_session_records",
        lambda _: ({"candidate_includes": includes}, {"comparison_parent": parent}, {}),
    )
    (tmp_path / "notes.txt").write_text("Outside frozen scope", encoding="utf-8")
    assert agent_measurement._unchanged_candidate(tmp_path / "campaign", tmp_path)

    engine.write_text("version = 2", encoding="utf-8")
    assert not agent_measurement._unchanged_candidate(tmp_path / "campaign", tmp_path)
