"""Attempt-scoped observations never settle a round or replace its receipt."""

import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli.evaluation_window import estimate
from inferrsi.apps.cli.orchestration import present
from inferrsi.apps.cli.performance_feedback import wait_for_feedback
from inferrsi.apps.cli.plugin import capabilities
from inferrsi.benchmark.qwen_image_feedback import TASK
from inferrsi.harness.analyzer.performance import LatencySample, candidate_impact, latency_feedback
from inferrsi.harness.records import agent_trace
from inferrsi.harness.records.artifact_primitives import digest

ATTEMPT = "b" * 32
PATH = "rounds/round-02/attempt-" + ATTEMPT


def write(root, path, value):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value).encode()
    file.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def observation(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERRSI_AUTONOMOUS", "1")
    spec = {"id": TASK + "-v1", "model": "demo", "revision": "one",
            "measurement": {"metric": "latency_median_s", "min_reduction_pct": 50,
                            "requests": 2, "warmups": 1}}
    spec_hash = write(tmp_path, "frozen/task.json", spec)
    base = PATH + "/measurement/baseline/"
    protocol = {"visible_devices": "device-a", "workload": "test"}
    manifest = [{"size": [1024, 1024], "mode": "RGBA", "seed": seed} for seed in (42, 43)]
    server = {"checkout": "engine", "import": "engine/vllm_omni/__init__.py", "commit": "one",
              "command": ["python", "-m", "serve", "serve", "demo", "--omni", "--host", "localhost",
                          "--port", "8000", "--enforce-eager"]}
    encoding = {"png_level": 6, "output_compression": 33}
    files = {"summary.json": {"latency_median_s": 6, **encoding}, "protocol.json": protocol,
             "manifest.json": manifest, "server.json": server}
    refs = {"performance/" + k: write(tmp_path, base + "performance/" + k, v)
            for k, v in files.items()}
    plan = {"task_source": "benchmark", "task": TASK, "frozen_files": {"task.json": spec_hash},
            "evaluation_settings": {"reference_files": refs}}
    write(tmp_path, "plan.json", plan)
    first = {"path": "rounds/round-01/attempt-" + "a" * 32, "kind": "round",
             "candidate_sha256": "1" * 64,
             "assessment": {"status": "completed", "quality_passed": True, "baseline_s": 6,
                            "candidate_s": 4, "revision": "one", "candidate_sha256": "1" * 64}}
    pending = {"path": PATH, "kind": "round", "candidate_sha256": "2" * 64,
               "started_at": time.time() - 2}
    state = {"schema_version": 1, "plan_digest": digest(plan), "state": "active",
             "rounds": [first], "pending": pending}
    write(tmp_path, "state.json", state)
    out = PATH + "/measurement/ci/performance/"
    raw = {"completed_requests": 2, "failed_requests": 0, "latency_median": 3.4,
           "endpoint": "/v1/images/generations", "task": "t2i", "model": "demo"}
    write(tmp_path, out + "prompts.json", raw)
    write(tmp_path, out + "warmup.json", {**raw, "completed_requests": 1})
    write(tmp_path, out + "protocol.json", {**protocol, "visible_devices": "device-b"})
    write(tmp_path, out + "manifest.json", manifest)
    server["command"][9] = "8001"
    write(tmp_path, out + "server.json", server)
    write(tmp_path, out + "summary.json", {**raw, **encoding, "latency_median_s": 3.4})
    for item, times in ((first, [10, 3.1, 3.3]), (pending, [12, 3.2, 3.3])):
        log = tmp_path / item["path"] / "measurement/ci/performance/server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(f"[OmniTiming] req=r{i} total={t}s engine={t}s stages=[]\n"
                               for i, t in enumerate(times)), encoding="utf-8")
    agent_trace.observe_evaluation_start(tmp_path, ATTEMPT)
    args = SimpleNamespace(session=tmp_path, session_action="status", attempt=ATTEMPT, timeout=0)
    receipt = {"state": "active", "completed_rounds": 1, "round_limit": 8,
               "remaining_search_seconds": 80, "pending": pending, "latest_observation": first,
               "next_action": "recover_existing_attempt_without_relaunch"}
    return args, receipt, state


def test_feedback_cli_observes_once_without_dispatching_wait(observation, monkeypatch, capsys):
    args, receipt, state = observation
    calls = []

    def status(request):
        calls.append((request.session_action, request.attempt))
        return receipt

    monkeypatch.setattr(cli, "_optimization_session", status)
    assert any(a["id"] == "session.feedback" for a in capabilities()["cli_actions"])
    cmd = ["session", "wait", "--until", "feedback", "--session", str(args.session),
           "--attempt", ATTEMPT, "--timeout", "0"]
    assert cli.main(cmd) == 0
    hint = json.loads(capsys.readouterr().out)["agent_guidance"]
    assert hint["progress"] == "provisional"
    before = hint["before_wait"]
    assert before["suggestions"] == ["analyze_locally", "wait_for_original_round"]
    assert before["evaluation_window"]["remaining_seconds"] is None
    assert calls == [("status", ATTEMPT)]
    assert json.loads((args.session / "state.json").read_bytes()) == state
    monkeypatch.delenv("INFERRSI_AUTONOMOUS")
    assert not any(a["id"] == "session.feedback" for a in capabilities().get("cli_actions", []))
    with pytest.raises(SystemExit):
        cli.main(cmd)


def test_wait_for_settlement_when_no_usable_feedback(observation, monkeypatch):
    args, receipt, state = observation
    write(args.session, PATH + "/measurement/ci/performance/manifest.json", [{}])
    view, code = wait_for_feedback(args, lambda _: receipt)
    assert code == 124 and view["authoritative"] is False
    args.timeout = 10

    def settle(seconds):
        assert 0 < seconds <= 1 and state["pending"]
        record = state["pending"]
        state["rounds"].append(record)
        state["pending"] = None
        write(args.session, "state.json", state)
        receipt.update(pending=None, completed_rounds=2, latest_observation=record)

    monkeypatch.setattr(time, "sleep", settle)
    (args.session / PATH / "measurement/ci/performance/summary.json").unlink()
    view, code = wait_for_feedback(args, lambda _: receipt)
    assert code == 0 and view.get("receipt", view)["pending"] is None
    assert "performance_analysis" not in view.get("agent_guidance", {})


@pytest.mark.parametrize("failure", ["stale", "missing", "async", "timeout", "switched"])
def test_wait_refuses_ambiguous_attempts(observation, failure):
    args, receipt, state = observation
    if failure == "async":
        state["pending"]["async_round"] = True
        write(args.session, "state.json", state)
    elif failure == "timeout":
        args.timeout = float("nan")
    elif failure == "switched":
        receipt["pending"] = state["rounds"][0]
    else:
        args.attempt = "a" * 32 if failure == "stale" else None
    with pytest.raises(ValueError):
        wait_for_feedback(args, lambda _: receipt)


def test_estimate_uses_paired_same_clock_feedback_or_runtime(observation):
    args, receipt, state = observation
    first = state["rounds"][0]
    first.update(started_at=1, elapsed_seconds=600,
                 execution={"status": "completed", "elapsed_seconds": 600})
    first["assessment"]["verdict"] = "FAIL"
    write(args.session, "state.json", state)
    before = present(args, receipt)["agent_guidance"]["before_wait"]
    window = before["evaluation_window"]
    assert window["remaining_source"] == "runtime_minus_elapsed"
    assert 0 < window["remaining_seconds"] < 600
    events, _ = agent_trace.read_events(args.session)
    start, preview = events
    old = {**start, "attempt_id": "a" * 32, "time": "1970-01-01T01:00:00+00:00"}
    signal = {**preview, "attempt_id": "a" * 32, "time": "1970-01-01T01:06:00+00:00"}
    end = {**signal, "action": "round", "suggestions": [], "time": "1970-01-01T01:10:00+00:00"}
    events.extend([old, signal, end])
    window = estimate(state, events, ATTEMPT, preview=True)
    assert window["remaining_seconds"] == 240 and window["remaining_sample_count"] == 1
    assert window["remaining_range_seconds"] == [240, 240]
    what_if = {**signal, "action": "candidate_impact"}
    assert estimate(state, [*events, what_if], ATTEMPT, preview=True) == window
    for bad in ([*events, signal], [*events[:-1], {**end, "clock_id": "9" * 32}]):
        assert estimate(state, bad, ATTEMPT, preview=True)["remaining_source"] == (
            "runtime_minus_elapsed")


def test_early_feedback_is_read_only_and_separate_from_settlement(observation):
    args, receipt, state = observation
    original = (args.session / "state.json").read_bytes()
    response = present(args, receipt)
    assert response["receipt"] is receipt
    hint = response["agent_guidance"]
    assert hint["attempt_id"] == ATTEMPT and hint["authoritative"] is False
    assert hint["verdict"] is None
    assert hint["before_wait"]["while_evaluating"]["device_work"] == "blocked"
    info = hint["performance_analysis"]
    assert info["phase"] == "provisional" and info["quality"] == "pending"
    assert info["target_ms"] == 3000 and info["remaining_gap_ms"] == 400
    assert info["engine_above_target_ms"] == 250
    assert info["target_budget"] == {
        "required_reduction_pct": 11.76, "change_pattern": "residual_down_engine_up",
        "residual_only_sufficient": False, "engine_reduction_pct_if_residual_fixed": 12.31}
    assert "investigate_engine_critical_path" in hint["suggestions"]
    assert "check_attribution_before_editing" in hint["suggestions"]
    assert info["change_since_previous_ms"] == {
        "end_to_end": -600, "engine": 50, "residual": -650}
    assert info["residual_attribution"] == "unknown"
    assert (args.session / "state.json").read_bytes() == original
    events, invalid = agent_trace.read_events(args.session)
    assert not invalid and "await_quality_before_adoption" in events[-1]["suggestions"]
    settled = {**state["pending"], "assessment": {
        **state["rounds"][0]["assessment"], "candidate_s": 3.5, "candidate_sha256": "2" * 64}}
    state["rounds"].append(settled)
    state["pending"] = None
    write(args.session, "state.json", state)
    assert "performance_analysis" not in present(args, receipt)["agent_guidance"]
    receipt.update(completed_rounds=2, pending=None, latest_observation=settled,
                   next_action="edit_candidate_and_submit_round")
    args.session_action, args.attempt = "round", None
    result = present(args, receipt)["agent_guidance"]["performance_analysis"]
    assert result["phase"] == "settled" and result["remaining_gap_ms"] == 500
    args.session_action, args.attempt = "status", ATTEMPT
    args.candidate_impact_ms = [200, 50]
    view = present(args, receipt)["agent_guidance"]
    assert view["candidate_impact"]["remaining_gap_ms"] == 350
    assert view["performance_analysis"]["remaining_gap_ms"] == 500
    settled["assessment"]["quality_passed"] = False
    write(args.session, "state.json", state)
    hint = present(args, receipt)["agent_guidance"]
    assert "investigate_quality_before_speed" in hint["suggestions"]
    assert "performance_analysis" not in hint
    assert "candidate_impact" not in hint


@pytest.mark.parametrize("failure", [
    "missing", "stale", "duplicate", "partial", "reference", "workload", "ordinary", "blocked",
])
def test_invalid_previews_leave_normal_responses(observation, failure, monkeypatch):
    args, receipt, _ = observation
    if failure == "missing":
        args.attempt = None
    elif failure == "stale":
        args.attempt = "a" * 32
    elif failure == "duplicate":
        agent_trace.observe_evaluation_start(args.session, ATTEMPT)
    elif failure == "partial":
        (args.session / PATH / "measurement/ci/performance/summary.json").write_bytes(b"{")
    elif failure == "reference":
        write(args.session, PATH + "/measurement/baseline/performance/summary.json",
              {"latency_median_s": 8})
    elif failure == "workload":
        write(args.session, PATH + "/measurement/ci/performance/protocol.json", {})
    elif failure == "blocked":
        receipt["cleanup_unconfirmed"] = True
    else:
        monkeypatch.delenv("INFERRSI_AUTONOMOUS")
        for flag in ("INFERRSI_AGENT_GUIDANCE", "INFERRSI_AGENT_TRACE"):
            monkeypatch.delenv(flag, raising=False)
        assert present(args, receipt) is receipt
    assert "performance_analysis" not in present(args, receipt).get("agent_guidance", {})


@pytest.mark.parametrize(("file", "field", "value"), [
    ("manifest", "size", [512, 1024]), ("manifest", "mode", "RGB"), ("manifest", "seed", 42),
    ("summary", "png_level", 0), ("summary", "output_compression", 1),
    ("server", "commit", "other"), ("server", "import", "elsewhere"),
    ("server", "command", ["python"] * 9 + ["8001"]),
])
def test_different_performance_workload_has_no_preview(observation, file, field, value):
    args, receipt, _ = observation
    path = args.session / PATH / "measurement/ci/performance" / (file + ".json")
    data = json.loads(path.read_bytes())
    row = data[1] if file == "manifest" else data
    row[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    result = present(args, receipt)
    assert result["receipt"] == receipt
    assert "performance_analysis" not in result["agent_guidance"]


def test_missing_timing_has_no_inferred_engine_cost(observation):
    args, receipt, _ = observation
    (args.session / PATH / "measurement/ci/performance/server.log").write_bytes(b"[OmniTiming]")
    info = present(args, receipt)["agent_guidance"]["performance_analysis"]
    assert info["history"][-1] == {"round": 2, "end_to_end_ms": 3400}
    assert "residual_share_pct" not in info
    assert "engine_above_target_ms" not in info
    assert "residual_only_sufficient" not in info["target_budget"]


def test_owner_scenario_is_attempt_bound_and_separate_from_measurement(
        observation, monkeypatch, capsys):
    args, receipt, _ = observation
    monkeypatch.setattr(cli, "_optimization_session", lambda _: receipt)
    original = (args.session / "state.json").read_bytes()
    cmd = ["session", "status", "--session", str(args.session), "--candidate-impact-ms",
           "500", "150"]
    with pytest.raises(SystemExit):
        cli.main(cmd)
    capsys.readouterr()
    assert cli.main([*cmd, "--attempt", ATTEMPT]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["receipt"] == receipt
    hint = response["agent_guidance"]
    assert hint["candidate_impact"] == {
        "basis": "owner_estimate", "base_round": 2, "saving_ms": 500, "extra_cost_ms": 150,
        "net_saving_ms": 350, "projected_latency_ms": 3050, "remaining_gap_ms": 50}
    assert hint["performance_analysis"]["remaining_gap_ms"] == 400
    assert hint["authoritative"] is False and hint["verdict"] is None
    events, invalid = agent_trace.read_events(args.session)
    assert not invalid and events[-1]["action"] == "candidate_impact"
    assert (args.session / "state.json").read_bytes() == original
    assert cli.main([*cmd, "--attempt", "f" * 32]) == 0
    assert "candidate_impact" not in json.loads(capsys.readouterr().out)["agent_guidance"]
    for value in ("nan", "-1", "inf"):
        with pytest.raises(SystemExit):
            cli.main([*cmd[:-1], value, "--attempt", ATTEMPT])
    monkeypatch.delenv("INFERRSI_AUTONOMOUS")
    with pytest.raises(SystemExit):
        cli.main([*cmd, "--attempt", ATTEMPT])


def test_last_attempt_keeps_facts_without_inviting_another_submission(observation):
    args, receipt, _ = observation
    receipt["round_limit"] = 2
    hint = present(args, receipt)["agent_guidance"]
    assert hint["performance_analysis"]["remaining_gap_ms"] == 400
    assert "estimate_net_candidate_impact" not in hint["suggestions"]
    assert "investigate_engine_critical_path" not in hint["suggestions"]


def test_budget_allows_unknown_timing_and_costs_larger_than_savings():
    a = LatencySample(1, 4, 2.5)
    b = LatencySample(2, 3.9, 2)
    info = latency_feedback(6, 50, [a, b], provisional=False)
    assert info["target_budget"]["change_pattern"] == "engine_down_residual_up"
    assert info["target_budget"]["residual_only_sufficient"] is True
    assert candidate_impact(info, 20, 25)["projected_latency_ms"] == 3905
    assert candidate_impact(info, 930, 30)["remaining_gap_ms"] == 0
    for value in (True, -1, float("nan"), float("inf"), 4000):
        with pytest.raises(ValueError):
            candidate_impact(info, value, 0)
    hit = latency_feedback(6, 50, [LatencySample(2, 2.5)], provisional=True)
    assert hit["target_budget"] == {"required_reduction_pct": 0, "change_pattern": "unknown"}


def test_valid_goals_and_nonfinite_results():
    result = latency_feedback(5, 40, [LatencySample(1, 2)], provisional=False)
    assert result["remaining_gap_ms"] == 0
    for latency in [True, 0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            latency_feedback(5, 40, [LatencySample(1, latency)], provisional=True)
