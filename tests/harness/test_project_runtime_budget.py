"""Budgets include performance, complete quality, preflight and an independent final."""

import json
from copy import deepcopy

import pytest

from inferrsi.harness.evaluator import project_runtime as runtime
from inferrsi.harness.evaluator.project import project_side_steps, project_steps
from tests.harness.test_sequential_project import one_shot  # noqa: F401


def plan(comparison="abba", mode="up_to"):
    return {"comparison": {"protocol": comparison}, "round_mode": mode, "round_limit": 3,
            "max_seconds": 200, "evaluation_timeout_seconds": 50,
            "final_reserve_seconds": 50,
            "evaluation_settings": {"warmups": 1, "repetitions": 2,
                "quality_order": "after_performance", "measure_command": ["measure"],
                "quality_command": ["quality"], "runtime_contract": {
                    "preflight_command": ["preflight"], "budget": {
                        "measurement_seconds": 3, "preflight_seconds": 2, "quality_seconds": 15}}}}


@pytest.mark.parametrize("order", ["after_performance", "after_performance_pass"])
def test_preflight_precedes_performance_without_moving_quality_earlier(order):
    settings = plan()["evaluation_settings"]
    settings["quality_order"] = order
    for steps in (project_steps(settings), project_side_steps(settings, "baseline"),
                  project_side_steps(settings, "candidate")):
        assert steps[0]["phase"] == "preflight"
        assert steps[1]["phase"] == "warmup"
        assert steps[-1]["phase"] == "quality"


@pytest.mark.parametrize("order,run_quality", [
    ("after_performance", True), ("after_performance_pass", False),
])
def test_sequential_performance_miss_respects_frozen_order(one_shot, order, run_quality):  # noqa: F811
    from inferrsi.harness import manager

    c = one_shot
    c.start(quality_order=order)
    c.run(manager.BaselineSession)
    c.diagnose()
    attempt = c.submit("slower", 9)["latest_observation"]
    assert attempt["assessment"]["reason"] == "performance_gate_not_met"
    assert c.events("quality") == (["A", "slower"] if run_quality else ["A"])
    assert attempt["assessment"]["quality_passed"] is (True if run_quality else None)
    assert ("quality_skipped" in attempt["execution"]) is not run_quality


@pytest.mark.parametrize("comparison,cost,minimum", [
    ("abba", 50, 100), ("reference_then_candidate", 26, 102),
])
def test_whole_chain_and_final_reserve_are_counted(comparison, cost, minimum):
    value = plan(comparison)
    runtime.validate(value)
    assert value["validation_budget"]["evaluation_seconds"] == cost
    assert value["validation_budget"]["minimum_total_seconds"] == minimum


@pytest.mark.parametrize("field,limit", [
    ("evaluation_timeout_seconds", 49), ("final_reserve_seconds", 49), ("max_seconds", 99),
])
def test_bad_outer_timeout_or_final_or_total_blocks_before_execution(field, limit):
    value = plan()
    value[field] = limit
    with pytest.raises(ValueError, match="complete validation budget"):
        runtime.validate(value)


def test_exact_rounds_and_reference_refresh_cannot_hide_a_second_side():
    value = plan(mode="exact")
    runtime.validate(value)
    assert value["validation_budget"]["minimum_total_seconds"] == 200
    value["max_seconds"] = 199
    with pytest.raises(ValueError):
        runtime.validate(value)
    sequential = plan("reference_then_candidate")
    with pytest.raises(ValueError, match="complete validation"):
        runtime.admit(sequential, 100, sides=2)


def test_runtime_admission_stops_new_search_before_spending_final_time():
    value = plan()
    runtime.admit(value, 50)
    with pytest.raises(ValueError, match="complete validation"):
        runtime.admit(value, 49.99)
    assert runtime.step_limit(value["evaluation_settings"], "quality") == 15
    assert runtime.step_limit(value["evaluation_settings"], "measurement") == 3


def test_legacy_settings_retain_their_frozen_execution_shape():
    value = plan()
    value["evaluation_settings"].pop("runtime_contract")
    before = deepcopy(value)
    runtime.validate(value)
    runtime.admit(value, 0)
    assert value == before
    assert project_steps(value["evaluation_settings"])[0]["phase"] == "warmup"


@pytest.mark.parametrize("outer,expected", [(105, 5), (150, 15)])
def test_quality_command_and_supervisor_share_the_earlier_deadline(
    tmp_path, monkeypatch, outer, expected,
):
    from inferrsi.harness.executor import _ordinary
    from inferrsi.harness.executor.trials import external

    monkeypatch.setattr(_ordinary.time, "monotonic", lambda: 100)
    monkeypatch.setattr(_ordinary.time, "time", lambda: 1000)
    monkeypatch.setattr(external, "execute_trial",
                        lambda command, cwd, output, end, *args, **kwargs: (command, end))
    value = dict(plan(), python="python", evaluation_prefix=[])
    step = {"id": "quality-candidate", "phase": "quality",
            "argv": ["quality", "{remaining_seconds}", "{deadline_utc}"]}
    command, end = _ordinary._project_step(
        tmp_path, tmp_path / "execution", value, outer, step, tmp_path, tmp_path,
    )
    assert end == 100 + expected
    assert command == ("quality", str(expected), str(1000 + expected))


def test_profile_command_uses_its_own_replay_deadline(tmp_path, monkeypatch):
    from inferrsi.harness.executor import search_profile

    monkeypatch.setattr(search_profile.time, "monotonic", lambda: 100)
    monkeypatch.setattr(search_profile.time, "time", lambda: 1000)
    value = dict(plan(), python="python", task_source="project", schema_version=4,
                 baseline_path="original", candidate_name="candidate")
    value["evaluation_settings"]["measure_command"] = [
        "measure", "{remaining_seconds}", "{deadline_utc}"]
    (tmp_path / "original").write_text("baseline")
    command, _, _ = search_profile._workload(tmp_path, tmp_path, value, deadline=107)
    assert command == ["measure", "7", "1007"]


def test_sequential_initial_baseline_preflight_precedes_any_measurement(one_shot):  # noqa: F811
    from inferrsi.harness import manager

    c = one_shot
    protocol = c.root.parent / "protocol"
    (protocol / "preflight.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({'qualified':False}))\n")
    quality = ["{python}", "{protocol}/evaluate.py", "quality", "{candidate}", "{result}"]
    (protocol / "project-runtime.json").write_text(json.dumps({
        "schema_version": 1, "quality_command": quality,
        "preflight_command": ["{python}", "{protocol}/preflight.py", "{result}"],
        "budget": {"measurement_seconds": 3, "preflight_seconds": 3, "quality_seconds": 3}}))
    c.start(quality_order="after_performance")
    result = c.run(manager.BaselineSession)
    assert result["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"
    assert result["latest_observation"]["assessment"]["reason"] == "quality_preflight_rejected"
    assert not (c.root.parent / "timeline.jsonl").exists()
    assert result["initial_reference"] is None



def _qualified_sequential(c, **options):
    protocol = c.root.parent / "protocol"
    (protocol / "preflight.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({'qualified':True}))\n")
    quality = ["{python}", "{protocol}/evaluate.py", "quality", "{candidate}", "{result}"]
    (protocol / "project-runtime.json").write_text(json.dumps({
        "schema_version": 1, "quality_command": quality,
        "preflight_command": ["{python}", "{protocol}/preflight.py", "{result}"],
        "budget": {"measurement_seconds": 3, "preflight_seconds": 3, "quality_seconds": 3}}))
    c.start(quality_order="after_performance", **options)


def test_refresh_of_unchanged_baseline_only_budgets_one_side(one_shot):  # noqa: F811
    from inferrsi.harness import manager

    c = one_shot
    _qualified_sequential(c, evaluation_timeout_seconds=10)
    c.run(manager.BaselineSession)
    result = c.run(manager.RefreshSessionReferences, drift=True, reason="Recheck baseline")
    assert result["latest_observation"]["assessment"]["verdict"] == "PASS"


def test_sequential_status_does_not_offer_an_unfinishable_final(one_shot, monkeypatch):  # noqa: F811
    from inferrsi.harness import manager
    from inferrsi.harness.manager import _sequential_project as sequential

    c = one_shot
    _qualified_sequential(c)
    c.run(manager.BaselineSession)
    c.diagnose()
    c.submit("B", 12)
    value, state, _ = manager.read_session_records(c.root)
    cost = runtime.required(value)
    monkeypatch.setattr(sequential.time, "time", lambda: state["deadline"] - cost + .1)
    status = sequential._status(c.root, value, state)
    assert not status["can_finalize"]
    assert status["final_block_reason"] == "insufficient_final_validation_budget"
    assert status["next_action"] == "insufficient_final_validation_budget"
    assert status["validation_budget"]["final_seconds"] == cost



def test_invalid_budget_can_be_corrected_at_the_same_session_path(one_shot):  # noqa: F811
    c = one_shot
    with pytest.raises(ValueError, match="complete validation budget"):
        _qualified_sequential(c, evaluation_timeout_seconds=8)
    assert not c.root.exists()
    _qualified_sequential(c, evaluation_timeout_seconds=20)
    assert (c.root / "state.json").is_file()
