"""Synthetic CPU latency rounds through project intake and the service-reuse manager."""

import json
from pathlib import Path

import pytest

from inferrsi.apps.cli import main, task_intake
from inferrsi.harness.evaluator.service_evidence import evaluation_reason
from tests.fixtures.campaign_intake import approved_start, write_start_record
from tests.fixtures.service_reuse import call, diagnose, settings, submit
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.target_review import calibrated_start


def start_gain_campaign(
    campaign, threshold_type, parent_gain, approved_min_pct, *, secondary_final=None,
):
    config = settings()
    config["objectives"][0].update(threshold_type=threshold_type, gain_threshold=parent_gain)
    if secondary_final is not None:
        config["objectives"][1]["final_min_improvement_pct"] = secondary_final
    config["reference_guard"] = {"max_rounds_without_refresh": 8}
    campaign["config"].write_text(json.dumps(config))
    mode = campaign["start"].index("--evaluation-mode")
    del campaign["start"][mode : mode + 2]
    args = approved_start(
        campaign["start"],
        overrides={
            "protocol.target_kind": "relative_improvement_pct",
            "protocol.target_value": 30,
            "acceptance.min_improvement_pct": approved_min_pct,
        },
    )
    assert main(args) == 0
    campaign["capsys"].readouterr()

    plan = json.loads((campaign["root"] / "plan.json").read_text())
    gate, _ = task_intake.campaign_gate(Path(args[-1]))
    brief = gate["task_brief"]
    approved = brief["campaign_launch"]
    assert "Independent final retest" in brief["performance_target"]
    assert "30% over the pinned baseline" in brief["performance_target"]
    unit = "%" if threshold_type == "relative_percent" else "ms"
    expected_gain = f"a: {parent_gain} {unit} improvement over the current comparison parent"
    assert expected_gain in brief["candidate_gains"]
    assert approved["performance_target"] == plan["performance_target"]
    primary = plan["evaluation_settings"]["objectives"][0]
    assert (primary["threshold_type"], primary["gain_threshold"]) == (threshold_type, parent_gain)
    assert plan["performance_target"] == {
        "target_kind": "relative_improvement_pct",
        "target_value": 30,
    }
    lines = task_intake.render(gate).splitlines()
    required = [line for line in lines if line.startswith("Required for final retest:")]
    if secondary_final is None:
        assert required == []
    else:
        assert required == [
            f"Required for final retest: b (latency): improve by at least {secondary_final}% "
            "over the pinned baseline"
        ]
    if threshold_type == "relative_percent":
        assert not any(line.startswith("Additional candidate prefilter") for line in lines)
        assert "candidate_min_improvement_pct" not in approved
        assert "candidate_min_improvement_pct" not in plan
    else:
        assert (
            f"Additional candidate prefilter: a (latency): at least {approved_min_pct}% "
            "improvement over the initial reference before quality evaluation"
        ) in lines
        assert approved["candidate_min_improvement_pct"] == approved_min_pct
        assert plan["candidate_min_improvement_pct"] == approved_min_pct

    baseline = call(campaign, "baseline")["best"]
    assert baseline["measurements"]["values"]["a"] == 100
    diagnose(campaign)
    return baseline


@pytest.mark.parametrize(
    ("threshold_type", "parent_gain", "approved_min_pct", "parent_rejects", "candidate_rejects"),
    [
        pytest.param("relative_percent", 30, 30, {85, 67}, set(), id="30-percent-parent"),
        pytest.param("relative_percent", 1, 1, set(), set(), id="1-percent-parent"),
        pytest.param("absolute", 1, 30, set(), {85}, id="1-ms-parent-and-30-percent-candidate"),
    ],
)
def test_published_service_gates_across_synthetic_rounds(
    campaign, threshold_type, parent_gain, approved_min_pct, parent_rejects, candidate_rejects
):
    baseline = start_gain_campaign(campaign, threshold_type, parent_gain, approved_min_pct)
    best_id = baseline["attempt_id"]
    for latency in (85, 69, 67):
        result = submit(campaign, a=latency)
        attempt = result["latest_observation"]
        gate = attempt["assessment"]["performance"]
        assert attempt["parent"]["attempt_id"] == best_id
        assert gate["metrics"]["a"]["gain_passed"] is (latency not in parent_rejects)
        reaches_quality = latency not in parent_rejects and latency not in candidate_rejects
        assert gate["passed"] is reaches_quality
        quality = campaign["root"] / attempt["path"] / "execution/quality/result.json"
        assert quality.is_file() is reaches_quality
        assert attempt["selected"] is reaches_quality
        if reaches_quality:
            best_id = attempt["attempt_id"]
        assert result["best"]["attempt_id"] == result["comparison_parent"]["attempt_id"] == best_id
        assert result["initial_reference"]["attempt_id"] == baseline["attempt_id"]


@pytest.mark.parametrize(
    ("candidate_latencies", "expected_verdict"),
    [
        pytest.param((85,), "FAIL", id="85-ms-below-final-target"),
        pytest.param((85, 69), "PASS", id="69-ms-meets-final-target"),
    ],
)
def test_independent_final_enforces_campaign_target(
    campaign, candidate_latencies, expected_verdict
):
    start_gain_campaign(campaign, "relative_percent", parent_gain=1, approved_min_pct=1)
    for latency in candidate_latencies:
        result = submit(campaign, a=latency)
        candidate = result["latest_observation"]
        assert (campaign["root"] / candidate["path"] / "execution/quality/result.json").is_file()
        assert result["best"]["attempt_id"] == candidate["attempt_id"]

    final = call(campaign, "final", "--reason", "Verify the selected synthetic latency")["final"]
    assessment = final["assessment"]
    gate = assessment["performance"]
    assert gate["metrics"]["a"]["value"] == candidate_latencies[-1]
    assert gate["metrics"]["a"]["gain_passed"]
    assert assessment["verdict"] == expected_verdict
    assert gate["passed"] is (expected_verdict == "PASS")
    if expected_verdict == "FAIL":
        assert gate["reason"] == "final_performance_target_not_met"


@pytest.mark.parametrize(("secondary_latency", "expected"), [(80, "PASS"), (81, "FAIL")])
def test_secondary_final_gate_is_independent_of_search(campaign, secondary_latency, expected):
    start_gain_campaign(campaign, "relative_percent", parent_gain=1, approved_min_pct=1,
                        secondary_final=20)
    result = submit(campaign, a=65, b=secondary_latency)
    assert result["latest_observation"]["selected"]
    final = call(campaign, "final", "--reason", "Check both latency goals")["final"]
    assessment = final["assessment"]
    assert assessment["verdict"] == expected
    assert assessment["performance"]["final_targets"] == {
        "b": {"min_improvement_pct": 20, "passed": expected == "PASS"},
    }


def test_prepare_reports_parent_threshold_conflict_separately_from_final(campaign):
    config = settings()
    config["objectives"][0]["gain_threshold"] = 30
    campaign["config"].write_text(json.dumps(config))
    start = calibrated_start(campaign["start"])
    path = write_start_record(
        start,
        overrides={
            "acceptance.min_improvement_pct": 1,
            "protocol.target_kind": "relative_improvement_pct",
            "protocol.target_value": 30,
        },
    )
    assert main([*start, "--intake", str(path), "--prepare-intake"]) == 2
    blocked = json.loads(campaign["capsys"].readouterr().out)
    assert blocked["conflicts"] == [
        {"field": "acceptance.min_improvement_pct", "approved": 1, "actual": 30}
    ]
    assert "comparison_parent" in blocked["message"]
    assert "protocol.target_value" in blocked["message"]
    assert not campaign["root"].exists()


@pytest.mark.parametrize(
    ("threshold_type", "parent_gain"), [("relative_percent", 30), ("absolute", 1)]
)
def test_legacy_prepared_brief_replays_frozen_gates(campaign, threshold_type, parent_gain):
    config = settings()
    config["objectives"][0].update(threshold_type=threshold_type, gain_threshold=parent_gain)
    campaign["config"].write_text(json.dumps(config))
    start = calibrated_start(campaign["start"])
    path = write_start_record(
        start,
        overrides={
            "acceptance.min_improvement_pct": 30,
            "protocol.target_kind": "relative_improvement_pct",
            "protocol.target_value": 10,
        },
    )
    args = [*start, "--intake", str(path)]
    assert main([*args, "--prepare-intake"]) == 0
    launch = json.loads(campaign["capsys"].readouterr().out)["task_brief"]["campaign_launch"]
    # Earlier intake approved both percentages in conditions, outside campaign_launch.
    del launch["performance_target"]
    launch.pop("candidate_min_improvement_pct", None)
    brief = task_intake.prepare_launch(path, task_intake.read_record(path), launch)["task_brief"]
    assert (
        main(
            [
                "task",
                "intake",
                "answer",
                "--record",
                str(path),
                "--question",
                brief["id"],
                "--value",
                "approve",
                "--json",
            ]
        )
        == 0
    )
    campaign["capsys"].readouterr()
    assert main(args) == 0
    campaign["capsys"].readouterr()
    call(campaign, "baseline")
    diagnose(campaign)
    observation = submit(campaign, a=85)["latest_observation"]
    root = campaign["root"]
    plan = json.loads((root / "plan.json").read_bytes())
    expected_prefilter = 30 if threshold_type == "absolute" else None
    assert plan.get("candidate_min_improvement_pct") == expected_prefilter
    assert plan["performance_target"]["target_value"] == 10
    gain = observation["assessment"]["performance"]["metrics"]["a"]["gain_passed"]
    assert gain is (threshold_type == "absolute")
    assert observation["assessment"]["verdict"] == "FAIL"
    assert not (root / observation["path"] / "execution/quality/result.json").exists()
    record = json.loads((root / observation["path"] / "observation.json").read_bytes())
    assert evaluation_reason(root, plan, record) is None
