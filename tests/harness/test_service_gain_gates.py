"""Synthetic CPU latency rounds through project intake and the service-reuse manager."""

import json

import pytest

from inferrsi.apps.cli import main
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.service_reuse import call, diagnose, settings, submit
from tests.fixtures.service_reuse import campaign as campaign


def start_gain_campaign(
    campaign, threshold_type, parent_gain, approved_min_pct, *, secondary_final=None,
):
    config = settings()
    config["objectives"][0].update(threshold_type=threshold_type, gain_threshold=parent_gain)
    if secondary_final is not None:
        config["objectives"][1]["final_min_improvement_pct"] = secondary_final
    campaign["config"].write_text(json.dumps(config))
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
    primary = plan["evaluation_settings"]["objectives"][0]
    assert (primary["threshold_type"], primary["gain_threshold"]) == (threshold_type, parent_gain)
    assert plan["performance_target"] == {
        "target_kind": "relative_improvement_pct",
        "target_value": 30,
    }
    if threshold_type == "relative_percent":
        assert "candidate_min_improvement_pct" not in plan
    else:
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
