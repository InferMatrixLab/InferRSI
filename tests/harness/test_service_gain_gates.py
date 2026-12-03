"""Synthetic CPU latency rounds through project intake and the service-reuse manager."""

import json

import pytest

from inferrsi.apps.cli import main
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.service_reuse import call, diagnose, settings, submit
from tests.fixtures.service_reuse import campaign as campaign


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
    config = settings()
    config["objectives"][0].update(threshold_type=threshold_type, gain_threshold=parent_gain)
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
