"""Decision-time checks for frozen log-latency forecasts and S4 bucket constraints."""

import json
import math
from copy import deepcopy
from statistics import NormalDist

import pytest

from inferrsi.harness.evaluator._s4_matrix import compare_buckets, matrix
from inferrsi.harness.executor.serving.gpu_s1.decision import (
    assess,
    bucket_limit_risk,
    forecast_score,
    measurement_variance,
    noise_floor,
    point_advice,
)

_RATE = dict(
    id="rate",
    threshold_type="relative_percent",
    direction="maximize",
    gain_threshold=5,
    parent_regression_limit=2,
)


def _issued(mean, actual, *, variance=0.01, advice="unknown"):
    return dict(
        mean_log=mean,
        variance=variance,
        calibrated_variance=variance,
        actual_log=actual,
        advice=advice,
    )


def test_measurement_variance_uses_only_received_repetitions_in_log_units():
    assert measurement_variance(None, "rate", 0.01) == 0.01
    assert measurement_variance({"samples": {"rate": [99]}}, "rate", 0.01) == 0.01
    assert measurement_variance({"samples": {"rate": [3, 3]}}, "rate", 0.01) == 0.005
    samples = {"samples": {"rate": [1, math.exp(0.4)]}}
    assert measurement_variance(samples, "rate", 0.01) == pytest.approx(0.04)
    assert noise_floor(0) > 0


def test_cold_start_probabilities_follow_frozen_rate_but_advice_respects_noise():
    for change, advice, p in (
        (0.05, "improvement", "p_improvement"),
        (-0.02, "unknown", "p_regression"),
    ):
        mean = -math.log1p(change)
        result = assess(math.expm1(mean), 0.01, [], _RATE, 0.03)
        assert result[p] == pytest.approx(0.5)
        assert result["advice"] == "unknown"
        assert advice == point_advice(math.expm1(mean), _RATE, 0.03)
        assert result["models"]["M0"]["relative_change"] == pytest.approx(1 / (1 + change) - 1)
        assert result["active_expert"] == "M0"
        assert result["priority_score"] == result["p_improvement"] - result["p_regression"]
        assert set(result["models"]) == {"M0"}
    boundary = -math.log1p(-0.03) + NormalDist().inv_cdf(0.9) * 0.1
    for n in (0, 8, 9):
        history = [_issued(0, 0)] * n
        at = assess(math.expm1(boundary), 0.01, history, _RATE, 0.03)
        below = assess(math.expm1(boundary - 1e-6), 0.01, history, _RATE, 0.03)
        assert at["advice"] == "regression" and below["advice"] == "unknown"
    impossible = assess(math.expm1(2), 0.01, [], dict(_RATE, parent_regression_limit=100), 0)
    assert impossible["p_regression"] == 0 and impossible["advice"] == "unknown"
    json.dumps(impossible, allow_nan=False)


def test_seven_bucket_limits_are_independent_of_primary_gain():
    caps = {req.kind: 5 for req in matrix("mixed")}
    assert len(caps) == 7
    objective = dict(_RATE, bucket_regression_pct=caps)
    parent = {kind: {"e2e": 100} for kind in caps}
    initial = dict(parent, D={"e2e": 90})
    candidate = dict(parent, D={"e2e": 105}, P={"e2e": 106})
    risk = bucket_limit_risk(objective, candidate, parent, initial)
    assert not risk["parent"]["D"] and risk["initial"]["D"]
    assert risk["parent"]["P"] and risk["initial"]["P"]

    def measurement(buckets):
        return {"values": {"rate": 1}, "s4_e2e_ms": {k: v["e2e"] for k, v in buckets.items()}}

    for ref, baseline in (("initial", initial), ("parent", parent)):
        report = compare_buckets(objective, measurement(candidate), measurement(baseline), None)
        assert risk[ref] == {k: not v["limits_passed"] for k, v in report["buckets"].items()}
    assert assess(-0.2, 0.01, [], objective, 0)["advice"] == "improvement"
    del candidate["P"]
    parent["D"]["e2e"] = 0
    risk = bucket_limit_risk(objective, candidate, parent, None)
    assert risk["parent"]["D"] is risk["parent"]["P"] is None
    assert set(risk["initial"].values()) == {None}


def test_only_past_raw_residuals_set_scale_and_frozen_intervals_determine_scores():
    history = [
        dict(_issued(0, actual), calibrated_variance=0.16)
        for actual in [9.0] + [0.0] * 22 + [0.3, 1.0]
    ]
    snapshot = deepcopy(history)
    result = assess(0, 0.01, history, _RATE, 0)["models"]["M0"]
    assert history == snapshot
    assert result == assess(0, 0.01, history[1:], _RATE, 0)["models"]["M0"]
    # At n=24 the finite-sample 90% order statistic is the second largest residual.
    z = NormalDist().inv_cdf(0.95)
    assert result["conformal_scale"] == pytest.approx(3 / z)
    assert result["calibrated_variance"] == pytest.approx((0.3 / z) ** 2)
    assert result["variance"] == 0.01
    assert result["window"]["n"] == 24 and result["window"]["coverage"] == 23 / 24
    assert result["window"]["direction_error"] is None
    nll, covered = forecast_score(0, 0.16, 0.3)
    assert covered and nll == pytest.approx((math.log(2 * math.pi * 0.16) + 0.3**2 / 0.16) / 2)


@pytest.mark.parametrize("mean,direction", [(-0.06, "improvement"), (0.06, "regression")])
def test_symmetric_confidence_gate_and_retest_variance_floor(mean, direction):
    delta = math.expm1(mean)
    history = [_issued(mean, mean)] * 9
    assert assess(delta, 0.01, history[:-1], _RATE, 0)["advice"] == "unknown"
    assert assess(delta, 0.000001, [], _RATE, 0)["advice"] == direction
    result = assess(delta, 0.01, history, _RATE, 0)
    assert result["models"]["M0"]["calibrated_variance"] == 0.01
    assert result["advice"] == "unknown"


@pytest.mark.parametrize(
    "n,hits,reliable", [(1, 0, True), (2, 1, True), (2, 0, False), (6, 4, True), (6, 3, False)]
)
def test_reliability_uses_exact_small_sample_coverage(n, hits, reliable):
    history = [_issued(0, 0 if i < hits else 1) for i in range(n)]
    result = assess(-0.3, 0.01, history, _RATE, 0)
    window = result["models"]["M0"]["window"]
    assert not window["ready"] and window["reliable"] is reliable
    assert result["advice"] == ("improvement" if reliable else "unknown")


@pytest.mark.parametrize("calls,reliable", [(3, True), (5, False)])
def test_direction_reliability_uses_only_issued_calls(calls, reliable):
    history = [_issued(-0.05, 0.05, advice="improvement")] * calls
    history.append(_issued(0, 0))
    window = assess(0, 0.01, history, _RATE, 0)["models"]["M0"]["window"]
    assert window["coverage"] == 1 and window["calls"] == calls
    assert window["direction_error"] == 1 and window["reliable"] is reliable


def test_history_can_suppress_advice_but_cannot_shift_the_des_forecast():
    history = [dict(_issued(-0.3, 0.12), version=1)] * 24
    delta = -0.32
    result = assess(delta, 0.01, history, _RATE, 0, version=1)
    model = result["models"]["M0"]
    assert model["relative_change"] == result["relative_change"] == delta
    assert model["mean_log"] == model["observed_mean_log"] == math.log1p(delta)
    assert model["training_pairs"] == 0 and model["epistemic_variance"] == 0
    assert model["calibrated_variance"] > model["variance"]
    assert model["window"]["coverage"] == 0 and result["advice"] == "unknown"
    fresh = assess(delta, 0.01, history, _RATE, 0, version=2)
    assert fresh["models"]["M0"]["window"]["n"] == 0
    assert fresh["relative_change"] == delta and fresh["advice"] == "improvement"
    blocked = assess(delta, 0.01, [], _RATE, 0, eligible=False)
    assert blocked["advice"] == blocked["models"]["M0"]["advice"] == "unknown"
