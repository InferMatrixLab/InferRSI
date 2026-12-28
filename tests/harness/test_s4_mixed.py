"""Adaptive S4 task calibration, consensus and retained output replay."""

import json
import math
from random import Random
from types import SimpleNamespace
from unittest import mock

import pytest

from inferrsi.apps.cli import task_intake
from inferrsi.harness.evaluator import (
    _s4_matrix,
    median_ci,
    mixed,
    mixed_task,
    s4,
    service,
    service_evidence,
)
from inferrsi.harness.executor.serving._plan import prepare_service, validate_service_settings
from inferrsi.harness.executor.serving.comparison import ComparisonError, validate_comparison_plan
from inferrsi.harness.manager.stream_pool.settlement import collect_settlement
from tests.fixtures.service_reuse import call, settings
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.serving_comparison import create_plan
from tests.harness.test_s4 import start, submit, task_profile

CORPUS = "a" * 64
CASES = _s4_matrix.matrix("mixed")
PILOT = {
    "service_id": "pilot",
    "revision": "base",
    "conditions": {"model": "text"},
    "effective_config": {"tp": 2},
}


def wave(i, rate=100, *, selected=None, binding=PILOT):
    scenario = {
        "workload": "text",
        "requests": 32,
        "successes": 32,
        "geomean_e2e_rate": rate,
        "units": {"a": "1/s"},
    }
    rows = []
    for case in CASES:
        scenario[case.kind] = {"e2e": 1000 / rate}
        row = {
            "ordinal": case.ordinal,
            "request_id": f"{i}-{case.ordinal}",
            "kind": case.kind,
            "input_tokens": case.input_tokens,
            "output_tokens": case.output_tokens,
            "top_k": 5,
        }
        if selected is None or case.ordinal in selected:
            row["sample"] = [[0, [[t, -2.0] for t in range(5)]] for _ in range(case.output_tokens)]
        rows.append(row)
    return {
        "status": "completed",
        "binding": {**binding},
        "requests": rows,
        "scenarios": {"mixed": scenario},
    }


def calibrate(fn=wave, **opts):
    opts.setdefault("policy", mixed.Policy(ci_half_width_pct=None))
    return mixed.calibrate(fn, workload_sha256=CORPUS, **opts)


def review(plan, waves):
    return mixed.review(json.loads(json.dumps(plan)), waves, workload_sha256=CORPUS)


def lower_overlap(doc, *, supplement=True):
    for row in doc["requests"]:
        for step in row.get("sample", []):
            if supplement:
                step.append([step[1][-1]])
            step[1][-1] = [99, -2.0]


def legacy_plan(plan):
    """Rebuild the v1/v2 fixture for identical pilots."""
    reference = {
        k: [[chosen, [i for i, _ in top]] for chosen, top in steps]
        for k, steps in plan["reference"].items()
    }
    return {
        **{k: v for k, v in plan.items() if k not in ("kl_limits", "pilot_kl")},
        "schema": "mixed-baseline/v2" if mixed.adaptive(plan) else "mixed-baseline/v1",
        "reference": reference,
        "prefixes": {k: [s[0] for s in steps] for k, steps in reference.items()},
        "pilot_first_difference": {k: [None] * len(plan["overlaps"]) for k in reference},
        "stable_tokens": plan["retained_tokens"],
    }


def activation(binding, rates, digest=CORPUS):
    docs = [wave(i, rate, binding=binding) for i, rate in enumerate(rates, 1)]
    return binding.copy(), docs, digest


@pytest.mark.parametrize("bad", [0, -1, 1.01, True, float("nan"), float("inf"), "96.5"])
def test_ratio_validation(bad):
    with pytest.raises(ValueError):
        mixed.Policy(top5_coefficient=bad)


@pytest.mark.parametrize("qa", [True, False])
@pytest.mark.parametrize("n", [3, 5, 7])
def test_shortest_reproducible_median_and_automatic_warmups(qa, n):
    rates = [80, 90, 100] + [101] * (n // 2) + [100] * 14
    plan = calibrate(lambda i: wave(i, rates[i - 1]), accuracy_first=qa)
    assert plan["sampling"] == {"warmups": 3 if qa else 3 + n, "repetitions": n}
    assert plan["first_stable_pilot"] == 3
    assert plan["pilot_rates"] == rates[: 2 + 2 * n]
    assert plan["mean_overlap"] == 1 and plan["threshold"] == 0.965
    assert plan["retained_tokens"] == 928 and "prefixes" not in plan
    assert not review(plan, [wave(i) for i in range(n)])["review_required"]


def test_budget_is_a_stop_and_not_a_fallback():
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        calibrate(
            lambda i: wave(i, 100 + 5 * (i % 2)),
            policy=mixed.Policy(max_pilots=6, ci_half_width_pct=None),
        )


def test_fixed_schedule_always_uses_first_pilot_for_quality():
    def pilot(i):
        doc = wave(i, rate=80 if i == 1 else 100)
        if i == 2:
            lower_overlap(doc)
        return doc

    plan = calibrate(pilot)
    assert plan["first_stable_pilot"] == 2
    assert plan["reference"]["1"][0] == pilot(1)["requests"][0]["sample"][0]
    assert plan["overlaps"] == [0.8] + [1] * 5
    assert plan["kl_limits"] == {"mean": 0, "max": 0}
    assert not review(plan, [pilot(i) for i in range(3, 6)])["review_required"]


def test_first_divergence_counts_once_and_each_request_has_equal_weight():
    def pilot(i):
        doc = wave(i)
        if i > 1:
            row = doc["requests"][0]
            row["sample"] = [[7, [[t, -2] for t in range(5, 10)]]] + row["sample"][1:]
        return doc

    with pytest.raises(ValueError, match="incomplete mixed KL calibration"):
        mixed_task.quality(calibrate(pilot))
    plan = calibrate(pilot, policy=mixed.Policy(top5_coefficient=0.9, ci_half_width_pct=None),
                     kl_limits={"mean": 0, "max": 0})
    assert plan["mean_overlap"] == 31 / 32
    assert plan["threshold"] == 0.9 * (31 / 32)
    docs = [pilot(i) for i in range(2, 5)]
    result = review(plan, docs)
    assert result["comparisons"][0]["compared"]["1"] == 1
    assert not result["top5_alert"] and result["review_required"]
    assert result["kl"]["missing"] == 3 and result["kl"]["mean"] is None
    for doc in docs:
        lower_overlap(doc)
    result = review(plan, docs)
    assert result["kl"]["missing"] == 3 and result["review_required"]


def test_top5_pass_without_token_or_probability_change_skips_kl_review(monkeypatch):
    monkeypatch.setattr(mixed, "review_prefixes", lambda *_: pytest.fail("unexpected prefix"))
    plan = calibrate()
    docs = [wave(i) for i in range(3)]
    lower_overlap(docs[0])
    monkeypatch.setattr(mixed, "_truncated_kl", lambda *_: pytest.fail("unexpected KL"))
    report = review(plan, docs)
    assert not report["top5_alert"] and not report["review_required"]
    assert report["kl"] is None and "prefix" not in report


@pytest.mark.parametrize("change", ["distribution", "missing", "excess"])
def test_same_choice_does_not_bypass_probability_review(tmp_path, change):
    def sample(i):
        doc = wave(i)
        doc["requests"][0]["sample"][0][1][0][1] = -1.5
        return doc

    plan = calibrate(sample)
    config = configuration(tmp_path, plan)
    docs = [sample(i) for i in range(3)]
    step = docs[1]["requests"][0]["sample"][0]
    if change == "distribution":
        for pair in step[1]:
            pair[1] -= 4
    elif change == "missing":
        step[1][-1][0] = 99
    else:
        step.append([[i, -2.0] for i in range(5, 8)])
    report = review(plan, docs)
    assert mixed_task.score(report) == 100 and not report["top5_alert"]
    assert all(not c["diverged"] for c in report["comparisons"])
    assert report["comparisons"][1]["logprobs_match"] == (change == "excess")
    assert report["review_required"]
    if change == "distribution":
        assert report["kl"]["max"] > plan["kl_limits"]["max"]
    else:
        assert report["kl"]["missing"] == 1
    with pytest.raises(ValueError, match="needs accuracy review"):
        service.service_quality_passed(config, 100, mixed_review=report)


@pytest.mark.parametrize("anchor,repeat,near_tie", [
    ((0.441, 0.439), (0.439, 0.441), True),
    ((0.84, 0.04), (0.839, 0.041), False),
])
def test_same_top5_token_divergence_requires_calibrated_kl(tmp_path, anchor, repeat, near_tie):
    def sample(i, pair):
        doc = wave(i)
        top = [[t, math.log(p)] for t, p in enumerate((*pair, 0.03, 0.02, 0.01))]
        doc["requests"][0]["sample"][-1] = [int(pair[1] > pair[0]), top]
        return doc

    plan = calibrate(lambda i: sample(i, anchor if i == 1 else repeat))
    config = configuration(tmp_path, plan)
    # One changed choice on the very last step leaves both length and membership intact.
    docs = [sample(0, anchor), sample(1, anchor[::-1]), sample(2, anchor)]
    report = mixed.review_window(mixed_task.load(config, tmp_path), docs)
    assert not report["top5_alert"] and mixed_task.score(report) == 100
    assert report["review_required"] is not near_tie
    assert [c["diverged"] for c in report["comparisons"]] == [[], ["1"], []]
    expected = (anchor[0] - anchor[1]) * math.log(anchor[0] / anchor[1])
    assert report["kl"]["max"] == pytest.approx(expected)
    positions = CASES[0].output_tokens * len(CASES) * len(docs)
    assert report["kl"]["mean"] == pytest.approx(expected / positions)
    assert report["kl"]["passed"] is near_tie
    if near_tie:
        assert service.service_quality_passed(config, 100, mixed_review=report)
    else:
        with pytest.raises(ValueError, match="needs accuracy review"):
            service.service_quality_passed(config, 100, mixed_review=report)


def test_truncated_kl_includes_first_divergence_but_not_different_histories():
    plan = calibrate(kl_limits={"mean": 1e-6, "max": 1e-5})
    docs = [wave(i) for i in range(3)]
    for doc in docs:
        lower_overlap(doc)
        for row in doc["requests"]:
            first, second = row["sample"][:2]
            first[0] = 1
            first[1][1][1] += 0.001
            first[1].reverse()
            second[2][0][1] = -1000
    report = review(plan, docs)
    assert report["below_threshold"] == [1, 2, 3]
    assert report["kl"]["compared"] == 3 * 32
    p = math.exp(-2)
    tail = 1 - 5 * p
    expected = -0.001 * p + tail * math.log(tail / (tail - p * math.expm1(0.001)))
    assert report["kl"]["mean"] == pytest.approx(expected)
    assert report["kl"]["max"] == pytest.approx(expected)
    assert not report["review_required"]
    docs[0]["requests"][0]["sample"][0][2][0][1] = -1000
    report = review(plan, docs)
    assert report["kl"]["max"] > 100 and report["review_required"]


def test_truncated_kl_detects_probability_moving_outside_top5():
    base = [-0.1875, -2.5, -3, -3.5, -5]
    p_other = 1 - math.fsum(map(math.exp, base))
    q_other = 1 - (1 - p_other) * math.exp(-10)

    def pilot(i):
        doc = wave(i)
        for row in doc["requests"]:
            row["sample"][0][1] = [[t, x] for t, x in enumerate(base)]
        return doc

    docs = [wave(i) for i in range(3)]
    for doc in docs:
        for row in doc["requests"]:
            scores = [[t, x - 10] for t, x in enumerate(base)]
            row["sample"][0] = [99, [[99, math.log(q_other)], *scores[:4]], scores[4:]]
    report = review(calibrate(pilot), docs)
    expected = 10 * (1 - p_other) + p_other * math.log(p_other / q_other)
    assert report["top5_alert"] and report["review_required"]
    assert report["kl"]["mean"] == pytest.approx(expected)
    assert report["kl"]["max"] == pytest.approx(expected)


def test_zero_or_invalid_other_mass_cannot_silently_clear_a_review():
    full = {i: math.log(0.2) for i in range(5)}
    partial = {i: math.log(0.1) for i in range(5)}
    assert mixed._truncated_kl(full, full) == 0
    assert mixed._truncated_kl(full, partial) == pytest.approx(math.log(2))
    assert mixed._truncated_kl(partial, full) is None
    assert mixed._truncated_kl(partial, {**partial, 99: 0}) is None


def test_pilot_kl_limits_are_frozen_and_each_limit_is_binding():
    def pilot(i):
        doc = wave(i)
        if i > 1:
            doc["requests"][0]["sample"][0][1][-1][1] -= 0.1
        return doc

    plan = calibrate(pilot)
    limits = plan["kl_limits"]
    assert 0 < limits["mean"] < limits["max"]
    with pytest.raises(ValueError, match="differ from calibration"):
        mixed.validate_plan({**plan, "kl_limits": {**limits, "max": 1}})
    docs = [wave(i) for i in range(3)]
    for doc in docs:
        lower_overlap(doc)
        doc["requests"][0]["sample"][0][2][0][1] -= 0.1
    result = review(plan, docs)["kl"]
    assert result["passed"] and result["mean"] == limits["mean"] and result["max"] == limits["max"]
    docs[0]["requests"][0]["sample"][1][2][0][1] -= 0.1
    result = review(plan, docs)["kl"]
    assert not result["passed"] and result["mean"] > limits["mean"]
    assert result["max"] == limits["max"]
    docs[0]["requests"][0]["sample"][0][2][0][1] -= 0.1
    result = review(calibrate(kl_limits={"mean": limits["max"], "max": limits["max"]}), docs)["kl"]
    assert not result["passed"] and result["mean"] < limits["max"] < result["max"]


@pytest.mark.parametrize("limits", [
    {"mean": -1, "max": 1}, {"mean": 1, "max": 0}, {"mean": 0, "max": float("inf")},
    {"mean": False, "max": 1}, {"mean": 1},
])
def test_invalid_kl_limits_are_rejected_before_sampling(limits):
    with pytest.raises(ValueError, match="KL limits"):
        calibrate(lambda i: pytest.fail("unexpected sample"), kl_limits=limits)


@pytest.mark.parametrize("extra", [[[4, float("nan")]], [[0, -2]], [[4, -1]], [[4, -2]] * 2])
def test_invalid_supplemental_scores_cannot_clear_top5(extra):
    docs = [wave(i) for i in range(3)]
    for doc in docs:
        lower_overlap(doc)
    docs[0]["requests"][0]["sample"][0][2] = extra
    with pytest.raises(ValueError, match="supplemental"):
        review(calibrate(), docs)


@pytest.mark.parametrize("below", [5, 6, 7])
def test_even_window_top5_tie_triggers_kl_fallback(tmp_path, below):
    plan = mixed.calibrate(wave, workload_sha256=CORPUS)
    config = configuration(tmp_path, plan)
    docs = [wave(i, 90 if i == 0 else 100) for i in range(12)]
    for doc in docs[:below]:
        lower_overlap(doc)
    report = review(plan, docs)
    assert report["top5_alert"] == (below >= 6)
    assert (report["kl"] is not None) == (below >= 6)
    score = mixed_task.score(report)
    assert service.service_quality_passed(config, score, mixed_review=report)
    with pytest.raises(ValueError, match="Missing mixed quality review"):
        service.service_quality_passed(config, score)
    with pytest.raises(ValueError, match="differs"):
        service.service_quality_passed(config, score + 1, mixed_review=report)


@pytest.mark.parametrize("adaptive", [False, True])
def test_frozen_mixed_rule_preserves_legacy_parallel_review(tmp_path, adaptive):
    plan = calibrate(policy=mixed.Policy(ci_half_width_pct=4 if adaptive else None))
    config = configuration(tmp_path, plan)
    path = tmp_path / "mixed-baseline.json"
    legacy = legacy_plan(json.loads(path.read_text()))
    path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="baseline changed"):
        mixed_task.load(config, tmp_path)
    summary = config["sampling"]["mixed_review"]
    del summary["schema"], summary["kl_limits"]
    summary["stable_tokens"] = legacy["stable_tokens"]
    mixed_task.validate(config)
    assert service.service_quality_passed(config, 100)
    assert not service.service_quality_passed(config, 80)
    with pytest.raises(ValueError):
        mixed_task.validate(config, new_campaign=True)
    frozen = mixed_task.load(config, tmp_path)
    docs = [wave(i) for i in range(7 if adaptive else 3)]
    assert not mixed.review_window(frozen, docs)["review_required"]
    for doc in docs:
        doc["requests"][0]["sample"][2][0] = 1
    report = mixed.review_window(frozen, docs)
    assert not report["top5_alert"] and report["prefix"]["alerts"] == ["1"]
    assert report["comparisons"][0].keys() == {"overlap", "by_request", "compared"}
    assert report["review_required"]
    for doc in docs:
        doc["requests"][0]["sample"][2][0] = 0
        lower_overlap(doc, supplement=False)
    report = mixed.review_window(frozen, docs)
    assert report["top5_alert"] and not report["prefix"]["alerts"]
    with pytest.raises(ValueError, match="needs accuracy review"):
        service.service_quality_passed(config, mixed_task.score(report), mixed_review=report)


def test_fixed_private_subset_and_incomplete_evidence():
    chosen = _s4_matrix.select(CASES, Random(0))
    plan = calibrate(lambda i: wave(i, selected=chosen))
    assert plan["retained_tokens"] == 648
    docs = [wave(i, selected=chosen) for i in range(3)]
    assert not review(plan, docs)["review_required"]
    with pytest.raises(ValueError):
        review(plan, [*docs[:2], wave(4)])
    with pytest.raises(ValueError):
        review(plan, docs[:2])
    with pytest.raises(ValueError):
        review(plan, [docs[0], *docs[:2]])
    with pytest.raises(ValueError):
        mixed.review(plan, docs, workload_sha256="b" * 64)
    with pytest.raises(ValueError):
        review({**plan, "threshold": 0}, docs)
    with pytest.raises(ValueError):
        review({**plan, "kl_limits": {}}, docs)
    docs[0]["requests"][chosen[0] - 1]["sample"][0][1][1][0] = 0
    with pytest.raises(ValueError):
        review(plan, docs)


def configuration(protocol, plan, *, business=False, **objective):
    config = settings()
    config["scenarios"] = [
        {"id": "mixed", "requests": 32, "required_successes": 32, "workload": "text"}
    ]
    config["objectives"] = config["objectives"][:1]
    config["objectives"][0].update(
        scenario="mixed",
        key="geomean_e2e_rate",
        direction="maximize",
        unit="1/s",
        aggregate="median",
        **objective,
    )
    config["ranking"] = ["a"]
    if not (business or plan["accuracy_first"]):
        config["quality"] = mixed_task.quality(plan)
    return mixed_task.configure(config, protocol, plan)


def test_business_quality_precedence_and_frozen_roles(tmp_path):
    plan = calibrate(accuracy_first=True)
    config = configuration(tmp_path, plan)
    validate_service_settings(config, new_campaign=True)
    assert not service.service_quality_passed(config, 0, mixed_review={"review_required": False})
    assert service.service_quality_passed(config, 1, mixed_review={"review_required": True})
    assert mixed_task.load(config, tmp_path)["threshold"] == 0.965
    with pytest.raises(ValueError):
        s4.mode(config, "l0")
    config["sampling"]["candidate"]["warmups"] += 1
    with pytest.raises(ValueError):
        validate_service_settings(config)


@pytest.mark.parametrize("accuracy_first", [False, True])
def test_incomplete_kl_pilots_are_diagnostic_only_for_business_quality(tmp_path, accuracy_first):
    def pilot(i):
        doc = wave(i)
        if i == 2:
            doc["requests"][0]["sample"][0][1][-1][0] = 99
        return doc

    plan = calibrate(pilot, accuracy_first=accuracy_first)
    assert plan["kl_limits"] is None and plan["pilot_kl"][0]["missing"] == 1
    config = configuration(tmp_path, plan, business=True)
    frozen = mixed_task.load(config, tmp_path)
    docs = [wave(i) for i in range(3)]
    for doc in docs:
        lower_overlap(doc)
    report = mixed.review_window(frozen, docs)
    assert report["kl"]["limits"] is None and report["review_required"]
    assert service.service_quality_passed(config, 1, mixed_review=report)
    assert not service.service_quality_passed(config, 0, mixed_review=report)
    config["quality"] = mixed_task.quality(calibrate())
    with pytest.raises(ValueError, match="incomplete mixed KL calibration"):
        mixed_task.validate(config, new_campaign=True)


@pytest.mark.parametrize("fault", ["legacy", "different_limits", None])
def test_new_campaign_rejects_mixed_review_in_formal_stage(campaign, fault):
    from tests.apps.test_staged_evaluation import configure as configure_stages

    configure_stages(campaign, limit=2, boundaries=(1,))
    path = campaign["config"]
    quick = json.loads(path.read_text())
    quick["sampling"]["s4_mode"] = "task"
    path.write_text(json.dumps(quick))
    protocol = path.parent / "protocol"
    formal = configuration(protocol, calibrate())
    formal["protocol_id"] = "formal"
    summary = formal["sampling"]["mixed_review"]
    if fault == "legacy":
        base = protocol / "mixed-baseline.json"
        base.write_text(json.dumps(legacy_plan(json.loads(base.read_text()))))
        del summary["schema"], summary["kl_limits"]
        summary["stable_tokens"] = summary["retained_tokens"]
    elif fault == "different_limits":
        summary["kl_limits"]["max"] = 1
    (protocol / "formal.json").write_text(json.dumps(formal))
    args = SimpleNamespace(
        evaluation_config=path, repo=campaign["repo"], protocol=protocol, multistage=True,
        instructions=path.parent / "TASK.md", include=["engine.py"], rounds=2,
    )
    with pytest.raises(ValueError, match="mixed_review|mixed KL calibration"):
        prepare_service(campaign["root"], args)
    assert not campaign["root"].exists()


@pytest.mark.parametrize("paired", [False, True])
def test_single_sample_comparison_rejects_kl_before_dispatch(tmp_path, campaign, paired):
    plan = create_plan(tmp_path / "fixture")
    plan["evaluation_settings"] = (task_profile(campaign, 3, "mixed", False) if paired
                                   else configuration(tmp_path, calibrate()))
    with pytest.raises(ComparisonError, match="window"):
        validate_comparison_plan(plan)
    plan["evaluation_settings"]["quality"] = settings()["quality"]
    validate_comparison_plan(plan)


@pytest.mark.parametrize("change", [
    {"direction": "minimize"}, {"unit": "ms"}, {"gain": False}, {"threshold_type": "absolute"},
])
def test_balanced_rate_must_be_a_relative_gain(tmp_path, change):
    config = configuration(tmp_path, mixed.calibrate(wave, workload_sha256=CORPUS))
    config["objectives"][0].update(change)
    with pytest.raises(ValueError, match="primary gain"):
        mixed_task.validate(config)


def bucket_trial(config, *changes):
    docs = []
    for i, patch in enumerate(changes, 1):
        doc = wave(i)
        scenario = doc["scenarios"]["mixed"]
        latencies = {case.kind: patch.get(case.kind, 100) for case in CASES}
        for k, latency in latencies.items():
            scenario[k]["e2e"] = latency
        scenario["geomean_e2e_rate"] = _s4_matrix.geomean_rate(latencies)
        docs.append(doc)
    return service.aggregate_service_measurements(config, docs, "candidate")


def test_task_bucket_medians_do_not_replace_the_rate_or_change_the_stop(tmp_path):
    config = configuration(tmp_path, calibrate(policy=mixed.Policy()))
    obj = config["objectives"][0]
    assert obj["bucket_regression_pct"] == {r.kind: 5 for r in CASES}
    changes = [{k: 50} for k in ("S", "M", "P", "D", "X", "H1", "H2")]
    measured = bucket_trial(config, *changes)
    assert measured["values"]["a"] == pytest.approx(10 * 2 ** (1 / 7))
    assert measured["s4_e2e_ms"] == {r.kind: 100 for r in CASES}
    assert "s4_groups" not in measured
    obj["bucket_regression_pct"]["S"] = 8
    with pytest.raises(ValueError, match="bucket limits changed"):
        mixed_task.load(config, tmp_path)
    del obj["bucket_regression_pct"]
    with pytest.raises(ValueError, match="every bucket"):
        validate_service_settings(config, new_campaign=True)
    validate_service_settings(config)
    with pytest.raises(ValueError, match="bucket limits changed"):
        mixed_task.load(config, tmp_path)
    path = tmp_path / "mixed-baseline.json"
    legacy = json.loads(path.read_text())
    del legacy["bucket_regression_pct"]
    path.write_text(json.dumps(legacy))
    assert mixed_task.load(config, tmp_path) == legacy
    assert "s4_e2e_ms" not in bucket_trial(config, *changes)


@pytest.mark.parametrize("limit", [5, 0, 3.5])
def test_mixed_bucket_limit_inclusive_for_all_references(tmp_path, limit):
    config = configuration(tmp_path, calibrate(), bucket_regression_pct=limit)
    assert config["objectives"][0]["bucket_regression_pct"] == {r.kind: limit for r in CASES}
    base = bucket_trial(config, {}, {}, {})
    parent = bucket_trial(config, *[{"S": 110}] * 3)
    edge = bucket_trial(config, *[{"S": 100 + limit, "D": 50}] * 3)
    slow = bucket_trial(config, *[{"S": 101 + limit, "D": 50}] * 3)
    assess = service.assess_service_performance
    assert assess(config, edge, base, base)["passed"]
    assert assess(config, slow, parent, None)["passed"]
    for a, b in ((base, None), (parent, base)):
        gate = assess(config, slow, a, b)
        assert not gate["passed"] and gate["metrics"]["a"]["gain_passed"]
        assert not gate["metrics"]["a"]["buckets"]["S"]["limits_passed"]
    plan = {"evaluation_settings": config, "stage_refresh_final_baseline": True}
    ref = {"measurements": parent}
    gate = service.service_trial_gate(
        plan, {"role": "final", "parent": ref, "initial": ref}, slow,
        final_baseline={"measurements": base},
    )
    assert not gate["passed"]
    assert gate["metrics"]["a"]["buckets"]["S"]["final_baseline_speedup"] < 1


def test_task_per_kind_overrides_and_incomplete_limits(tmp_path):
    caps = {r.kind: 0 if r.kind == "S" else 5 for r in CASES}
    config = configuration(tmp_path, calibrate(), bucket_regression_pct=caps)
    base = bucket_trial(config, {}, {}, {})
    for kind in ("S", "M"):
        trial = bucket_trial(config, *[{kind: 101, "D": 50}] * 3)
        gate = service.assess_service_performance(config, trial, base, base)
        assert gate["passed"] == (kind == "M")
    for value in (True, -1, float("inf"), "5", None):
        caps["M"] = value
        with pytest.raises(ValueError, match="every bucket"):
            mixed_task.validate(config)
    del caps["M"]
    with pytest.raises(ValueError, match="every bucket"):
        mixed_task.validate(config)


@pytest.mark.parametrize("adaptive,business", [(False, False), (True, False), (True, True)])
def test_real_task_execution_replays_review_and_respects_quality(campaign, adaptive, business):
    protocol = campaign["repo"].parent / "protocol"
    policy = mixed.Policy(
        ci_half_width_pct=4.0 if adaptive else None, max_pilots=8 if business else 16
    )
    config = configuration(protocol, calibrate(policy=policy), business=business)
    (protocol / "sample.json").write_text(json.dumps(wave(0)))
    script = protocol / "protocol.py"
    with script.open("a") as f:
        f.write(f"\nbusiness = {business!r}\n")
        f.write("""
if phase in ("measure", "quality"):
    doc = json.loads(result_path.read_text())
    if phase == "measure":
        data = json.loads(Path(__file__).with_name("sample.json").read_text())
        i = int(result_path.parent.name.split("-")[1])
        rows = data["requests"]
        for row in rows:
            row["request_id"] += f"-{i}"
            if config["a"] == 80:
                for step in row["sample"]:
                    step.append([[4, -2.0]])
                    step[1][-1][0] = 99
        if config["a"] in (100, 70):
            rows[0]["sample"][0][0] = 1
        if config["a"] == 70:
            rows[0]["sample"][0][1][:2] = [[1, -0.6], [0, -10.0]]
        scenario = data["scenarios"]["mixed"]
        rate = 200 - config["a"]
        if config["a"] == 60 and i % 2:
            rate = 100
        scenario["geomean_e2e_rate"] = rate
        for row in rows:
            scenario[row["kind"]]["e2e"] = 1000 / rate
        if config["a"] == 50:
            from statistics import geometric_mean
            scenario["S"]["e2e"] = 11
            scenario["geomean_e2e_rate"] = 1000 / geometric_mean(
                scenario[k]["e2e"] for k in ("S", "M", "P", "D", "X", "H1", "H2")
            )
        doc.update(scenarios=data["scenarios"], request_ids=[r["request_id"] for r in rows])
        write(result_path.with_name("requests.json"),
              dict(binding=request, repetition=i, requests=rows))
    elif not business:
        doc.update(dataset="text", scorer="mixed-top5-overlap/v1",
                   samples=32, unit="%", quality=80 if config["a"] == 80 else 100)
    write(result_path, doc)
""")
    with pytest.raises(ValueError, match="mixed_review"):
        s4.mode(config, "multistage", new_campaign=True)
    # Simulate admission before the paired protocol, then exercise unmodified legacy replay.
    mode = s4.mode
    with mock.patch.object(s4, "mode", side_effect=lambda *args, new_campaign=False: (
        None if new_campaign else mode(*args)
    )):
        start(campaign, config)
    root = campaign["root"]
    gate, _ = task_intake.campaign_gate(root / "intake.json")
    description = gate["task_brief"]["quality_gate"]
    if business:
        assert "absolute threshold" in description
    else:
        assert "Top-5 overlap >= 96.5%" in description and "truncated KL" in description
        assert "chosen tokens match the baseline" in description
        assert "all five baseline logprobs match" in description
    baseline = json.loads((root / "state.json").read_text())["attempts"][0]
    assert baseline["execution"]["mixed_review"]["kl"]["passed"]
    first = submit(campaign, a=80)["latest_observation"]
    assert first["selected"] and not first["execution"]["mixed_review"]["review_required"]
    assert first["execution"]["mixed_review"]["top5_alert"]
    if not business:
        assert first["execution"]["quality_score"] == 80 < config["quality"]["threshold"]
    if adaptive:
        ci = first["execution"]["mixed_review"]["median_ci"]
        assert ci["n"] == 7 and ci["converged"]
        assert first["execution"]["measurements"]["values"]["a"] == ci["median"]
    plan = json.loads((root / "plan.json").read_text())
    assert service_evidence.evaluation_reason(root, plan, baseline) is None
    assert service_evidence.evaluation_reason(root, plan, first) is None
    if adaptive and not business:
        blocked = submit(campaign, a=50)["latest_observation"]
        metric = blocked["assessment"]["performance"]["metrics"]["a"]
        assert metric["gain_passed"] and not metric["buckets"]["S"]["limits_passed"]
        assert not blocked["selected"] and blocked["assessment"]["verdict"] == "FAIL"
        assert service_evidence.evaluation_reason(root, plan, blocked) is None
    if adaptive:
        drift = submit(campaign, a=70, expected=0 if business else 2)["latest_observation"]
        report = drift["execution"]["mixed_review"]
        assert mixed_task.score(report) == 100 and not report["top5_alert"]
        assert not report["kl"]["passed"] and report["review_required"]
        if business:
            assert drift["selected"] and drift["assessment"]["verdict"] == "PASS"
            assert service_evidence.evaluation_reason(root, plan, drift) is None
        else:
            assert not drift["selected"] and drift["assessment"]["verdict"] == "INCONCLUSIVE"
    else:
        final = call(campaign, "final", "--reason", "Confirm the selected candidate")["final"]
        assert final["assessment"]["verdict"] == "PASS"
        assert final["execution"]["quality_score"] == 80
        assert service_evidence.evaluation_reason(root, plan, final) is None
    records = {r["attempt_id"]: r for r in collect_settlement(root)["records"]}
    if adaptive:
        assert records[drift["attempt_id"]]["current_eligible"] is business
    record = records[first["attempt_id"]]
    assert not record["gaps"] and record["current_eligible"]
    assert record["sampling"]["repetitions"] == (7 if adaptive else 3)
    if business:
        capped = submit(campaign, a=60, expected=2)["latest_observation"]
        execution = capped["execution"]
        assert not capped["selected"] and capped["assessment"]["verdict"] == "INCONCLUSIVE"
        assert execution["failed_stage"] == "median_ci" and not execution["median_ci"]["converged"]
        assert execution["measurements"] is None and execution["quality_score"] is None
        steps = [s for s in execution["steps"] if s["id"].startswith("measure-")]
        assert len(steps) == execution["median_ci"]["n"] == 8
        for step in steps:
            directory = root / capped["path"] / "execution" / step["id"]
            assert step["status"] == "completed"
            assert step["result"] == json.loads((directory / "result.json").read_text())
            assert (directory / "requests.json").is_file()
    path = root / first["path"] / "execution/measure-001/requests.json"
    rows = json.loads(path.read_text())
    rows["requests"][0]["sample"][0][2][0][1] = -3
    path.write_text(json.dumps(rows))
    assert (
        service_evidence.evaluation_reason(root, plan, first) == "unverifiable_evaluation_evidence"
    )
    assert not any(r["current_eligible"] and r["attempt_id"] == first["attempt_id"]
                   for r in collect_settlement(root)["records"])


def test_legacy_cross_boot_prefixes_keep_the_first_schedule_and_threshold():
    initial = legacy_plan(calibrate())
    binding = PILOT
    docs = [wave(i) for i in range(3)]
    for d in docs:
        d["binding"] = {**binding, "service_id": "confirmation"}
    docs[0]["requests"][0]["sample"][3][0] = 1

    def confirm(plan, pilot):
        return mixed.confirm_prefixes(plan, docs, pilot_binding=pilot, workload_sha256=CORPUS)

    confirmed = confirm(initial, binding)
    assert confirmed["sampling"] == initial["sampling"]
    assert confirmed["threshold"] == initial["threshold"]
    assert len(confirmed["prefixes"]["1"]) == 3
    assert len(initial["prefixes"]["1"]) == 24
    assert confirmed["stable_tokens"] == 907
    mixed.validate_plan(confirmed)
    with pytest.raises(ValueError, match="calibration evidence"):
        mixed.validate_plan({
            **confirmed, "prefixes": {**confirmed["prefixes"], "1": [0, 0]}, "stable_tokens": 906,
        })
    with pytest.raises(ValueError, match="independent matching"):
        mixed.summarize_aa(confirmed, [
            (docs[0]["binding"], docs, CORPUS),
            activation({**binding, "service_id": "b"}, [100] * 3),
        ])
    with pytest.raises(ValueError):
        confirm(confirmed, binding)
    with pytest.raises(ValueError):
        confirm(initial, docs[0]["binding"])
    with pytest.raises(ValueError):
        confirm(initial, {**binding, "revision": "other"})
    with pytest.raises(ValueError):
        confirm(initial, {**binding, "service_id": "not-the-pilot"})
    docs[-1].update(wave(10, 120), binding=docs[0]["binding"])
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        confirm(initial, binding)


@pytest.mark.parametrize("bad", [0, -1, True, "4.0", float("nan"), float("inf")])
def test_invalid_precision(bad):
    with pytest.raises(ValueError):
        mixed.Policy(ci_half_width_pct=bad)


def test_anytime_median_stops_only_when_both_bounds_fit():
    with pytest.raises(ValueError):
        mixed.Policy(max_pilots=6)
    for n in range(1, 7):
        assert not median_ci.interval([100] * n)["converged"]
    ci = median_ci.interval([96, 104] + [100] * 5)
    assert ci["converged"] and ci["median"] == 100 and ci["lower"] == 96 and ci["upper"] == 104
    assert not median_ci.interval([95] + [100] * 6)["converged"]
    assert not median_ci.interval([105] + [100] * 6)["converged"]
    assert median_ci.interval([105] + [100] * 6, 5)["converged"]
    for invalid in ([], [None], [False], [0], [-1], [float("inf")], [float("nan")]):
        with pytest.raises(ValueError):
            median_ci.interval(invalid)


def test_crossing_probability_for_repeated_looks():
    alive = [1]
    for n in range(1, 65):
        rank = median_ci._rank(n)
        counts = [x + y for x, y in zip([0] + alive, alive + [0], strict=True)]
        alive = [
            count if rank is None or rank < k < n - rank else 0 for k, count in enumerate(counts)
        ]
        assert 20 * ((1 << n) - sum(alive)) <= 1 << n


def test_replay_reconstructs_each_pilot_prefix_even_if_total_coverage_is_unchanged():
    plan = legacy_plan(calibrate())
    plan["pilot_first_difference"]["1"][0] = 4
    plan["stable_tokens"] -= len(plan["prefixes"]["1"]) - 3
    plan["prefixes"]["1"] = [0, 0, 0]
    mixed.validate_plan(plan)
    assert plan["pilot_first_difference"]["1"] == [4, None, None, None, None]
    assert plan["prefixes"]["1"] == [0, 0, 0]
    plan["prefixes"]["1"].append(plan["prefixes"]["2"].pop())
    with pytest.raises(ValueError, match="calibration evidence"):
        mixed.validate_plan(plan)


def test_frozen_pilot_cannot_be_replaced_and_legacy_replay_remains_available(tmp_path):
    plan = calibrate()
    config = configuration(tmp_path, plan)
    path = tmp_path / "mixed-baseline.json"
    frozen = json.loads(path.read_text())
    frozen["pilot_binding"]["revision"] = "different"
    path.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="baseline changed"):
        mixed_task.load(config, tmp_path)
    frozen = legacy_plan(frozen)
    del frozen["pilot_binding"], frozen["pilot_first_difference"]
    summary = config["sampling"]["mixed_review"]
    del summary["pilot_binding"], summary["schema"], summary["kl_limits"]
    summary["stable_tokens"] = frozen["stable_tokens"]
    path.write_text(json.dumps(frozen))
    legacy = mixed_task.load(config, tmp_path)
    assert mixed.review_window(legacy, [wave(i) for i in range(3)])["median"] == 100
    with pytest.raises(ValueError, match="identity"):
        mixed.summarize_aa(legacy, [activation({**PILOT, "service_id": "a"}, [100] * 3)])


@pytest.mark.parametrize("change", [
    {"revision": "other"}, {"conditions": {"model": "other"}}, {"effective_config": {"tp": 1}},
])
def test_matching_boots_cannot_replace_the_original_pilot(change):
    plan = legacy_plan(mixed.calibrate(wave, workload_sha256=CORPUS))
    other = {**PILOT, **change}
    docs = [wave(i) for i in range(7)]
    for doc in docs:
        doc["binding"] = {**other, "service_id": "confirmation"}
        doc["requests"][0]["sample"][3][0] = 1
    with pytest.raises(ValueError):
        mixed.confirm_prefixes(plan, docs, pilot_binding=other, workload_sha256=CORPUS)
    with pytest.raises(ValueError):
        mixed.summarize_aa(plan, [activation({**other, "service_id": s}, [100] * 7)
                                  for s in ("a", "b")])


@pytest.mark.parametrize("field,value", [
    ("conditions", ...), ("effective_config", ...), ("revision", ...),
    ("conditions", None), ("effective_config", None), ("revision", None),
    ("conditions", {}), ("conditions", "text"), ("effective_config", []),
    ("revision", 1), ("service_id", " "),
])
def test_missing_or_malformed_launch_evidence(field, value):
    plan = legacy_plan(calibrate())
    a, b = ({**PILOT, "service_id": s} for s in ("a", "b"))
    first = activation(a, [100] * 3)
    for binding in (a, b):
        if value is ...:
            del binding[field]
        else:
            binding[field] = value
    bad = activation(b, [101] * 3)
    with pytest.raises(ValueError, match="identity"):
        calibrate(lambda i: wave(i, binding=a))
    for pilot in (PILOT, a):
        with pytest.raises(ValueError, match="identity"):
            mixed.confirm_prefixes(plan, bad[1], pilot_binding=pilot, workload_sha256=CORPUS)
    for left in (first, activation(a, [100] * 3)):
        with pytest.raises(ValueError, match="identity"):
            mixed.summarize_aa(plan, [left, bad])


def test_explicit_empty_config_and_independent_activation_records():
    pilot = {**PILOT, "effective_config": {}}
    plan = calibrate(lambda i: wave(i, binding=pilot))
    a = activation({**pilot, "service_id": "a"}, [100] * 3)
    b = activation({**pilot, "service_id": "b"}, [101] * 3)
    assert mixed.summarize_aa(plan, [a, b])["baseline_samples"] == [100, 101]
    with pytest.raises(ValueError, match="does not use prefix"):
        mixed.confirm_prefixes(plan, a[1], pilot_binding=pilot, workload_sha256=CORPUS)
    with pytest.raises(ValueError, match="Unbound"):
        mixed.summarize_aa(plan, [a, (b[0], a[1], CORPUS)])
    with pytest.raises(ValueError, match="Unbound"):
        mixed.summarize_aa(plan, [a, (b[0], [101] * 3, CORPUS)])


def test_aa_checks_each_private_corpus_before_freezing(tmp_path):
    plan = calibrate()
    a = activation({**PILOT, "service_id": "a"}, [100] * 3)
    b = activation({**PILOT, "service_id": "b"}, [101] * 3)
    assert mixed.summarize_aa(plan, [a, b])["baseline_samples"] == [100, 101]
    for bad in (b[:2], (*b[:2], None), (*b[:2], "b" * 64)):
        with pytest.raises(ValueError):
            mixed.summarize_aa(plan, [a, bad])
    config = configuration(tmp_path, plan)
    public = mixed_task.load(config, tmp_path)
    assert CORPUS not in json.dumps([public, config])
    with pytest.raises(ValueError, match="workload"):
        mixed.summarize_aa(public, [a, b])


@pytest.mark.parametrize("field", ["conditions", "effective_config"])
def test_aa_preserves_nested_json_types_across_launches_and_waves(field):
    pilot = {**PILOT, field: {"nested": [{"flag": True, "tp": 2}]}}
    plan = calibrate(lambda i: wave(i, binding=pilot))
    a = activation({**pilot, "service_id": "a"}, [100] * 3)
    other = {**pilot, "service_id": "b", field: {"nested": [{"tp": 2, "flag": True}]}}
    b = activation(other, [101] * 3)
    assert mixed.summarize_aa(plan, [a, b])["baseline_samples"] == [100, 101]
    changed = {**other, field: {"nested": [{"tp": 2, "flag": 1}]}}
    with pytest.raises(ValueError, match="independent"):
        mixed.summarize_aa(plan, [a, activation(changed, [101] * 3)])
    b[1][-1]["binding"] = changed
    with pytest.raises(ValueError, match="Unbound"):
        mixed.summarize_aa(plan, [a, b])
    with pytest.raises(ValueError, match="incompatible"):
        review(plan, b[1])
    with pytest.raises(ValueError, match="pilot identity"):
        mixed.confirm_prefixes(
            legacy_plan(plan), a[1], pilot_binding={**changed, "service_id": "pilot"},
            workload_sha256=CORPUS,
        )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), (1,), {1: "one"}])
def test_pilot_rejects_non_json_values_and_coerced_config(bad):
    for binding in (
        {**PILOT, "conditions": {"nested": [bad]}},
        {**PILOT, "conditions": {"effective_config": {"a": True}}, "effective_config": {"a": 1}},
    ):
        with pytest.raises(ValueError, match="identity"):
            calibrate(lambda i: wave(i, binding=binding))


def test_aa_gives_each_independent_median_one_vote():
    plan = mixed.calibrate(wave, workload_sha256=CORPUS)
    a = {**PILOT, "service_id": "a"}
    b = {**a, "service_id": "b"}
    report = mixed.summarize_aa(plan, [activation(a, [99] * 7), activation(b, [90] + [101] * 11)])
    assert report["wave_counts"] == [7, 12]
    assert report["baseline_samples"] == [99, 101]
    assert report["median"] == 100
    assert report["median_spread_pct"] == 2
    assert report["wave_spread_pct"] == pytest.approx(1100 / 101)


def test_aa_rejects_unmatched_or_unfinished_windows():
    plan = mixed.calibrate(wave, workload_sha256=CORPUS)
    a = {**PILOT, "service_id": "a"}
    b = {**a, "service_id": "b"}
    first = activation(a, [100] * 7)
    with pytest.raises(ValueError, match="at least two"):
        mixed.summarize_aa(plan, [first])
    for invalid in [a, PILOT, {**b, "revision": "other"}, {**b, "effective_config": {"tp": 1}}]:
        with pytest.raises(ValueError, match="independent matching"):
            mixed.summarize_aa(plan, [first, activation(invalid, [100] * 7)])
    with pytest.raises(median_ci.Unconverged):
        mixed.summarize_aa(plan, [first, activation(b, [90, 110] * 8)])
    with pytest.raises(ValueError, match="Extra"):
        mixed.summarize_aa(plan, [first, activation(b, [100] * 8)])
    fixed = calibrate()
    pair = [activation(a, [98.5] * 3), activation(b, [101.5] * 3)]
    assert mixed.summarize_aa(fixed, pair)["median_spread_pct"] == 3
    with pytest.raises(ValueError, match="repetition count"):
        mixed.summarize_aa(fixed, [pair[0], activation(b, [100] * 2)])


def test_each_boot_stops_independently_and_replay_requires_earliest_stop():
    plan = mixed.calibrate(wave, workload_sha256=CORPUS)
    assert plan["schema"] == "mixed-baseline/v3"
    assert plan["median_ci"]["n"] == 7 and plan["sampling"] == {"warmups": 1, "repetitions": 16}
    assert plan["policy"]["ci_half_width_pct"] == 4.0
    assert plan["threshold"] == 0.965 and plan["kl_limits"] == {"mean": 0, "max": 0}
    calls = []

    def collect_one(i):
        calls.append(i)
        return wave(i, 90 if i == 3 else 100)

    docs = mixed.collect(plan, collect_one)
    assert calls == list(range(1, 13))
    report = review(plan, docs)
    assert report["median"] == report["median_ci"]["median"] == 100
    assert report["median_ci"]["n"] == 12 and report["rates"][2] == 90
    assert len(report["comparisons"]) == 12
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        review(plan, docs[:-1])
    with pytest.raises(ValueError, match="Extra"):
        review(plan, docs + [wave(15)])
    with pytest.raises(ValueError):
        mixed.validate_plan({**plan, "median_ci": {**plan["median_ci"], "median": 101}})
    loose = mixed.calibrate(
        collect_one, workload_sha256=CORPUS, policy=mixed.Policy(ci_half_width_pct=10)
    )
    assert loose["median_ci"]["n"] == 7
    assert len(mixed.collect(loose, collect_one)) == 7


def test_unconverged_interval_is_descriptive_only():
    def alternating(i):
        return wave(i, 100 if i % 2 else 110)

    with pytest.raises(median_ci.Unconverged) as error:
        mixed.calibrate(alternating, workload_sha256=CORPUS)
    assert error.value.result["n"] == 16
    assert error.value.result["median"] == 105 and not error.value.result["converged"]
    plan = mixed.calibrate(wave, workload_sha256=CORPUS, policy=mixed.Policy(max_pilots=9))
    with pytest.raises(median_ci.Unconverged) as error:
        mixed.collect(plan, alternating)
    assert error.value.result["n"] == 9
