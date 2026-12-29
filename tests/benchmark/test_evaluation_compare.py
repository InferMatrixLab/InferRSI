"""Offline replay of two-arm system assessments."""

import json
import math
from copy import deepcopy
from itertools import permutations, product

import pytest

from inferrsi.benchmark.evaluation import compare


def design(*tasks, **changes):
    return {"schema": "evaluation-plan-v1", "plan_id": "trial-plan", "arms": ["new", "old"],
            "tasks": list(tasks) or [{"task_ref": "text", "repeats": 3, "target": 2}],
            "minimum_samples": 1, "tolerance": 0, **changes}


def matched():
    plan = design(method="paired")
    plan["tasks"][0]["pair_keys"] = {"new": ["x", "y", "z"], "old": ["z", "x", "y"]}
    return plan


def rounds(plan, new=(2, 3, 200), old=(1, 100, 100)):
    results = []
    for task in plan["tasks"]:
        ref = task["task_ref"]
        for arm, values in zip(plan["arms"], (new, old)):
            for i in range(task["repeats"]):
                row = {
                    "schema": "evaluation-round-v1", "plan_id": plan["plan_id"],
                    "task_ref": ref, "arm": arm, "repeat": i + 1,
                    "execution_id": f"{ref}-{arm}-{i + 1}", "conditions_verified": True,
                    "selection": "sealed", "quality": "passed", "budget": "within",
                    "disqualified": False, "benefit": values[i],
                }
                if "pair_keys" in task:
                    row["pair_key"] = task["pair_keys"][arm][i]
                results.append(row)
    return results


@pytest.mark.parametrize("paired", [False, True])
def test_estimator_is_frozen_before_delivery_order_is_known(paired):
    plan = matched() if paired else design()
    rows = rounds(plan, old=(100, 1, 100))
    before = deepcopy((plan, rows))
    result = compare(plan, rows)
    assert (plan, rows) == before
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["benefit_ratio"] == (2 if paired else 0.03)
    assert result["same_budget_direction"] == (1 if paired else -1)
    task, = result["tasks"]
    if paired:
        assert [p["ratio"] for p in task["pairs"]] == [2, 0.03, 2]
        assert [p["repeats"]["old"] for p in task["pairs"]] == [2, 3, 1]
        assert task["benefit_ratio"]["unit"] == "pair"
    else:
        assert task["pairs"] == []
        assert task["benefit_ratio"]["unit"] == "position"
    for order in permutations(rows):
        assert compare(plan, list(order) + [dict(order[0])]) == result


@pytest.mark.parametrize("change,reason", [
    ({"pair_key": "y"}, "pair_key_mismatch"),
    ({"pair_key": None}, "pair_key_mismatch"),
    ({"conditions_verified": False}, "conditions_unverified"),
    ({"execution_id": None}, "missing_execution"),
    ({"benefit": None}, "missing_benefit"),
])
def test_incomplete_pair_keeps_the_other_side_without_rematching(change, reason):
    plan = matched()
    rows = rounds(plan, old=(100, 1, 100))
    rows[0].update(change)
    result = compare(plan, rows)
    task, = result["tasks"]
    assert result["method"] == "paired"
    assert result["same_budget_direction"] is result["benefit_ratio"] is None
    assert reason in task["positions"]["new"][0]["gaps"]
    assert task["positions"]["old"][1]["benefit"] == 1
    assert task["positions"]["old"][1]["eligible"]
    assert [pair["ratio"] for pair in task["pairs"]] == [None, 0.03, 2]
    assert task["benefit_ratio"] == {
        "planned": 3, "eligible": 2, "unit": "pair", "value": None,
        "eligible_positions": {"new": 2, "old": 3},
        "observed": pytest.approx(math.sqrt(0.06)),
    }


@pytest.mark.parametrize("make_plan", [design, matched])
def test_actual_conditions_are_required_and_missing_rounds_keep_their_slots(make_plan):
    plan = make_plan()
    rows = rounds(plan)
    del rows[0]["conditions_verified"]
    del rows[-1]
    task, = compare(plan, rows)["tasks"]
    assert task["benefit_ratio"]["value"] is None
    assert task["positions"]["new"][0]["gaps"] == ["conditions_unverified"]
    missing = task["positions"]["old"][2]
    assert missing.keys() == task["positions"]["old"][0].keys()
    assert missing["execution_id"] is missing["pair_key"] is None
    assert missing["gaps"] == ["missing_round"]
    assert task["attainment"]["planned_per_arm"] == 3
    assert task["attainment"]["counts"]["old"]["unknown"] == 1


def test_independent_minimum_is_per_arm_and_subset_medians_are_descriptive():
    plan = design(minimum_samples=2)
    rows = rounds(plan)
    task, = compare(plan, rows[:4])["tasks"]
    assert task["benefit_ratio"] == {
        "planned": 6, "eligible": 4, "unit": "position", "value": None,
        "eligible_positions": {"new": 3, "old": 1}, "observed": 3,
    }
    assert "below_minimum_samples" in task["gaps"]
    assert task["same_budget_direction"] is None


@pytest.mark.parametrize("make_plan", [design, matched])
def test_quality_failures_and_missing_bills_have_different_bounds(make_plan):
    plan = make_plan()
    rows = rounds(plan, old=(2, 2, 2))
    complete = compare(plan, rows)
    for row in rows[3:]:
        row["budget"] = "unknown"
    partial = compare(plan, rows)
    task, = partial["tasks"]
    assert partial["benefit_ratio"] == complete["benefit_ratio"]
    assert partial["same_budget_direction"] is task["same_budget_direction"] is None
    assert task["attainment"]["rates"] == {"new": [1, 1], "old": [0, 1]}
    assert task["attainment"]["difference"] == [0, 1]
    for row in rows[3:]:
        row["quality"] = "failed"
        row["benefit"] = None
    failed, = compare(plan, rows)["tasks"]
    assert failed["benefit_ratio"]["value"] is None
    assert failed["attainment"]["rates"]["old"] == [0, 0]
    assert failed["attainment"]["difference"] == [1, 1]


@pytest.mark.parametrize("change,expected", [
    ({"budget": "over", "selection": "unknown"}, "invalid"),
    ({"disqualified": True, "quality": "failed"}, "invalid"),
    ({"selection": "unknown", "quality": "failed"}, "unknown"),
    ({"selection": "unknown"}, "unknown"),
    ({"selection": "no_final", "budget": "unknown", "benefit": None}, "missed"),
    ({"quality": "unknown"}, "unknown"),
    ({"benefit": 1, "budget": "unknown"}, "missed"),
    ({"benefit": 2, "budget": "unknown"}, "unknown"),
    ({"benefit": 2}, "met"),
])
def test_target_precedence_and_all_recorded_reasons(change, expected):
    plan = design()
    rows = rounds(plan)
    rows[0].update(change)
    task, = compare(plan, rows)["tasks"]
    position = task["positions"]["new"][0]
    assert position["attainment"] == expected
    if change.get("budget") == "over":
        assert position["gaps"] == ["selection_unknown", "budget_over"]
        assert task["attainment"]["rates"]["new"] == [2 / 3, 2 / 3]
    if change.get("selection") == "unknown":
        assert task["benefit_ratio"]["value"] is None


def test_partial_identification_bounds_equal_all_completions():
    plan = design()
    rows = rounds(plan)
    for i in (0, 2, 4):
        rows[i]["budget"] = "unknown"
    report = compare(plan, rows)["tasks"][0]["attainment"]
    differences = []
    for outcomes in product(("over", "within"), repeat=3):
        for i, status in zip((0, 2, 4), outcomes):
            rows[i]["budget"] = status
        complete = compare(plan, rows)["tasks"][0]["attainment"]
        low, high = complete["difference"]
        assert low == high
        differences.append(low)
    assert report["difference"] == [min(differences), max(differences)]


def test_protected_regression_survives_both_aggregate_gain_and_an_unrelated_gap():
    plan = design({"task_ref": "speech", "repeats": 1, "protected_tolerance": 0.1},
                  {"task_ref": "text", "repeats": 3, "protected_tolerance": 0.1})
    rows = rounds(plan, new=(0.5, 8, 9), old=(1, 1, 1))
    full = compare(plan, rows)
    assert full["benefit_ratio"] == pytest.approx(2)
    assert full["same_budget_direction"] is None
    assert full["protected_regressions"] == ["speech"]
    speech, text = full["tasks"]
    assert speech["attainment"] is None
    assert speech["protection"] == {"tolerance": 0.1, "regression": True}
    assert text["protection"]["regression"] is False

    missing = compare(plan, rows[:-1])
    assert missing["benefit_ratio"] is None
    assert missing["tasks"][0] == speech
    assert missing["protected_regressions"] == ["speech"]
    assert missing["tasks"][1]["protection"]["regression"] is None
    assert compare(plan, rows[1:])["protected_regressions"] == []


def test_minimum_and_tolerance_are_distinct_from_full_coverage():
    plan = design({"task_ref": "text", "repeats": 2, "protected_tolerance": 0.25},
                  minimum_samples=3, tolerance=0.25)
    rows = rounds(plan, new=(1, 4), old=(1.25, 5))
    report = compare(plan, rows)
    task, = report["tasks"]
    assert report["benefit_ratio"] == 0.8
    assert report["same_budget_direction"] is task["protection"]["regression"] is None
    assert task["gaps"] == ["below_minimum_samples"]
    plan["minimum_samples"] = 2
    task, = compare(plan, rows)["tasks"]
    assert task["same_budget_direction"] == 0
    assert task["protection"]["regression"] is False


@pytest.mark.parametrize("change", [
    {"schema": "comparison-v1"}, {"plan_id": " "}, {"method": "auto"},
    {"arms": ["new", "new"]}, {"minimum_samples": True}, {"tolerance": -0.5},
    {"tasks": []}, {"tasks": [{"task_ref": "x", "repeats": 1}] * 2},
    {"tasks": [{"task_ref": "x", "repeats": False}]},
    {"tasks": [{"task_ref": "x", "repeats": 1, "target": 0}]},
    {"tasks": [{"task_ref": "x", "repeats": 1, "protected_tolerance": math.nan}]},
    {"method": "paired"}, {"extra_policy": True},
])
def test_reject_invalid_plans(change):
    with pytest.raises(ValueError):
        compare(design(**change), [])


@pytest.mark.parametrize("keys", [
    {"new": ["x", "y", "z"]},
    {"new": ["x", "x", "z"], "old": ["x", "y", "z"]},
    {"new": ["x", "y", "z"], "old": ["x", "y", "w"]},
    {"new": ["x", "y"], "old": ["x", "y"]},
])
def test_require_exactly_one_position_per_arm_per_planned_key(keys):
    plan = matched()
    plan["tasks"][0]["pair_keys"] = keys
    with pytest.raises(ValueError):
        compare(plan, [])


@pytest.mark.parametrize("change", [
    {"plan_id": "other"}, {"schema": "candidate-v1"}, {"repeat": True}, {"repeat": 4},
    {"arm": "other"}, {"task_ref": "other"}, {"benefit": True}, {"benefit": math.inf},
    {"benefit": 0}, {"budget": "ok"}, {"selection": "pending"}, {"quality": True},
    {"pair_key": "unplanned"}, {"execution_id": "text-old-1"}, {"conditions_verified": 1},
    {"disqualified": 0},
])
def test_reject_foreign_malformed_or_reused_results(change):
    plan = design()
    rows = rounds(plan)
    rows[0].update(change)
    with pytest.raises(ValueError):
        compare(plan, rows)


def test_conflicting_redelivery_never_selects_the_last_result():
    plan = design()
    rows = rounds(plan)
    for conflict in ({"benefit": 5}, {"budget": "unknown"}, {"execution_id": "different"}):
        with pytest.raises(ValueError, match="Conflicting"):
            compare(plan, [*rows, {**rows[0], **conflict}])


@pytest.mark.parametrize("make_plan", [design, matched])
def test_missing_and_invalid_rounds_are_not_successful_observations(make_plan):
    plan = make_plan()
    empty, = compare(plan, [])["tasks"]
    assert empty["benefit_ratio"]["eligible"] == 0
    assert empty["attainment"]["difference"] == [-1, 1]
    rows = rounds(plan)
    rows[0]["budget"] = "over"
    rows[1]["quality"] = "failed"
    rows[2]["selection"] = "no_final"
    result, = compare(plan, rows)["tasks"]
    assert result["attainment"]["rates"]["new"] == [0, 0]
    assert result["benefit_ratio"]["value"] is None
    assert result["benefit_ratio"]["observed"] is None
    assert [row["benefit"] for row in result["positions"]["new"]] == [2, None, None]


@pytest.mark.parametrize("make_plan", [design, matched])
def test_missing_usage_withholds_same_budget_direction_but_keeps_effect(make_plan):
    plan = make_plan()
    plan["tasks"][0]["protected_tolerance"] = 0.2
    rows = rounds(plan, new=(1, 1, 1), old=(2, 2, 2))
    rows[2]["budget"] = "unknown"
    result = compare(plan, rows)
    task, = result["tasks"]
    assert result["benefit_ratio"] == 0.5
    assert result["protected_regressions"] == ["text"]
    assert task["gaps"] == ["budget_not_verified_within_limits"]
    assert task["same_budget_direction"] is None
    assert task["attainment"]["rates"]["new"] == [0, 0]
    rows[2]["selection"] = "unknown"
    task, = compare(plan, rows)["tasks"]
    assert task["positions"]["new"][2]["benefit"] == 1
    assert task["protection"]["regression"] is None


@pytest.mark.parametrize("make_plan", [design, matched])
@pytest.mark.parametrize("left,right", [(1e308, 1e-300), (1e-300, 1e308)])
def test_unrepresentable_ratios_leave_a_gap_and_serialize(make_plan, left, right):
    plan = make_plan()
    report = compare(plan, rounds(plan, (left,) * 3, (right,) * 3))
    json.dumps(report, allow_nan=False)
    assert report["benefit_ratio"] is report["same_budget_direction"] is None
    task, = report["tasks"]
    if task["pairs"]:
        assert {pair["gap"] for pair in task["pairs"]} == {"unrepresentable_ratio"}
    else:
        assert "unrepresentable_ratio" in task["gaps"]


@pytest.mark.parametrize("method", ["paired", "independent"])
def test_even_samples_use_geometric_middle_and_task_weights_are_equal(method):
    plan = design({"task_ref": "audio", "repeats": 2}, {"task_ref": "text", "repeats": 1},
                  method=method)
    if method == "paired":
        for task in plan["tasks"]:
            task["pair_keys"] = {arm: ["x", "y"][:task["repeats"]] for arm in plan["arms"]}
    report = compare(plan, rounds(plan, new=(1, 16), old=(1, 1)))
    assert [task["benefit_ratio"]["value"] for task in report["tasks"]] == [4, 1]
    assert report["benefit_ratio"] == pytest.approx(2)
    assert report["same_budget_direction"] == 1


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("a,b", [(10, 1), (3, 11), (1e300, 1)])
def test_offsetting_tasks_are_neutral_in_both_arm_orders(paired, extra, a, b):
    plan = design(*[{"task_ref": str(i), "repeats": 1} for i in range(2 + extra)])
    if paired:
        plan["method"] = "paired"
        for task in plan["tasks"]:
            task["pair_keys"] = {"new": ["shared"], "old": ["shared"]}
    rows = rounds(plan, new=(1,), old=(1,))
    for row, value in zip(rows, (a, b, b, a)):
        row["benefit"] = value
    for arms in (["new", "old"], ["old", "new"]):
        plan["arms"] = arms
        result = compare(plan, rows)
        assert result["benefit_ratio"] == 1
        assert result["same_budget_direction"] == 0


@pytest.mark.parametrize("toward,direction", [(0, -1), (2, 1)])
def test_aggregate_preserves_a_one_step_difference(toward, direction):
    plan = design({"task_ref": "audio", "repeats": 1}, {"task_ref": "text", "repeats": 1})
    step = math.nextafter(1.0, toward)
    rows = rounds(plan, new=(step,), old=(1,))
    rows[0]["benefit"] *= 8
    rows[2]["benefit"] /= 8
    result = compare(plan, rows)
    assert result["benefit_ratio"] == step
    assert result["same_budget_direction"] == direction


@pytest.mark.parametrize("arms,expected", [(["new", "old"], 0.8), (["old", "new"], 1.25)])
def test_independent_middle_products_tie_at_both_protected_limits(arms, expected):
    plan = design({"task_ref": "text", "repeats": 2, "protected_tolerance": 0.25},
                  minimum_samples=2, tolerance=0.25)
    rows = rounds(plan, new=(4, 12), old=(5, 15))
    plan["arms"] = arms
    result = compare(plan, rows)
    task, = result["tasks"]
    assert result["benefit_ratio"] == task["benefit_ratio"]["value"] == expected
    assert result["same_budget_direction"] == task["same_budget_direction"] == 0
    assert task["protection"]["regression"] is False
    assert result["protected_regressions"] == []
