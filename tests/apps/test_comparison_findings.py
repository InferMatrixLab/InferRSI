"""Offline Case Trace findings must respect the original Benchmark comparisons."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from inferrsi.apps.views.comparison_findings import comparison_findings
from inferrsi.apps.views.comparison_report import write_comparison_report
from inferrsi.apps.views.comparison_trace import comparison_review
from inferrsi.benchmark.comparison import final_performance, summarize
from inferrsi.benchmark.summary import POLICY, comparison
from tests.benchmark.test_benchmark_metrics import summary
from tests.benchmark.test_comparison_report import _attempt, report


def _snapshot(focus="knowledge", *, duplex=False, missing_tokens=False):
    doc = report()
    arms = {"knowledge": ("on", "off"), "inferrsi": ("inferrsi", "plain"),
            "analyzer": ("candidate", "baseline"), "indexer": ("candidate", "baseline")}[focus]
    task = "vllm-omni-minicpmo-duplex-npu" if duplex else "task"
    doc.update(focus=focus, plan_digest="d" * 64, tasks=[task])
    if missing_tokens:
        doc["policy"] = {**doc["policy"], "metrics": ["speedup", "tokens"]}
    for side, trial in enumerate(doc["trials"]):
        speedup = trial["metrics"]["speedup"]
        trial["observed_settings"] = {
            "model": "test-model", "effort": "high", "environment_id": "cpu",
            "environment_fingerprint": "a" * 64, "knowledge_policy_violation": False,
        }
        if focus == "inferrsi":
            trial["observed_settings"]["optimizer"] = arms[side]
        owner = "grading_job" if arms[side] == "plain" else "attempt"
        trial.update(id=f"{task}-r001-{arms[side]}", condition=arms[side], task=task,
                     metrics_comparable=True, benchmark_metrics=summary(speedup=speedup),
                     attempts=[_attempt(1, "completed", campaign_ownership=owner)])
        assessment = {"status": "completed", "verdict": "PASS", "quality_passed": True}
        trial["final"] = {"speedup": speedup, "binding": {"verified": True},
                          "assessment": assessment, "delivery_accepted": True,
                          "selected_candidate": {"kind": "candidate",
                                                 "candidate_id": "candidate-001"}}
        if duplex:
            assessment.update(metric="median_ttfp_ms", baseline_ms=1800, baseline_rtf=1.3,
                              candidate_ms=1800 / speedup, candidate_rtf=(0.95, 0.97)[side],
                              rtf_target_met=True, overlap_passed=True)

    doc["assessment"] = summarize(doc["trials"], [task], 1, doc["policy"], arms=arms, focus=focus)
    metrics = comparison(doc["trials"], [task], 1, POLICY, arms=arms)
    doc.update(benchmark_metrics=metrics,
               final_performance=final_performance(metrics, doc["policy"]))
    return doc


def _inputs(doc):
    raw = json.dumps(doc).encode()
    trace = comparison_review(doc, hashlib.sha256(raw).hexdigest())
    return raw, json.dumps(trace).encode()


def _finding(doc):
    return comparison_findings(*_inputs(doc))["findings"][0]


def test_native_export_binds_the_current_attempt_and_excludes_private_details(tmp_path):
    doc = _snapshot("inferrsi", duplex=True)
    left, right = doc["trials"]
    left["attempts"] = [_attempt(1, "failed", native_session={"session_id": "private-1"}),
                        _attempt(2, "completed", campaign_ownership="attempt")]
    left["trace"][0].update(strategy="private-2", hypothesis="private-3",
                            knowledge_refs=["private-4"], speedup=3, best_speedup=3)
    doc["trials"] = [right, left]  # Report iteration order is not the arm order.
    paths = write_comparison_report(doc, tmp_path / "report", case_trace=True)
    inputs = tuple(Path(paths[key]).read_bytes() for key in ("json", "trace"))
    findings = comparison_findings(*inputs)
    assert findings == comparison_findings(*inputs)
    assert "private-" not in json.dumps(findings)
    assert findings["allowed_use"] == "review_only" and not findings["eligible_for_evolver"]
    assert findings["plan_digest"] == doc["plan_digest"]
    assert findings["report_sha256"] == hashlib.sha256(inputs[0]).hexdigest()
    assert findings["trace_sha256"] == hashlib.sha256(inputs[1]).hexdigest()
    pair, = findings["findings"]
    assert not pair["gaps"] and pair["efficiency_eligible"]
    side = pair["sides"][1]
    assert side["current_attempt"] == 2 and side["attempts"][0]["status"] == "failed"
    first, rejected = side["rounds"]
    assert first["metrics"][0]["unit"] is None and first["metrics"][0]["value"] == 3
    assert first["extensions"]["quality_passed"] is None  # Legacy verdict only.
    assert not rejected["metrics"]  # Never fill a missing measurement with best_speedup.
    assert side["final"]["extensions"]["attempt"] == 2
    assert pair["aligned_rounds"][0] == {
        "round": 1,
        "treatment": {"trial_id": left["id"], "attempt_id": "attempt-2:round-1",
                      "ref": "/trials/1/trace/0"},
        "reference": {"trial_id": right["id"], "attempt_id": "attempt-1:round-1",
                      "ref": "/trials/0/trace/0"},
    }
    speed, ttfp, rtf = pair["metrics"]
    assert speed["delta"] == 0.5 and speed["treatment"] == 2
    assert ttfp["delta"] == -300 and ttfp["unit"] == "ms"
    assert ttfp["refs"]["inferrsi"] == "/trials/1/final/assessment/candidate_ms"
    assert rtf["delta"] == -0.02 and rtf["reference"] == 0.97
    assert "packet_timestamps" in pair["unavailable_in_summary"]


def test_efficiency_exclusion_does_not_erase_performance_or_imply_a_budget_win():
    pair = _finding(_snapshot(missing_tokens=True))
    assert pair["efficiency_eligible"] is False
    assert pair["metrics"][0]["delta"] == 0.5


def test_missing_repeat_does_not_invalidate_a_different_repeat_or_supply_a_direction():
    doc = _snapshot()
    doc["repeats"] = 2
    for trial in deepcopy(doc["trials"]):
        trial.update(id=trial["id"].replace("r001", "r002"), repeat=2, status="pending",
                     eligible=False, attempts=[_attempt(1, "pending")], trace=[], final=None,
                     metrics_comparable=False, benchmark_metrics=None)
        doc["trials"].append(trial)
    doc["assessment"] = summarize(doc["trials"], doc["tasks"], 2, doc["policy"])
    doc["benchmark_metrics"] = comparison(doc["trials"], doc["tasks"], 2, POLICY)
    doc["final_performance"] = final_performance(doc["benchmark_metrics"], doc["policy"])
    assert doc["final_performance"]["tasks"][0]["direction"] is None
    valid, pending = comparison_findings(*_inputs(doc))["findings"]
    assert valid["metrics"][0]["delta"] == 0.5 and "direction" not in valid
    assert pending["metrics"][0]["delta"] is None and pending["gaps"]
    assert all(not s["rounds"] and s["final"] is None for s in pending["sides"])


def test_align_by_recorded_round_with_gaps_and_interrupted_decisions():
    doc = _snapshot()
    first, second = doc["trials"]
    first["trace"] = [
        {"round": n, "assessment_status": "interrupted" if n == 4 else "completed",
         "adopted": None if n == 8 else n in (1, 10), "speedup": 2}
        for n in (1, 2, 3, 4, 5, 7, 8, 9, 10)]
    second["trace"] = [{"round": n, "assessment_status": "completed", "adopted": False}
                       for n in (2, 6, 9)]
    pair = _finding(doc)
    assert [row["round"] for row in pair["aligned_rounds"]] == [2, 9]
    assert pair["aligned_rounds"][1]["treatment"]["ref"] == "/trials/0/trace/7"
    left, right = pair["sides"]
    assert left["first_adopted_round"] == 1
    assert left["non_adoption_intervals"] == [{"start_round": 2, "end_round": 3}]
    assert right["first_adopted_round"] is None and not right["non_adoption_intervals"]


@pytest.mark.parametrize("damage", [
    "missing_arm", "duplicate_arm", "duplicate_id", "wrong_pair", "missing_plan",
    "incomparable", "pending", "unbound_final", "no_final", "unverified", "quality_failed",
    "bad_policy", "wrong_focus", "wrong_repeat", "contradictory_final", "excluded_pairs",
    "no_reported_performance", "duplicate_pair",
])
def test_gaps_withhold_deltas_but_keep_each_independent_observation(damage):
    doc = _snapshot("analyzer")
    first, second = doc["trials"]
    if damage == "missing_arm":
        doc["trials"].pop()
    elif damage == "duplicate_arm":
        doc["trials"].append(deepcopy(second))
    elif damage == "duplicate_id":
        second["id"] = first["id"]
    elif damage == "wrong_pair":
        doc["assessment"]["pairs"][0]["candidate"] = second["id"]
    elif damage == "missing_plan":
        del doc["plan_digest"]
    elif damage == "incomparable":
        second["metrics_comparable"] = False
    elif damage == "pending":
        second.update(status="pending", attempts=[_attempt(1, "pending")], final=None, trace=[])
    elif damage == "unbound_final":
        second["final"]["binding"]["verified"] = False
    elif damage == "no_final":
        second["final"] = None
    elif damage == "unverified":
        second["attempts"][0]["reverification"] = {"verified": False, "status": "blocked"}
    elif damage == "quality_failed":
        second["final"]["assessment"]["quality_passed"] = False
    elif damage == "bad_policy":
        second["benchmark_metrics"]["metrics_schema_version"] = True
    elif damage == "wrong_focus":
        doc["focus"] = "inferrsi"
    elif damage == "wrong_repeat":
        doc["assessment"]["pairs"][0]["repeat"] = True
    elif damage == "excluded_pairs":
        doc["final_performance"]["tasks"][0]["eligible_pairs"] = 0
    elif damage == "no_reported_performance":
        doc["final_performance"]["tasks"][0]["value"] = None
    elif damage == "duplicate_pair":
        doc["assessment"]["pairs"] *= 2
    else:
        second["final"]["speedup"] = 3
    pair = _finding(doc)
    assert pair["gaps"] and all(item["delta"] is None for item in pair["metrics"])
    assert not pair["aligned_rounds"]
    assert pair["sides"][0]["final_speedup"] == 2


@pytest.mark.parametrize("damage", ["stale_bytes", "wrong_attempt", "typed_value"])
def test_report_and_trace_must_match_before_comparing(damage):
    raw, view = _inputs(_snapshot("indexer"))
    trace = json.loads(view)
    if damage == "stale_bytes":
        raw += b" "
    elif damage == "wrong_attempt":
        trace["cases"][0]["extensions"]["comparison"]["current_attempt"] = 2
    else:
        trace["cases"][0]["attempts"][0]["round"] = True
    result = comparison_findings(raw, json.dumps(trace).encode())
    pair, = result["findings"]
    assert "trace_mismatch" in pair["gaps"]
    assert pair["metrics"][0]["delta"] is None


def test_missing_duplex_measurements_stay_local_and_never_come_from_speedup():
    doc = _snapshot("inferrsi", duplex=True)
    assessment = doc["trials"][1]["final"]["assessment"]
    del assessment["candidate_ms"]
    speed, ttfp, rtf = _finding(doc)["metrics"]
    assert speed["delta"] == 0.5 and rtf["delta"] == -0.02
    assert ttfp["delta"] is None and ttfp["reference"] is None
    assessment["baseline_rtf"] = 1.12
    assert "duplex_baseline_unmatched" in _finding(doc)["metrics"][2]["gaps"]


def test_malformed_or_ambiguous_json_is_not_a_snapshot():
    raw, trace = _inputs(_snapshot())
    for bad in [b"[]", b"{}", b'{"schema_version":1,' + raw[1:],
                b'{"schema_version":true}', b"not-json", b"\xff", b'{"a":1e9999}', b'{"a":NaN}']:
        with pytest.raises(ValueError):
            comparison_findings(bad, trace)

@pytest.mark.parametrize("damage", [
    "swapped_ids", "unbound_attempt", "wrong_owner", "attempt_eligibility", "settings",
    "conflicting_summary", "failed_without_quality", "conflicting_latency", "conflicting_gate",
])
def test_matching_projection_does_not_validate_inconsistent_source(damage):
    doc = _snapshot("inferrsi", duplex=True)
    left, right = doc["trials"]
    if damage == "swapped_ids":
        left["id"], right["id"] = right["id"], left["id"]
        doc["assessment"]["pairs"][0].update(inferrsi=left["id"], plain=right["id"])
    elif damage == "wrong_owner":
        right["attempts"][0]["campaign_ownership"] = "attempt"
    elif damage == "unbound_attempt":
        left["attempts"][0]["campaign_ownership"] = "legacy_trial_only"
    elif damage == "attempt_eligibility":
        left["attempts"][0]["eligible"] = False
    elif damage == "settings":
        left["observed_settings"]["model"] = "different"
    elif damage == "conflicting_summary":
        scores = doc["benchmark_metrics"]["tasks"][0]["metrics"]
        scores["performance_benefit_ratio"].update(eligible_pairs=0, value=None)
    elif damage == "failed_without_quality":
        left["final"]["assessment"].update(verdict="FAIL", quality_passed=None)
    elif damage == "conflicting_latency":
        left["final"]["assessment"]["candidate_ms"] = 2500
    else:
        left["final"]["assessment"]["rtf_target_met"] = False
    pair = _finding(doc)
    assert pair["gaps"] and all(metric["delta"] is None for metric in pair["metrics"])
    assert pair["sides"][0]["final"]["status"] == "completed"

@pytest.mark.parametrize("field", ["model", "effort", "environment_id", "environment_fingerprint"])
@pytest.mark.parametrize("missing", [None, "", "  ", False])
def test_identical_missing_observations_are_not_a_match(field, missing):
    doc = _snapshot("inferrsi", duplex=True)
    for trial in doc["trials"]:
        trial["observed_settings"][field] = missing
    finding = _finding(doc)
    assert "missing_or_invalid_observed_settings" in finding["gaps"]
    assert not finding["aligned_rounds"]
    assert all(m["delta"] is None for m in finding["metrics"])
    assert finding["sides"][0]["duplex"]["candidate_ms"] == 900


def test_absent_host_observations_leave_both_sides_unpaired():
    doc = _snapshot()
    for trial in doc["trials"]:
        del trial["observed_settings"]
    assert _finding(doc)["metrics"][0]["delta"] is None
