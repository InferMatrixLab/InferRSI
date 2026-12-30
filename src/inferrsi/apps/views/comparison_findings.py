"""Read-only paired findings from a comparison report and its Case Trace projection.

The caller supplies two authorized snapshots. Matching them establishes consistency,
not the authenticity of the original experiment or permission to publish its data.
"""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal

from .case_trace import LIMITS, from_search
from .comparison_trace import comparison_review

_ARMS = {
    "knowledge": ("on", "off"), "inferrsi": ("inferrsi", "plain"),
    "indexer": ("candidate", "baseline"), "analyzer": ("candidate", "baseline"),
}
_DUPLEX = "vllm-omni-minicpmo-duplex-npu"
_OBSERVED = ("model", "effort", "environment_id", "environment_fingerprint")


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def _finite(token):
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("Non-finite comparison input")
    return number


def _document(raw, version):
    if not isinstance(raw, bytes):
        raise ValueError("Expected snapshot bytes")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                           parse_float=_finite, parse_constant=_finite)
    except RecursionError as e:
        raise ValueError("Invalid comparison snapshot") from e
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int
            or value["schema_version"] != version):
        raise ValueError("Unsupported snapshot version")
    return value


def _canonical(value):
    # Typed equality: in particular JSON true cannot stand for round 1 or a metric.
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _positive(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def _decisions(rounds):
    """Describe only explicit decisions in this attempt, never the order of source edits."""
    first, intervals = None, []
    for row in rounds:
        if row["status"] != "completed":
            continue
        number, adopted = row["round"], row["extensions"]["adopted"]
        if adopted is True and first is None:
            first = number
        if adopted is False:
            if intervals and intervals[-1]["end_round"] + 1 == number:
                intervals[-1]["end_round"] = number
            else:
                intervals.append({"start_round": number, "end_round": number})
    return {"first_adopted_round": first,
            "non_adoption_intervals": [r for r in intervals if r["end_round"] > r["start_round"]]}


def _aligned_rounds(sides, arms):
    """Round alignment is for navigation only, not proof of equal work or parentage."""
    index = {side["condition"]: {
        r["round"]: {"trial_id": side["trial_id"], "attempt_id": r["attempt_id"], "ref": r["ref"]}
        for r in side["rounds"]} for side in sides}
    left, right = (index[arm] for arm in arms)
    return [{"round": n, "treatment": left[n], "reference": right[n]}
            for n in sorted(left.keys() & right.keys())]


def _side(trial, case, matches, unique_id):
    source = case["extensions"]["comparison"]
    history = source["attempts"]
    current = history[-1]
    check = current["reverification"]
    gaps = []
    if not matches:
        gaps.append("trace_mismatch")
    if not unique_id:
        gaps.append("ambiguous_trial_id")
    ownership = "grading_job" if source["condition"] == "plain" else "attempt"
    if (source["status"] != "completed"
            or (check and (check["verified"] is not True or check["status"] != source["status"]))
            or current["status"] != source["status"]
            or source["eligible"] is None or current["eligible"] != source["eligible"]
            or (check and check["eligible"] != source["eligible"])
            or current["campaign_ownership"] != ownership):
        gaps.append("current_attempt_unverified")
    observed = trial.get("observed_settings")
    if (not isinstance(observed, dict)
            or any(not isinstance(observed.get(k), str) or not observed[k].strip()
                   for k in _OBSERVED)
            or observed.get("knowledge_policy_violation") is not False
            or (source["focus"] == "inferrsi"
                and observed.get("optimizer") != source["condition"])):
        gaps.append("missing_or_invalid_observed_settings")
    if source["metrics_comparable"] is not True:
        gaps.append("metrics_incomparable")
    if source["focus"] == "inferrsi" and source["eligible"] is not True:
        gaps.append("ineligible_inferrsi_trial")

    rows = case["attempts"]
    final = rows[-1] if rows and rows[-1]["phase"] == "final" else None
    rounds = rows[:-1] if final else rows
    if any(b["round"] <= a["round"] for a, b in zip(rounds, rounds[1:])):
        raise ValueError("Unordered comparison rounds")
    if (not final or final["status"] != "completed" or final["verdict"] not in ("PASS", "FAIL")
            or final["extensions"]["binding_verified"] is not True
            or final["extensions"]["quality_passed"] is False
            or (final["verdict"] == "FAIL" and final["extensions"]["quality_passed"] is not True)):
        gaps.append("verified_final_unavailable")
    # Benchmark can retain comparable finals despite gaps in efficiency accounting.
    summary = trial.get("benchmark_metrics") or {}
    version = summary.get("metrics_schema_version")
    speedup = (_positive(summary.get("final_speedup"))
               if type(version) is int and version == 1 and final else None)
    if speedup is None:
        gaps.append("versioned_final_speedup_unavailable")
    elif final["metrics"] and final["metrics"][0]["value"] != speedup:
        gaps.append("conflicting_final_speedup")

    side = {"trial_id": trial["id"], "case_id": case["case_id"] if matches else None,
            "gaps": gaps, "exclusion_ref": source["ref"] + "/gaps" if trial.get("gaps") else None,
            "attempts": history, "rounds": rounds, **_decisions(rounds),
            "final": final, "final_speedup": speedup,
            **{k: source[k] for k in ("condition", "current_attempt", "status", "eligible",
                                      "metrics_comparable", "ref")}}
    if source["task"] == _DUPLEX and final and final["status"] == "completed":
        assessment = (trial.get("final") or {}).get("assessment") or {}
        if assessment.get("metric") == "median_ttfp_ms":
            side["duplex"] = {
                **{k: _positive(assessment.get(k)) for k in (
                    "baseline_ms", "candidate_ms", "baseline_rtf", "candidate_rtf")},
                **{k: assessment[k] if type(assessment.get(k)) is bool else None
                   for k in ("rtf_target_met", "overlap_passed")},
                "ref": source["ref"] + "/final/assessment",
            }
            duplex = side["duplex"]
            # Check consistency of published facts only. No regrading or reconstruction.
            if (duplex["overlap_passed"] is False
                    or (final["verdict"] == "PASS" and duplex["rtf_target_met"] is False)):
                gaps.append("conflicting_duplex_gates")
            if (final["extensions"]["selection"] == "candidate" and speedup
                    and duplex["baseline_ms"] and duplex["candidate_ms"]
                    and not math.isclose(duplex["baseline_ms"] / duplex["candidate_ms"],
                                         speedup, rel_tol=1e-12)):
                gaps.append("conflicting_duplex_latency")
    return side


def _metric(sides, arms, name, unit, window, field, gaps):
    """Only pair unique observations. A missing condition remains explicitly absent."""
    values, refs = {}, {}
    for arm in arms:
        rows = [side for side in sides if side["condition"] == arm]
        row = rows[0] if len(rows) == 1 else {}
        if field == "final_speedup":
            path = "/benchmark_metrics/final_speedup"
            value = row.get(field)
        else:
            path = "/final/assessment/" + field
            value = row.get("duplex", {}).get(field)
        values[arm] = value
        refs[arm] = row["ref"] + path if value is not None else None
    treatment, reference = (values[arm] for arm in arms)
    if treatment is None or reference is None:
        gaps = [*gaps, "missing_observation"]
    return {"name": name, "unit": unit, "window": window, "refs": refs,
            "treatment": treatment, "reference": reference, "gaps": gaps,
            "delta": None if gaps else float(Decimal(str(treatment)) - Decimal(str(reference)))}


def _finding(key, sides, arms, pairs, report, common, settings):
    task, repeat = key
    repeats = report["repeats"]
    gaps = list(common)
    if Counter(row["condition"] for row in sides) != Counter(arms):
        gaps.append("missing_or_duplicate_arm")
    pair_index, pair = pairs[0] if len(pairs) == 1 else (None, {})
    if (type(pair.get("eligible")) is not bool
            or any(pair.get(s["condition"]) != s["trial_id"] for s in sides)):
        gaps.append("pair_binding_unavailable")
    gaps.extend(sorted({gap for s in sides for gap in s["gaps"]}))
    if (len(sides) == 2 and "missing_or_invalid_observed_settings" not in gaps
            and any(settings[0][k] != settings[1][k] for k in _OBSERVED)):
        gaps.append("observed_settings_mismatch")
    performance = (report.get("final_performance") or {}).get("tasks", [])
    rows = [(i, row) for i, row in enumerate(performance) if row.get("task") == task]
    perf_index, perf = rows[0] if len(rows) == 1 else (None, {})
    summaries = [t["metrics"]["performance_benefit_ratio"]
                 for t in (report.get("benchmark_metrics") or {}).get("tasks", [])
                 if t.get("task") == task]
    if len(summaries) != 1 or any(
        _canonical(summaries[0].get(k)) != _canonical(perf.get(k))
        for k in ("eligible_pairs", "planned_pairs", "value")
    ):
        gaps.append("conflicting_performance_summary")
    # A partial task may contain a valid repeat. Never infer a task-level direction.
    if (type(perf.get("planned_pairs")) is not int or perf["planned_pairs"] != repeats
            or type(perf.get("eligible_pairs")) is not int
            or not 0 < perf["eligible_pairs"] <= repeats
            or (perf["eligible_pairs"] == repeats and _positive(perf.get("value")) is None)):
        gaps.append("final_performance_unavailable")
    metrics = [_metric(sides, arms, "final_speedup", "ratio", "independent_final",
                       "final_speedup", gaps)]
    missing = ["parent_revision", "candidate_diff", "runtime_path", "stage_timings"]
    if task == _DUPLEX:
        missing.extend(("round_ttfp_ms", "round_rtf", "packet_timestamps"))
        baseline = [(s.get("duplex", {}).get("baseline_ms"),
                     s.get("duplex", {}).get("baseline_rtf")) for s in sides]
        problems = list(gaps)
        if len(set(baseline)) != 1 or any(None in row for row in baseline):
            problems.append("duplex_baseline_unmatched")
        metrics.extend([
            _metric(sides, arms, "median_ttfp_ms", "ms", "speech_end_to_first_packet",
                    "candidate_ms", problems),
            _metric(sides, arms, "median_sustained_rtf", "ratio",
                    "first_to_last_packet_over_remaining_audio", "candidate_rtf", problems),
        ])
    return {
        "task": task, "repeat": repeat, "sides": sides, "metrics": metrics, "gaps": gaps,
        "aligned_rounds": [] if gaps else _aligned_rounds(sides, arms),
        "pair_ref": f"/assessment/pairs/{pair_index}" if pair else None,
        "final_performance_ref": (f"/final_performance/tasks/{perf_index}"
                                  if perf_index is not None else None),
        "efficiency_eligible": pair["eligible"] if not gaps else None,
        "unavailable_in_summary": missing,
        "observation": "paired_final_difference" if not gaps else "unpaired_observations",
        "verification_plan": (
            "Verify the missing or conflicting bindings before comparing finals." if gaps else
            "Check packet timings at fixed PCM. A later first packet without an earlier last "
            "packet can lower sustained RTF without earlier completion." if task == _DUPLEX else
            "Isolate one change on the same parent. Check whether the endpoint also improves "
            "when the local signal improves at unchanged quality."
        ),
    }


def comparison_findings(report_bytes: bytes, trace_bytes: bytes) -> dict:
    """Return descriptive final deltas (treatment minus reference), never a new verdict.

    Malformed input raises ValueError. Unpaired and incomparable rows retain their
    report-side observations with explicit gaps. Only the safe projection is exposed.
    """
    report, trace = _document(report_bytes, 1), _document(trace_bytes, 2)
    digest = hashlib.sha256(report_bytes).hexdigest()
    focus = report.get("focus")
    if not isinstance(focus, str) or focus not in _ARMS or trace.get("kind") != "trace_review":
        raise ValueError("Expected comparison report and Case Trace")
    arms = _ARMS[focus]
    try:
        expected = comparison_review(report, digest)
        cases = trace.pop("cases")
        if not isinstance(cases, list) or not isinstance(report["tasks"], list):
            raise ValueError("Invalid comparison snapshot")
        projected = expected.pop("cases")
        common = []
        if len(cases) != len(projected) or _canonical(trace) != _canonical(expected):
            common.append("trace_envelope_mismatch")
        plan = report.get("plan_digest")
        if not isinstance(plan, str) or not re.fullmatch("[0-9a-f]{64}", plan):
            plan = None
            common.append("missing_plan_digest")
        summary = report.get("benchmark_metrics") or {}
        final = report.get("final_performance") or {}
        if (type(summary.get("metrics_schema_version")) is not int
                or summary["metrics_schema_version"] != 1
                or final.get("metric") != "performance_benefit_ratio"
                or any((doc.get("treatment"), doc.get("reference")) != arms
                       for doc in (summary, final))):
            common.append("unsupported_performance_contract")

        groups, pairs, observed = defaultdict(list), defaultdict(list), defaultdict(list)
        for i, pair in enumerate(report.get("assessment", {}).get("pairs", [])):
            if type(pair["repeat"]) is int:
                pairs[pair["task"], pair["repeat"]].append((i, pair))
        ids = Counter(t["id"] for t in report["trials"])
        for i, (trial, case) in enumerate(zip(report["trials"], projected, strict=True)):
            tid = trial["id"]
            if not isinstance(tid, str) or not re.fullmatch("[a-z0-9-]+", tid):
                raise ValueError("Invalid trial ID")
            matched = i < len(cases) and _canonical(cases[i]) == _canonical(case)
            side = _side(trial, case, matched, ids[tid] == 1)
            if (tid != f"{trial['task']}-r{trial['repeat']:03d}-{trial['condition']}"
                    or report["tasks"].count(trial["task"]) != 1
                    or type(report["repeats"]) is not int
                    or trial["repeat"] > report["repeats"]):
                side["gaps"].append("outside_declared_matrix")
            key = (trial["task"], trial["repeat"])
            groups[key].append(side)
            observed[key].append(trial.get("observed_settings") or {})
        findings = [_finding(key, sides, arms, pairs[key], report, common, observed[key])
                    for key, sides in groups.items()]
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError) as e:
        raise ValueError("Invalid comparison snapshot") from e
    return {
        "kind": "comparison_findings", "schema_version": 1, "algorithm_version": 1,
        "summary_only": True,
        **LIMITS, "report_sha256": digest, "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "plan_digest": plan, "focus": focus, "treatment": arms[0], "reference": arms[1],
        "findings": findings,
    }


def managed_round_findings(trace_bytes: bytes) -> dict:
    """Separate the task gate from the selection reason for one managed CLI session.

    A managed trace retains two views of a submission. Bind their attempt IDs before
    interpreting a gate. Do not expose strategy text, queries or free-form errors.
    """
    trace = _document(trace_bytes, 2)
    try:
        case, = trace["cases"]
        path = case["search_path"]
        if (trace["kind"] != "trace_review" or case["kind"] != "case_trace"
                or type(case["schema_version"]) is not int or case["schema_version"] != 1
                or case["source"] != "managed" or path["source"] != "managed"
                or any(d.get("allowed_use") != "review_only"
                       or d.get("eligible_for_evolver") is not False for d in (trace, case, path))
                or trace["campaign_id"] != path["campaign_id"]
                or case["case_id"] != "managed:" + path["campaign_id"]):
            raise ValueError("Expected a managed session snapshot")

        # Reproduce the native projection so the selected score, verdict and
        # retry all refer to the same attempt, even with repeated round numbers.
        if _canonical(from_search(path)["attempts"]) != _canonical(case["attempts"]):
            raise ValueError("Conflicting managed attempt")
        rows = []
        for index, (attempt, step) in enumerate(zip(
                case["attempts"], path["iterations"], strict=True)):
            decision = step["decision"]
            n = step["round"]
            key = step.get("attempt_id")
            if (type(n) is not int or n < 1 or not isinstance(key, str) or not key.strip()
                    or key != decision.get("attempt_id") or key != attempt["attempt_id"]
                    or attempt["candidate_id"] != decision["candidate_id"]):
                raise ValueError("Conflicting managed attempt")
            completed = decision["status"] == "completed"
            score = decision.get("score")
            if score is not None and type(score) not in (int, float):
                raise ValueError("Invalid managed score")
            verdict = decision.get("verdict")
            adopted = {"adopted": True, "rejected": False}.get(decision["outcome"])
            gate = decision.get("assessment_reason")
            reason = decision.get("reason")
            rows.append({
                "round": n, "attempt_ref": f"/cases/0/attempts/{index}",
                "decision_ref": f"/cases/0/search_path/iterations/{index}/decision",
                "completed": completed, "adopted": adopted if completed else None,
                "task_score": score if completed else None,
                "verdict": verdict if verdict in ("PASS", "FAIL", "INCONCLUSIVE") else None,
                "selection_reason": reason if reason in (
                    "adopted", "not_eligible", "not_better_than_best", "baseline_identity"
                ) else None,
                "assessment_reason": gate if completed and gate in (
                    "rtf_target_missed", "ttfp_improved", "no_improvement") else None,
            })
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError) as e:
        raise ValueError("Invalid managed session trace") from e

    return {
        "kind": "managed_round_findings", "schema_version": 1, "algorithm_version": 1,
        **LIMITS, "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "rounds": rows,
        "rtf_miss_refs": [r["decision_ref"] for r in rows
                          if r["assessment_reason"] == "rtf_target_missed"],
    }
