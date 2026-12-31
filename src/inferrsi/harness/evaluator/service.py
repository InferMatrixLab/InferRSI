"""Decide service stages from frozen rules and already collected receipts."""

from dataclasses import dataclass
from decimal import Decimal
from math import isclose
from statistics import mean, median

from ..records import service_io
from . import _s4_matrix, median_ci, mixed_task
from .project import meets_target, quality_score_in_unit

INCOMPARABLE_REASONS = {"invalid_service_request_evidence", "service_success_ids_changed"}


def _fixed_request_receipt(scenario, result):
    """Return the receipt summary and the P95 computed from validated successes."""
    spec = scenario["fixed_requests"]
    manifest = spec["manifest"]
    groups = {}
    for group in manifest.values():
        counts = groups.setdefault(group, {"planned": 0, "succeeded": 0})
        counts["planned"] += 1

    errors = set()
    outcomes = result.get("request_results")
    if not isinstance(outcomes, list):
        errors.add("missing_request_results")
        outcomes = []
    successes = {}
    seen = set()
    for outcome in outcomes:
        request_id = outcome.get("id") if isinstance(outcome, dict) else None
        if not isinstance(request_id, str) or request_id not in manifest:
            errors.add("unknown_request_id")
            continue
        if request_id in seen:
            errors.add("duplicate_request_id")
            continue
        seen.add(request_id)
        group_matches = outcome.get("group") == manifest[request_id]
        if not group_matches:
            errors.add("request_group_mismatch")
        status, duration = outcome.get("status"), outcome.get("duration")
        if status not in ("success", "timeout", "failure") or not (
            service_io.finite_number(duration) and duration >= 0
        ):
            errors.add("invalid_request_outcome")
            continue
        if status == "success":
            successes[request_id] = duration
            if group_matches:
                groups[manifest[request_id]]["succeeded"] += 1

    if seen != manifest.keys():
        errors.add("missing_request_ids")
    if (
        result.get("workload") != scenario["workload"]
        or result.get("timing_unit") != spec["timing_unit"]
        or type(result.get("requests")) is not int
        or result["requests"] != scenario["requests"]
        or type(result.get("successes")) is not int
        or result["successes"] != len(successes)
    ):
        errors.add("inconsistent_request_summary")
    if len(successes) < scenario["required_successes"]:
        errors.add("insufficient_successes")

    for counts in groups.values():
        counts["completion_rate"] = counts["succeeded"] / counts["planned"]
    summary = {"success_ids": sorted(successes), "groups": groups, "errors": sorted(errors)}
    if errors:
        return summary, None
    rank = (95 * len(successes) + 99) // 100
    return summary, sorted(successes.values())[rank - 1]


def _fixed_request_gate(measured, references):
    cohorts = measured.get("request_cohorts")
    if not cohorts or any(row["errors"] for repeats in cohorts.values() for row in repeats):
        return {"passed": False, "metrics": {}, "inconclusive": True,
                "reason": "invalid_service_request_evidence"}

    def success_sets(observations):
        return {scenario: [row["success_ids"] for row in repeats]
                for scenario, repeats in observations.items()}

    expected = success_sets(cohorts)
    mismatches = []
    for kind, reference in references.items():
        prior = (reference or {}).get("measurements", {}).get("request_cohorts")
        if not prior or any(row["errors"] for repeats in prior.values() for row in repeats):
            return {"passed": False, "metrics": {}, "inconclusive": True,
                    "reason": "invalid_service_request_evidence", "reference": kind}
        actual = success_sets(prior)
        for scenario in sorted(expected.keys() | actual.keys()):
            candidate, baseline = expected.get(scenario, []), actual.get(scenario, [])
            for i in range(max(len(candidate), len(baseline))):
                if i >= len(candidate) or i >= len(baseline) or candidate[i] != baseline[i]:
                    mismatches.append({"reference": kind, "scenario": scenario,
                                       "repetition": i + 1})
    if mismatches:
        return {"passed": False, "metrics": {}, "inconclusive": True,
                "reason": "service_success_ids_changed", "mismatches": mismatches}
    return None


def service_client_completed(step, process):
    """A zero exit code alone cannot establish that the client process group drained."""
    return (
        step["execution_status"] == process["status"] == "completed"
        and process["cleanup_verified"] is True and step["cleanup_verified"] is True
        and type(process["pid"]) is int and process["pid"] > 0
        and process["process_exited"] is True and process["termination_requested"] is False
        and type(process["returncode"]) is int and process["returncode"] == 0
        and all(step.get(k) == v for k, v in process.items())
    )


def _metric_value(document, key):
    for part in key.split("."):
        if not isinstance(document, dict) or part not in document:
            raise ValueError(f"Missing metric: {key}")
        document = document[part]
    return document


def service_measurement_metric(obj, result, *, optimistic=False):
    """For partial matrices reject only domain violations no completion can repair."""
    metric = _metric_value(result, obj["key"])
    if (
        result.get("units", {}).get(obj["id"]) != obj["unit"]
        or not service_io.finite_number(metric)
        or (metric < obj["domain"]["min"] and (not optimistic or obj["direction"] == "maximize"))
        or (metric > obj["domain"]["max"] and (not optimistic or obj["direction"] == "minimize"))
    ):
        raise ValueError(f"Invalid metric domain or unit: {obj['id']}")
    return metric


def _has_buckets(sampling):
    return not {"s4", "mixed_review", "request_profile", "isolated_mixed"}.isdisjoint(sampling)


def aggregate_service_measurements(
    settings, documents, role, *, screening=False, matrix_policy=None, baseline_launch=False,
):
    if settings.get("schema_version") == service_io.FIXED_REQUEST_SCHEMA:
        if len(documents) != settings["sampling"][role]["repetitions"]:
            raise ValueError("Incomplete performance repetitions")
        return _aggregate_fixed_requests(settings, documents)
    sampling = settings["sampling"]
    policy = matrix_policy
    if not screening and mixed_task.adaptive(sampling):
        policy = sampling["mixed_review"]["policy"]
    if not policy and len(documents) != sampling[role]["repetitions"]:
        raise ValueError("Incomplete performance repetitions")
    samples = {obj["id"]: [] for obj in settings["objectives"]}
    for document in documents:
        for scenario in settings["scenarios"]:
            result = document.get("scenarios", {}).get(scenario["id"], {})
            if (
                result.get("workload") != scenario["workload"]
                or type(result.get("requests")) is not int
                or result["requests"] != scenario["requests"]
                or type(result.get("successes")) is not int
                or not scenario["required_successes"] <= result["successes"] <= (result["requests"])
            ):
                raise ValueError("Incomplete or incompatible scenario requests")
        for obj in settings["objectives"]:
            result = document["scenarios"][obj["scenario"]]
            samples[obj["id"]].append(service_measurement_metric(obj, result))
    if policy:
        interval = median_ci.verify(samples[settings["ranking"][0]], policy)
    aggregates = {
        obj["id"]: (median if obj["aggregate"] == "median" else mean)(samples[obj["id"]])
        for obj in settings["objectives"]
    }
    if not all(service_io.finite_number(v) for v in aggregates.values()):
        raise ValueError("Nonfinite aggregate")
    result = {"values": aggregates, "samples": samples}
    matrix = "s4" in sampling
    if matrix_policy:
        result["median_ci"] = interval
    if not screening and _has_buckets(sampling):
        primary = next(obj for obj in settings["objectives"] if obj["id"] == settings["ranking"][0])
        reduce_group = median if primary["aggregate"] == "median" else mean
        if "bucket_regression_pct" in primary:
            bucket_samples = {k: [] for k in primary["bucket_regression_pct"]}
            for doc in documents:
                scenario = doc["scenarios"][primary["scenario"]]
                latencies = {k: scenario.get(k, {}).get("e2e") for k in bucket_samples}
                observed = _s4_matrix.geomean_rate(latencies)
                rate = scenario[primary["key"]]
                if observed != rate and (matrix or not isclose(observed, rate)):
                    raise ValueError("Inconsistent S4 bucket measurements")
                for k, value in latencies.items():
                    bucket_samples[k].append(value)
            reduce_bucket = median if "mixed_review" in sampling else reduce_group
            result["s4_e2e_ms"] = {k: reduce_bucket(v) for k, v in bucket_samples.items()}
        elif matrix and baseline_launch:
            kinds = dict.fromkeys(r.kind for r in _s4_matrix.matrix(sampling["s4"]["profile"]))
            rows = [doc["scenarios"][primary["scenario"]] for doc in documents]
            result["s4_e2e_ms"] = {k: reduce_group(row[k]["e2e"] for row in rows) for k in kinds}
        if not matrix:
            return result
        if not policy and primary["key"] == _s4_matrix.GEOMEAN_RATE:
            rate = _s4_matrix.geomean_rate(result["s4_e2e_ms"])
            if not primary["domain"]["min"] <= rate <= primary["domain"]["max"]:
                raise ValueError("Aggregate S4 rate outside metric domain")
            aggregates[primary["id"]] = rate
        keys = ("e2e", "goodput") if settings["sampling"]["s4"]["slo_ms"] else ("e2e",)
        result["s4_groups"] = [
            {key: reduce_group(group[key] for group in cohort) for key in keys}
            for cohort in zip(*(doc["s4"]["groups"] for doc in documents), strict=True)
        ]
    return result


def _aggregate_service_samples(settings, samples):
    aggregates = {
        obj["id"]: (median if obj["aggregate"] == "median" else mean)(samples[obj["id"]])
        for obj in settings["objectives"]
    }
    if not all(service_io.finite_number(v) for v in aggregates.values()):
        raise ValueError("Nonfinite aggregate")
    return {"values": aggregates, "samples": samples}


def _aggregate_fixed_requests(settings, documents):
    objectives = {obj["scenario"]: obj for obj in settings["objectives"]}
    cohorts = {scenario["id"]: [] for scenario in settings["scenarios"]}
    samples = {obj["id"]: [] for obj in objectives.values()}
    for document in documents:
        results = document.get("scenarios")
        for scenario in settings["scenarios"]:
            name = scenario["id"]
            result = results.get(name) if isinstance(results, dict) else None
            result = result if isinstance(result, dict) else {}
            summary, p95 = _fixed_request_receipt(scenario, result)
            cohorts[name].append(summary)
            if p95 is None:
                continue
            obj = objectives[name]
            units = result.get("units")
            try:
                reported = _metric_value(result, obj["key"])
            except ValueError:
                reported = None
            if (
                not isinstance(units, dict) or units.get(obj["id"]) != obj["unit"]
                or not service_io.finite_number(reported) or reported != p95
                or not obj["domain"]["min"] <= p95 <= obj["domain"]["max"]
            ):
                summary["errors"].append("inconsistent_reported_p95")
            else:
                samples[obj["id"]].append(p95)
    report = {"values": {}, "samples": samples}
    if not any(row["errors"] for repeats in cohorts.values() for row in repeats):
        report = _aggregate_service_samples(settings, samples)
    return {**report, "request_cohorts": cohorts}


def service_metric_change(obj, candidate, reference):
    sign = 1 if obj["direction"] == "maximize" else -1
    delta = sign * (candidate - reference)
    if obj["threshold_type"] == "relative_percent":
        if reference == 0:
            if candidate != 0:
                raise ValueError(f"Undefined relative change from zero: {obj['id']}")
            return 0
        delta = 100 * delta / abs(reference)
    if not service_io.finite_number(delta):
        raise ValueError("Nonfinite derived change")
    return delta


def assess_service_performance(
    settings, measured, parent, initial, *, screening=False, final=None, legacy_buckets=False,
):
    sampling = settings.get("sampling", {})
    metrics, limits, gain, actual_gain = {}, True, False, False
    for obj in settings["objectives"]:
        name = obj["id"]
        p = (service_metric_change(obj, measured["values"][name], parent["values"][name])
             if parent is not None else None)
        bounded = p is None or p >= -obj["parent_regression_limit"]
        thresholds = {k: obj[k] for k in (
            "threshold_type", "gain_threshold", "parent_regression_limit"
        )}
        cumulative = {}
        if initial is not None:
            change = service_metric_change(obj, measured["values"][name], initial["values"][name])
            thresholds["cumulative_regression_limit"] = obj["cumulative_regression_limit"]
            bounded &= change >= -obj["cumulative_regression_limit"]
            cumulative["initial_change"] = change
        if not screening and "bucket_regression_pct" in obj and _has_buckets(sampling):
            report = _s4_matrix.compare_buckets(
                obj, measured, parent, initial, final=final, legacy=legacy_buckets,
            )
            bounded &= all(row["limits_passed"] for row in report["buckets"].values())
            cumulative.update(report)
        improved = obj["gain"] and p is not None and p > 0
        if improved and "isolated_mixed" in sampling:
            meets_gain = meets_target(
                {"target_kind": "relative_improvement_pct", "target_value": obj["gain_threshold"]},
                baseline=parent["values"][name], candidate=measured["values"][name],
                direction=obj["direction"],
            )
        else:
            meets_gain = improved and p >= obj["gain_threshold"]
        metrics[name] = {
            "value": measured["values"][name],
            "unit": obj["unit"],
            "parent_change": p,
            **cumulative,
            "limits_passed": bounded,
            "gain_passed": meets_gain,
            "thresholds": thresholds,
        }
        limits &= bounded
        actual_gain |= improved
        gain |= metrics[name]["gain_passed"]
    passed = limits and (parent is None or (actual_gain if screening else gain))
    return {
        "passed": passed,
        "metrics": metrics,
        "reason": "performance_gate_satisfied" if passed else "performance_gate_not_met",
    }


def refresh_final_baseline(plan):
    """Keep the independent final reference policy pinned to the frozen plan."""
    return plan.get("stage_refresh_final_baseline") or plan.get("stage_parent_only")


def service_trial_gate(plan, attempt, measured, *, final_baseline=None):
    """Determine eligibility from the frozen plan and the trial's recorded references."""
    settings = plan["evaluation_settings"]
    parent = attempt.get("parent")
    initial = attempt.get("initial")
    if settings.get("schema_version") == service_io.FIXED_REQUEST_SCHEMA:
        references = {kind: ref for kind, ref in (("parent", parent), ("initial", initial))
                      if ref is not None}
        if attempt["role"] == "final" and refresh_final_baseline(plan):
            references["final_baseline"] = final_baseline
        if rejection := _fixed_request_gate(measured, references):
            return rejection
    sampling = settings.get("sampling", {})
    bucket_limits = (
        "mixed_review" in sampling or _s4_matrix.frozen_policy(plan, attempt.get("stage_id"))
    ) and any("bucket_regression_pct" in obj for obj in settings["objectives"])
    final = final_baseline["measurements"] if bucket_limits and final_baseline is not None else None
    legacy_buckets = plan.get("baseline_rule") in (None, "paired-service/v1")
    gate = {"passed": True, "metrics": {}}
    if parent is not None:
        if not plan.get("stage_parent_only") and initial is None:
            raise ValueError("Missing compatible initial reference")
        gate = assess_service_performance(
            settings, measured, parent["measurements"],
            initial["measurements"] if initial else None, final=final,
            legacy_buckets=legacy_buckets,
        )
    elif attempt["role"] == "final" and (
        final is not None
        or initial is not None and (
            bucket_limits or "reference_guard" in plan.get("comparison", {})
        )
    ):
        gate = assess_service_performance(
            settings, measured, None, initial["measurements"] if initial else None, final=final,
            legacy_buckets=legacy_buckets,
        )
    if not gate["passed"]:
        return gate

    role = attempt["role"]
    if role == "final":
        target = plan.get("performance_target")
        failure = "final_performance_target_not_met"
    elif role == "candidate" and "candidate_min_improvement_pct" in plan:
        target = {
            "target_kind": "relative_improvement_pct",
            "target_value": plan["candidate_min_improvement_pct"],
        }
        failure = "performance_gate_not_met"
    else:
        return gate
    if refresh_final_baseline(plan):
        reference = final_baseline if role == "final" else parent
    else:
        reference = initial

    def target_passed(objective, bound):
        metric = objective["id"]
        passed = meets_target(
            bound, baseline=reference["measurements"]["values"][metric] if reference else None,
            candidate=measured["values"][metric], direction=objective["direction"],
        )
        if passed is None:
            raise ValueError(f"Undefined performance target against the baseline: {metric}")
        return passed

    passed = True
    if target is not None:
        primary = next(obj for obj in settings["objectives"] if obj["id"] == settings["ranking"][0])
        passed = target_passed(primary, target)
    final_targets = {}
    if role == "final":
        for objective in settings["objectives"]:
            if "final_min_improvement_pct" in objective:
                minimum = objective["final_min_improvement_pct"]
                meets_minimum = target_passed(objective, {
                    "target_kind": "relative_improvement_pct", "target_value": minimum,
                })
                final_targets[objective["id"]] = {
                    "min_improvement_pct": minimum, "passed": meets_minimum,
                }
                passed &= meets_minimum
    if target is None and not final_targets:
        return gate
    if final_targets:
        gate = {**gate, "final_targets": final_targets}
    return {**gate, "passed": passed, "reason": "performance_gate_satisfied" if passed else failure}


def prefer_service_measurements(settings, left, right):
    by_id = {obj["id"]: obj for obj in settings["objectives"]}
    for name in settings["ranking"]:
        if left[name] != right[name]:
            return (
                left[name] < right[name]
                if by_id[name]["direction"] == "minimize"
                else left[name] > right[name]
            )
    return False


def service_quality_score(settings, document):
    config = settings["quality"]
    if document.get("dataset") != config["dataset"] or document.get("scorer") != config["scorer"]:
        raise ValueError("Incompatible quality dataset/scorer")
    score = _metric_value(document, config["key"])
    if (
        not service_io.finite_number(score)
        or type(document.get("samples")) is not int
        or document["samples"] != config["samples"]
    ):
        raise ValueError("Missing numerical quality evidence")
    if "unit" in config:
        return quality_score_in_unit(score, document.get("unit"), config["unit"])
    return score


def service_quality_passed(settings, score, reference=None, *, mixed_review=None):
    config = settings["quality"]
    if mixed_task.check(settings, mixed_review, score):
        return True
    sign = 1 if config["direction"] == "maximize" else -1
    if config["mode"] == "absolute":
        return sign * (score - config["threshold"]) >= 0
    if reference is None or not service_io.finite_number(reference):
        raise ValueError("Missing compatible baseline quality reference")
    # Retained legacy plans did not declare a scale and keep their original comparison.
    if "unit" not in config:
        return sign * (score - reference) >= -config["tolerance"]
    allowance = Decimal(str(config["tolerance"]))
    difference = Decimal(str(score)) - Decimal(str(reference))
    return sign * difference >= -allowance


def service_assessment(verdict, reason, **fields):
    return {
        "status": "infrastructure_failure" if verdict == "INCONCLUSIVE" else "completed",
        "verdict": verdict,
        "eligible": verdict == "PASS",
        "reason": reason,
        **fields,
    }


def service_ready(ready, *, revision, pid, expected=True):
    return (
        ready.get("ready") is expected
        and ready.get("ownership") == "local_process_domain"
        and ready.get("owner_pid") == pid
        and ready.get("loaded_revision") == revision
    )


@dataclass(frozen=True)
class ServiceStageDecision:
    """Ordered groups of skipped steps, followed by a verdict or a quality evidence request."""

    assessment: dict | None
    skipped: tuple[tuple[tuple[str, ...], str], ...] = ()
    quality_reference: str | None = None


def service_precheck_passed(receipt):
    if receipt.get("status") == "candidate_failure" or receipt.get("passed") is False:
        return False
    if receipt.get("passed") is not True:
        raise ValueError("Missing functional/numerical check evidence")
    return True


def quality_reference(role, reference_kind, quality):
    if role == "baseline" and reference_kind not in (
        "stage_parent", "stage_baseline", "confirmation",
    ):
        return quality.get("reference_path")
    return None


def service_measurement_decision(role, reference_kind, gate, quality, *, require_quality=False):
    if gate.get("inconclusive"):
        return ServiceStageDecision(
            service_assessment("INCONCLUSIVE", gate["reason"], performance=gate),
            ((("quality", "profile"), gate["reason"]),),
        )
    if not gate["passed"] and not require_quality:
        skipped = ((("quality",), "performance_gate_not_met"),)
        if role != "candidate":
            skipped += ((("profile",), "not_required"),)
        return ServiceStageDecision(
            service_assessment("FAIL", gate.get("reason", "performance_gate_not_met"),
                               performance=gate),
            skipped,
        )
    if reference_kind in ("parent", "final_baseline"):
        return ServiceStageDecision(
            service_assessment(
                "PASS", "performance_reference_refreshed", performance=gate, eligible=False
            ),
            ((("quality", "profile"), "performance_reference_only"),),
        )
    reference = quality_reference(role, reference_kind, quality)
    return ServiceStageDecision(None, quality_reference=reference)


def check_service_quality_reference(settings, receipt, revision, conditions):
    if (
        receipt.get("revision") != revision
        or receipt.get("conditions") != conditions
        or not receipt.get("service_id")
        or not receipt.get("run_id")
    ):
        raise ValueError("quality: missing/stale/incompatible baseline reference")
    service_quality_score(settings, receipt)


def service_quality_decision(role, gate, passed, *, kl=None):
    if kl is not None and not kl["passed"]:
        return ServiceStageDecision(
            service_assessment(
                "INCONCLUSIVE", "s4_kl_unresolved", quality_passed=False, performance=gate,
            ),
            ((("profile",), "s4_kl_unresolved"),),
        )
    if not passed:
        return ServiceStageDecision(
            service_assessment(
                "FAIL", "quality_gate_not_met", quality_passed=False, performance=gate
            ),
            ((("profile",), "quality_gate_not_met"),),
        )
    skipped = ((("profile",), "not_required"),) if role != "candidate" else ()
    if not gate["passed"]:
        return ServiceStageDecision(
            service_assessment("FAIL", gate.get("reason", "performance_gate_not_met"),
                               quality_passed=True,
                               performance=gate), skipped,
        )
    return ServiceStageDecision(
        service_assessment("PASS", "fixed_checks_satisfied", quality_passed=True, performance=gate),
        skipped,
    )


def service_profile_eligible(reason):
    return reason in ("fixed_checks_satisfied", "performance_gate_not_met")
