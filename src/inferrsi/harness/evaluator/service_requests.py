"""Validate fixed-request service receipts before comparing latency."""

from ..records.service_io import finite_number

FIXED_REQUEST_SCHEMA = 2
P95_RULE = "nearest_rank_p95"
INCOMPARABLE_REASONS = {"invalid_service_request_evidence", "service_success_ids_changed"}


def validate_fixed_requests(scenario):
    spec = scenario.get("fixed_requests")
    if not isinstance(spec, dict) or set(spec) != {"manifest", "timing_unit", "percentile"}:
        raise ValueError("Fixed requests require a manifest, timing unit and percentile rule")
    if spec["timing_unit"] not in ("s", "ms", "us", "ns") or spec["percentile"] != P95_RULE:
        raise ValueError("Unsupported fixed-request timing unit or percentile rule")
    manifest = spec["manifest"]
    if (
        not isinstance(manifest, dict)
        or len(manifest) != scenario["requests"]
        or any(not isinstance(key, str) or not key.strip()
               or not isinstance(group, str) or not group.strip()
               for key, group in manifest.items())
    ):
        raise ValueError("Fixed-request manifest must group every planned request ID")


def fixed_request_receipt(scenario, result):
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
        status, duration = outcome.get("status"), outcome.get("duration")
        if status not in ("success", "timeout", "failure") or not (
            finite_number(duration) and duration >= 0
        ):
            errors.add("invalid_request_outcome")
            continue
        if status == "success":
            successes[request_id] = duration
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
    # Nearest rank uses an observed value and needs no floating-point rank calculation.
    rank = (95 * len(successes) + 99) // 100
    return summary, sorted(successes.values())[rank - 1]


def fixed_request_gate(measured, references):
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
