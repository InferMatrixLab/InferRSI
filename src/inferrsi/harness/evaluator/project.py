"""Order project checks, interpret each receipt and judge the frozen project contract."""

import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import median

from inferrsi.harness.records.artifact_primitives import sha256
from inferrsi.harness.records.evidence import validate_quality_unit

from .measurement import explain, paired_statistics, profile_evidence, validate_mechanism


def project_steps(settings: dict) -> list[dict]:
    result = [{"id": f"quality-{side}", "phase": "quality", "side": side,
               "argv": settings["quality_command"]} for side in ("baseline", "candidate")]
    for phase, count in (("warmup", settings["warmups"]),
                         ("measurement", settings["repetitions"])):
        for index in range(count):
            for side in (("baseline", "candidate") if index % 2 == 0
                         else ("candidate", "baseline")):
                result.append({"id": f"{phase}-{index + 1:03d}-{side}",
                               "phase": phase, "side": side,
                               "argv": settings["measure_command"]})
    if settings.get("quality_order") == "after_performance":
        result = result[2:] + result[:2]
    from .project_runtime import preflight

    return preflight(settings) + result


def project_side_steps(settings: dict, side: str, *, prefix: str = "") -> list[dict]:
    steps = [{"id": f"{prefix}quality-{side}", "phase": "quality", "side": side,
              "argv": settings["quality_command"]}]
    for phase, count in (("warmup", settings["warmups"]),
                         ("measurement", settings["repetitions"])):
        steps.extend({"id": f"{prefix}{phase}-{i:03d}-{side}", "phase": phase, "side": side,
                      "argv": settings["measure_command"]} for i in range(1, count + 1))
    if settings.get("quality_order") == "after_performance":
        steps = steps[1:] + steps[:1]
    from .project_runtime import preflight

    return preflight(settings, side, prefix) + steps


def _value(document, key):
    value = document
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def relative_target_delta(reference: Fraction, percent) -> Fraction:
    return abs(reference) * Fraction(str(percent)) / 100


def meets_target(target, *, baseline, candidate, direction):
    if candidate is None:
        return None
    if target["target_kind"] == "absolute":
        limit = target["target_value"]
        return candidate <= limit if direction == "minimize" else candidate >= limit
    if baseline in (None, 0):
        return None
    change = (candidate - baseline) / abs(baseline) * 100
    if not math.isfinite(change):
        return None
    # Compare the recorded decimal numbers exactly, including at the target boundary.
    reference = Fraction(str(baseline))
    gain = Fraction(str(candidate)) - reference
    signed_gain = gain if direction == "maximize" else -gain
    return signed_gain >= relative_target_delta(reference, target["target_value"])


def quality_score_in_unit(score, reported_unit, approved_unit):
    """Return the score in the frozen unit; only proportional scales can cross units."""
    try:
        validate_quality_unit(reported_unit)
        validate_quality_unit(approved_unit)
    except ValueError as error:
        raise ValueError("quality_unit_mismatch") from error
    if reported_unit == approved_unit:
        return score
    scales = {"%": 2, "percent": 2, "fraction": 0, "ratio": 0}
    if reported_unit not in scales or approved_unit not in scales:
        raise ValueError("quality_unit_mismatch")
    converted = float(Decimal(str(score)).scaleb(scales[approved_unit] - scales[reported_unit]))
    if not math.isfinite(converted):
        raise ValueError("quality_unit_mismatch")
    return converted


def inspect_project_step(
    directory: Path, settings: dict, definition: dict, execution: dict,
) -> dict:
    """Interpret one frozen script's explicit result, never guess a crash's cause."""
    failure = {"status": "infrastructure_failure", "reason": "failed_execution"}
    if execution.get("status") != "completed":
        return failure
    relative = "execution/" + definition["id"] + "/result.json"
    path = directory / relative
    try:
        if path.is_symlink():
            raise ValueError("Symbolic result")
        document = json.loads(path.read_bytes())
        if not isinstance(document, dict):
            raise ValueError("Result must be an object")
    except (OSError, ValueError):
        return {**failure, "reason": "missing_or_invalid_result"}
    evidence = {relative: sha256(path)}
    retained = document.get("retained_evidence", {})
    if not isinstance(retained, dict):
        return {**failure, "reason": "invalid_retained_evidence", "evidence_files": evidence}
    for name, expected_digest in retained.items():
        if not isinstance(name, str):
            return {**failure, "reason": "invalid_retained_evidence", "evidence_files": evidence}
        artifact = path.parent / name
        try:
            if (not isinstance(expected_digest, str) or artifact.is_symlink()
                    or not artifact.resolve().is_relative_to(path.parent.resolve())
                    or sha256(artifact) != expected_digest):
                raise ValueError("Retained quality evidence changed")
        except (OSError, ValueError):
            return {**failure, "reason": "retained_quality_evidence_changed",
                    "evidence_files": evidence}
        evidence[artifact.relative_to(directory).as_posix()] = expected_digest
    rejected = document.get("status") == "candidate_failure"
    benchmark = settings.get("quality_benchmark")
    if (definition["phase"] == "quality" and benchmark is not None and not rejected
            and document.get("dataset") != benchmark):
        return {**failure, "reason": "quality_benchmark_mismatch", "evidence_files": evidence}
    if definition["phase"] == "preflight":
        if document.get("qualified") is not True:
            return {**failure, "reason": "quality_preflight_rejected", "evidence_files": evidence}
        return {"status": "completed", "value": None, "profile": {}, "evidence_files": evidence}
    quality = _value(document, settings["quality_key"])
    video_quality = definition["phase"] == "quality" and benchmark == "vbench-fixed-target-v1"
    alerts = document.get("proxy_alerts")
    if video_quality and quality is True and (alerts or document.get("verdict", "PASS") != "PASS"):
        return {**failure, "reason": "invalid_quality_review", "evidence_files": evidence}
    # A pending review requires both retained runs, already hash-checked above.
    if video_quality and document.get("reason") == "proxy_review_required" and not rejected:
        if (definition["side"] != "candidate" or settings["quality_key"] != "quality_passed"
                or document.get("quality_passed", False) is not None
                or document.get("verdict") != "INCONCLUSIVE"
                or document.get("assessment_basis") != "video-output-gates-v1"
                or document.get("vbench_status") != "performed"
                or document.get("vbench_verdict") != "PASS"
                or not isinstance(alerts, dict) or not alerts
                or not all(isinstance(items, list) and items for items in alerts.values())
                or not {"baseline-evidence/completed.json",
                        "candidate-evidence/completed.json"} <= retained.keys()):
            return {**failure, "reason": "invalid_quality_review", "evidence_files": evidence}
        return {"status": "completed", "quality_passed": None, "quality_status": "review_required",
                "reason": document["reason"], "evidence_files": evidence}
    bound = settings.get("quality_bound")
    if definition["phase"] == "quality" and bound and quality is True:
        score = _value(document, bound["metric"])
        unit = document.get("unit")
        if (type(score) is bool and bound["metric"] == settings["quality_key"]
                and bound.get("unit") == "boolean"):
            unit = document.get("unit", "boolean")
            score = int(score)
        if type(score) not in (float, int) or not math.isfinite(score):
            return {**failure, "reason": "missing_numeric_quality_evidence",
                    "evidence_files": evidence}
        try:
            score = quality_score_in_unit(score, unit, bound.get("unit"))
        except ValueError as exc:
            return {**failure, "reason": str(exc), "evidence_files": evidence}
        limit = bound["limit"]
        quality = {"at_least": score >= limit, "at_most": score <= limit, "equal": score == limit}[
            bound["comparator"]]
    if rejected or (definition["phase"] == "quality" and quality is False):
        return {"status": ("candidate_failure" if definition["side"] == "candidate"
                           else "infrastructure_failure"),
                "reason": "candidate_check_rejected" if definition["side"] == "candidate"
                          else "baseline_check_rejected",
                "quality_passed": False if definition["phase"] == "quality" else None,
                "evidence_files": evidence}
    if definition["phase"] == "quality" and type(quality) is not bool:
        return {**failure, "reason": "missing_boolean_quality_evidence", "evidence_files": evidence}
    value = _value(document, settings["metric_key"])
    if definition["phase"] == "measurement" and (
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
    ):
        return {**failure, "reason": "invalid_metric", "evidence_files": evidence}
    profile = {key: document[key] for key in ("breakdown", "counters") if key in document}
    return {"status": "completed", "value": value, "profile": profile,
            "evidence_files": evidence}


def assess_project_baseline(directory: Path, settings: dict, execution: dict, *,
                            side: str = "baseline", prefix: str = "",
                            performance_only: bool = False) -> dict:
    """Assess a single version without substituting samples from another attempt."""
    expected = project_side_steps(settings, side, prefix=prefix)
    ignored = {step["id"] for step in expected if performance_only and step["phase"] == "quality"}
    expected = [step for step in expected if step["id"] not in ignored]
    actual = [step for step in execution.get("steps", ())
              if step["id"].startswith("parent-") == bool(prefix) and step["id"] not in ignored]
    checks = [check for check in execution.get("source_checks", ())
              if check["step"].startswith("parent-") == bool(prefix)
              and check["step"] not in ignored]
    result = {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE",
              "reason": "incomplete_execution", "score": None, "quality_passed": None,
              "evidence_files": {}}
    if (not actual or len(actual) > len(expected) or len(checks) != len(actual)
            or any(check.get("verified") is not True for check in checks)):
        return result
    samples = []
    for definition, step, check in zip(expected, actual, checks):
        if step["id"] != definition["id"] or check["step"] != definition["id"]:
            return {**result, "reason": "failed_or_mismatched_execution"}
        if step.get("cleanup_verified") is not True:
            return {**result, "reason": "process_cleanup_unconfirmed"}
        evaluated = inspect_project_step(directory, settings, definition, step)
        result["evidence_files"].update(evaluated.get("evidence_files", {}))
        if evaluated["status"] != "completed":
            failed = evaluated["status"] == "candidate_failure"
            return {**result, "status": evaluated["status"], "reason": evaluated["reason"],
                    "verdict": "FAIL" if failed else "INCONCLUSIVE",
                    "quality_passed": evaluated.get("quality_passed", result["quality_passed"])}
        if definition["phase"] == "quality":
            result["quality_passed"] = evaluated.get("quality_passed", True)
            if evaluated.get("quality_status") == "review_required":
                result.update(reason=evaluated["reason"], quality_status="review_required",
                              eligible=False)
        elif definition["phase"] == "measurement":
            samples.append(evaluated["value"])
    if len(actual) != len(expected):
        return result
    value = median(samples)
    if not math.isfinite(value):
        return {**result, "reason": "nonfinite_derived_metric"}
    if result.get("quality_status") == "review_required":
        return {**result, "status": "completed", "score": value}
    unit = settings["metric_unit"]
    return {**result, "status": "completed", "verdict": "PASS", "score": value,
            "reason": "fixed_checks_satisfied", "scope": settings["scope"],
            "performance": {"value": value, "unit": unit, "parent_change": None,
                            "initial_change": None},
            "metrics": {"name": settings["metric_key"], "unit": unit,
                        "direction": settings["direction"], side: value,
                        "samples": {side: samples}},
            "quality_contract": settings.get("quality_bound")}


def assess_project_sequential(directory: Path, settings: dict, execution: dict, *,
                              parent_value: float | None, initial_value: float,
                              cumulative_regression_limit: float,
                              final_target: dict | None = None,
                              performance_only: bool = False) -> dict:
    """Judge one candidate against the frozen parent and initial measurements."""
    skipped = (settings.get("quality_order") == "after_performance"
               and execution.get("quality_skipped") == "performance_not_passed")
    result = assess_project_baseline(directory, settings, execution, side="candidate",
                                    performance_only=performance_only or skipped)
    if performance_only or skipped:
        result.update(quality_status="not_performed", quality_passed=None)
    if result["verdict"] != "PASS":
        return result
    value = result["score"]
    minimize = settings["direction"] == "minimize"

    def change(reference):
        return (value - reference) / reference * (-100 if minimize else 100)

    parent_change = change(parent_value) if parent_value is not None else None
    initial_change = change(initial_value)
    speedup = initial_value / value if minimize else value / initial_value
    if (not math.isfinite(initial_change) or not math.isfinite(speedup)
            or (parent_change is not None and not math.isfinite(parent_change))):
        return {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE",
                "reason": "nonfinite_derived_metric", "score": None,
                "quality_passed": result["quality_passed"],
                "evidence_files": result["evidence_files"]}
    verdict, reason = "PASS", "fixed_checks_satisfied"
    if parent_change is not None and (
        parent_change <= 0 or parent_change < settings["min_improvement_pct"]
    ):
        verdict, reason = "FAIL", "performance_gate_not_met"
    elif initial_change < -cumulative_regression_limit:
        verdict, reason = "FAIL", "cumulative_regression_limit_exceeded"
    elif final_target is not None:
        passed = meets_target(final_target, baseline=initial_value, candidate=value,
                              direction=settings["direction"])
        if passed is None:
            verdict, reason = "INCONCLUSIVE", "final_target_evidence_unavailable"
        elif not passed:
            verdict, reason = "FAIL", "final_performance_target_not_met"
    if skipped and verdict == "PASS":
        verdict, reason = "INCONCLUSIVE", "quality_skipped_without_failed_performance"
    return {**result, "verdict": verdict, "reason": reason,
            "eligible": verdict == "PASS" and not performance_only,
            "baseline_score": initial_value, "improvement_pct": parent_change,
            "speedup": speedup, "metrics": {**result["metrics"], "baseline": initial_value},
            "performance": {**result["performance"], "parent_change": parent_change,
                            "initial_change": initial_change}}


def assess_project(directory: Path, settings: dict, execution: dict, *,
                   mechanism: dict | None = None,
                   final_target: dict | None = None, performance_only: bool = False) -> dict:
    """Judge one attempt; ``mechanism`` is the declaration bound before execution."""
    evidence = {}

    def result(status, reason, **fields):
        return {"status": status, "score": None,
                "verdict": "FAIL" if status == "candidate_failure" else "INCONCLUSIVE",
                "reason": reason, "evidence_files": evidence, **fields}

    expected = project_steps(settings)
    if (not performance_only and settings.get("quality_order") == "after_performance"
            and execution.get("quality_skipped") == "performance_not_passed"):
        performance = assess_project(directory, settings, execution, mechanism=mechanism,
                                     final_target=final_target, performance_only=True)
        if performance["verdict"] != "PASS":
            return {**performance, "quality_status": "not_performed",
                    "quality_passed": None}
        return result("infrastructure_failure", "quality_skipped_without_failed_performance")
    if performance_only:
        expected = [step for step in expected if step["phase"] != "quality"]
    actual = execution.get("steps", [])
    checks = execution.get("source_checks", [])
    if (not actual or len(actual) > len(expected) or len(checks) != len(actual)
            or any(c.get("verified") is not True for c in checks)):
        return result("infrastructure_failure", "incomplete_execution")
    samples = {"baseline": [], "candidate": []}
    profiles = {"baseline": [], "candidate": []}
    candidate_quality = None
    review = {}
    for definition, record in zip(expected, actual):
        if record.get("id") != definition["id"]:
            return result("infrastructure_failure", "failed_or_mismatched_execution")
        checked = inspect_project_step(directory, settings, definition, record)
        evidence.update(checked.get("evidence_files", {}))
        if checked["status"] != "completed":
            return result(checked["status"], checked["reason"],
                          quality_passed=(checked.get("quality_passed")
                                          if checked.get("quality_passed") is not None
                                          else candidate_quality))
        if definition["phase"] == "quality" and definition["side"] == "candidate":
            candidate_quality = checked.get("quality_passed", True)
            if checked.get("quality_status") == "review_required":
                review["quality_status"] = checked["quality_status"]
        if definition["phase"] == "measurement":
            samples[definition["side"]].append(checked["value"])
            profiles[definition["side"]].append(checked["profile"])
    if execution.get("status") != "completed" or len(actual) != len(expected):
        return result("infrastructure_failure", "incomplete_execution")
    before, after = median(samples["baseline"]), median(samples["candidate"])
    improvement = (after - before) / before * 100
    if settings["direction"] == "minimize":
        improvement = -improvement
    speedup = before / after if settings["direction"] == "minimize" else after / before
    decision = settings.get("decision", "point")
    point_finite = all(math.isfinite(value) for value in (before, after, improvement, speedup))
    if not point_finite:
        if decision != "paired":
            return result("infrastructure_failure", "nonfinite_derived_metric")
        # The paired decision does not read the point estimate; keep the record JSON.
        before, after, improvement, speedup = (
            value if math.isfinite(value) else None
            for value in (before, after, improvement, speedup))
    point_accepted = (point_finite and improvement > 0
                      and improvement >= settings["min_improvement_pct"])
    paired = paired_statistics(samples["baseline"], samples["candidate"],
                               direction=settings["direction"],
                               min_improvement_pct=settings["min_improvement_pct"],
                               point_gate_passed=point_accepted,
                               decides=decision == "paired")
    verdict, reason = (("PASS", "fixed_checks_satisfied") if point_accepted
                       else ("FAIL", "performance_gate_not_met"))
    if decision == "paired":
        relation = paired.get("gate_relation")
        if paired.get("status") != "available":
            verdict, reason = "INCONCLUSIVE", "paired_statistics_unavailable"
        elif relation == "above_gate":
            verdict, reason = "PASS", "paired_interval_above_gate"
        elif relation == "straddles_gate":
            # Not shown to pass is not evidence that the gate was missed.
            verdict, reason = "INCONCLUSIVE", "within_noise"
        else:
            verdict, reason = "FAIL", "performance_gate_not_met"
    try:
        mechanism = None if mechanism is None else validate_mechanism(mechanism)
        mechanism_error = None
    except ValueError as error:
        mechanism, mechanism_error = None, str(error)
    reference = [item["region"] for item in (mechanism or {}).get("expect", [])
                 if "region" in item and item["direction"] == "unchanged"]
    try:
        observed = profile_evidence(profiles["baseline"], profiles["candidate"],
                                    reference_regions=reference,
                                    family_size=len((mechanism or {}).get("expect", [])) or 1)
    except (ArithmeticError, TypeError, ValueError) as error:
        # Profile evidence is a report: a failure here must not change the verdict.
        observed = {"status": "unavailable", "reason": f"Profile evidence failed: {error}"}
    explanation = explain(mechanism, observed)
    if mechanism_error:
        explanation = {"status": "unverifiable", "reason": mechanism_error}
    if settings.get("require_explanation", False) and verdict == "PASS" and not performance_only:
        # Only evidence against the prediction fails; missing evidence is INCONCLUSIVE.
        if explanation["status"] == "contradicted":
            verdict, reason = "FAIL", "explanation_" + explanation["status"]
        elif explanation["status"] != "explained":
            verdict, reason = "INCONCLUSIVE", "explanation_" + explanation["status"]
    if final_target and verdict == "PASS":
        passed = meets_target(final_target, baseline=before, candidate=after,
                              direction=settings["direction"])
        if passed is None:
            verdict, reason = "INCONCLUSIVE", "final_target_evidence_unavailable"
        elif not passed:
            verdict, reason = "FAIL", "final_performance_target_not_met"
    if review and verdict == "PASS":
        verdict, reason = "INCONCLUSIVE", "proxy_review_required"
    accepted = verdict == "PASS"
    point = {"improvement_pct": improvement, "speedup": speedup}
    score, baseline_score, basis = after, before, "candidate_median"
    if decision == "paired":
        # The paired decision ranks candidates too: the score is the median paired
        # speedup against the frozen baseline (1.0), measured within this round, so
        # independent medians cannot outrank or veto a paired PASS.
        speedup = paired.get("median_speedup") if paired.get("status") != "unavailable" else None
        if speedup is None:
            # INCONCLUSIVE and never adopted; no point value is relabelled as paired.
            basis = improvement = None
        else:
            basis = "paired_median_speedup"
            improvement = ((1 - 1 / speedup) if settings["direction"] == "minimize"
                           else (speedup - 1)) * 100
            if not math.isfinite(improvement):  # an extreme ratio; the record stays JSON
                improvement = None
        score, baseline_score = speedup, 1.0
    return result(
        "completed", reason,
        verdict=verdict, score=score, baseline_score=baseline_score, score_basis=basis,
        eligible=accepted and not performance_only, quality_passed=candidate_quality,
        improvement_pct=improvement, speedup=speedup,
        point_estimate=point,
        metrics={"name": settings["metric_key"], "unit": settings["metric_unit"],
                 "direction": settings["direction"], "baseline": before, "candidate": after,
                 "samples": samples},
        scope=settings["scope"], statistical_significance="not_established",
        paired_statistics=paired, decision=decision,
        require_explanation=settings.get("require_explanation", False),
        profile_evidence=observed, explanation=explanation,
        quality_contract=settings.get(
            "quality_bound", "Only the supplied frozen quality script and its boolean result"),
        environment_qualification="Caller-managed; no automatic hardware isolation claim",
        **review,
    )
