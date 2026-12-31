"""Check a project's proposed gain against its workload-specific calibration before freeze."""

import json
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

from ..executor.candidates import members
from ..records.evidence import bounded_record_bytes
from ..records.service_io import finite_number, no_fingerprints, safe_path
from .project import relative_target_delta
from .service import service_metric_change


def _assess(objective, goal, calibration, *, defer=False, baseline=None, advisory=False):
    name = objective["id"]
    target = objective["gain_threshold"]
    if (not isinstance(goal, dict) or not finite_number(goal.get("target"))
            or goal["target"] != target):
        raise ValueError(f"Target review for {name} must preserve the proposed target {target}")
    if goal.get("source") not in ("user", "derived"):
        raise ValueError(f"Identify target source for {name} as user or derived")
    if not isinstance(goal.get("target_reference"), str) or not goal["target_reference"].strip():
        raise ValueError(f"Target review for {name} requires target_reference")

    binding = {
        "metric": objective["key"],
        "unit": objective["unit"],
        "direction": objective["direction"],
        "threshold_type": objective["threshold_type"],
    }
    if "scenario" in objective:
        binding.update(scenario=objective["scenario"], aggregate=objective["aggregate"])
    if not isinstance(calibration, dict) or any(
        calibration.get(key) != expected for key, expected in binding.items()
    ):
        raise ValueError(f"Calibration for {name} is not comparable to the proposed metric")
    if calibration.get("method") not in ("workload_measurement", "calibrated_projection"):
        raise ValueError(f"Identify measurement or calibrated projection for {name}")
    evidence = calibration.get("calibration_evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError(f"Supply calibration evidence and assumptions for {name}")
    samples = [] if defer else calibration.get("baseline_samples")
    attainable = calibration.get("attainable_value")
    if not defer and (not isinstance(samples, list) or len(samples) < 2
                      or not all(finite_number(v) for v in samples)):
        raise ValueError(f"Insufficient evidence for {name}: supply repeated baseline samples")
    if not finite_number(attainable):
        raise ValueError(f"Insufficient evidence for {name}: supply a calibrated attainable value")
    for value in [*samples, attainable]:
        if domain := objective.get("domain"):
            if not domain["min"] <= value <= domain["max"]:
                raise ValueError(f"Target calibration outside the declared domain for {name}")
        elif value <= 0:  # The ordinary AB/BA evaluator accepts only positive metric values.
            raise ValueError(f"Target calibration for {name} requires positive metric values")

    proposal = {
        **binding,
        "target": target,
        "source": goal["source"],
        "target_reference": goal["target_reference"],
        "method": calibration["method"],
        "calibration_evidence": evidence,
        "attainable_value": attainable,
    }
    if defer:
        return {**proposal, "decision": "pending_baseline"}
    measured = baseline is not None
    if not measured:
        baseline = (mean if objective["aggregate"] == "mean" else median)(samples)
    if not finite_number(baseline):
        raise ValueError(f"Nonfinite baseline for {name}")
    relative = objective["threshold_type"] == "relative_percent"
    if relative and baseline == 0:
        raise ValueError(f"Relative target for {name} needs a nonzero calibrated baseline")
    # Use the observed baseline range in the evaluator's gain units. This is a
    # conservative planning screen, not a statistical confidence interval.
    noise = abs(
        service_metric_change(objective, max(samples), baseline)
        - service_metric_change(objective, min(samples), baseline)
    )
    if not finite_number(noise):
        raise ValueError(f"Nonfinite target calibration for {name}")
    threshold, spread = target, noise
    if not advisory:
        gain = headroom = service_metric_change(objective, attainable, baseline)
    if relative or advisory:
        reference = Fraction(str(baseline))
        threshold = relative_target_delta(reference, target) if relative else Fraction(str(target))
        spread = Fraction(str(max(samples))) - Fraction(str(min(samples)))
        gain = Fraction(str(attainable)) - reference
        if objective["direction"] == "minimize":
            gain = -gain
    exceeds_noise = threshold > spread
    if advisory:
        proposal["exceeds_noise"] = exceeds_noise
        if not relative:
            noise = float(spread)
        estimate = 100 * gain / abs(reference) if relative else gain
        try:
            headroom = float(estimate)
        except OverflowError:
            headroom = str(estimate)
    retention_only = (
        not measured and "scenario" not in objective
        and target == 0 and objective.get("role") == "candidate_retention"
    )
    if gain <= 0 or threshold > gain:
        verdict = "outside_attainable_range"
    elif (measured or spread > 0) and not exceeds_noise and not retention_only:
        verdict = "indistinguishable_from_baseline"
    else:
        verdict = "supported"
    return {
        **proposal,
        "baseline_samples": samples,
        "baseline": baseline,
        "observed_noise": noise,
        "attainable_gain": headroom,
        "decision": verdict,
    }


def measured_targets(settings, review, measurements, *, advisory):
    """Keep the frozen proposal and use the two independent service aggregates as evidence."""
    decisions = {}
    for obj in settings["objectives"]:
        if obj["gain"]:
            name = obj["id"]
            goal = review["objectives"][name]
            decisions[name] = _assess(
                obj, goal, {**goal, "baseline_samples": measurements["samples"][name]},
                baseline=measurements["values"][name], advisory=advisory,
            )
    return decisions


def _read(root, relative):
    raw, status = bounded_record_bytes(root, relative, 4 * 1024 * 1024)
    if raw is None:
        raise ValueError(f"Invalid target review input {relative!r}: {status}")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid JSON in target review input {relative!r}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Target review input {relative!r} must be a JSON object")
    return data


def review_targets(path: Path | None, context: dict, objectives: list[dict], *,
                   defer=False) -> dict:
    """Bind the requested goals to independently recorded calibration and compute feasibility."""
    if path is None:
        raise ValueError("--target-review requires a calibration-backed goal review")
    review = _read(path.parent, path.name)
    calibration = _read(path.parent, review.get("calibration"))
    if path.samefile(path.parent / review["calibration"]):
        raise ValueError("Supply the calibration in a separate file from the target declaration")
    if calibration.get("context") != context:
        raise ValueError(
            "Target calibration is not comparable: check baseline, workload and device"
        )
    names = {obj["id"] for obj in objectives}
    goals, samples = review.get("objectives"), calibration.get("objectives")
    if any(not isinstance(rows, dict) or set(rows) != names for rows in (goals, samples)):
        raise ValueError("Supply a goal and calibration for every declared gain objective")
    decisions = {
        obj["id"]: _assess(obj, goals[obj["id"]], samples[obj["id"]], defer=defer)
        for obj in objectives
    }
    # Service selection accepts a gain on any enabled objective (and checks all
    # regression guards). Report each assessment and use the same any-gain rule.
    if not defer and not any(row["decision"] == "supported" for row in decisions.values()):
        detail = ", ".join(
            f"{name}: {row['decision']} ({row['source']} target {row['target']:g}, "
            f"noise {row['observed_noise']:g}, attainable {row['attainable_gain']:g})"
            for name, row in decisions.items()
        )
        raise ValueError(f"Unsupported performance target: {detail}. Revisit goal or calibration.")
    return {"context": context, "calibration": review["calibration"], "objectives": decisions}


def review_one_shot_targets(path, frozen, *, baseline, device_scope, comparison,
                            python, evaluation_prefix):
    """Assess the proposed gain against calibration for this frozen one-shot workload."""
    settings = frozen["evaluation_settings"]
    context = {key: settings[key] for key in (
        "scope", "decision", "measure_command", "quality_command", "quality_benchmark",
        "quality_key", "warmups", "repetitions",
    )}
    context.update(
        baseline_snapshot=baseline, device_scope=device_scope, comparison=comparison,
        python=python, evaluation_prefix=evaluation_prefix,
        protocol_files={key.removeprefix("protocol/"): value
                        for key, value in frozen["frozen_files"].items()
                        if key.startswith("protocol/")},
    )
    objective = {
        "id": settings["metric_key"], "key": settings["metric_key"],
        "unit": settings["metric_unit"],
        "direction": settings["direction"], "threshold_type": "relative_percent",
        "aggregate": "median", "gain_threshold": settings["min_improvement_pct"],
        "role": "candidate_retention" if comparison == "reference_then_candidate" else "goal",
    }
    return review_targets(path, context, [objective])


def review_service_targets(path, conditions, revision, settings, protocol, *,
                           python, evaluation_prefix, defer=False):
    """Bind service gains to the calibrated launcher, workload and retained protocol files."""
    context = {
        "conditions": conditions, "baseline_revision": revision, "scenarios": settings["scenarios"],
        "python": python, "evaluation_prefix": evaluation_prefix,
        **{key: settings[key] for key in ("protocol_id", "commands", "sampling", "quality")},
    }
    review = review_targets(path, context, [obj for obj in settings["objectives"] if obj["gain"]],
                            defer=defer)
    snapshot = safe_path(path.parent, review["calibration"] + ".protocol")
    if not snapshot.is_dir() or snapshot.samefile(protocol):
        raise ValueError("Supply an independent copy of the calibrated service protocol")
    expected, actual = members(snapshot), members(protocol)
    if expected.keys() != actual.keys() or any(
        expected[name].read_bytes() != file.read_bytes()
        or (expected[name].stat().st_mode ^ file.stat().st_mode) & 0o111
        for name, file in actual.items()
    ):
        raise ValueError("Target calibration is not comparable: service protocol changed")
    no_fingerprints(review)
    return review
