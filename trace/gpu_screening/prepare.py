"""Prepare CPU-only generic GPU S1 screening settings before freezing an InferRSI campaign."""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from typing import Any


def _inferrsi_version() -> str:
    try:
        return version("inferrsi")
    except PackageNotFoundError:
        return "dev"


def predict(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate the supplied shapes in-process using the same CPU oracle as session rounds."""
    from inferrsi.harness.executor.serving.gpu_s1 import predict_job
    from inferrsi.harness.executor.serving.gpu_s1.base_model import BACKEND_ERRORS

    try:
        result = predict_job(dict(case, deadline=time.monotonic() + case["budget_seconds"]))
    except BACKEND_ERRORS:
        case["unavailable"] = "unavailable_gpu_s1_backend"
        return []
    except TimeoutError:
        case["unavailable"] = "preparation_timeout"
        return []
    return result["table"]


def prepare(
    settings: dict[str, Any],
    case: dict[str, Any],
    *,
    calibration: dict[str, Any] | None = None,
    probe: dict[str, Any] | None = None,
    kineto_summary: dict[str, Any] | None = None,
    cached: dict[str, Any] | None = None,
    custom_hw_path: Path | None = None,
    hf_config_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze optional deployment settings, measured anchors and affordable step costs."""
    from inferrsi.harness.executor.serving.gpu_s1 import (
        CalibrationProfile,
        StepSpec,
        backend_available,
        extract_kineto_hotspots,
    )
    from inferrsi.harness.executor.serving.gpu_s1.base_model import BACKEND_ERRORS
    from inferrsi.harness.executor.serving.gpu_s1.micro_probe import (
        anchor_modes,
        case_target,
        fit_step_anchors,
        probe_deployment,
    )
    from inferrsi.harness.executor.serving.gpu_s1.policy import resolve_paths, resolve_policy

    started = time.monotonic()
    cpu = time.process_time()
    target = case_target(case, custom_hw_path=custom_hw_path, hf_config_path=hf_config_path)
    matrix = settings.get("sampling", {}).get("s4")
    matrix_des = matrix and (
        case.get("window", {}).get("entry")
        or case.get("vllm_driver")
        or case.get("deployment", {}).get("entry")
    )
    if (
        not (
            case.get("steps")
            or case.get("kernel")
            or matrix_des
            or case.get("step_anchors")
            or probe
        )
        or type(case.get("reuse")) is not int
        or case["reuse"] < 1
    ):
        raise ValueError(
            "Expected steps, anchors, a kernel or a matrix deployment and positive reuse"
        )

    policy = resolve_policy(dict(settings, gpu_screening=target))
    if policy is None:
        raise ValueError("Incompatible GPU deployment or model configuration")
    identity = dict(policy["identity"], version=f"inferrsi-gpu-s1/{_inferrsi_version()}")

    cal_profile = (
        CalibrationProfile.from_dict(calibration)
        if isinstance(calibration, dict)
        else (
            CalibrationProfile.from_dict(case["calibration"])
            if isinstance(case.get("calibration"), dict)
            else CalibrationProfile()
        )
    )
    if kineto_summary is not None:
        shares = extract_kineto_hotspots(kineto_summary)
        if any(v > 0.0 for v in shares.values()):
            cal_profile = CalibrationProfile.from_dict(
                {**cal_profile.to_dict(), "hotspot_shares": shares}
            )
    noise = float(case.get("noise", 0.03))
    unavailable = None if backend_available() else "missing_gpu_s1_extra"
    anchors = case.get("step_anchors", [])
    prior = cal_profile
    probe_seconds = 0.0
    if anchors or probe is not None:
        hw, hf = resolve_paths(policy)
        deployment = probe_deployment(identity, hw)
        modes = anchor_modes(deployment, anchors, probe=probe)
        anchors = [sample.to_dict() for _, sample in modes]
        if probe is not None:
            probe_seconds = probe["elapsed_seconds"]
        if not unavailable:
            try:
                cal_profile = fit_step_anchors(
                    modes, prior, noise=noise, custom_hw_path=hw, hf_config_path=hf
                )
            except BACKEND_ERRORS:
                unavailable = "unavailable_gpu_s1_backend"
    cal_dict = cal_profile.to_dict()

    def table_shape(row):
        return StepSpec.from_dict(row).with_explicit_lengths()

    # DES generates its own workload. Its calibration grid is not a pricing table.
    steps = case.get("steps") or ([] if matrix else [a["step"] for a in anchors])
    shapes = dict.fromkeys(map(table_shape, steps))
    rows = {}
    if (
        isinstance(cached, dict)
        and not any(k in policy or k in cached for k in ("hf_config_path", "custom_hw_path"))
        and cached.get("identity") == identity
        and cached.get("calibration") == cal_dict
    ):
        rows = {table_shape(row): row for row in cached.get("table", [])}

    history = case.get("history", {})
    times = [median(values) for values in history.values() if values]
    missing = [step.to_dict() for step in shapes if step not in rows]
    estimate = float(case.get("estimate_seconds", 0.0))

    prepared: dict[str, Any] = {
        "identity": identity,
        **{k: target[k] for k in ("custom_hw_path", "hf_config_path") if k in target},
        "calibration": cal_dict,
        "calibrate_on_baseline": bool(case.get("calibrate_on_baseline", True)),
        "reuse": case["reuse"],
        "history": history,
        "noise": noise,
    }
    if shapes:
        prepared["steps"] = [step.to_dict() for step in shapes]
    if anchors:
        prepared["step_anchors"] = anchors
        prepared["calibration_prior"] = prior.to_dict()

    # A missing timing history defers pricing to the round's budget.
    if unavailable and (anchors or (missing and times)):
        prepared["unavailable"] = unavailable
    elif missing and times:
        limit = min(times) * case["reuse"] / 10.0 - probe_seconds - (time.monotonic() - started)
        if estimate < limit:
            job = dict(
                policy,
                identity=identity,
                steps=missing,
                calibration=cal_dict,
                budget_seconds=limit,
            )
            if estimate > 0:
                job["steps"] = missing[: int(limit / estimate)]
            for row in predict(job):
                rows[table_shape(row)] = row
            if "unavailable" in job:
                prepared["unavailable"] = job["unavailable"]

    prepared["table"] = [rows[k] for k in shapes if k in rows]
    if shapes and times and not prepared["table"] and "unavailable" not in prepared:
        raise ValueError("No prepared step fits the budget. Reuse a compatible table.")

    for optional_key in (
        "window",
        "vllm_driver",
        "prewarm_scheduler",
        "graph",
        "adaptive",
        "bucket_steps",
        "metric_steps",
        "deployment",
        "kernel",
    ):
        if optional_key in case:
            prepared[optional_key] = case[optional_key]

    prepared["preparation_seconds"] = probe_seconds + (time.monotonic() - started)
    prepared["cpu_seconds"] = time.process_time() - cpu
    return prepared


def main() -> None:
    from inferrsi.harness.executor.serving._plan import validate_service_settings
    from inferrsi.harness.executor.serving.gpu_s1.policy import validate_gpu_screening

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "case", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--calibration", type=Path, help="Optional initial CalibrationProfile JSON")
    parser.add_argument("--probe", type=Path, help="Paired Round-0 measurements from probe.py")
    parser.add_argument(
        "--kineto", type=Path, help="Baseline Kineto trace JSON or complete operator summary JSON"
    )
    parser.add_argument("--custom-hw", type=Path, help="Optional custom GPU hardware spec JSON")
    parser.add_argument("--hf-config", type=Path, help="Optional HuggingFace config.json")
    parser.add_argument("--reuse", type=Path, help="Previously prepared evaluation settings")
    args = parser.parse_args()

    settings = json.loads(args.evaluation.read_bytes())
    plan = prepare(
        settings,
        json.loads(args.case.read_bytes()),
        calibration=json.loads(args.calibration.read_bytes()) if args.calibration else None,
        probe=json.loads(args.probe.read_bytes()) if args.probe else None,
        kineto_summary=json.loads(args.kineto.read_bytes()) if args.kineto else None,
        cached=json.loads(args.reuse.read_bytes())["gpu_screening"] if args.reuse else None,
        custom_hw_path=args.custom_hw,
        hf_config_path=args.hf_config,
    )
    settings["gpu_screening"] = plan
    validate_service_settings(settings)
    validate_gpu_screening(settings)
    args.output.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
