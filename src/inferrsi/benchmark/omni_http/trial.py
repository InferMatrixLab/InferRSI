"""Run configured Omni Bench trials against a Harness source snapshot."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from decimal import Decimal
from pathlib import Path
from statistics import median
from xml.etree.ElementTree import ParseError

from .upstream_omni import UpstreamReportError, run_upstream, validate_case_reports


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def numeric_report_metrics(report):
    """Retain numeric metrics, including grouped percentiles, without request payloads."""
    metrics = {}
    for key, value in report.items():
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]*", key):
            continue
        if finite_number(value):
            metrics[key] = value
        elif isinstance(value, dict):
            nested = numeric_report_metrics(value)
            if nested:
                metrics[key] = nested
    return metrics


def compare_metrics(current, baseline, directions):
    comparison = {}
    for key, direction in directions.items():
        before, after = baseline[key], current[key]
        if any(not finite_number(value) or value < 0 for value in (before, after)):
            raise ValueError(f"Missing or invalid comparison value for {key}")
        comparison[key] = {
            "baseline": before, "candidate": after,
            "change_pct": float((Decimal(str(after)) / Decimal(str(before)) - 1) * 100)
            if before else None,
            "direction": direction,
        }
    return comparison


def performance_gate(comparisons, max_regression_pct, *, primary_metric, min_improvement_pct=0,
                     no_regression_metrics=()):
    if not comparisons:
        raise ValueError("No scenario measurements for the performance gate")
    primary_gains = {}
    regressions = []
    for load, metrics in comparisons.items():
        missing = set(no_regression_metrics) - metrics.keys()
        if missing:
            raise ValueError(f"Missing required metrics for {load}: {sorted(missing)}")
        if primary_metric not in metrics:
            raise ValueError(f"Missing primary metric {primary_metric} for {load}")
        for metric, row in metrics.items():
            direction = 1 if row["direction"] == "maximize" else -1
            change = row["change_pct"]
            if change is not None:
                gain = change * direction
                if metric == primary_metric:
                    primary_gains[load] = gain
                tolerance = 0 if metric in no_regression_metrics else max_regression_pct
                if gain < -tolerance:
                    regressions.append(f"{load}.{metric}")
            elif (row["candidate"] - row["baseline"]) * direction < 0:
                regressions.append(f"{load}.{metric}")
    unmet = [
        load for load in comparisons
        if load not in primary_gains
        or primary_gains[load] <= 0
        or primary_gains[load] < min_improvement_pct
    ]
    passed = not regressions and not unmet
    # Keep the measured gain visible below the acceptance threshold.
    rankable = not regressions and len(primary_gains) == len(comparisons)
    return {
        "score": 1.0 + max(0, min(primary_gains.values())) / 100 if rankable else 1.0,
        "passed": passed,
        "primary_metric": primary_metric,
        "primary_improvement_pct": primary_gains,
        "min_improvement_pct": min_improvement_pct,
        "unmet_scenarios": unmet,
        "regressions": regressions,
        "max_regression_pct": max_regression_pct,
        **({"no_regression_metrics": list(no_regression_metrics)} if no_regression_metrics else {}),
    }


def protocol_path(root, path):
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Omni Bench input must stay inside its declared root: {path}")
    return resolved


def measured_reference(campaign, metrics):
    state = read_json(campaign / "state.json")
    reference = state["initial_reference"]
    record = next(attempt for attempt in state["attempts"]
                  if attempt["attempt_id"] == reference["attempt_id"])
    observation = protocol_path(campaign, reference["observation"])
    raw = observation.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["observation_sha256"]:
        raise ValueError("Local baseline observation changed")
    documents = []
    for name, digest in json.loads(raw)["assessment"]["evidence_files"].items():
        if name.startswith("execution/measurement-") and name.endswith("-baseline/result.json"):
            receipt = protocol_path(observation.parent, name).read_bytes()
            if hashlib.sha256(receipt).hexdigest() != digest:
                raise ValueError("Local baseline measurement changed")
            documents.append(json.loads(receipt)["metrics"])
    if not documents:
        raise ValueError("No committed local baseline measurements")
    return {
        load: {key: median(doc[load][key] for doc in documents) for key in metrics}
        for load in documents[0]
    }


_AUDIO_METRICS = {"seed_tts_content_error_mean": "minimize", "seed_tts_sim_mean": "maximize"}


def _scores_audio(params):
    return (params.get("seed_tts_wer_eval") is True
            and params.get("require_seed_tts_sim_coverage") is True)


def quality_metric(config):
    expected = config.get("expected_params", {})
    if expected.get("dataset_name") == "seed-tts" or config["dataset_id"] == "seed-tts":
        if not _scores_audio(expected):
            raise ValueError("Seed-TTS requires WER and speaker similarity coverage")
        return "seed_tts_passed"
    return "requests_complete"


def _audio_regressions(sample, baseline):
    for load, current in sample["benchmark_metrics"].items():
        before = current if baseline is None else baseline[load]
        for field, row in compare_metrics(current, before, _AUDIO_METRICS).items():
            if row["candidate"] != sample["metrics"][load][field]:
                raise ValueError("Inconsistent Seed-TTS quality evidence")
            change = row["candidate"] - row["baseline"]
            if (change if row["direction"] == "minimize" else -change) > 0:
                yield f"{load}.{field}"


def validate_snapshot(snapshot, result, protocol, reference, campaign):
    """Read the current attempt's scored samples without starting another service."""
    config = read_json(protocol / "omni-bench.json")
    cases = read_json(protocol / "upstream-omni/cases.json")
    if not cases or [case["test_name"] for case in cases] != config["upstream_cases"]:
        raise ValueError("Missing or mismatched frozen Omni cases")
    side = "baseline" if snapshot.resolve() == reference.resolve() else "candidate"
    step = result.parent.name
    if step not in (f"quality-{side}", f"parent-quality-{side}"):
        raise ValueError("Expected the current side's Harness quality step")
    prefix = step.removesuffix(f"quality-{side}")
    repetitions = config["repetitions"]
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Positive measurement repetitions required")

    metric = quality_metric(config)
    audio = metric == "seed_tts_passed"
    if audio and not all(_scores_audio(p) for case in cases for p in case["benchmark_params"]):
        raise ValueError("Frozen Seed-TTS case is missing audio evaluation")
    baseline = None
    if audio and side == "candidate":
        baseline = measured_reference(campaign, _AUDIO_METRICS)
    failures = []
    receipts = {}
    for index in range(1, repetitions + 1):
        name = f"{prefix}measurement-{index:03d}-{side}"
        path = result.parent.parent.resolve() / name / "result.json"
        if path.resolve(strict=True) != path:
            raise ValueError("Unexpected measurement receipt path")
        raw = path.read_bytes()
        sample = json.loads(raw)
        if sample["dataset"] != config["dataset_id"]:
            raise ValueError("Measurement dataset differs from the frozen task")
        receipts[name] = hashlib.sha256(raw).hexdigest()
        reports = sample["benchmark_metrics"]
        for case in cases:
            validate_case_reports(case["test_name"], case, reports)
        if audio:
            failures.extend(f"{name}.{key}" for key in _audio_regressions(sample, baseline))
    document = {"dataset": config["dataset_id"], "quality": {
        metric: not failures, "regressions": failures, "measurements": receipts,
    }}
    result.write_text(json.dumps(document), encoding="utf-8")


def run_trial(snapshot, result, protocol, *, reference=None, campaign=None, deadline=None):
    config = read_json(protocol / "omni-bench.json")
    reports = run_upstream(snapshot, result.parent, protocol / "upstream-omni", deadline=deadline)
    document = {"dataset": config["dataset_id"]}
    metrics = config["metrics"]
    # Retain scalar upstream measurements without embedding prompts or per-request payloads.
    document["benchmark_metrics"] = {
        load: numeric_report_metrics(report) for load, report in reports.items()
    }
    document["metrics"] = {
        load: {key: report[key] for key in metrics} for load, report in reports.items()
    }
    if reference is None or snapshot.resolve() == reference.resolve():
        for report in reports.values():
            compare_metrics(report, report, metrics)
        if reference is not None:
            document["performance_gate"] = {"score": 1.0}
    else:
        baseline = measured_reference(campaign, metrics)
        document["comparison"] = {
            load: compare_metrics(report, baseline[load], metrics)
            for load, report in reports.items()
        }
        gate = config["performance_gate"]
        document["performance_gate"] = performance_gate(
            document["comparison"], gate["max_regression_pct"],
            primary_metric=gate["primary_metric"],
            min_improvement_pct=gate.get("min_improvement_pct", 0),
            no_regression_metrics=gate.get("no_regression_metrics", ()),
        )
    result.write_text(json.dumps(document), encoding="utf-8")


def _check_profile_cleanup():
    """Only inspect the dedicated Linux profiling session created by the E2E driver."""
    if os.environ.get("INFERRSI_PROFILE_SESSION") != "1":
        return
    # The benchmark CLI launches this runner as its direct child.
    leader = os.getsid(0)
    if leader not in (os.getpid(), os.getppid()):
        raise RuntimeError("Cannot verify profiling session ownership")
    live = 0
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit() or int(entry.name) in (leader, os.getpid()):
                continue
            try:
                if os.getsid(int(entry.name)) != leader:
                    continue
                fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if fields[0] != b"Z":
                live += 1
    except (IndexError, OSError) as error:
        raise RuntimeError("Cannot verify profiling worker cleanup") from error
    if live:
        raise RuntimeError(f"Profiling cleanup incomplete: {live} live processes remain")


def profile_snapshot(snapshot, directory, protocol, deadline):
    from .omni_profile import KernelTimingError, kernel_summary, read_kernels

    frozen = protocol / "upstream-omni"
    profile = read_json(protocol / "diagnostic-profiling.json")
    pending = [case["test_name"] for case in read_json(frozen / "cases.json")]
    if not pending:
        raise ValueError("No frozen scenarios to profile")
    scenarios = {}
    for attempt in range(2):
        output = directory if not attempt else directory / "retry"
        replay = profile
        if profile.get("retry_without_record_shapes") is True:
            replay = {**profile, "record_shapes": attempt == 0}
            print(f"[omni-profile] attempt={attempt + 1} record_shapes={replay['record_shapes']} "
                  f"requests={profile['requests']}", flush=True)
        failed = []
        for name in pending:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Profiling deadline expired before the next scenario")
            try:
                run_upstream(snapshot, output, frozen, profile=replay,
                             deadline=deadline, profile_case=name)
                scenarios[name] = read_kernels(output / name, profile, deadline)
            except (
                UpstreamReportError, KernelTimingError, csv.Error, ParseError, UnicodeDecodeError,
                TimeoutError, subprocess.CalledProcessError, subprocess.TimeoutExpired,
            ) as exc:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Profiling deadline expired during collection") from exc
                reason = type(exc).__name__
                if isinstance(exc, subprocess.CalledProcessError):
                    reason += f" (exit {exc.returncode})"
                elif isinstance(exc, KernelTimingError):
                    reason += f": {exc}"
                print(f"Profile attempt {attempt + 1} failed for {name}: {reason}", flush=True)
                failed.append(name)
            finally:
                _check_profile_cleanup()
        if not failed:
            summary = kernel_summary(scenarios)
            if profile.get("npu_level0") and "offline_workers" in profile:
                summary.update(npu_level0=True, reduced_counters=True)
            return summary
        pending = failed
        if not attempt:
            print(f"Retrying incomplete profiles: {', '.join(pending)}", flush=True)
    raise ValueError(f"Incomplete Ascend kernel timings after retry: {', '.join(pending)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("measure-snapshot", "observe-snapshot", "validate-snapshot",
                          "profile-snapshot"),
    )
    parser.add_argument("result", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--timeout-seconds", type=float)
    args = parser.parse_args()
    deadline = None
    if args.timeout_seconds is not None:
        if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
            parser.error("--timeout-seconds must be finite and positive")
        deadline = time.monotonic() + args.timeout_seconds
    result = args.result.resolve()
    if args.phase == "profile-snapshot":
        summary = profile_snapshot(args.snapshot, result.parent, args.protocol, deadline)
        result.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return
    if args.phase == "observe-snapshot":
        if args.reference is not None or args.campaign is not None:
            parser.error("observe-snapshot does not accept --reference or --campaign")
    elif args.reference is None or args.campaign is None:
        parser.error("--reference and --campaign are required for snapshot evaluation")
    if args.phase == "validate-snapshot":
        validate_snapshot(args.snapshot, result, args.protocol, args.reference, args.campaign)
        return
    run_trial(
        args.snapshot, result, args.protocol,
        reference=args.reference, campaign=args.campaign,
        deadline=deadline,
    )
