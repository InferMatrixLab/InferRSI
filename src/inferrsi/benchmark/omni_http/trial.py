"""Run configured Omni Bench trials against a Harness source snapshot."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import time
from decimal import Decimal
from pathlib import Path
from statistics import median
from xml.etree.ElementTree import ParseError

from .upstream_omni import UpstreamReportError, run_upstream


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


def run_trial(snapshot, result, protocol, *, score, reference=None, campaign=None, deadline=None):
    config = read_json(protocol / "omni-bench.json")
    reports = run_upstream(snapshot, result.parent, protocol / "upstream-omni",
                           collect_only=score, deadline=deadline)
    document = {"dataset": config["dataset_id"]}
    metrics = config["metrics"]
    if score:
        document["quality"] = {"passed": True, "basis": "upstream_pytest_collection"}
    else:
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
        failed = []
        for name in pending:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Profiling deadline expired before the next scenario")
            try:
                run_upstream(snapshot, output, frozen, collect_only=False, profile=profile,
                             deadline=deadline, profile_case=name)
                scenarios[name] = read_kernels(output / name, profile.get("stages", ()))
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
        if not failed:
            return kernel_summary(scenarios)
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
    run_trial(
        args.snapshot, result, args.protocol,
        score=args.phase == "validate-snapshot", reference=args.reference, campaign=args.campaign,
        deadline=deadline,
    )
