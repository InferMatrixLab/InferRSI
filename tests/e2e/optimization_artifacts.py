"""Write shared Buildkite metrics for InferRSI and direct benchmark runs."""

import hashlib
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from inferrsi.benchmark.omni_http.trial import protocol_path
from inferrsi.benchmark.summary import POLICY, single
from inferrsi.harness.manager import read_session_records


def metric_prefix(task, *, started=None):
    """Compute once per run so all measurements share the Beijing start date."""
    beijing = timezone(timedelta(hours=8))
    date = (started or datetime.now(beijing)).astimezone(beijing)
    step = os.environ.get("BUILDKITE_STEP_KEY")
    if step and not re.fullmatch(r"[A-Za-z0-9_-]+", step):
        raise ValueError("Invalid Buildkite step key for metric filename")
    prefix = f"{Path(task).stem}_{date:%Y%m%d}_"
    return f"{prefix}{step}_" if step else prefix


def _scenario_comparisons(comparison):
    scenarios = {}
    for scenario, metrics in comparison.items():
        scenarios[scenario] = {}
        for metric, row in metrics.items():
            before, after = row["baseline"], row["candidate"]
            if row["direction"] == "maximize":
                before, after = after, before
            ratio = before / after if before > 0 and after > 0 else None
            scenarios[scenario][metric] = {
                **row,
                "improvement_ratio": ratio if ratio is not None and math.isfinite(ratio) else None,
            }
    return scenarios


def _trial_measurements(campaign, record):
    directory = protocol_path(campaign, record["path"])
    evidence = record["assessment"].get("evidence_files", {})
    measurements = []
    for name, digest in sorted(evidence.items()):
        if not name.endswith("/result.json") or "measurement-" not in name:
            continue
        raw = protocol_path(directory, name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Benchmark measurement receipt changed")
        result = json.loads(raw)
        step = name.removesuffix("/result.json").removeprefix("execution/")
        measurements.append(measurement(step, digest, result))
    return measurements


def measurement(step, digest, result):
    return {
        "step": step,
        "receipt_sha256": digest,
        "performance_gate": result.get("performance_gate"),
        "benchmark_metrics": result.get("benchmark_metrics", result["metrics"]),
        "scenarios": _scenario_comparisons(result.get("comparison", {})),
    }


def write_optimization_metrics(path, campaign, report, *, source_revision, dataset,
                               primary_metric, usage):
    _, state, _ = read_session_records(campaign)
    final = report["final"] or {}
    final_id = final.get("attempt_id")
    trials = [{
        "attempt_id": record["attempt_id"],
        "kind": record["kind"],
        "round": record.get("round_number"),
        "reference_epoch": record.get("reference_epoch"),
        "verdict": record["assessment"].get("verdict"),
        "reason": record["assessment"].get("reason"),
        "selected": record.get("selected"),
        "measurements": _trial_measurements(campaign, record),
    } for record in state["attempts"]]
    write_benchmark_summary(
        path, trials, report["rounds"], source_revision=source_revision, dataset=dataset,
        primary_metric=primary_metric, usage=usage, final_id=final_id,
        accepted=(final.get("binding", {}).get("verified")
                  and report["acceptance"]["delivery_accepted"]),
        verdict=report["acceptance"]["verdict"], wall_seconds=report["usage"].get("wall_seconds"),
    )


def write_benchmark_summary(path, trials, rounds, *, source_revision, dataset, primary_metric,
                            usage, final_id, accepted, verdict, wall_seconds):
    token_record = {
        "scope": POLICY["token_scope"],
        "source": (usage or {}).get("source"),
        "coverage": (usage or {}).get("coverage"),
        "value": usage,
    }
    metrics = single(POLICY, rounds, None, None, usage=token_record)
    ratios = [
        scenario[primary_metric]["improvement_ratio"]
        for trial in trials if trial["attempt_id"] == final_id
        for sample in trial["measurements"]
        for scenario in sample["scenarios"].values()
    ]
    if accepted and ratios and all(value is not None for value in ratios):
        metrics["final_speedup"] = min(ratios)
        metrics["final_kind"] = "candidate"
        metrics["missing_reasons"].pop("final_speedup", None)
    path.write_text(
        json.dumps({
            "schema_version": 1,
            "benchmark": "omni-http-e2e",
            "dataset": dataset,
            "baseline_revision": source_revision,
            "final_attempt_id": final_id,
            "verdict": verdict,
            "primary_metric": primary_metric,
            "final_speedup_aggregation": "minimum primary metric ratio across retest samples",
            "benchmark_summary": metrics,
            "agent_usage": usage,
            "wall_seconds": wall_seconds,
            "attempts": trials,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
