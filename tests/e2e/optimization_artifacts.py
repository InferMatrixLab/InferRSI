"""Write Buildkite metrics for Omni project sessions and packaged benchmarks."""

import hashlib
import json
import math
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from inferrsi.benchmark.omni_http.trial import numeric_report_metrics, protocol_path
from inferrsi.benchmark.summary import POLICY, single
from inferrsi.harness.manager import read_session_records


class RunTiming:
    """Exclusive wall time for synchronous stages, including interrupted calls."""

    def __init__(self):
        self.started = time.monotonic()
        self.seconds = dict.fromkeys(
            ("baseline", "optimization", "profile", "round", "resume", "final",
             "accuracy", "export"),
            0.0,
        )
        self.events = []
        self.parent = None

    @contextmanager
    def stage(self, name):
        parent = self.parent
        event = {"stage": name, "seconds": 0.0}
        self.events.append(event)
        self.parent = event
        start = time.monotonic()
        try:
            yield
        finally:
            elapsed = time.monotonic() - start
            event["seconds"] += elapsed
            self.seconds[name] += event["seconds"]
            if parent is not None:
                parent["seconds"] -= elapsed
            self.parent = parent

    def summary(self):
        total = time.monotonic() - self.started
        performance = sum(self.seconds[k] for k in ("baseline", "round", "resume", "final"))
        return {
            "total_seconds": total,
            "performance_seconds": performance,
            **{f"{k}_seconds": v for k, v in self.seconds.items()},
            "other_seconds": max(0.0, total - sum(self.seconds.values())),
            "events": self.events,
        }


@contextmanager
def record_metrics(path, metrics):
    timing = RunTiming()
    try:
        yield timing.stage
    finally:
        metrics["timing"] = timing.summary()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metric_prefix(task, *, started=None):
    """Compute once per run so all measurements share the Beijing start date."""
    beijing = timezone(timedelta(hours=8))
    date = (started or datetime.now(beijing)).astimezone(beijing)
    step = os.environ.get("BUILDKITE_STEP_KEY")
    if step and not re.fullmatch(r"[A-Za-z0-9_-]+", step):
        raise ValueError("Invalid Buildkite step key for metric filename")
    prefix = f"{Path(task).stem}_{date:%Y%m%d}_"
    return f"{prefix}{step}_" if step else prefix


def packaged_metrics(assessment):
    """Project the evaluator's checked measurements without logs or request payloads."""
    metrics = {name: assessment[name] for name in (
        "verdict", "speedup", "raw_speedup", "baseline_s", "candidate_s", "reduction_pct",
        "target_met", "quality_passed", "ssim", "psnr_db", "revision",
    ) if name in assessment}
    if "cases" in assessment:
        metrics["cases"] = [numeric_report_metrics(case) for case in assessment["cases"]]
    return metrics


def packaged_reason(assessment):
    reason = assessment.get("reason")
    # Infrastructure errors can contain private paths or subprocess output.
    if reason and not re.fullmatch(r"[a-z_0-9]+", reason):
        return assessment.get("status")
    return reason


def packaged_attempt(record, number, profile_id):
    assessment = record["assessment"]
    outcome = (record.get("selection") or {}).get("outcome")
    measurements = []
    if "candidate_s" in assessment or assessment.get("cases"):
        measurements.append({
            "step": "measurement",
            "receipt_sha256": assessment.get("evidence_files", {}).get("measurement/result.json"),
            "benchmark_metrics": packaged_metrics(assessment),
        })
    return {
        "kind": "round",
        "round": number,
        "candidate_id": record.get("candidate_id"),
        "candidate_sha256": record.get("candidate_sha256"),
        "profile_id": profile_id,
        "elapsed_seconds": record.get("elapsed_seconds"),
        "status": assessment.get("status"),
        "verdict": assessment.get("verdict"),
        "reason": packaged_reason(assessment),
        "selection": outcome,
        "selected": outcome == "adopted" if outcome else None,
        "measurements": measurements,
    }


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


def optimization_metrics(campaign, report, *, source_revision, dataset, primary_metric, usage):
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
    return _benchmark_summary(
        trials, report["rounds"], source_revision=source_revision, dataset=dataset,
        primary_metric=primary_metric, usage=usage, final_id=final_id,
        accepted=(final.get("binding", {}).get("verified")
                  and report["acceptance"]["delivery_accepted"]),
        verdict=report["acceptance"]["verdict"], wall_seconds=report["usage"].get("wall_seconds"),
    )


def _benchmark_summary(trials, rounds, *, source_revision, dataset, primary_metric,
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
    return {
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
    }
