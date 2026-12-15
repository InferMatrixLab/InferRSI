"""Write Buildkite metrics from hash-bound project measurement receipts."""

import hashlib
import json
import math

from inferrsi.benchmark.omni_http.trial import protocol_path
from inferrsi.benchmark.summary import POLICY, single
from inferrsi.harness.manager import read_session_records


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
        measurements.append({
            "step": name.removesuffix("/result.json").removeprefix("execution/"),
            "receipt_sha256": digest,
            "performance_gate": result["performance_gate"],
            "benchmark_metrics": result.get("benchmark_metrics", result["metrics"]),
            "scenarios": _scenario_comparisons(result.get("comparison", {})),
        })
    return measurements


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
    token_record = {
        "scope": POLICY["token_scope"],
        "source": (usage or {}).get("source"),
        "coverage": (usage or {}).get("coverage"),
        "value": usage,
    }
    metrics = single(POLICY, report["rounds"], None, None, usage=token_record)
    ratios = [
        scenario[primary_metric]["improvement_ratio"]
        for trial in trials if trial["attempt_id"] == final_id
        for sample in trial["measurements"]
        for scenario in sample["scenarios"].values()
    ]
    final_verified = final.get("binding", {}).get("verified")
    if (final_verified and report["acceptance"]["delivery_accepted"]
            and ratios and all(value is not None for value in ratios)):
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
            "verdict": report["acceptance"]["verdict"],
            "primary_metric": primary_metric,
            "final_speedup_aggregation": "minimum primary metric ratio across retest samples",
            "benchmark_summary": metrics,
            "agent_usage": usage,
            "wall_seconds": report["usage"].get("wall_seconds"),
            "attempts": trials,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
