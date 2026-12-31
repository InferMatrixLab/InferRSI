"""Write Buildkite metrics for Omni project sessions and packaged benchmarks."""

import hashlib
import json
import math
import os
import re
import stat
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from inferrsi.benchmark.comparison import TOKEN_COVERAGE_RULE
from inferrsi.benchmark.omni_http.trial import finite_number, numeric_report_metrics, protocol_path
from inferrsi.benchmark.summary import POLICY, single, token_usage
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


def _artifact_owner(directory):
    if directory == Path("buildkite-artifacts") and os.name == "posix" and os.geteuid() == 0:
        owner = Path.cwd().stat()
        if owner.st_uid != 0:
            return owner
    return None


def _handoff_artifacts(directory, owner):
    uid = os.geteuid()
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    folder = os.open(directory, flags | os.O_DIRECTORY)
    try:
        for name in os.listdir(folder):
            info = os.stat(name, dir_fd=folder, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != uid:
                continue
            fd = os.open(name, flags, dir_fd=folder)
            try:
                current = os.fstat(fd)
                if os.path.samestat(info, current) and current.st_nlink == 1:
                    os.fchown(fd, owner.st_uid, owner.st_gid)
            finally:
                os.close(fd)
        if os.fstat(folder).st_uid == uid:
            os.fchown(folder, owner.st_uid, owner.st_gid)
    finally:
        os.close(folder)


@contextmanager
def record_metrics(path, metrics):
    timing = RunTiming()
    try:
        yield timing.stage
    finally:
        metrics["timing"] = timing.summary()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        finally:
            try:
                owner = _artifact_owner(path.parent)
                if owner is not None:
                    _handoff_artifacts(path.parent, owner)
            except OSError as error:
                print(f"Buildkite artifact ownership transfer failed (errno {error.errno})",
                      flush=True)


def metric_prefix(task, *, started=None):
    """Compute once per run so all measurements share the Beijing start date."""
    beijing = timezone(timedelta(hours=8))
    date = (started or datetime.now(beijing)).astimezone(beijing)
    step = os.environ.get("BUILDKITE_STEP_KEY")
    if step and not re.fullmatch(r"[A-Za-z0-9_-]+", step):
        raise ValueError("Invalid Buildkite step key for metric filename")
    prefix = f"{Path(task).stem}_{date:%Y%m%d}_"
    return f"{prefix}{step}_" if step else prefix


def h3_final_status(session_state, best_kind, outcome_kind, assessment):
    """Classify a settled independent final, never a search observation."""
    verdict = assessment.get("verdict")
    if (session_state == "blocked" and assessment.get("status") == "candidate_failure"
            and verdict == "FAIL" and assessment.get("eligible") is False
            and assessment.get("score") is None and assessment.get("scenarios")):
        return "final_rejected"
    if (session_state == "completed" and assessment.get("status") == "completed"
            and assessment.get("quality_passed") is True):
        target = assessment.get("target_met")
        if (best_kind == "baseline" and outcome_kind == "baseline_retained"
                and assessment.get("score") == 1.0 and assessment.get("eligible") is False
                and target is not True and verdict in ("PASS", "FAIL")):
            return "baseline_retained"
        score, speedup = assessment.get("score"), assessment.get("speedup")
        if (best_kind == "candidate" and finite_number(score) and finite_number(speedup)
                and score == speedup):
            eligible = assessment.get("eligible")
            if target is False and verdict == "FAIL" and outcome_kind == "undetermined":
                if score == 1.0 and eligible is False:
                    return "no_improvement"
                if score > 1 and eligible is True:
                    return "target_not_reached"
            if (score > 1 and eligible is True and verdict == "PASS"
                    and target is not False and outcome_kind == "improved"):
                return "improved"
    return "FAIL" if verdict == "FAIL" else "INCONCLUSIVE"


def h3_usage(turns):
    # Codex exec events are not a terminal, identity-bound native session receipt.
    usage = token_usage({"value": turns, "scope": "codex_exec_turns", "source": turns["source"]})
    return {
        **turns, **usage, "token_coverage_rule": TOKEN_COVERAGE_RULE,
        "turn_coverage": "unknown" if turns["coverage"] == "unavailable" else turns["coverage"],
    }


_H3_SCENARIOS = ("8step", "50step")
_H3_REASONS = (
    "http_error", "decode_error", "layout_mismatch", "invalid_audio", "audio_mismatch",
    "invalid_output", "nondeterministic", "psnr_below_threshold", "ssim_below_threshold",
)


def _h3_fields(row, *keys):
    values = {}
    for key in keys:
        if key not in row:
            continue
        value = row[key]
        if key in ("samples_s", "raw_samples_s"):
            if isinstance(value, list) and all(finite_number(s) for s in value):
                values[key] = list(value)
            continue
        if key in ("passed", "eligible", "target_met", "quality_passed", "require_deterministic"):
            valid = type(value) is bool
        else:
            valid = finite_number(value) or (key.endswith("psnr_db") and value == "inf")
        if valid or value is None:
            values[key] = value
    return values


def _h3_scenarios(source, *, quality=False):
    scenarios = {}
    for name, row in source["scenarios"].items():
        if name not in _H3_SCENARIOS:
            continue
        if quality:
            result = _h3_fields(row, "passed", "determinism_psnr_db", "psnr_db", "ssim")
            if "reasons" in row:
                result["reasons"] = [r for r in row["reasons"] if r in _H3_REASONS]
        elif "failure" in row:
            # Rejected media can still have diagnostic timings, never a valid ratio.
            result = _h3_fields(row, "baseline_s", "raw_median_s", "raw_samples_s")
            if row["failure"] == "candidate_failure":
                result["failure"] = row["failure"]
        else:
            result = _h3_fields(row, "baseline_s", "median_s", "ratio", "over_cap", "samples_s")
        if "request_failures" in row:
            result["request_failures"] = [{
                "stage": failure["stage"],
                **_h3_fields(failure, "index", "http_code"),
                "reasons": [r for r in failure["reasons"] if r in _H3_REASONS],
            } for failure in row["request_failures"]
                if failure.get("stage") in ("warmup", "run", "quality")]
        scenarios[name] = result
    return scenarios


def _h3_metrics(assessment):
    # Selection score, worst-case guardrail and optional user target are independent.
    metrics = _h3_fields(assessment, "score", "speedup", "raw_speedup", "gate_ratio",
                         "eligible", "quality_passed", "target_speedup", "target_met")
    if assessment.get("verdict") in ("PASS", "FAIL", "INCONCLUSIVE"):
        metrics["verdict"] = assessment["verdict"]
    for key in ("revision", "candidate_sha256", "reference_sha256", "patch_sha256"):
        value = assessment.get(key)
        pattern = r"[a-f0-9]{40}" if key == "revision" else r"[a-f0-9]{64}"
        if isinstance(value, str) and re.fullmatch(pattern, value):
            metrics[key] = value
    metrics["scenarios"] = _h3_scenarios(assessment)
    if "violations" in assessment:
        metrics["violations"] = [n for n in assessment["violations"] if n in _H3_SCENARIOS]
    if quality := assessment.get("quality"):
        summary = _h3_fields(quality, "passed")
        if quality.get("tier") in ("strict", "parity"):
            summary["tier"] = quality["tier"]
        if "thresholds" in quality:
            summary["thresholds"] = _h3_fields(quality["thresholds"], "psnr_db", "ssim",
                                              "require_deterministic")
        metrics["quality"] = {**summary, "scenarios": _h3_scenarios(quality, quality=True)}
    return metrics


def packaged_metrics(assessment):
    """Project the evaluator's checked measurements without logs or request payloads."""
    if "scenarios" in assessment:
        return _h3_metrics(assessment)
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
    if not reason or re.fullmatch(r"[a-z_0-9]+", reason):
        return reason
    category, _, names = reason.rpartition("_")
    if (category in ("invalid_output", "cap_exceeded", "quality_rejected")
            and all(name in _H3_SCENARIOS for name in names.split(","))):
        return reason
    return assessment.get("status")


def packaged_attempt(record, number, profile_id):
    assessment = record["assessment"]
    outcome = (record.get("selection") or {}).get("outcome")
    measurements = []
    candidate = record.get("candidate_sha256")
    if "candidate_s" in assessment or assessment.get("cases") or assessment.get("scenarios"):
        metrics = packaged_metrics(assessment)
        receipt = assessment.get("evidence_files", {}).get("measurement/result.json")
        if assessment.get("scenarios"):
            # The session owns the candidate identity; never reconstruct it from a result.
            if not candidate or candidate != metrics.get("candidate_sha256"):
                raise ValueError("Packaged measurement belongs to a different candidate")
            if not isinstance(receipt, str) or not re.fullmatch(r"[a-f0-9]{64}", receipt):
                receipt = None
        measurements.append({
            "step": "measurement",
            "receipt_sha256": receipt,
            "benchmark_metrics": metrics,
        })
    return {
        "kind": "round",
        "round": number,
        "candidate_id": record.get("candidate_id"),
        "candidate_sha256": candidate,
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
