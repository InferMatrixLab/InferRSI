"""Read private GPU S1 screening costs and adaptive accuracy trajectory after a campaign."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median, quantiles
from typing import Any

from inferrsi.harness.executor.serving.gpu_s1.adaptive import AdaptiveS1Engine, spearman_rho
from inferrsi.harness.executor.serving.gpu_s1.contracts import objective_change, objective_direction
from inferrsi.harness.executor.serving.gpu_s1.decision import bucket_limit_risk, forecast_score
from inferrsi.harness.executor.serving.gpu_s1.des_screening import read_settled_trace
from inferrsi.harness.executor.serving.gpu_s1.worker import _launch_options
from inferrsi.harness.records import service_io as io


def _ranking(rows, key):
    """Only siblings are comparable in pairs. Tied predictions receive half credit."""
    samples = [r for r in rows if r[key] is not None]
    n = len(samples)
    pred = [r[key] for r in samples]
    rho = spearman_rho(pred, [r["actual"] for r in samples])
    ties = sum(math.comb(v, 2) for v in Counter(pred).values())
    wins = total = 0
    for a, b in combinations(samples, 2):
        if a["parent_id"] is None or a["parent_id"] != b["parent_id"] or a["actual"] == b["actual"]:
            continue
        total += 1
        correct = (a[key] > b[key]) == (a["actual"] > b["actual"])
        wins += 0.5 if a[key] == b[key] else correct
    return {
        "n": n,
        "status": "estimated" if rho is not None else "not_estimable",
        "rho": rho,
        "tie_fraction": ties / math.comb(n, 2) if n > 1 else None,
        "compared_pairs": total,
        "pair_accuracy": wins / total if total else None,
    }


def _risk(rows):
    """Invert the binomial lower tail for an exact one-sided 95% upper bound."""
    n = len(rows)
    k = sum(r["advice"] == "regression" for r in rows)
    lo, hi = 0.0, 1.0
    if k < n:
        coeff = [math.log(math.comb(n, j)) for j in range(k + 1)]
        for _ in range(45):
            p = (lo + hi) / 2
            cdf = sum(
                math.exp(c + j * math.log(p) + (n - j) * math.log1p(-p))
                for j, c in enumerate(coeff)
            )
            if cdf > 0.05:
                lo = p
            else:
                hi = p
    return {
        "numerator": k,
        "denominator": n,
        "rate": k / n if n else None,
        "upper_95": hi if n else None,
    }


def _metrics(rows):
    observed = [r for r in rows if r["actual"] is not None]
    points = [r for r in observed if r["point"] is not None]
    called = [r for r in observed if r["advice"] in ("improvement", "regression")]
    counts = Counter(improvement=0, flat=0, regression=0)
    counts.update(r["label"] for r in observed)
    frequencies = Counter(r["label"] for r in points)
    correct = Counter(r["label"] for r in points if r["label"] == r["point_label"])
    recall = [correct[k] / n for k, n in frequencies.items()]
    scores = [r["score"] for r in observed if r["score"] is not None]
    point = _ranking(observed, "point")
    # Only historical forecasts can differ from their physical estimates.
    physical = (
        point
        if all(r["point"] == r["physical"] for r in observed)
        else _ranking(observed, "physical")
    )
    return {
        "n": len(rows),
        "physical": physical,
        "capture_rule": _ranking(observed, "capture_rule"),
        "n_scored": len(scores),
        "nll": mean(loss for loss, _ in scores) if scores else None,
        "interval_coverage_90": mean(covered for _, covered in scores) if scores else None,
        "observed": dict(counts),
        "point": point,
        "balanced_accuracy": mean(recall) if len(recall) == 3 else None,
        "coverage": sum(r["advice"] in ("improvement", "regression") for r in rows) / len(rows)
        if rows
        else None,
        "regression_recall": sum(r["label"] == r["advice"] == "regression" for r in called)
        / counts["regression"]
        if counts["regression"]
        else None,
        "direction_error": mean(r["advice"] != r["label"] for r in called) if called else None,
        "unknown": sum(r["status"] == "completed" and r["advice"] == "unknown" for r in rows),
        "skipped": sum(r["status"] == "skipped" for r in rows),
        "inconclusive": sum(r["status"] == "inconclusive" for r in rows),
        "missing_prediction": sum(r["status"] is None for r in rows),
        "missing_observation": len(rows) - len(observed),
        "false_prune_improved": _risk([r for r in observed if r["label"] == "improvement"]),
        "false_prune_promotable": _risk([r for r in rows if r["promotable"]]),
    }


def _stratified(items):
    parents = defaultdict(list)
    for item in items:
        if item["parent_id"] is not None:
            parents[item["parent_id"]].append(item)
    groups = {}
    for parent, samples in parents.items():
        coverage = defaultdict(list)
        for item in samples:
            if item["group"]:
                coverage[item["group"]].append(item)
        groups[parent] = {
            **_metrics(samples),
            "capture": {k: _metrics(v) for k, v in coverage.items()},
        }
    return {**_metrics(items), "by_parent": groups}


def _diagnostics(rows, objective):
    """Compare the original forecast with the later settlement, independently of refits."""
    times, surrogate, errors = defaultdict(list), defaultdict(list), defaultdict(list)
    absolute = defaultdict(list)
    compared, matched = Counter(), Counter()
    risks = {"parent": Counter(), "initial": Counter()}
    for r in rows:
        for phase, seconds in r.get("timings", {}).items():
            if phase in ("build_seconds", "cache_seconds") and seconds == 0:
                continue
            if io.finite_number(seconds):
                times[phase].append(seconds)
        trace = r.get("trace_match") or {}
        compared.update(trace.get("compared", {}))
        matched.update(trace.get("matches", {}))
        for name in ("weighted_error", "pair_error"):
            value = (r.get("surrogate") or {}).get(name)
            if io.finite_number(value):
                surrogate[name].append(value)
        for kind, pred in (r.get("predicted_buckets") or {}).items():
            obs = (r.get("buckets") or {}).get(kind, {})
            for metric in ("ttft", "tpot", "e2e"):
                if io.positive_number(obs.get(metric)) and io.finite_number(pred.get(metric)):
                    errors[f"{kind}.{metric}"].append(abs(pred[metric] / obs[metric] - 1))
                    absolute[f"{kind}.{metric}"].append(abs(pred[metric] - obs[metric]))
        risk = r.get("bucket_limit_risk")
        if risk is None:
            risk = bucket_limit_risk(
                objective,
                r.get("predicted_buckets"),
                r.get("parent_buckets"),
                r.get("initial_buckets"),
            )
        for ref, counts in risks.items():
            for kind, exceeded in risk.get(ref, {}).items():
                if exceeded is not None:
                    counts[kind] += exceeded
    return {
        "timings": {
            k: {
                "n": len(v),
                "median": median(v),
                "p95": quantiles(v, n=20, method="inclusive")[-1] if len(v) > 1 else v[0],
                "max": max(v),
            }
            for k, v in times.items()
        },
        "trajectory": {
            k: {"matched": matched[k], "compared": n, "fraction": matched[k] / n if n else None}
            for k, n in compared.items()
        },
        "surrogate": {k: mean(v) for k, v in surrogate.items()},
        "surrogate_max": {k: max(v) for k, v in surrogate.items()},
        "bucket_mape": {k: mean(v) for k, v in errors.items()},
        "bucket_mdae_ms": {k: median(v) for k, v in absolute.items()},
        "predicted_bucket_violations": risks,
    }


def evaluate(rows, settings):
    """Score frozen, pre-feedback latency changes in the objective's gain convention."""
    objective = next(
        (obj for obj in settings.get("objectives", ()) if obj["id"] == settings["ranking"][0]), {}
    )
    if (
        objective.get("threshold_type") != "relative_percent"
        or "gain_threshold" not in objective
        or "parent_regression_limit" not in objective
    ):
        return {
            "status": "not_estimable",
            "reason": "missing_relative_objective",
            **_diagnostics(rows, {}),
        }
    gain, loss = objective["gain_threshold"], objective["parent_regression_limit"]
    config = settings.get("conditions", {}).get("effective_config", {})
    launch = _launch_options(config.get("hardware_profile", {}))
    concurrency = settings.get("sampling", {}).get("s4", {}).get("concurrency")
    engine = config.get("max_num_seqs", launch.get("max_num_seqs"))
    width = min((n for n in (concurrency, engine) if n), default=None)

    direction = objective["direction"]
    policy = settings.get("gpu_screening") or {}
    default_track = (
        "scheduler"
        if policy.get("window")
        else "config"
        if policy.get("deployment")
        else "unclassified"
    )
    tracks = defaultdict(list)
    for r in rows:
        point = objective_change(r.get("s1_relative_change"), direction)
        actual = objective_change(r.get("actual_relative_change"), direction)
        forecast = (r.get("models") or {}).get("M0") or {}
        location = forecast.get("observed_mean_log", forecast.get("mean_log"))
        variance = forecast.get("calibrated_variance", forecast.get("variance"))
        score = None
        if actual is not None and io.finite_number(location) and io.positive_number(variance):
            score = forecast_score(location, variance, math.log1p(r["actual_relative_change"]))
        group = None
        before, after = r.get("parent_max_capture"), r.get("max_capture")
        if width and before is not None and after is not None:
            group = (
                ("kept" if after >= width else "lost")
                if before >= width
                else ("gained" if after >= width else "uncovered")
            )
        track = r.get("track")
        if not track or track == "unclassified":
            track = default_track
        tracks[track].append(
            dict(
                parent_id=r.get("parent_id"),
                status=r["s1"],
                advice=r.get("s1_advice"),
                physical=objective_change(r.get("s1_phys_relative_change"), direction),
                point=point,
                actual=actual,
                score=score,
                label=objective_direction(actual, gain, loss),
                point_label=objective_direction(point, gain, loss),
                promotable=r.get("promotable", r.get("promoted")),
                capture_rule=int(after >= width) if group else None,
                group=group,
            )
        )
    return {
        "gain_pct": gain,
        "regression_pct": loss,
        "decode_width": width,
        "tracks": {track: _stratified(items) for track, items in tracks.items()},
        **_diagnostics(rows, objective),
    }


def _scope_key(stage, protocol, scope):
    return stage, protocol, json.dumps(scope, sort_keys=True, allow_nan=False)


def _progress(engine):
    """Count settled M0 comparisons and diagnostics from the current calibration."""
    state = engine.des_state
    # Older checkpoints kept the same forecast counts beside their training pairs.
    diagnostics = state.get("diagnostics", state.get("evolution", {}))
    if not diagnostics and "prefill_attention" not in state:
        return engine.progress_summary()
    version = state.get("fitted_revision", 0)
    tracks = {}
    for name, data in diagnostics.items():
        history = data["history"]
        tracks[name] = dict(
            observed_rounds=data.get("observed_rounds", len(data.get("pairs", history))),
            window_observations=sum(h["version"] == version for h in history),
            retained_history=len(history),
        )
    return dict(
        observed_rounds=sum(t["observed_rounds"] for t in tracks.values()),
        active_expert="M0",
        calibration_version=version,
        tracks=tracks,
    )


def _retained_captures(root, plan):
    """Recover the missing v1 capture limits from retained candidate data only."""
    policy = plan.get("evaluation_settings", {}).get("gpu_screening", {})
    entry = policy.get("deployment", {}).get("entry")
    result = {}
    if entry and plan.get("candidate_name"):
        for pattern in ("baseline/attempt-*", "rounds/*/attempt-*"):
            for attempt in root.glob(pattern):
                rel = attempt.relative_to(root) / plan["candidate_name"] / entry
                path = io.safe_path(root, rel.as_posix())
                if path.is_file():
                    deployment = io.read(path)
                    sizes = deployment.get("cudagraph_capture_sizes")
                    if deployment.get("enforce_eager") or deployment.get("cuda_graph") is False:
                        sizes = []
                    if isinstance(sizes, list):
                        result[attempt.name.removeprefix("attempt-")] = max(sizes, default=0)
    return result


def report(root: Path, *, settings=None, attempt_ids=None) -> dict[str, Any]:
    """Summarize per-attempt GPU S1 predictions, accuracy, and calibration progress."""
    rows: list[dict[str, Any]] = []
    uses: Counter[tuple] = Counter()
    directory = io.safe_path(root, ".private/gpu_s1")
    history_path = io.safe_path(directory, "history.json")
    totals: dict[tuple, float] = {}
    baseline_cals: list[dict[str, Any]] = []
    plan_path = io.safe_path(root, "plan.json")
    plan = io.read(plan_path) if plan_path.is_file() else {}
    settings = settings or plan.get("evaluation_settings", {})
    unavailable = []

    if history_path.is_file():
        for group in io.read(history_path).get("groups", []):
            key = _scope_key(
                group["scope"].get("stage_id"), group.get("protocol_id"), group.get("scope_key")
            )
            if "preparation_seconds" in group:
                totals[key] = float(group["preparation_seconds"])
            if "baseline_calibration" in group:
                baseline_cals.append({"scope": group["scope"], **group["baseline_calibration"]})

    if directory.is_dir():
        attempts = {
            p.parent for name in ("s1.json", "feedback.json") for p in directory.glob("*/" + name)
        }
        for attempt in sorted(attempts):
            if attempt_ids is not None and attempt.name not in attempt_ids:
                continue
            path = io.safe_path(attempt, "s1.json")
            first = io.read(path) if path.is_file() else {}
            s1 = first.get("s1", {})
            fb_path = io.safe_path(attempt, "feedback.json")
            fb = io.read(fb_path) if fb_path.is_file() else {}
            if any(doc.get("kind", "round") != "round" for doc in (first, fb)):
                continue
            key = _scope_key(first.get("stage_id"), first.get("protocol_id"), first.get("scope"))
            if "preparation_seconds" in first:
                totals.setdefault(key, float(first["preparation_seconds"]))
            last_upd = (fb.get("updates") or [{}])[-1]
            if any(
                doc.get("attempt_id", attempt.name) != attempt.name for doc in (first, fb, last_upd)
            ):
                raise ValueError("Mismatched GPU S1 attempt")
            if (
                first
                and "pre_relative_change" in last_upd
                and (last_upd["pre_relative_change"] != s1.get("relative_change"))
            ):
                raise ValueError("GPU S1 prediction changed after feedback")
            common = dict(
                parent_id=fb.get("parent_id", s1.get("parent_id")),
                track=s1.get("track") or fb.get("track"),
                s1=s1.get("status"),
                s1_reason=s1.get("reason"),
                mode=s1.get("mode"),
                actual_relative_change=fb.get(
                    "actual_relative_change", last_upd.get("actual_relative_change")
                ),
                promoted=fb.get("promoted", False),
                promotable=fb.get("promotable", fb.get("promoted")),
                timings={**s1.get("timings", {}), **fb.get("timings", {})},
            )
            elapsed = first.get(
                "total_elapsed_seconds",
                float(first.get("elapsed_seconds", 0.0))
                + float(first.get("driver_preparation_seconds", 0.0)),
            )
            if not first or s1.get("status") == "skipped":
                if "elapsed_seconds" in first:
                    common["timings"]["skipped_seconds"] = elapsed
                unavailable.append(common)
                continue
            uses[key] += 1
            if fb.get("trace_evidence") and s1.get("rows"):
                _, _, fb["trace_match"] = read_settled_trace(root, fb["trace_evidence"], s1["rows"])
            rows.append(
                {
                    **common,
                    **{
                        k: s1[k]
                        for k in (
                            "s1_only_prediction",
                            "snapshot_id",
                            "artifact",
                            "mixed_kernel_changes",
                            "parent_max_capture",
                            "max_capture",
                            "predicted_buckets",
                            "parent_buckets",
                            "initial_buckets",
                            "models",
                            "bucket_limit_risk",
                            "surrogate",
                            "calibration",
                            "calibration_version",
                            "stats",
                            "parent_cache_hit",
                            "scheduler_module",
                            "analysis_mode",
                            "graph_diff",
                            "comparison",
                            "modeled_relative_change",
                            "failure_side",
                            "driver_workers",
                            "schedule_delta_ms",
                            "parent_stats",
                            "first_divergence",
                        )
                        if k in s1
                    },
                    **{k: fb[k] for k in ("trace_match", "buckets") if k in fb},
                    "scope": first.get("scope"),
                    "s1_scope": s1.get("scope"),
                    "stage_id": first.get("stage_id"),
                    "protocol_id": first.get("protocol_id"),
                    "attempt_id": first["attempt_id"],
                    "startup": first.get("startup"),
                    "tier": s1.get("tier"),
                    "s1_advice": s1.get("advice"),
                    "active_expert": s1.get("active_expert"),
                    "s1_phys_relative_change": s1.get("phys_relative_change"),
                    "s1_relative_change": s1.get("relative_change"),
                    "s1_uncertainty": s1.get("uncertainty"),
                    "aci_quantile": s1.get("aci_quantile"),
                    "s3_relative_change": last_upd.get("s3_relative_change"),
                    "abs_error": last_upd.get("abs_error"),
                    "prior_abs_error": last_upd.get("prior_abs_error"),
                    "s1_seconds": elapsed,
                    "preparation_seconds": float(first.get("preparation_seconds", 0.0)),
                    "limit_seconds": float(first.get("budget_seconds", 0.0))
                    + float(first.get("charge_seconds", 0.0)),
                }
            )

    captures = {}
    if any(r["track"] == "config" and "max_capture" not in r for r in rows):
        captures = _retained_captures(root, plan)
    for row in rows:
        if row["track"] == "config" and captures:
            row.setdefault("max_capture", captures.get(row["attempt_id"]))
            row.setdefault("parent_max_capture", captures.get(row["parent_id"]))
        key = _scope_key(row["stage_id"], row["protocol_id"], row["scope"])
        count = uses[key]
        share = totals.get(key, 0.0) / count
        total = share + row["s1_seconds"]
        row.update(
            consumers=count,
            actual_share_seconds=share,
            total_seconds=total,
            over_budget=total > row["limit_seconds"],
        )
        row["timings"].update(s1_seconds=row["s1_seconds"], total_seconds=total)

    evaluation = evaluate(rows + unavailable, settings)
    evaluation["skip_reasons"] = Counter(
        r["s1_reason"] for r in unavailable if r["s1"] == "skipped"
    )
    evaluation["skipped_s1_seconds"] = sum(
        row["timings"].get("skipped_seconds", 0.0) for row in unavailable
    )

    for (stage, protocol, scope), seconds in totals.items():
        if not uses[stage, protocol, scope] and seconds:
            rows.append(
                {
                    "scope": json.loads(scope),
                    "stage_id": stage,
                    "protocol_id": protocol,
                    "consumers": 0,
                    "unamortized_seconds": seconds,
                    "total_seconds": seconds,
                    "over_budget": True,
                }
            )

    adaptive_summaries: list[dict[str, Any]] = []
    adaptive_dir = io.safe_path(directory, "adaptive")
    if adaptive_dir.is_dir():
        for state_file in sorted(adaptive_dir.glob("*.json")):
            engine = AdaptiveS1Engine.load(state_file)
            adaptive_summaries.append({"scope_file": state_file.name, **_progress(engine)})

    return {
        "attempts": rows,
        "baseline_calibrations": baseline_cals,
        "adaptive_progress": adaptive_summaries,
        "evaluation": evaluation,
    }


def historical_report(root, replay_csv, rounds_csv):
    """Join ordered v1 forecasts to retained rounds without refitting or selecting a parent."""
    settings = io.read(io.safe_path(root, "plan.json"))["evaluation_settings"]
    rows = []
    ids = {}
    with (
        replay_csv.open(encoding="utf-8", newline="") as a,
        rounds_csv.open(encoding="utf-8", newline="") as b,
    ):
        predictions, rounds = csv.DictReader(a), csv.DictReader(b)
        prediction_fields = {
            "round",
            "parent",
            "state",
            "observed",
            "estimate",
            "physical",
            "advice",
            "selected",
            "s1_ms",
        }
        round_fields = {
            "round",
            "attempt_id",
            "parent",
            "rate_change_pct",
            "actual_latency_change_pct",
            "quality",
            "cleanup",
            "verdict",
            "selected",
            "prediction_before_start",
        }
        capture = {"max_capture", "parent_max"}
        if capture.intersection(rounds.fieldnames or ()):
            round_fields.update(capture)
        for option, path, reader, fields in (
            ("--replay-csv", replay_csv, predictions, prediction_fields),
            ("--rounds-csv", rounds_csv, rounds, round_fields),
        ):
            missing = fields.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(
                    f"{option} {path} is missing required columns: {', '.join(sorted(missing))}"
                )
        previous = 0
        for p, r in zip(predictions, rounds, strict=True):
            number = int(r["round"])
            parent = int(r["parent"])
            ids.setdefault(0, p["parent"])
            if (
                number <= previous
                or number != int(p["round"])
                or ids.get(parent) != p["parent"]
                or not math.isclose(float(p["observed"]), float(r["rate_change_pct"]), abs_tol=1e-8)
                or p["selected"] != r["selected"]
                or r["prediction_before_start"] != "True"
            ):
                raise ValueError("Mismatched or non-chronological GPU S1 replay")
            previous = number
            ids[number] = r["attempt_id"]
            config = "max_capture" in r
            valid = r["quality"] == r["cleanup"] == "True" and r["verdict"] in ("PASS", "FAIL")
            rows.append(
                dict(
                    parent_id=str(parent),
                    track="config" if config else "scheduler",
                    s1=p["state"],
                    s1_advice=p["advice"],
                    s1_phys_relative_change=float(p["physical"]) if p["physical"] else None,
                    s1_relative_change=100 / (100 + float(p["estimate"])) - 1
                    if p["estimate"]
                    else None,
                    actual_relative_change=float(r["actual_latency_change_pct"]) / 100
                    if valid
                    else None,
                    promotable=r["verdict"] == "PASS",
                    parent_max_capture=int(r["parent_max"]) if config else None,
                    max_capture=int(r["max_capture"]) if config else None,
                    timings={"s1_seconds": float(p["s1_ms"]) / 1000},
                )
            )
    return evaluate(rows, settings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--replay-csv", type=Path, help="Chronological v1 replay predictions")
    parser.add_argument("--rounds-csv", type=Path, help="Matching retained v1 service observations")
    args = parser.parse_args()
    if bool(args.replay_csv) != bool(args.rounds_csv):
        parser.error("Supply both --replay-csv and --rounds-csv")
    try:
        result = (
            historical_report(args.session, args.replay_csv, args.rounds_csv)
            if args.replay_csv
            else report(args.session)
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
