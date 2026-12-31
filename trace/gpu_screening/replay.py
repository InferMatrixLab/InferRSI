"""Replay GPU S1 decisions in a temporary campaign without touching frozen evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median, quantiles
from tempfile import TemporaryDirectory
from time import monotonic

from inferrsi.harness.evaluator import _l1_timing, s4, service
from inferrsi.harness.executor.artifact_sandbox import read_regular
from inferrsi.harness.executor.serving import _gpu_s1
from inferrsi.harness.executor.serving.gpu_s1._sched_sandbox import SCHEDULER
from inferrsi.harness.executor.serving.gpu_s1.des_screening import primary
from inferrsi.harness.executor.serving.gpu_s1.des_simulator import compare_trajectory
from inferrsi.harness.records import service_io as io

if __package__:
    from .account import report
else:
    from account import report


def _copy(source, target, limit=io.JSON_SIZE_LIMIT):
    data = read_regular(source, limit)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _metrics(rate, buckets):
    return {"rate": rate, "D.tpot": buckets["D"]["tpot"], "X.e2e": buckets["X"]["e2e"]}


def _entries(settings):
    policy = settings["gpu_screening"]
    entries = {k: policy[k]["entry"] for k in ("deployment", "window", "kernel") if k in policy}
    if policy.get("vllm_driver") and not policy.get("window"):
        entries["vllm_driver"] = SCHEDULER
    if not entries or not settings["sampling"].get("s4"):
        raise ValueError("Expected a frozen S4 deployment, scheduler or kernel entry")
    return entries


def _copy_fit_inputs(source, root, ref, entries):
    """Only deployment fitting needs local copies. Prediction reads both retained trees."""
    for kind in ("deployment", "window"):
        if entry := entries.get(kind):
            src = io.safe_path(io.safe_path(source, ref), entry)
            if src.is_file():
                _copy(src, io.safe_path(io.safe_path(root, ref), entry), 2 << 20)


def _baseline(source, plan):
    """Revalidate each independent baseline against its own frozen binding and S4 ledgers."""
    settings = plan["evaluation_settings"]
    directory = io.safe_path(source, "baseline")
    binding = io.read(io.safe_path(directory, "request.json"))
    execution = io.read(io.safe_path(directory, "execution/execution.json"))
    assessment = execution["assessment"]
    if (
        binding["revision"] != plan["baseline_revision"]
        or not io.same_json(binding["conditions"], settings["conditions"])
        or not io.same_json(binding["effective_config"], settings["conditions"]["effective_config"])
        or not io.same_json(binding, execution["binding"])
        or execution["status"] != "completed"
        or execution["cleanup_verified"] is not True
        or assessment["verdict"] != "PASS"
        or assessment["quality_passed"] is not True
    ):
        raise ValueError("Unverified baseline or mismatched measurement binding")
    record = dict(
        kind="baseline",
        role="baseline",
        attempt_id=binding["attempt_id"],
        path="baseline",
        conditions=settings["conditions"],
        protocol_id=settings["protocol_id"],
        execution=execution,
        assessment=assessment,
    )
    documents = s4.replay_measurements(
        source,
        directory,
        settings,
        record,
        lambda step: io.read(io.safe_path(directory, f"execution/{step}/result.json")),
    )
    measured = service.aggregate_service_measurements(settings, documents, "baseline")
    if not io.same_json(measured, execution["measurements"]):
        raise ValueError("Baseline aggregates differ from verified repetitions")
    obj = primary(settings)
    scenarios = [doc["scenarios"][obj["scenario"]] for doc in documents]
    samples = [_metrics(s[obj["key"]], s) for s in scenarios]
    reduce = median if obj["aggregate"] == "median" else mean
    aggregate = {k: reduce(s[k] for s in samples) for k in ("D.tpot", "X.e2e")}
    # The matrix objective takes the reciprocal geometric mean of reduced E2E latencies.
    aggregate["rate"] = measured["values"][obj["id"]]
    return record, aggregate, samples


def _change(parent, candidate):
    return {k: 100 * (candidate[k] / value - 1) for k, value in parent.items()}


def compare(source, candidate, root, *, prewarm=False):
    """Predict an edit using only the reference baseline, then open the held-out run."""
    plan = io.read(io.safe_path(source, "plan.json"))
    other = io.read(io.safe_path(candidate, "plan.json"))
    settings = plan["evaluation_settings"]
    name = plan["candidate_name"]
    if not io.same_json(settings, other["evaluation_settings"]) or name != other["candidate_name"]:
        raise ValueError("Comparison requires identical frozen evaluation settings")
    entries = _entries(settings)
    config = settings["sampling"]["s4"]
    if config["profile"] != "mixed" or primary(settings)["key"] != "geomean_e2e_rate":
        raise ValueError("Comparison requires a mixed S4 matrix with a geometric mean rate")

    baseline, before, base_samples = _baseline(source, plan)
    _copy_fit_inputs(source, root, f"baseline/{name}", entries)
    for i in range(1, len(base_samples) + 1):
        ledger = f"measure-{i:03d}/s4.json"
        src = io.safe_path(s4.private_directory(source, source / "baseline"), ledger)
        _copy(src, s4.private_directory(root, root / "baseline") / ledger)
    _gpu_s1.record_settlement(root, plan, baseline)

    parent = dict(
        kind="baseline",
        attempt_id=baseline["attempt_id"],
        path=f"baseline/{name}",
        conditions=settings["conditions"],
        measurements=baseline["execution"]["measurements"],
    )
    pending = dict(
        kind="round",
        attempt_id="comparison",
        path="baseline",
        parent=parent,
        initial=parent,
        protocol_id=settings["protocol_id"],
        conditions=settings["conditions"],
    )
    scheduler = "window" in entries or "vllm_driver" in entries
    _gpu_s1.begin(
        root,
        plan,
        pending,
        ["R2_scheduler"] if scheduler else [],
        file_buckets=list(entries.values()),
        input_roots=(source, candidate),
        prewarm=prewarm,
    )
    path = _gpu_s1._path(root, pending, "s1")
    prediction = io.read(path)["s1"] if path.is_file() else {"reason": "unavailable_policy"}

    _, after, candidate_samples = _baseline(candidate, other)
    result = dict(
        status=prediction.get("status", "inconclusive"),
        reason=prediction["reason"],
        advice=prediction.get("advice", "unknown"),
        predicted_pct=None,
        measured_pct=_change(before, after),
        repetitions=[],
        calibration=prediction.get("calibration"),
    )
    if "s1_only_prediction" in prediction:
        result["s1_only_prediction"] = prediction["s1_only_prediction"]
    if prediction.get("mode") in ("1B", "2"):
        result.update(
            {
                key: prediction[key]
                for key in (
                    "mode",
                    "scheduler_module",
                    "first_divergence",
                    "timings",
                    "schedule_delta_ms",
                    "driver_workers",
                )
                if key in prediction
            }
        )
    if prediction.get("rows"):
        result.update(
            predicted_pct=_change(
                _metrics(1000 / prediction["parent_ms"], prediction["parent_buckets"]),
                _metrics(1000 / prediction["candidate_ms"], prediction["predicted_buckets"]),
            ),
        )
    directory = s4.private_directory(candidate, candidate / "baseline")
    for i, (a, b) in enumerate(zip(base_samples, candidate_samples, strict=True), 1):
        row = dict(repetition=i, measured_pct=_change(a, b))
        if prediction.get("rows"):
            ledger = io.read(io.safe_path(directory, f"measure-{i:03d}/s4.json"))
            row["trace_match"] = compare_trajectory(
                config["profile"], prediction["rows"], ledger["rows"]
            )
        result["repetitions"].append(row)
    return result


def replay(source, root, *, holdout_parent=None, prewarm=False):
    plan = io.read(io.safe_path(source, "plan.json"))
    settings = plan["evaluation_settings"]
    entries = _entries(settings)
    state = json.loads(read_regular(io.safe_path(source, "state.json"), 256 << 20))
    promotion = None
    if holdout_parent is not None:
        matches = [
            row
            for row in state["attempts"]
            if row["kind"] == "round"
            and row.get("round_number") == holdout_parent
            and row.get("selected") is True
        ]
        if len(matches) != 1:
            raise ValueError("Expected a unique promoted parent round")
        promotion = matches[0]
    elapsed = []

    def settle(row):
        # Counters and labels become visible only after the corresponding predictions.
        directory = io.safe_path(source, row["path"])
        target = io.safe_path(root, row["path"])
        ledger = s4.private_directory(source, directory)
        for path in ledger.glob("measure-*/s4.json"):
            _copy(path, s4.private_directory(root, target) / path.parent.name / path.name)
        start = monotonic()
        _gpu_s1.record_settlement(root, plan, row)
        elapsed.append(monotonic() - start)

    held_id = None
    deferred = []
    for row in state["attempts"]:
        if row["kind"] not in ("baseline", "round", "refresh"):
            continue
        if held_id is not None and (
            row["kind"] != "round" or row["parent"]["attempt_id"] != held_id
        ):
            continue
        aid = row["attempt_id"]
        target = io.safe_path(root, row["path"])
        if row["kind"] == "refresh":
            ref = row["execution"]["references"][-1]["path"]
        else:
            ref = (target / plan["candidate_name"]).relative_to(root).as_posix()
        _copy_fit_inputs(source, root, ref, entries)
        if row["kind"] == "round":
            # A held-out parent supplies routing evidence but no admission or outcome.
            for kind in ("l0",) if row is promotion else ("l0", "admission"):
                evidence = _l1_timing.evidence_path(source, aid, kind)
                if evidence.is_file():
                    _copy(evidence, _l1_timing.evidence_path(root, aid, kind))
            if row is promotion:
                held_id = aid
                continue
            pending = {
                k: row[k]
                for k in (
                    "kind",
                    "parent",
                    "initial",
                    "conditions",
                    "path",
                    "attempt_id",
                    "protocol_id",
                    "stage_id",
                    "reference_epoch",
                )
                if k in row
            }
            # The first sibling may finish a pending fit using only pre-promotion
            # receipts. Freeze even a failed fit for every subsequent sibling.
            _gpu_s1.predict(
                root,
                plan,
                pending,
                source=source,
                freeze_calibration=bool(deferred),
                prewarm=prewarm,
            )
        if held_id is None:
            settle(row)
        else:
            deferred.append(row)
    selected = None
    if holdout_parent is not None:
        if not deferred:
            raise ValueError("Expected a promoted parent round with subsequent comparisons")
        selected = {row["attempt_id"] for row in deferred}
        elapsed.clear()
        for row in deferred:
            settle(row)
    result = report(root, settings=settings, attempt_ids=selected)
    if held_id is not None:
        versions = {
            row["calibration_version"]
            for row in result.get("attempts", ())
            if "calibration_version" in row
        }
        if len(versions) > 1:
            raise ValueError("Calibration changed within a held-out parent cohort")
        result["evaluation"]["holdout"] = dict(
            parent_id=held_id,
            round_number=holdout_parent,
            attempts=len(deferred),
            calibration_version=next(iter(versions), None),
        )
    if elapsed:
        result["evaluation"]["timings"]["full_settlement_seconds"] = dict(
            n=len(elapsed),
            median=median(elapsed),
            max=max(elapsed),
            p95=quantiles(elapsed, n=20, method="inclusive")[-1]
            if len(elapsed) > 1
            else elapsed[0],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--attempts", action="store_true", help="Include per-attempt predictions")
    parser.add_argument(
        "--prewarm",
        action="store_true",
        help="Prepare both deployment tables even when the parent trajectory is cached",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--compare", type=Path, help="Compare two independent S4 baseline runs")
    options.add_argument(
        "--holdout-parent",
        type=int,
        metavar="ROUND",
        help="Freeze before this promotion and evaluate only its children without feedback",
    )
    args = parser.parse_args()
    if args.compare and args.attempts:
        parser.error("--attempts is incompatible with --compare")
    with TemporaryDirectory(prefix="gpu-s1-replay-") as tmp:
        try:
            if args.compare:
                result = compare(
                    args.session.resolve(), args.compare.resolve(), Path(tmp), prewarm=args.prewarm
                )
            else:
                result = replay(
                    args.session.resolve(),
                    Path(tmp),
                    holdout_parent=args.holdout_parent,
                    prewarm=args.prewarm,
                )
                if not args.attempts:
                    result = result["evaluation"]
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
