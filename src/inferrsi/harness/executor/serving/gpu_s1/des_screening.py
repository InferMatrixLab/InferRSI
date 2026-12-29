"""Pairwise DES estimates and delayed calibration over settled reference measurements."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache, partial
from itertools import zip_longest
from math import log1p
from statistics import median
from time import monotonic

from ....evaluator import s4
from ....evaluator._s4_matrix import matrix
from ....records import service_io as io
from ....records.artifact_primitives import file_lock
from ....records.atomic_json import atomic_write_json
from ...artifact_sandbox import read_regular
from . import decision
from ._sched_sandbox import MIN_RUN, SCHEDULER, InsufficientBudget, dynamic, read_limits
from .contracts import (
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    is_positive_finite,
)
from .des_calibrator import Observation, fit_des
from .des_simulator import aggregate_buckets, compare_trajectory, simulate
from .genz_adapter import ColdPhysics, genz_import_seconds
from .micro_probe import probe_deployment, step_observation
from .specs import needs_genz_model
from .step_oracle import StepCostOracle
from .surrogate import AdaptiveStepSurrogate
from .worker import warm_physics


def primary(settings):
    return {obj["id"]: obj for obj in settings["objectives"]}[settings["ranking"][0]]


def _retain_reference(refs, row):
    """Keep the baseline and four recent references, retaining both execution modes."""
    refs.append(row)
    if len(refs) <= 5:
        return
    latest = {}
    for i, ref in enumerate(refs[1:], start=1):
        dep = ref.get("deployment")
        if dep is not None:
            latest[bool(dep["cuda_graph"] and dep["cudagraph_capture_sizes"])] = i
    del refs[next(i for i in range(1, len(refs)) if i not in latest.values())]


def _receipts(directory, execution, settings):
    """Only complete, bound measurement receipts can supply calibration data."""
    config = settings["sampling"]["s4"]
    kinds = dict.fromkeys(r.kind for r in matrix(config["profile"]))
    scenario = primary(settings)["scenario"]
    samples, repetitions = [], {}
    for stage in execution.get("steps", []):
        if stage["status"] != "completed" or not stage["id"].startswith("measure-"):
            continue
        doc = stage.get("result") or {}
        if not (
            execution.get("binding")
            and doc.get("binding") == execution["binding"]
            and doc.get("s4", {}).get("complete") is True
        ):
            continue
        measured = doc["scenarios"][scenario]
        values = {k: {m: measured[k][m] for m in ("ttft", "tpot", "e2e")} for k in kinds}
        if not all(is_positive_finite(v) for row in values.values() for v in row.values()):
            continue
        samples.append(values)
        repetitions[stage["id"]] = doc["s4"].get("repetition")
    return samples, dict(
        path=directory,
        binding=execution.get("binding"),
        protocol=settings["protocol_id"],
        config=config,
        repetitions=repetitions,
    )


def read_settled_trace(root, evidence, predicted_rows=None):
    """Resolve a settled receipt outside the session lock, ignoring unrelated repetitions."""
    config = evidence["config"]
    directory = s4.private_directory(root, io.safe_path(root, evidence["path"]))
    tails, first_tokens = [], []
    match = None
    for stage, repetition in evidence["repetitions"].items():
        path = io.safe_path(directory, stage + "/s4.json")
        if not path.is_file():
            continue
        # The service has validated the ledger. Only consume timing and execution counters.
        ledger = json.loads(read_regular(path, io.JSON_SIZE_LIMIT))
        if (
            ledger.get("binding") != evidence["binding"]
            or ledger.get("config") != config
            or ledger.get("protocol") != evidence["protocol"]
            or ledger.get("repetition") != repetition
        ):
            continue
        rows = ledger["rows"]
        if predicted_rows:
            check = compare_trajectory(config["profile"], predicted_rows, rows)
            if match is None:
                match = check
            else:
                for part in ("matches", "compared"):
                    for key, value in check[part].items():
                        match[part][key] += value
        tails.extend(r["end"] - r["last"] for r in rows if r["end"] >= r["last"])
        first_tokens.extend(r["first"] - r["start"] for r in rows)
    return median(tails) if tails else None, min(first_tokens, default=None), match


def _use_causal_costs(state):
    """Keep verified receipts and discard diagnostics from incompatible forecasts."""
    state.pop("evolution", None)
    if state.get("prefill_attention") == "causal":
        return
    state["prefill_attention"] = "causal"
    state.pop("fitted_revision", None)
    state.pop("diagnostics", None)


def _observe(state, record, prediction, actual):
    """Keep frozen M0 forecasts for interval and direction checks only."""
    models = prediction.get("models", {})
    if (
        prediction.get("reason") != "ok"
        or prediction.get("surrogate", {}).get("prefill_attention") != "causal"
        # Older multi-model forecasts used a conditional interval even for M0.
        or models.keys() != {"M0"}
        or prediction.get("parent_id") != record["parent"]["attempt_id"]
        or actual is None
        or actual <= -1
    ):
        return
    model = models["M0"]
    data = state.setdefault("diagnostics", {}).setdefault(
        prediction["track"], {"observed_rounds": 0, "history": []}
    )
    data["observed_rounds"] += 1
    data["history"].append(
        dict(
            version=prediction["calibration_version"],
            actual_log=log1p(actual),
            mean_log=model["mean_log"],
            variance=model["variance"],
            calibrated_variance=model["calibrated_variance"],
            advice=model["advice"],
        )
    )
    del data["history"][: -decision.WINDOW]


def settle(
    root,
    record,
    reference,
    execution,
    settings,
    policy,
    engine,
    candidate_name,
    prediction,
    anchors,
    actual,
):
    """Record an observation under the manager lock without pricing or executing candidate code."""
    aid = record["attempt_id"]
    promoted = record.get("selected") is True
    directory = io.safe_path(root, record["path"])
    config = settings["sampling"]["s4"]
    samples, evidence = [], None
    if config["profile"] in ("short", "mixed", "long"):
        source = record["path"]
        if record["kind"] == "refresh":
            source = io.safe_path(root, reference["path"]).parent.relative_to(root).as_posix()
        samples, evidence = _receipts(source, execution, settings)
    state = engine.des_state
    if promoted or record["kind"] != "round":
        head = reference["attempt_id"]
        engine.lineage_head_id = head
        if record["kind"] == "refresh":
            state.clear()
            engine.regime_epoch += 1
        verified = record["kind"] != "refresh" or (
            execution.get("assessment", {}).get("quality_passed") is True
        )
        # Static calibration requires a deployment that reproduces the edit.
        replayable = record["kind"] != "round" or (
            prediction.get("mode") in ("0", "1A")
            and prediction.get("track") in ("config", "scheduler")
            and prediction.get("deployment")
        )
        if verified and replayable and policy["calibrate_on_baseline"] and (samples or anchors):
            path = (
                reference["path"]
                if record["kind"] == "refresh"
                else (directory / candidate_name).relative_to(root).as_posix()
            )
            row = dict(
                attempt_id=head,
                path=path,
                samples=samples,
                trace_evidence=evidence,
                anchors=[a.to_dict() for a in anchors],
            )
            if prediction.get("deployment"):
                row["deployment"] = prediction["deployment"]
            _retain_reference(state.setdefault("references", []), row)
            state["revision"] = state.get("revision", 0) + 1
    if state.get("prefill_attention") != "causal":
        engine.live_calibration = CalibrationProfile.from_dict(policy.get("calibration", {}))
    _use_causal_costs(state)
    if record["kind"] != "round":
        if verified and samples:
            values = execution.get("measurements") or {}
            key = primary(settings)["id"]
            count = len(values.get("samples", {}).get(key, ()))
            state["single_variance"] = max(count, 1) * decision.measurement_variance(
                values, key, decision.noise_floor(policy["noise"])
            )
        return dict(
            baseline_calibration=dict(
                attempt_id=aid,
                reference_id=head,
                kind=record["kind"],
                status="pending" if state.get("references") else engine.live_calibration.status,
                anchor_count=len(anchors) + len(policy.get("step_anchors", ())),
                repetitions=len(samples),
                regime_epoch=engine.regime_epoch,
            )
        )
    if samples and prediction.get("regime_epoch") == engine.regime_epoch:
        _observe(state, record, prediction, actual)
    return dict(
        feedback=dict(
            attempt_id=aid,
            parent_id=record["parent"]["attempt_id"],
            promoted=promoted,
            promotable=record["assessment"]["verdict"] == "PASS",
            actual_relative_change=actual,
            track=prediction.get("track", "unclassified"),
            buckets=aggregate_buckets(samples, primary(settings)["aggregate"]) if samples else {},
            trace_evidence=evidence if prediction.get("rows") else None,
            calibration_status=engine.live_calibration.status,
            calibration_version=prediction.get(
                "calibration_version", state.get("fitted_revision", 0)
            ),
            updates=[],
        )
    )


def checkpoint_lock(root, path):
    relative = path.with_suffix(".lock").relative_to(root).as_posix()
    return file_lock(io.safe_path(root, relative))


def publish_fit(root, path, scope, engine, fit, deadline):
    """Commit only the fitted fields if no settlement or competing fit advanced the snapshot."""
    try:
        with checkpoint_lock(root, path):
            current = io.read(path)
            if (
                current.get("scope") != scope
                or current["lineage_head_id"] != engine.lineage_head_id
                or current["des_state"] != engine.des_state
                or monotonic() >= deadline
            ):
                return False
            state = current["des_state"]
            _use_causal_costs(state)
            state["fitted_revision"] = state["revision"]
            current["live_calibration"] = fit.to_dict()
            if state["revision"] == 1:
                current["baseline_calibration"] = fit.to_dict()
            atomic_write_json(path, current, indent=None)
            engine.des_state = state
            engine.live_calibration = fit
            return True
    except BlockingIOError:
        return False


def _coverage(dep):
    return max(dep.cudagraph_capture_sizes, default=0) if dep.cuda_graph else 0


def physics(dep, hw, hf, cache_path, deadline, times, prepared=None):
    """Reuse the exact deployment's capacity and device costs across preparation and scoring."""
    key = (dep, hw, hf, cache_path)
    if prepared and key in prepared.physics:
        return prepared.physics[key]
    start = monotonic()
    imported = genz_import_seconds()
    cold_seconds = 0.0
    cold = prepared is not None and "GenZ" not in sys.modules

    def build(model=None):
        if cold and model is None and needs_genz_model(dep.model, hf):
            raise ColdPhysics
        oracle = StepCostOracle(
            dep, model=model, custom_hw_path=hw, hf_config_path=hf, cache_path=cache_path
        )
        oracle.backend.cache_only = cold
        capacity = None if dep.sku == "generic" else oracle.kv_capacity_blocks()
        return AdaptiveStepSurrogate(oracle.backend, deadline=deadline), capacity

    try:
        proxy, capacity = build()
        hit = proxy.stats["cache_hit"]
    except ColdPhysics:
        model, cold_seconds = warm_physics(dep, hw, hf, cache_path, deadline)
        times["import_seconds"] = times.get("import_seconds", 0) + cold_seconds
        proxy, capacity = build(model)
        hit = False
    phase = "cache_seconds" if hit else "build_seconds"
    duration = monotonic() - start - cold_seconds - (genz_import_seconds() - imported)
    times[phase] = times.get(phase, 0) + max(0, duration)
    if prepared:
        prepared.physics[key] = proxy, capacity
    return proxy, capacity


def parent_cache(cache_path, scope, parent_id, dep, config, engine, driver=None, site=None):
    cal = engine.live_calibration
    key = dict(
        scope=scope,
        parent=parent_id,
        deployment=dep.to_dict(),
        config=config,
        version=engine.des_state.get("fitted_revision", 0),
        calibration=cal.to_dict(),
    )
    if cal.launch_overhead_us is not None and (
        cal.alpha_eager_launch_ms is None or (dep.cuda_graph and cal.alpha_graph_ms is None)
    ):
        key["calibrated_launch"] = True
    if driver:
        key["driver"] = driver
    if site:
        key.update(site_packages=str(site), native_timing=True)
    path = cache_path.with_suffix(".parent.json")
    cached = io.read(path) if path.is_file() else {}
    if cached.get("key") != key or AdaptiveStepSurrogate.requires_replay(
        cached.get("surrogate", {})
    ):
        cached = None
    return path, key, cached


def _startup_estimate(history, count):
    """Keep incomplete starts separate from the median of successful wall times."""
    key = str(count)
    failed = history.get("driver_start_lower_bound_seconds", {}).get(key, 0)
    starts = history.get("driver_start_seconds", {}).get(key) or history.get(
        "driver_import_seconds", []
    )
    return max(failed, median(starts) if starts else 0)


def _schedule_delta(parent, candidate):
    """Subtract the common host cost and reject shifts inside the robust noise band."""
    shift = candidate["schedule_ms"] - parent["schedule_ms"]
    noise = 1.4826 * (parent["schedule_mad_ms"] + candidate["schedule_mad_ms"])
    return shift if abs(shift) > max(0.01, 3 * noise) else 0.0


def estimate(
    root,
    settings,
    policy,
    pending,
    engine,
    *,
    parent,
    candidate,
    read_deployment,
    read_policy,
    hw,
    hf,
    cache_path,
    checkpoint,
    scope,
    deadline,
    drivers=None,
    prepared=None,
    history=None,
    prewarm=False,
):
    """Evaluate the two endpoints at one calibration version and a common S4 workload."""
    config = settings["sampling"]["s4"]
    obj = primary(settings)
    times = {}
    window = policy.get("window")
    parent_id = pending["parent"]["attempt_id"]
    result = dict(
        track="scheduler" if window or drivers else "config",
        parent_id=parent_id,
        tier="tier_b_coarse",
        advice="unknown",
        timings=times,
    )
    if config.get("profile") not in ("short", "mixed", "long"):
        return dict(result, status="inconclusive", reason="unsupported_profile")
    if obj["key"] != "geomean_e2e_rate":
        return dict(result, status="inconclusive", reason="unsupported_objective")

    @lru_cache(maxsize=None)
    def deployment(path):
        dep = read_deployment(path)
        if not window or (drivers and (path in drivers.sources or dynamic(read_policy(path)))):
            return dep
        start = monotonic()
        limit = (
            prepared.online_deadline(deadline)
            if drivers and path in (parent, candidate)
            else deadline
        )
        scheduler = read_limits(read_policy(path), dep.scheduler, deadline=limit)
        times["isolation_seconds"] = times.get("isolation_seconds", 0) + monotonic() - start
        return replace(dep, scheduler=scheduler) if scheduler else None

    before, after = deployment(parent), deployment(candidate)
    if before is None and after is None and window.get("parent_batches"):
        return None
    if before is None or after is None:
        return dict(result, status="inconclusive", reason="driver_incompatible")
    if before.scheduler.async_scheduling or after.scheduler.async_scheduling:
        return dict(result, status="inconclusive", reason="async_scheduling")
    if before.scheduler != after.scheduler:
        result["track"] = "scheduler"
    result.update(
        parent_max_capture=_coverage(before),
        max_capture=_coverage(after),
        deployment=after.to_dict(),
        mode=drivers.mode if drivers else ("1A" if window else "0"),
    )

    site = drivers.site if drivers else None
    prepare_by = deadline - MIN_RUN if drivers else deadline
    physics_by = prepare_by

    @lru_cache(maxsize=None)
    def runner(dep):
        proxy, capacity = physics(dep, hw, hf, cache_path, physics_by, times, prepared)
        run = partial(
            simulate,
            config,
            dep.scheduler,
            proxy,
            block_size=dep.block_size,
            capacity_blocks=capacity,
        )
        return proxy, capacity, run

    def calibrate():
        """Fit settled references before the driver starts consuming its online budget."""
        state = engine.des_state
        legacy = bool(state) and state.get("prefill_attention") != "causal"
        if (
            not policy.get("freeze_calibration")
            and state.get("revision")
            and (legacy or state.get("revision") != state.get("fitted_revision"))
        ):
            training = []
            for row in state["references"]:
                dep = (
                    DeploymentSpec.from_dict(row["deployment"])
                    if "deployment" in row
                    else deployment(io.safe_path(root, row["path"]))
                )
                if dep is None or dep.scheduler.async_scheduling:
                    continue
                proxy, _, run = runner(dep)
                anchors = [
                    (proxy(a.step), a.observed_ms, a.weight)
                    for a in map(AnchorSample.from_dict, row["anchors"])
                ]
                tail = first_token = None
                if row.get("trace_evidence"):
                    tail, first_token, _ = read_settled_trace(root, row["trace_evidence"])
                training.append(
                    Observation(
                        lambda cal, run=run: run(calibration=cal, deadline=fit_stop),
                        row["samples"],
                        anchors,
                        tail,
                        first_token,
                    )
                )
            prior = policy.get("calibration", {})
            if policy.get("step_anchors"):
                # These samples enter the joint objective once, never its regularization center.
                prior = policy["calibration_prior"]
                training.append(
                    step_observation(
                        probe_deployment(policy["identity"], hw),
                        policy["step_anchors"],
                        lambda dep, step: runner(dep)[0](step),
                    )
                )
            start = monotonic()
            # Leave time to price the pair with the previous calibration on a slow refit.
            fit_stop = prepare_by - min(MIN_RUN, (prepare_by - start) / 2)
            try:
                fit = fit_des(
                    training,
                    config,
                    CalibrationProfile.from_dict(prior),
                    aggregate=obj["aggregate"],
                    noise=policy["noise"],
                    deadline=fit_stop,
                )
            except TimeoutError:
                fit = None
            times["fit_seconds"] = monotonic() - start
            start = monotonic()
            result["fit_published"] = fit is not None and publish_fit(
                root, checkpoint, scope, engine, fit, fit_stop
            )
            times["publish_seconds"] = monotonic() - start
        if legacy and not result.get("fit_published"):
            _use_causal_costs(engine.des_state)
            engine.live_calibration = CalibrationProfile.from_dict(policy.get("calibration", {}))

    with prepared.preparation(prepare_by) if drivers else nullcontext():
        calibrate()
        cal = engine.live_calibration
        version = engine.des_state.get("fitted_revision", 0)
        result.update(
            calibration_status=cal.status, calibration_version=version, calibration=cal.to_dict()
        )
        driver = None
        if drivers:
            driver = drivers.mode if parent in drivers.sources else "1A"
        path, key, cached = parent_cache(
            cache_path, scope, parent_id, before, config, engine, driver, site
        )
        result["parent_cache_hit"] = cached is not None
        if drivers:
            count = 1 if cached else 2
            if site:
                result.update(scheduler_module=SCHEDULER, driver_workers=count)
                if not prepared.workers:
                    physics_by -= _startup_estimate(history, count)
                    if monotonic() >= physics_by:
                        raise InsufficientBudget
            if prewarm or not cached:
                runner(before)
            proxy, _, _ = runner(after)
            if site:
                prepared.launch(site, proxy.backend.model, count, prepare_by)
    if drivers:
        deadline = prepared.online_deadline(deadline)

    def evaluate(dep, directory):
        proxy, capacity, run = runner(dep)
        proxy.reset_frequencies()
        proxy.deadline = deadline
        start = monotonic()
        context = (
            drivers.callback(prepared, directory, dep, capacity, config["profile"], deadline)
            if drivers
            else nullcontext()
        )
        with context as callback:
            if callback:
                times["isolation_seconds"] = times.get("isolation_seconds", 0) + monotonic() - start
            start = monotonic()
            steps = [] if site else None
            trace = run(
                calibration=cal, decide_step=callback, deadline=deadline, native_steps=steps
            )
            if site and directory == candidate:
                delta = _schedule_delta(cached["stats"], trace.stats)
                result["schedule_delta_ms"] = delta
                if delta:
                    # Reprice the observed choices without re-executing submitted code.
                    decisions = iter(steps)
                    proxy.reset_frequencies()
                    trace = run(
                        calibration=cal,
                        decide_step=lambda _: next(decisions, None),
                        deadline=deadline,
                        native_steps=[],
                        host_delta_ms=delta,
                    )
            times["des_seconds"] = times.get("des_seconds", 0) + monotonic() - start
        return trace, proxy

    if not cached:
        base, proxy = evaluate(before, parent)
        cached = dict(
            key=key,
            buckets=base.buckets,
            rate=base.rate,
            stats=base.stats,
            surrogate=proxy.stats,
            plan=json.dumps(base.plan, separators=(",", ":")),
            valid=compare_trajectory(config["profile"], base.rows)["valid"],
        )
        if not proxy.stats["low_surrogate_confidence"]:
            atomic_write_json(path, cached)
    cand, proxy = evaluate(after, candidate)
    stats = proxy.stats
    stats["pair_error"] = proxy.pair_error(cached["surrogate"])
    low = (
        stats["low_surrogate_confidence"]
        or cached["surrogate"]["low_surrogate_confidence"]
        or stats["pair_error"] is None
        or stats["pair_error"] >= 0.005
    )
    result.update(
        surrogate=stats,
        low_surrogate_confidence=low,
        predicted_buckets=cand.buckets,
        parent_buckets=cached["buckets"],
        rows=cand.rows,
        stats=cand.stats,
        parent_stats=cached["stats"],
        parent_ms=1000 / cached["rate"],
        candidate_ms=1000 / cand.rate,
    )
    if (pending.get("initial") or {}).get("attempt_id") == parent_id:
        result["initial_buckets"] = cached["buckets"]
    else:
        initial = (pending.get("initial") or {}).get("measurements", {}).get("s4_e2e_ms", {})
        measured = pending["parent"].get("measurements", {}).get("s4_e2e_ms", {})
        result["initial_buckets"] = {
            k: {"e2e": ms * cached["buckets"][k]["e2e"] / measured[k]}
            for k, ms in initial.items()
            if k in cached["buckets"] and measured.get(k)
        }
    delta = cached["rate"] / cand.rate - 1
    result.update(phys_relative_change=delta, status="completed")
    same = False
    if result["track"] == "scheduler":
        plan = json.loads(cached["plan"])
        same = plan == cand.plan
        if drivers and not same:
            for index, (a, b) in enumerate(zip_longest(plan, cand.plan)):
                if a != b:
                    result["first_divergence"] = dict(step=index, parent=a, candidate=b)
                    break
    reason = "ok"
    if not cached["valid"] or not compare_trajectory(config["profile"], cand.rows)["valid"]:
        reason = "unverified_trajectory"
    # A deployment edit can change device cost while preserving every batch.
    elif same and delta == 0 and not result.get("schedule_delta_ms"):
        reason = "no_schedule_divergence"
    elif low:
        reason = "low_surrogate_confidence"
    elif before == after and not drivers:
        reason = "no_comparable_change"
    start = monotonic()
    state = engine.des_state
    data = state.get("diagnostics", {}).get(result["track"], {})
    single = state.get("single_variance", decision.noise_floor(policy["noise"]))
    parent_variance = decision.measurement_variance(
        pending["parent"].get("measurements"), obj["id"], single
    )
    result.update(
        decision.assess(
            delta,
            parent_variance + single,
            data.get("history", []),
            obj,
            policy["noise"],
            version=version,
            eligible=reason == "ok",
        )
    )
    result.update(
        reason=reason,
        bucket_limit_risk=decision.bucket_limit_risk(
            obj, cand.buckets, cached["buckets"], result["initial_buckets"]
        ),
    )
    times["decision_seconds"] = monotonic() - start
    if drivers and monotonic() >= deadline:
        raise TimeoutError
    return result
