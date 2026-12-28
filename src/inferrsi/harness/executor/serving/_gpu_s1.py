"""Private, CPU-only GPU screening. Shared writes belong to locked service settlement."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from bisect import insort
from contextlib import ExitStack, contextmanager, suppress
from itertools import chain
from pathlib import Path
from statistics import median
from typing import Any, NamedTuple

from ...records import service_io as io
from ...records.atomic_json import atomic_write_json, durable_write_json
from .. import artifact_sandbox
from ._screening_window import window_ms
from .gpu_s1 import _sched_sandbox, des_screening
from .gpu_s1 import worker as _gpu_worker
from .gpu_s1.adaptive import AdaptiveS1Engine
from .gpu_s1.base_model import BackendUnavailableError, backend_available
from .gpu_s1.compiler_audit import compare_artifacts
from .gpu_s1.contracts import (
    SCHEMA_VERSION,
    AnchorSample,
    CalibrationProfile,
    StepSpec,
    is_finite_number,
    is_positive_finite,
)
from .gpu_s1.genz_adapter import ColdPhysics, genz_import_seconds
from .gpu_s1.graph_diff import diff_graph_sources
from .gpu_s1.hotspots import profile_binding, profile_shares
from .gpu_s1.pipeline import S1Estimator
from .gpu_s1.specs import get_hardware_spec, get_model_spec, needs_genz_model
from .gpu_s1.step_oracle import StepCostOracle
from .gpu_s1.workload import matrix_steps, scheduler_latency

_MAX_SOURCE_BYTES = 2 << 20
_DEFAULT_AUTO_STEPS: tuple[dict[str, Any], ...] = (
    {"phase": "prefill", "lengths": [512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512], "prefix": 0},
    {"phase": "decode", "lengths": [512, 512, 512, 512], "prefix": 0},
)

_LOG = logging.getLogger(__name__)
_INPUT_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    ArithmeticError,
    IndexError,
    AttributeError,
    RecursionError,
)


def resolve_policy(settings, *, plan=None, settlement=False):
    if not isinstance(settings, dict) or "mindie_screening" in settings:
        return None
    raw = settings.get("gpu_screening", {})
    if not isinstance(raw, dict) or raw.get("enabled") is False:
        return None
    conditions = settings.get("conditions") or {}
    runtime = str(conditions.get("runtime", "")).casefold()
    if runtime not in _gpu_worker.GPU_RUNTIMES or not settings.get("protocol_id"):
        return None
    config = conditions.get("effective_config", {})
    if not isinstance(config, dict):
        return None
    profile = config.get("hardware_profile", {})
    if not isinstance(profile, dict):
        return None
    vllm = (
        runtime.startswith("vllm")
        or "vllm" in config
        or "vllm_version" in config
        or ("model" in profile and ("serve_args" in profile or "prefill" in profile))
    )
    if not vllm and "gpu_screening" not in settings:
        return None
    identity = raw.get("identity")
    if identity is None:
        identity = {
            "model": raw.get("model") or profile.get("model") or conditions.get("model"),
            "sku": raw.get("sku") or _gpu_worker.configured_sku(conditions) or "generic",
            "conditions": conditions,
            "protocol_id": settings["protocol_id"],
            "schema": SCHEMA_VERSION,
            "version": "inferrsi-gpu-s1/auto",
            **{k: raw[k] for k in ("tp", "pp", "dp", "ep") if k in raw},
        }
    try:
        policy = dict(raw, auto_resolved="identity" not in raw)
        if not raw.get("hf_config_path") and config.get("model_path"):
            config_path = Path(config["model_path"]) / "config.json"
            if config_path.is_absolute() and config_path.is_file():
                policy["hf_config_path"] = str(config_path)
        hw, hf = _resolve_paths_from_policy(policy)
        dep = _gpu_worker.parse_deployment(identity, custom_hw_path=hw)
        if _gpu_worker.is_pd(identity):
            _gpu_worker.parse_deployment(identity, phase="decode", custom_hw_path=hw)
        identity = {**identity, **{k: getattr(dep, k) for k in ("tp", "pp", "dp", "ep")}}
        policy["identity"] = identity
        if not settlement:
            get_hardware_spec(dep.sku, custom_path=hw)
        defer_model = (raw.get("window") or raw.get("vllm_driver")) and (
            "GenZ" not in sys.modules and needs_genz_model(dep.model, hf)
        )
        if not settlement and not defer_model and (hf is not None or backend_available()):
            get_model_spec(dep.model, hf_config_path=hf)
        policy.setdefault("history", {})
        policy.setdefault("preparation_seconds", 0.0)
        policy.setdefault("noise", 0.03)
        policy.setdefault("skip_hot_switch", True)
        policy.setdefault("reuse", max(1, (plan or {}).get("round_limit") or 10))
        policy.setdefault("table", [])
        policy.pop("_matrix", None)
        if (
            not settlement
            and "steps" not in raw
            and not policy["table"]
            and not policy.get("window")
        ):
            config = settings.get("sampling", {}).get("s4", {})
            workload = matrix_steps(config)
            if workload:
                policy["_matrix"] = config
                policy["steps"] = [
                    step.to_dict()
                    for step in dict.fromkeys(s for group in workload.values() for s in group)
                ]
        policy.setdefault(
            "steps",
            policy["table"] or ([] if policy.get("window") else list(_DEFAULT_AUTO_STEPS)),
        )
        policy.setdefault("calibrate_on_baseline", True)
        return policy
    except _INPUT_ERRORS:
        return None


def is_active(settings, *, plan=None):
    return resolve_policy(settings, plan=plan) is not None


def _settings(plan, row):
    settings = plan["evaluation_settings"]
    if row.get("kind") != "refresh" and not row.get("reference_epoch"):
        return settings
    if settings["conditions"] == row["conditions"]:
        return settings
    # Recheck frozen deployment constraints against the refreshed conditions.
    settings = dict(settings, conditions=row["conditions"])
    raw = settings.get("gpu_screening", {})
    if "identity" in raw or "step_anchors" in raw:
        fresh = dict(raw, table=[], history={}, preparation_seconds=0.0, cpu_seconds=0.0)
        if "identity" in raw:
            fresh["identity"] = dict(raw["identity"], conditions=row["conditions"])
        if fresh.pop("step_anchors", None):
            fresh.pop("calibration", None)
            fresh.pop("calibration_prior", None)
        settings["gpu_screening"] = fresh
    return settings


def _path(root: Path, attempt: dict[str, Any], name: str) -> Path:
    return io.safe_path(root, f".private/gpu_s1/{attempt['attempt_id']}/{name}.json")


def _scope_dict(pending: dict[str, Any]) -> dict[str, Any]:
    return {k: pending.get(k) for k in ("stage_id", "protocol_id", "conditions")}


def _scope_index(root: Path, pending: dict[str, Any]) -> int:
    """History is append-only. Its ordinal is a path component, never an identity check."""
    _, groups, group = _series(root, pending)
    return groups.index(group)


def _adaptive_path(root: Path, pending: dict[str, Any], *, index=None) -> Path:
    if index is None:
        index = _scope_index(root, pending)
    return io.safe_path(root, f".private/gpu_s1/adaptive/v3-{index}.json")


def _physics_cache_path(root: Path, pending: dict[str, Any]) -> Path:
    return io.safe_path(root, f".private/gpu_s1/physics/v3-{_scope_index(root, pending)}.json")


def startup(root: Path, box: bool) -> str:
    if box:
        from .box_resident import session_zygote_cleanup_pending

        if session_zygote_cleanup_pending(root) and not session_zygote_cleanup_pending(
            root, allow_active=True
        ):
            return "warm"
    return "cold"


def _series(
    root: Path, pending: dict[str, Any]
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    path = io.safe_path(root, ".private/gpu_s1/history.json")
    groups = io.read(path)["groups"] if path.exists() else []
    scope = _scope_dict(pending)
    for group in groups:
        if group["scope"] == scope or (
            scope["protocol_id"] is None
            and group["scope"] == dict(scope, protocol_id=group.get("protocol_id"))
        ):
            return path, groups, group
    group: dict[str, Any] = dict(scope=scope, cold=[], warm=[], steady=[], attempts=[])
    groups.append(group)
    return path, groups, group


def _load_or_create_engine(
    state_path: Path, pending: dict[str, Any], policy: dict[str, Any]
) -> AdaptiveS1Engine:
    if state_path.is_file():
        data = io.read(state_path)
        if data.get("scope") == _scope_dict(pending):
            return AdaptiveS1Engine.from_dict(data, learn_residuals=False)
    base_cal = (
        CalibrationProfile.from_dict(policy["calibration"])
        if isinstance(policy.get("calibration"), dict)
        else CalibrationProfile()
    )
    adaptive_cfg = policy.get("adaptive") if isinstance(policy.get("adaptive"), dict) else {}
    return AdaptiveS1Engine(
        base_calibration=base_cal,
        learn_residuals=False,
        noise=float(policy.get("noise", 0.03)),
        aci_alpha=float(adaptive_cfg.get("aci_alpha", 0.05)),
        aci_step=float(adaptive_cfg.get("aci_step", 0.015)),
        lcb_z=float(adaptive_cfg.get("lcb_z", 1.0)),
        recency_decay=float(adaptive_cfg.get("recency_decay", 0.94)),
        lineage_decay=float(adaptive_cfg.get("lineage_decay", 0.85)),
        epoch_decay=float(adaptive_cfg.get("epoch_decay", 0.80)),
    )


def _resolve_paths_from_policy(policy: dict[str, Any]) -> tuple[Path | None, Path | None]:
    hw = Path(policy["custom_hw_path"]) if policy.get("custom_hw_path") else None
    hf = Path(policy["hf_config_path"]) if policy.get("hf_config_path") else None
    for path in (hw, hf):
        if path is not None and (not path.is_absolute() or ".." in path.parts):
            raise ValueError("GPU spec paths must be absolute and normalized")
    return hw, hf


def _policy_steps(policy: dict[str, Any]) -> list[StepSpec]:
    raw = policy.get("steps") or policy.get("table") or []
    steps: list[StepSpec] = []
    for item in raw:
        if isinstance(item, dict) and "phase" in item:
            with suppress(ValueError, KeyError, TypeError):
                steps.append(StepSpec.from_dict(item))
    if not steps and isinstance(policy.get("window"), dict):
        win = policy["window"]
        phase = win.get("phase")
        prefix = int(win.get("prefix", 0))
        reqs = win.get("requests") or []
        seen: set[tuple[int, ...]] = set()
        for batch in win.get("parent_batches", []):
            lengths = tuple(int(reqs[i]["length"]) for i in batch if 0 <= i < len(reqs))
            if lengths and lengths not in seen:
                seen.add(lengths)
                steps.append(StepSpec(phase=phase, lengths=lengths, prefix=prefix))
        for req in reqs:
            lengths = (int(req["length"]),)
            if lengths not in seen:
                seen.add(lengths)
                steps.append(StepSpec(phase=phase, lengths=lengths, prefix=prefix))
    return steps


def _hotspots(root, execution, reference):
    return profile_shares(root, profile_binding(execution, reference))


def _parent_shares(root, source, engine, parent):
    """Prepared shares apply only to the initial baseline, never to a promoted or refreshed head."""
    if engine.lineage_head_id and engine.lineage_head_id != parent["attempt_id"]:
        return {}
    binding = engine.des_state.get("parent_profile")
    if binding:
        return profile_shares(source, binding, cache=_path(root, parent, "hotspots"))
    if parent.get("kind") == "baseline" and not parent.get("reference_epoch"):
        return engine.baseline_calibration.hotspot_shares
    return {}


def _extract_anchors_from_record(
    record: dict[str, Any] | None,
    policy: dict[str, Any],
    settings: dict[str, Any],
) -> list[AnchorSample]:
    """Extract empirical step anchors from InferRSI service measurements."""
    if not isinstance(record, dict):
        return []
    measurements = record.get("measurements")
    if not isinstance(measurements, dict):
        return []

    anchors: list[AnchorSample] = []

    # The evaluator aggregates objective values. Explicit step samples remain in
    # the original bound measurement receipts, outside the ranking protocol.
    docs = [measurements]
    for stage in record.get("steps", []):
        if stage["id"].startswith("measure-") and stage["status"] == "completed":
            result = stage.get("result")
            if isinstance(result, dict) and result.get("binding") == record.get("binding"):
                docs.append(result)
    for doc in docs:
        for item in doc.get("step_anchors", doc.get("anchors", [])):
            if len(anchors) == 64:
                break
            if isinstance(item, dict) and "step" in item:
                with suppress(ValueError, KeyError, TypeError):
                    anchors.append(AnchorSample.from_dict(item))
    if (
        anchors
        or policy.get("step_anchors")
        or record.get("s4_mode") == "matrix"
        or settings.get("sampling", {}).get("s4")
    ):
        return anchors
    bucket_steps = policy.get("bucket_steps")
    s4_e2e = measurements.get("s4_e2e_ms")
    if isinstance(bucket_steps, dict) and isinstance(s4_e2e, dict):
        for bucket, step_dict in bucket_steps.items():
            obs = s4_e2e.get(bucket)
            if is_positive_finite(obs) and isinstance(step_dict, dict):
                with suppress(ValueError, KeyError, TypeError):
                    anchors.append(
                        AnchorSample(
                            step=StepSpec.from_dict(step_dict),
                            observed_ms=float(obs),
                            source=f"s4_bucket:{bucket}",
                        )
                    )
        if anchors:
            return anchors

    values = measurements.get("values")
    if not isinstance(values, dict) or not values:
        return []
    obj_by_id = {obj["id"]: obj for obj in settings.get("objectives", [])}

    def _to_ms(metric_id, val):
        if not is_positive_finite(val):
            return None
        unit = str(obj_by_id.get(metric_id, {}).get("unit", "")).strip().casefold()
        if unit in ("s", "sec", "second", "seconds"):
            return float(val) * 1000.0
        if unit in ("us", "usec", "microsecond", "microseconds"):
            return float(val) / 1000.0
        if unit in ("ms", "msec", "millisecond", "milliseconds"):
            return float(val)
        return None

    # Explicit metric-to-step map in policy if supplied
    metric_steps = policy.get("metric_steps")
    if isinstance(metric_steps, dict):
        for metric_id, step_dict in metric_steps.items():
            if metric_id in values and isinstance(step_dict, dict):
                ms = _to_ms(metric_id, values[metric_id])
                if ms is not None:
                    with suppress(ValueError, KeyError, TypeError):
                        anchors.append(
                            AnchorSample(
                                step=StepSpec.from_dict(step_dict),
                                observed_ms=ms,
                                source=f"metric:{metric_id}",
                            )
                        )
        if anchors:
            return anchors

    steps = _policy_steps(policy)
    for phase, names in (
        ("prefill", ("ttft_ms", "ttft", "prefill_ms", "prefill_latency_ms")),
        ("decode", ("tpot_ms", "tpot", "itl_ms", "decode_ms", "decode_latency_ms")),
    ):
        step = next((step for step in steps if step.phase == phase), None)
        for key, obj in obj_by_id.items():
            if step and (key in names or obj.get("key") in names):
                ms = _to_ms(key, values.get(key))
                if ms is not None:
                    anchors.append(AnchorSample(step, ms, source=f"baseline:{key}"))
                    break
    return anchors


def _actual_relative_change(
    settings: dict[str, Any],
    candidate_measurements: dict[str, Any] | None,
    parent_measurements: dict[str, Any] | None,
) -> float | None:
    """Compute latency-convention relative change (negative = faster) from InferRSI measurements."""
    if not isinstance(candidate_measurements, dict) or not isinstance(parent_measurements, dict):
        return None
    cand_vals = candidate_measurements.get("values")
    parent_vals = parent_measurements.get("values")
    if not isinstance(cand_vals, dict) or not isinstance(parent_vals, dict):
        return None

    target_id = settings["ranking"][0]
    direction = {obj["id"]: obj["direction"] for obj in settings["objectives"]}[target_id]
    c_val, p_val = cand_vals.get(target_id), parent_vals.get(target_id)
    if not (is_positive_finite(c_val) and is_positive_finite(p_val)):
        return None

    if direction == "maximize":
        # Throughput / rate: higher is better -> equivalent latency ratio is parent / candidate
        change = float(p_val) / float(c_val) - 1.0
    else:
        change = float(c_val) / float(p_val) - 1.0
    return change if is_finite_number(change) else None


def _budget(
    root: Path,
    pending: dict[str, Any],
    policy: dict[str, Any],
    mode: str,
    group: dict[str, Any] | None = None,
) -> float:
    if group is None:
        _, _, group = _series(root, pending)
    samples = (group.get(mode, []) if mode in ("cold", "warm") else []) + policy.get(
        "history", {}
    ).get(mode, [])
    costs = samples or group.get("steady", []) or policy.get("history", {}).get("cold", [])
    if not costs or not all(map(io.positive_number, costs)):
        # Auto-resolved pure-Python GPU S1 has zero offline prep cost; cap to a small CPU budget
        # until baseline timing populates history.
        return (
            2.0
            if policy.get("auto_resolved") and policy.get("preparation_seconds", 0.0) == 0.0
            else 0.0
        )
    share = policy["preparation_seconds"] / policy["reuse"]
    return max(0.0, median(costs) / 10 - share)


def _read(directory, rel, limit=_MAX_SOURCE_BYTES):
    return artifact_sandbox.read_regular(io.safe_path(directory, rel), limit)


def _python_files(directory, deadline):
    for path, dirs, names in os.walk(directory, followlinks=False):
        if time.monotonic() >= deadline:
            raise TimeoutError
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
        for name in sorted(names):
            if name.endswith(".py"):
                yield (Path(path) / name).relative_to(directory).as_posix()


def _graph_sources(parent, candidate, policy, file_buckets, deadline, *, baseline, scan):
    """Resolve actual graph edits relative to the promoted parent, including reversions."""
    graph = policy.get("graph", {})
    explicit = [graph["entry"]] if graph.get("entry") else graph.get("entries")
    scheduler = (policy.get("window") or {}).get("entry")
    paths = explicit or file_buckets
    if not paths and scan:
        paths = _python_files(candidate, deadline)
    frozen = graph.get("parent_source") if baseline and explicit and len(explicit) == 1 else None
    for rel in paths:
        if time.monotonic() >= deadline:
            raise TimeoutError
        if not explicit and (
            not rel.endswith(".py") or rel in (scheduler, _sched_sandbox.SCHEDULER)
        ):
            continue
        if frozen is None and not io.safe_path(parent, rel).is_file():
            continue
        if not io.safe_path(candidate, rel).is_file():
            continue
        before = _read(parent, rel) if frozen is None else frozen.encode()
        after = _read(candidate, rel)
        if before == after:
            continue
        if len(before) > _MAX_SOURCE_BYTES:
            raise ValueError("Oversized parent source")
        yield rel, before.decode(), after.decode()


def _graph(sources, graph, deployment, hf, deadline):
    model = get_model_spec(deployment.model, hf_config_path=hf)
    merged, reports = None, []
    for rel, before, after in sources:
        diff = diff_graph_sources(
            before,
            after,
            hidden_size=model.hidden_size,
            activation_dtype=deployment.precision,
            entrypoint=graph.get("entrypoint"),
            fake_tensor=graph.get("fake_tensor"),
            deadline=deadline,
            contiguous_is_noop=graph.get("contiguous_is_noop") is True,
        )
        if diff.tier == "unclassified":
            raise ValueError(diff.reason)
        row = dict(file=rel, tier=diff.tier, reason=diff.reason, analysis_mode=diff.analysis_mode)
        if diff.conditional_ops:
            row["conditional_ops"] = list(diff.conditional_ops)
        if diff.fallback_reason:
            row["fallback_reason"] = diff.fallback_reason
        reports.append(row)
        merged = diff.overlay if merged is None else merged.merge(diff.overlay)
    return merged, reports


def _deployment_override(directory, entry, identity):
    # Only model deployment knobs, never follow a path or run a launcher from candidate JSON.
    data = json.loads(_read(directory, entry))
    keys = {
        "block_size",
        "gpu_memory_utilization",
        "kv_cache_dtype",
        "cuda_graph",
        "enforce_eager",
        "cudagraph_capture_sizes",
        "quantization",
        "long_prefill_token_threshold",
    } | _gpu_worker.SCHEDULER_KEYS
    if not isinstance(data, dict) or not keys.intersection(data):
        raise ValueError("No supported deployment settings")
    conditions = identity["conditions"]
    config = {**conditions["effective_config"], **{k: data[k] for k in keys.intersection(data)}}
    return dict(identity, conditions=dict(conditions, effective_config=config))


def _deployment(path, entry, identity, hw):
    target = _deployment_override(path, entry, identity) if entry else identity
    return _gpu_worker.parse_deployment(target, custom_hw_path=hw)


@contextmanager
def prepare_scheduler(root, plan, pending, *, deadline):
    """Prepare the requested deployments and only the namespaces missing from the pair."""
    settings = _settings(plan, pending)
    policy = resolve_policy(settings, plan=plan)
    config = settings.get("sampling", {}).get("s4", {})
    if (
        not policy
        or not backend_available()
        or _gpu_worker.is_pd(policy["identity"])
        or config.get("profile") not in ("short", "mixed", "long")
    ):
        raise _sched_sandbox.DriverError
    hw, hf = _resolve_paths_from_policy(policy)
    entry = (policy.get("deployment") or {}).get("entry")
    parent = pending["parent"]
    cache = _physics_cache_path(root, pending)
    with ExitStack() as stack:
        prepared = _sched_sandbox.Prepared(stack)
        with prepared.preparation(deadline):
            before, after = (
                _deployment(directory, entry, policy["identity"], hw)
                for directory in (
                    io.safe_path(root, parent["path"]),
                    io.safe_path(io.safe_path(root, pending["path"]), plan["candidate_name"]),
                )
            )
            if before.scheduler.async_scheduling or after.scheduler.async_scheduling:
                raise ValueError("async_scheduling")
            if not policy.get("window"):
                site = _sched_sandbox.dependencies(policy.get("vllm_driver"), check=True)
                engine = _load_or_create_engine(_adaptive_path(root, pending), pending, policy)
                _, _, cached = des_screening.parent_cache(
                    cache,
                    _scope_dict(pending),
                    parent["attempt_id"],
                    before,
                    config,
                    engine,
                    "2",
                    site,
                )
            for dep in (before, after):
                proxy, _ = des_screening.physics(dep, hw, hf, cache, deadline, {}, prepared)
            if not policy.get("window"):
                prepared.launch(site, proxy.backend.model, 1 if cached else 2, deadline)
        yield prepared


def _scheduler_source(path, entry, limit):
    try:
        return _read(path, entry, limit)
    except (ValueError, OSError) as exc:
        raise _sched_sandbox.DriverError from exc


class _KernelChange(NamedTuple):
    artifact: str
    before: bytes | None
    after: bytes | None
    mixed: bool


def _relative_route(parent, candidate, files, buckets, policy, deadline):
    """Resolve baseline-relative L0 paths against the current parent, retaining one PTXAS pair."""
    configured = policy.get("kernel", {}).get("entry")
    if not (configured or "R1_kernel" in buckets or any(p.endswith(".ptxas") for p in files)):
        return files, buckets, None

    paths = dict(files) if isinstance(files, dict) else dict.fromkeys(files, ())
    deployment = policy.get("deployment", {}).get("entry")
    window = policy.get("window", {}).get("entry")
    graph = policy.get("graph", {})
    graph_paths = [graph["entry"]] if graph.get("entry") else graph.get("entries", ())
    other_inputs = (deployment, window, *graph_paths)
    for entry in (configured, *other_inputs):
        if entry:
            paths.setdefault(entry, ())
    routed = {}
    pair = fallback = None
    mixed = False
    for name, labels in paths.items():
        summary = name == configured or name.endswith(".ptxas")
        other_source = name in other_inputs or (
            name.endswith(".py") and set(labels) != {"R1_kernel"}
        )
        if summary or other_source or "R1_kernel" in labels:
            if time.monotonic() >= deadline:
                raise TimeoutError
            left, right = (
                _read(d, name) if io.safe_path(d, name).is_file() else None
                for d in (parent, candidate)
            )
            if left == right:
                # A source edit can yield identical PTXAS statistics. Prefer any actual change.
                if summary and left is not None and (fallback is None or name == configured):
                    fallback = (name, left, right)
                # A promoted scheduler still drives both endpoints of a deployment-only edit.
                if "R2_scheduler" in labels:
                    routed[name] = ["R2_scheduler"]
                continue
            if summary:
                mixed |= pair is not None
                if pair is None or name == configured:
                    pair = (name, left, right)
            elif other_source:
                mixed = True
        routed[name] = labels

    # Explicit replay entries are already the inputs for this pair. Only L0 maps need rebasing.
    if isinstance(files, dict):
        original = {label for labels in files.values() for label in labels}
        current = {label for labels in routed.values() for label in labels}
        buckets = [b for b in buckets if b not in original - current]
        buckets.extend(sorted(current.difference(buckets)))
        files = routed
    if pair is None and "R1_kernel" in buckets:
        pair = fallback
    return files, buckets, _KernelChange(*pair, mixed) if pair else None


def _prediction(
    root,
    plan,
    pending,
    policy,
    engine,
    result,
    file_buckets,
    deadline,
    *,
    input_roots,
    prepared,
    history,
    prewarm,
):
    parent = pending["parent"]
    reference_root, candidate_root = input_roots
    parent_dir = io.safe_path(reference_root, parent["path"])
    candidate = io.safe_path(io.safe_path(candidate_root, pending["path"]), plan["candidate_name"])
    identity = policy["identity"]
    cal = engine.live_calibration
    result.update(
        status="completed",
        advice="unknown",
        calibration_status=cal.status,
        regime_epoch=engine.regime_epoch,
        hardware=identity["sku"],
    )
    parent_id = candidate_id = identity
    entry = (policy.get("deployment") or {}).get("entry")
    window = policy.get("window")
    file_buckets, buckets, change = _relative_route(
        parent_dir, candidate, file_buckets, result["buckets"], policy, deadline
    )
    result["buckets"] = buckets
    if change or "R1_kernel" in buckets:
        result.update(track="kernel", tier="tier_c_microarch", parent_id=parent["attempt_id"])
        if not change or change.before is None or change.after is None:
            return dict(result, reason="missing_kernel_artifacts")
        kernel = policy.get("kernel", {})
        mapped = change.artifact == kernel.get("entry") and not change.mixed
        family = kernel.get("hotspot_family") if mapped else None
        shares = _parent_shares(root, reference_root, engine, parent) if family else None
        result.update(
            compare_artifacts(
                change.before.decode(), change.after.decode(), family=family, hotspot_shares=shares
            ),
            artifact=change.artifact,
            mixed_kernel_changes=change.mixed,
        )
        return result
    hw, hf = _resolve_paths_from_policy(policy)
    cache_path = _physics_cache_path(root, pending)
    steps = _policy_steps(policy)
    settings = _settings(plan, pending)
    pd = _gpu_worker.is_pd(identity)
    matrix = settings.get("sampling", {}).get("s4") if not pd else None
    routed = "R2_scheduler" in buckets
    # L0 also uses R3 as a fallback for configuration files. Only changed Python selects C3.
    first_graph = None
    if not routed or "R3_model_graph" in buckets:
        changes = _graph_sources(
            parent_dir,
            candidate,
            policy,
            file_buckets,
            deadline,
            baseline=parent.get("kind") == "baseline",
            scan="R3_model_graph" in buckets or not (window or (matrix and entry)),
        )
        first_graph = next(changes, None)
        if first_graph is not None:
            result["track"] = "graph"
    if first_graph is None and matrix and (window or routed or entry):
        scheduler = _sched_sandbox.SCHEDULER
        sources = {}

        def read_policy(path):
            if path not in sources:
                sources[path] = _scheduler_source(path, window["entry"], 65536)
            return sources[path]

        def failure(reason):
            return dict(
                result,
                status="inconclusive",
                track="scheduler" if routed or window else "config",
                reason=reason,
            )

        try:
            if window:
                for directory in (parent_dir, candidate):
                    read_policy(directory)
            elif routed and scheduler in file_buckets:
                sources = {
                    p: _scheduler_source(p, scheduler, _MAX_SOURCE_BYTES)
                    for p in (parent_dir, candidate)
                }
            drivers = _sched_sandbox.route(
                window, entry, routed, file_buckets, sources, policy.get("vllm_driver"), deadline
            )
            if drivers:
                result.update(mode=drivers.mode, track="scheduler")
            pair = des_screening.estimate(
                root,
                settings,
                policy,
                pending,
                engine,
                parent=parent_dir,
                candidate=candidate,
                read_deployment=lambda path: _deployment(path, entry, identity, hw),
                read_policy=read_policy,
                hw=hw,
                hf=hf,
                cache_path=cache_path,
                checkpoint=_adaptive_path(root, pending),
                scope=_scope_dict(pending),
                deadline=deadline,
                drivers=drivers,
                prepared=prepared if drivers else None,
                history=history,
                prewarm=prewarm,
            )
        except (_sched_sandbox.InsufficientBudget, ColdPhysics):
            return dict(result, **_skip("insufficient_budget"))
        except TimeoutError:
            return failure("deadline")
        except artifact_sandbox.SandboxUnavailable:
            return failure("cpu_isolation_unavailable")
        except _sched_sandbox.DriverError:
            return failure("driver_incompatible")
        except ValueError as exc:
            if str(exc) in (
                "async_scheduling",
                "insufficient_kv_capacity",
                "unschedulable_request",
            ):
                return failure(str(exc))
            raise
        if pair is not None:
            return dict(result, **pair)
    if entry:
        parent_id = _deployment_override(parent_dir, entry, identity)
        candidate_id = _deployment_override(candidate, entry, identity)
    if first_graph is None and window and (matrix or routed or not buckets):
        result["coverage"] = "single_phase"

        def price(deployment, shapes):
            return _gpu_worker.predict_job(
                dict(
                    policy,
                    identity=deployment,
                    steps=[step.to_dict() for step in shapes],
                    calibration=cal.to_dict(),
                    physics_cache_path=str(cache_path),
                    deadline=deadline,
                )
            )["table"]

        def table_for(deployment):
            prepared = policy.get("table")
            if (
                prepared
                and not hw
                and not hf
                and deployment == identity
                and CalibrationProfile.from_dict(policy.get("calibration", {})) == cal
                and {StepSpec.from_dict(row) for row in prepared} == set(steps)
            ):
                return prepared
            return price(deployment, steps)

        source = _read(candidate, window["entry"], 65536)
        table = table_for(candidate_id)
        old_table = table if candidate_id == parent_id else table_for(parent_id)
        (batches,) = artifact_sandbox.replay(
            source, [[window["requests"], table]], deadline=deadline
        )
        if parent.get("kind") == "baseline":
            previous = window["parent_batches"]
        else:
            # A promoted scheduler may make different decisions after recalibration.
            source = _read(parent_dir, window["entry"], 65536)
            (previous,) = artifact_sandbox.replay(
                source, [[window["requests"], old_table]], deadline=deadline
            )
        new_events, old_events = [], []
        current = window_ms(window, table, batches, timeline=new_events)
        baseline = window_ms(window, old_table, previous, timeline=old_events)
        if current is None or not io.positive_number(baseline):
            return dict(result, reason="uncovered_window", track="scheduler")
        result["window_ms"] = current
        config = settings.get("sampling", {}).get("s4", {})
        workload = matrix_steps(config) if window["phase"] == "prefill" else {}
        if workload and "prompt" in window["requests"][0]:
            decode = {s for group in workload.values() for s in group if s.phase == "decode"}

            def decode_costs(deployment):
                costs = {StepSpec.from_dict(r): r["ms"] for r in price(deployment, decode)}
                return {
                    k: sum(n * costs[s] for s, n in group.items() if s in costs)
                    for k, group in workload.items()
                }

            old_decode = decode_costs(parent_id)
            new_decode = old_decode if parent_id == candidate_id else decode_costs(candidate_id)
            a = scheduler_latency(config, window, old_events, old_decode)
            b = scheduler_latency(config, window, new_events, new_decode)
            if a and b:
                baseline, current = a, b
        ap = engine.predict(phys_delta=current / baseline - 1, track="scheduler")
        result.update(ap.to_dict())
        return dict(
            result,
            track="scheduler",
            tier="tier_b_coarse",
            reason="ok",
            batches=batches,
            parent_ms=baseline,
            candidate_ms=current,
        )

    before = _gpu_worker.parse_deployment(parent_id, custom_hw_path=hw)
    after = _gpu_worker.parse_deployment(candidate_id, custom_hw_path=hw)
    overlay, reports = None, []
    if first_graph is not None:
        overlay, reports = _graph(
            chain((first_graph,), changes), policy.get("graph", {}), before, hf, deadline
        )
        modes = {row["analysis_mode"] for row in reports}
        result.update(
            graph_diff={"files": reports}, analysis_mode=modes.pop() if len(modes) == 1 else "mixed"
        )
    elif before == after:
        return dict(result, track="config", tier="unclassified", reason="no_comparable_change")

    workload = matrix_steps(policy.get("_matrix", {}))
    if reports and matrix and not steps:
        workload = matrix_steps(matrix)
        steps = list(dict.fromkeys(step for group in workload.values() for step in group))
    report = S1Estimator(
        custom_hw_path=hw, hf_config_path=hf, cache_path=cache_path
    ).evaluate_round(
        parent_deployment=before,
        candidate_deployment=after,
        steps=steps,
        workload=workload,
        decode_deployment=_gpu_worker.parse_deployment(parent_id, phase="decode", custom_hw_path=hw)
        if pd
        else None,
        candidate_decode=_gpu_worker.parse_deployment(
            candidate_id, phase="decode", custom_hw_path=hw
        )
        if pd
        else None,
        overlay=overlay,
        conditional_risk=any("conditional_ops" in row for row in reports),
        deadline=deadline,
        calibration=cal,
        adaptive_engine=engine,
        attempt_id=pending["attempt_id"],
        noise=policy["noise"],
    )
    result.update(
        status=report.status,
        advice=report.advice,
        tier=report.tier,
        track=report.track,
        reason=report.reason,
    )
    if report.relative_change is None:
        return result
    result.update(report.details.get("adaptive", {}))
    result.update(
        parent_ms=report.parent_ms,
        candidate_ms=report.candidate_ms,
        exec_mode=report.details.get("exec_mode"),
        layer_edits=report.details.get("layer_edits", {}),
    )
    if report.track == "graph" and all(r["tier"] == "tier_c_microarch" for r in reports):
        result.update(tier="tier_c_microarch", advice="unknown")
    return result


def predict(
    root,
    plan,
    pending,
    *,
    source=None,
    deadline=None,
    box=False,
    hot=False,
    freeze_calibration=False,
    prepared=None,
    prewarm=False,
):
    from ...evaluator import _l1_timing

    if pending["kind"] != "round":
        return
    try:
        start = time.monotonic()
        import_start = genz_import_seconds()
        settings = _settings(plan, pending)
        policy = resolve_policy(settings, plan=plan)
        if not policy:
            return
        if freeze_calibration:
            policy["freeze_calibration"] = True
        aid = pending["attempt_id"]
        admission = _l1_timing.read_evidence(root, aid, "admission", optional=True) or {}
        if not admission and plan.get("candidate_pre_check") == "multistage":
            return
        receipt = _l1_timing.read_evidence(root, aid, "l0", optional=True) or {}
        handoff = receipt.get("handoff", {})
        if handoff and (
            handoff["attempt_id"] != aid or handoff["snapshot_id"] != admission.get("snapshot_id")
        ):
            raise ValueError("GPU screening receipt mismatch")
        if admission.get("snapshot_id") and not pending.get("pre_check"):
            pending = dict(pending, pre_check={"snapshot_id": admission["snapshot_id"]})
        files = handoff.get("route", {}).get("file_buckets")
        buckets = admission.get("l1_plan", {}).get("matched_buckets", [])
        parent = pending.get("parent") or {}
        if isinstance(files, dict) and parent.get("kind") != "baseline":
            # The union includes edits reverted to baseline since the parent was promoted.
            prior = _l1_timing.read_evidence(root, parent["attempt_id"], "l0", optional=True) or {}
            old = prior.get("handoff", {})
            prior_files = old.get("route", {}).get("file_buckets")
            if (
                old.get("attempt_id") == parent["attempt_id"]
                and handoff.get("baseline_id")
                and old.get("baseline_id") == handoff.get("baseline_id")
                and isinstance(prior_files, dict)
            ):
                inherited = {
                    p: v
                    for p, v in prior_files.items()
                    if p.endswith((".py", ".ptxas")) or "R1_kernel" in v
                }
                files = {**inherited, **files}
                if "R2_scheduler" not in buckets and any(
                    "R2_scheduler" in labels for labels in inherited.values()
                ):
                    buckets = [*buckets, "R2_scheduler"]
            elif not any(p.endswith(".ptxas") for p in files):
                # Without a compatible parent route, C3 must scan for reverted Python edits.
                files = None
        begin(
            root,
            plan,
            pending,
            buckets,
            file_buckets=files,
            input_roots=(source, source) if source else None,
            deadline=deadline,
            box=box,
            hot=hot,
            policy=policy,
            start=start,
            import_start=import_start,
            prepared=prepared,
            prewarm=prewarm,
        )
    except _INPUT_ERRORS as exc:
        _LOG.warning("GPU S1 prediction unavailable (%s)", type(exc).__name__)


def begin(
    root,
    plan,
    pending,
    buckets,
    *,
    file_buckets=None,
    input_roots=None,
    deadline=None,
    box=False,
    hot=False,
    policy=None,
    start=None,
    import_start=None,
    prepared=None,
    prewarm=False,
):
    if start is None:
        start = time.monotonic()
    if import_start is None:
        import_start = genz_import_seconds()
    parent = pending.get("parent")
    if not parent or not parent.get("attempt_id"):
        return
    path = _path(root, pending, "s1")
    fallback_cost = 0.0
    if path.exists():
        previous = io.read(path)
        if hot or previous.get("startup") != "hot":
            return
        # A failed hot switch and its cold retry share an attempt ID.
        fallback_cost = previous.get(
            "total_elapsed_seconds",
            previous.get("elapsed_seconds", 0.0) + previous.get("driver_preparation_seconds", 0.0),
        )
    settings = _settings(plan, pending)
    if not pending.get("protocol_id"):
        pending = dict(pending, protocol_id=settings["protocol_id"])
    policy = policy or resolve_policy(settings, plan=plan)
    if not policy:
        return
    mode = "hot" if hot else startup(root, box)
    _, _, group = _series(root, pending)
    prep = group.get("preparation_seconds", policy["preparation_seconds"])
    policy = dict(policy, preparation_seconds=prep)
    budget = _budget(root, pending, policy, mode, group)
    preparation = prepared.seconds if prepared else 0.0
    available = budget - fallback_cost - preparation
    for limit in (pending.get("evaluation_deadline"), deadline):
        if limit is not None:
            available = min(available, limit - time.time())
    stop = start + available - min(0.05, available * 0.1)
    conditions = pending["conditions"]
    if not backend_available():
        result = _skip("missing_gpu_s1_extra")
    elif hot and policy.get("skip_hot_switch", True):
        result = _skip("hot_switch")
    elif (
        conditions != settings["conditions"]
        or conditions != parent["conditions"]
        or conditions != policy["identity"]["conditions"]
    ):
        result = _skip("deployment_changed")
    elif time.monotonic() >= stop:
        result = _skip("insufficient_budget")
    else:
        # Keep routing evidence even if analysis or the native price of a single step expires.
        result = dict(buckets=list(buckets))
        try:
            with ExitStack() as stack:
                prepared = prepared or _sched_sandbox.Prepared(stack)
                prepared.begin(start)
                engine = _load_or_create_engine(_adaptive_path(root, pending), pending, policy)
                result = _prediction(
                    root,
                    plan,
                    pending,
                    policy,
                    engine,
                    result,
                    file_buckets or {},
                    stop,
                    input_roots=input_roots or (root, root),
                    prepared=prepared,
                    history=group,
                    prewarm=prewarm or policy.get("prewarm_scheduler"),
                )
            if time.monotonic() >= stop and result.get("status") == "completed":
                raise TimeoutError
        except BackendUnavailableError:
            result = _skip("missing_gpu_s1_extra")
        except artifact_sandbox.SandboxUnavailable:
            result = _inconclusive(result, "cpu_isolation_unavailable")
        except TimeoutError:
            result = _inconclusive(result, "deadline")
        except _INPUT_ERRORS as exc:
            result = _inconclusive(result, "unavailable_input", error=type(exc).__name__)
    if result["status"] == "skipped" and (
        "R1_kernel" in buckets or any(p.endswith(".ptxas") for p in file_buckets or ())
    ):
        result.update(track="kernel", parent_id=parent["attempt_id"])
    if result.get("track") == "kernel":
        result["snapshot_id"] = (pending.get("pre_check") or {}).get("snapshot_id")
    imported = genz_import_seconds() - import_start
    total = time.monotonic() - start + preparation + fallback_cost
    preparation = prepared.seconds if prepared else 0.0
    elapsed = total - preparation
    if prepared and (preparation or result.get("mode") in ("1B", "2")):
        times = result.setdefault("timings", {})
        times["driver_online_seconds"] = elapsed - fallback_cost
        if preparation:
            times["driver_preparation_seconds"] = preparation
        if prepared.count:
            result["driver_workers"] = prepared.count
        if prepared.import_seconds:
            times["driver_import_seconds"] = prepared.import_seconds
            times["driver_start_seconds"] = prepared.start_seconds
        if prepared.failed_seconds:
            times["driver_start_lower_bound_seconds"] = prepared.failed_seconds
    if imported > 0:
        times = result.setdefault("timings", {})
        times["import_seconds"] = times.get("import_seconds", 0) + imported
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    durable_write_json(
        path,
        dict(
            attempt_id=pending["attempt_id"],
            schema_version=SCHEMA_VERSION,
            stage_id=pending.get("stage_id"),
            protocol_id=settings["protocol_id"],
            scope=_scope_dict(pending),
            startup=mode,
            budget_seconds=budget,
            preparation_seconds=prep,
            charge_seconds=prep / policy["reuse"],
            elapsed_seconds=elapsed,
            total_elapsed_seconds=total,
            driver_preparation_seconds=preparation,
            s1=result,
        ),
    )


def _inconclusive(partial, reason, **details):
    """Keep auditable evidence without publishing a stale estimate or action."""
    keys = ("track", "mode", "graph_diff", "analysis_mode", "buckets")
    evidence = {key: partial[key] for key in keys if key in partial}
    return dict(status="inconclusive", reason=reason, advice="unknown", **evidence, **details)


def _skip(reason):
    return {"status": "skipped", "reason": reason}


def _timing(execution, mode):
    elapsed = execution.get("elapsed_seconds")
    if not io.positive_number(elapsed):
        return {}
    stages = {s["id"]: s for s in execution.get("steps", [])}
    start = stages.get("service", {}).get("started_at")
    ready = stages.get("ready", {}).get("ended_at")
    end = stages.get("service", {}).get("ended_at")
    timing = {"startup": mode, "seconds": elapsed}
    if all(map(io.positive_number, (start, ready, end))) and start <= ready < end:
        capture = (execution.get("capture") or {}).get("elapsed_seconds", 0)
        if end - ready > capture:
            timing.update(seconds=end - start - capture, steady=end - ready - capture)
    return timing


def _feedback(record, settings, engine, oracle, anchors, hotspots, s1):
    aid = record["attempt_id"]
    parent = record["parent"]
    execution = record["execution"]
    promoted = record.get("selected") is True
    preview = _actual_relative_change(
        settings, (execution.get("screening") or {}).get("measurements"), parent.get("measurements")
    )
    actual = _actual_relative_change(
        settings, execution.get("measurements"), parent.get("measurements")
    )
    updates = []
    if (
        actual is not None
        and s1.get("status") == "completed"
        and is_finite_number(s1.get("phys_relative_change"))
    ):
        updates.append(
            engine.observe(
                attempt_id=aid,
                parent_id=parent["attempt_id"],
                track=s1["track"],
                phys_delta=s1["phys_relative_change"],
                actual_delta=actual,
                snapshot=s1,
                preview=preview,
                exec_mode=s1.get("exec_mode", "mixed"),
                layer_edits=s1.get("layer_edits"),
                parent_ms=s1.get("parent_ms"),
                num_layers=oracle.model.num_hidden_layers,
                is_cliff=s1.get("tier") == "tier_a_cliff",
                promoted=promoted,
                measured_anchors=anchors,
                kineto_hotspots=hotspots,
                base_oracle=oracle,
            )
        )
    elif promoted:
        engine.promote_parent(
            aid, measured_anchors=anchors, kineto_hotspots=hotspots, base_oracle=oracle
        )
    return dict(
        attempt_id=aid,
        parent_id=parent["attempt_id"],
        promoted=promoted,
        promotable=record["assessment"]["verdict"] == "PASS",
        actual_relative_change=actual,
        updates=updates,
        calibration_status=engine.live_calibration.status,
        regime_epoch=engine.regime_epoch,
        active_expert=engine.active_expert,
        aci_quantile=engine.aci_quantile,
    )


def _apply(root, record, settings, policy, engine, candidate_name):
    aid = record["attempt_id"]
    execution = record["execution"]
    reference = record
    if record["kind"] == "refresh":
        reference = execution["references"][-1]
        execution = execution["runs"][-1]
    matrix = settings.get("sampling", {}).get("s4") and not _gpu_worker.is_pd(policy["identity"])
    if matrix:
        path = _path(root, record, "s1")
        doc = io.read(path) if path.is_file() else {}
        data = des_screening.settle(
            root,
            record,
            reference,
            execution,
            settings,
            policy,
            engine,
            candidate_name,
            doc.get("s1", {}),
            _extract_anchors_from_record(execution, policy, settings),
            _actual_relative_change(
                settings,
                execution.get("measurements"),
                (record.get("parent") or {}).get("measurements"),
            ),
        )
        entry = dict(
            des=True, attempt_id=aid, timing=_timing(execution, doc.get("startup", "cold")), **data
        )
        prediction = doc.get("s1", {})
        if prediction.get("driver_workers"):
            entry["driver_workers"] = prediction["driver_workers"]
            times = prediction.get("timings", {})
            for name in (
                "driver_import_seconds",
                "driver_start_seconds",
                "driver_start_lower_bound_seconds",
            ):
                if name in times:
                    entry[name] = times[name]
    # The selected reference owns the mapping, even when no new capture was collected.
    mapped = policy.get("kernel", {}).get("hotspot_family")
    if mapped and (record["kind"] != "round" or record.get("selected")):
        engine.des_state["parent_profile"] = (
            profile_binding(execution, reference) if policy["calibrate_on_baseline"] else None
        )
    if matrix:
        return entry
    hw, hf = _resolve_paths_from_policy(policy)
    cache_path = _physics_cache_path(root, record)
    identity = policy["identity"]
    entry = (policy.get("deployment") or {}).get("entry")
    if entry:
        directory = io.safe_path(root, reference["path"])
        if record["kind"] != "refresh":
            directory = io.safe_path(directory, candidate_name)
        identity = _deployment_override(directory, entry, identity)
    oracle = StepCostOracle(
        _gpu_worker.parse_deployment(identity, custom_hw_path=hw),
        custom_hw_path=hw,
        hf_config_path=hf,
        cache_path=cache_path,
    )
    if _gpu_worker.is_pd(identity):
        oracle.decode_oracle = StepCostOracle(
            _gpu_worker.parse_deployment(identity, phase="decode", custom_hw_path=hw),
            custom_hw_path=hw,
            hf_config_path=hf,
            cache_path=cache_path,
        )
    if record["kind"] != "round":
        # Charge the initial shape evaluation to baseline or refresh settlement.
        for step in _policy_steps(policy):
            oracle.predict_step_components(step)
        if oracle.hardware.sku != "generic":
            oracle.kv_capacity_blocks()
            if oracle.decode_oracle is not None:
                oracle.decode_oracle.kv_capacity_blocks()
    anchors = _extract_anchors_from_record(execution, policy, settings)
    hotspots = None if mapped else _hotspots(root, execution, reference)
    mode = "cold"
    entry = {"attempt_id": aid}
    if record["kind"] == "round":
        path = _path(root, record, "s1")
        doc = io.read(path) if path.is_file() else {}
        mode = doc.get("startup", "cold")
        entry["feedback"] = _feedback(
            record, settings, engine, oracle, anchors, hotspots, doc.get("s1", {})
        )
    else:
        head = reference["attempt_id"]
        if not policy["calibrate_on_baseline"]:
            anchors, hotspots = [], None
        if engine.lineage_head_id:
            cal = engine.promote_parent(
                head, measured_anchors=anchors, kineto_hotspots=hotspots, base_oracle=oracle
            )
        else:
            cal = engine.calibrate_baseline(
                oracle, anchors, baseline_attempt_id=head, kineto_hotspots=hotspots
            )
        entry["baseline_calibration"] = dict(
            attempt_id=aid,
            reference_id=head,
            kind=record["kind"],
            status=cal.status,
            anchor_count=cal.anchor_count,
            fit_mape=cal.fit_mape,
            loo_mape=cal.loo_mape,
            eager_baseline_floor_ms=cal.eager_baseline_floor_ms,
            has_kineto_hotspots=bool(cal.hotspot_shares),
            regime_epoch=engine.regime_epoch,
        )
    entry["timing"] = _timing(execution, mode)
    return entry


def _settle(root, plan, record):
    start = time.monotonic()
    settings = _settings(plan, record)
    if not record.get("protocol_id"):
        record = dict(record, protocol_id=settings["protocol_id"])
    policy = resolve_policy(
        settings, plan=plan, settlement=bool(settings.get("sampling", {}).get("s4"))
    )
    if policy is None or policy["identity"]["conditions"] != record["conditions"]:
        return
    history, groups, group = _series(root, record)
    aid = record["attempt_id"]
    if aid in group["attempts"]:
        return
    group.setdefault("protocol_id", settings["protocol_id"])
    group["scope_key"] = group["scope"]
    group.setdefault("preparation_seconds", policy["preparation_seconds"])
    group.setdefault("cpu_seconds", policy.get("cpu_seconds", 0.0))
    state = _adaptive_path(root, record, index=groups.index(group))
    state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A synchronous caller already owns the session lock. Only the checkpoint is shared
    # with the asynchronous fit publisher, and its entire read-modify-write must serialize.
    waiting = time.monotonic()
    with des_screening.checkpoint_lock(root, state):
        acquired = time.monotonic()
        engine = _load_or_create_engine(state, record, policy)
        loaded = time.monotonic()
        previous = engine.last_settlement
        if previous and previous["attempt_id"] not in group["attempts"]:
            _publish(root, history, groups, group, previous)
            if previous["attempt_id"] == aid:
                return
        entry = _apply(root, record, settings, policy, engine, plan["candidate_name"])
        engine.last_settlement = entry
        snapshot = dict(engine.to_dict(), scope=group["scope"])
        writing = time.monotonic()
        if entry.get("des"):
            atomic_write_json(state, snapshot, indent=None)
        else:
            durable_write_json(state, snapshot)
    if entry.get("des") and "feedback" in entry:
        entry["feedback"]["timings"] = dict(
            settlement_setup_seconds=waiting - start,
            checkpoint_wait_seconds=acquired - waiting,
            checkpoint_read_seconds=loaded - acquired,
            settlement_apply_seconds=writing - loaded,
            checkpoint_write_seconds=time.monotonic() - writing,
        )
    _publish(root, history, groups, group, entry, start=start)


def _publish(root, history, groups, group, entry, *, start=None):
    aid = entry["attempt_id"]
    timing = entry["timing"]
    # DES receipts can be replayed from the last atomically published checkpoint.
    write = atomic_write_json if entry.get("des") else durable_write_json
    if "baseline_calibration" in entry:
        group["baseline_calibration"] = entry["baseline_calibration"]
    if "driver_workers" in entry:
        count = str(entry["driver_workers"])
        lower = group.setdefault("driver_start_lower_bound_seconds", {})
        if "driver_start_lower_bound_seconds" in entry:
            lower[count] = entry["driver_start_lower_bound_seconds"]
        elif "driver_start_seconds" in entry:
            lower.pop(count, None)
            imports = group.setdefault("driver_import_seconds", [])
            imports.append(entry["driver_import_seconds"])
            del imports[:-24]
            starts = group.setdefault("driver_start_seconds", {}).setdefault(count, [])
            starts.append(entry["driver_start_seconds"])
            del starts[:-24]
    if timing:
        mode = timing["startup"]
        if mode in ("cold", "warm"):
            insort(group[mode], timing["seconds"])
        if timing.get("steady"):
            insort(group["steady"], timing["steady"])
        path = _path(root, entry, "reference")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write(path, dict(attempt_id=aid, **timing))
    if "feedback" in entry:
        path = _path(root, entry, "feedback")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if start is not None:
            entry["feedback"].setdefault("timings", {})["settlement_seconds"] = (
                time.monotonic() - start
            )
        write(path, entry["feedback"])
    group["attempts"].append(aid)
    write(history, {"groups": groups})


def record_settlement(root, plan, record):
    """Called once the manager has revalidated measurements and selected a parent under lock."""
    if record.get("kind") not in ("baseline", "refresh", "round"):
        return
    if not backend_available():
        return
    assessment = record["assessment"]
    verdict = assessment["verdict"]
    if record["execution"].get("cleanup_verified") is not True:
        return
    quality = assessment.get("quality_passed")
    if record["kind"] == "refresh" and quality is None:
        runs = record["execution"].get("runs", [])
        quality = bool(runs) and all(
            run.get("assessment", {}).get("quality_passed") is True
            or (
                run.get("assessment", {}).get("reason") == "performance_reference_refreshed"
                and "quality_passed" not in run["assessment"]
                and run["assessment"]["verdict"] == "PASS"
            )
            for run in runs
        )
    if quality is not True or verdict == "INCONCLUSIVE":
        return
    if verdict != "PASS" and not (
        verdict == "FAIL"
        and record["kind"] == "round"
        and assessment.get("quality_passed") is True
        and (assessment.get("performance") or {}).get("passed") is False
    ):
        return
    try:
        # Give an in-flight atomic publication time to finish without stalling the manager.
        stop = time.monotonic() + 0.010
        while True:
            try:
                _settle(root, plan, record)
                return
            except BlockingIOError:
                if time.monotonic() >= stop:
                    raise
                time.sleep(0.001)
            except InterruptedError:
                # The last round may have no later settlement to replay its checkpoint.
                return _settle(root, plan, record)
    except _INPUT_ERRORS as exc:
        _LOG.warning("GPU S1 settlement unavailable (%s)", type(exc).__name__)
