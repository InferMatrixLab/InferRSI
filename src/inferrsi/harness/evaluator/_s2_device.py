"""Run the frozen S2 controls once under the existing single-device lease."""

import os
import time
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from ..records import service_io
from . import _device_probes as probes
from . import _token_check
from ._l1_gate import DEFAULT_PROBE_THRESHOLDS
from ._qwen2_replay import LayerReplayGap, entry_paths, layer_cases, op_cases
from ._tensor_entry import CoverageGap


def _cases(torch, qwen2, archive, adapter, plan, manifest, workload, details):
    backend = manifest["backend"]
    if workload == "L1_B":
        # Read each immutable CPU slice once. load_state_dict still copies
        # parameters into independent baseline, candidate and FP32 models.
        weights = SimpleNamespace(keys=archive.keys, get_tensor=cache(archive.get_tensor))
        return layer_cases(torch, qwen2, weights, adapter, backend), []
    if "op_shape_corpus" not in manifest["assets"]:
        raise CoverageGap("missing_op_shape_corpus")
    corpus = probes._read_json(manifest["assets"]["op_shape_corpus"])
    limits = manifest["thresholds"]
    try:
        ordered, groups = _token_check.controls(adapter, corpus, plan)
    except (IndexError, KeyError, TypeError, ValueError) as error:
        # The base numerical sweep is independent of neighbor availability.
        details["token_gap"] = str(error) if isinstance(error, CoverageGap) else "invalid_controls"
        ordered, groups = corpus, []
    sampling = {**plan, "required_probes": ["L1_A"], "lookup_integers": []}
    cases = op_cases(torch, qwen2, archive, adapter, ordered, sampling, limits, backend, details)
    return cases, groups


def _check_case(torch, api, backend, workload, entries, case, adapter, limits,
                required, measured, evidence, first, control):
    row, x, ops, reference = case
    runs = [entry.bind(torch, api, op) for entry, op in zip(entries, ops, strict=True)]
    try:
        tolerance = adapter["tolerances"][workload][row["dtype"]]
    except (KeyError, TypeError) as error:
        raise CoverageGap("missing_calibrated_tolerance") from error
    if not isinstance(tolerance, dict):
        raise CoverageGap("invalid_calibrated_tolerance")
    row["numeric"] = probes._numeric(torch, api, runs, x, reference, tolerance, evidence)
    measured.update(("precision_reference", "cache_content_aliasing"))
    if first or workload == "L1_B":
        probes._stream_check(torch, api, entries, ops, x, reference, tolerance)
        measured.add("multistream_fork_join")
        if adapter["graph_required"] or "graph_and_trace_attribution" in required:
            row["graph_activation_peak_bytes"] = probes._graph_check(
                torch, api, runs, x, reference, tolerance, backend,
            )
            row["graph_replay_updates"] = 2
        if "stream_resource_50x" in required:
            growth = probes._resource_check(
                torch, api, entries, ops, x, limits["steady_state_rounds"],
            )
            row["resource_growth"] = growth
            if growth["persistent_growth"]:
                raise probes.GateFailure("resource_leak_ok")
            measured.add("stream_resource_50x")
        if "env_invariance" in required:
            probes._environment_check(torch, api, runs, x, reference, tolerance)
            measured.add("env_invariance")
    anchors = adapter.get("expected_kernels", {})
    targeted = control and ("shape_domain_sweep" in required or "lookup_neighbor_pair" in required)
    if ("graph_and_trace_attribution" in required or targeted
            or (first and isinstance(anchors, dict) and workload in anchors)):
        try:
            if not isinstance(anchors, dict) or not anchors.get(workload):
                raise CoverageGap("uncalibrated_baseline_trace")
            kernels = [probes._trace(torch, backend, api, run, x) for run in runs]
            row["trace_path"] = probes._attribute_kernels(
                torch, backend, api, x, workload, ops[1], kernels,
                anchors[workload], False,
            )
            measured.add("graph_and_trace_attribution")
            evidence["trace_attribution_ok"] = True
        except CoverageGap as error:
            row["trace_gap"] = str(error)
            gaps = evidence.setdefault("coverage_gaps", [])
            if str(error) not in gaps:
                gaps.append(str(error))
    return runs[1], x, reference, tolerance


def _exercise_workload(torch, api, qwen2, archive, manifest, adapter, plan, workload,
                       pair, deadline, details, measured, evidence):
    required = plan["required_probes"]
    cases, groups = _cases(torch, qwen2, archive, adapter, plan, manifest, workload, details)
    selected = {id(row) for group in groups for row in group}
    controls = {}
    while True:
        probes._check_time(deadline)
        started = time.perf_counter()
        case = next(cases, None)
        if case is None:
            break
        api.synchronize()
        evidence["load_seconds"] += time.perf_counter() - started
        row = case[0]
        details["cases"].append(row)
        try:
            control = _check_case(
                torch, api, manifest["backend"], workload, pair, case, adapter,
                manifest["thresholds"], required, measured, evidence, len(details["cases"]) == 1,
                id(row) in selected,
            )
        except CoverageGap as error:
            row["coverage_gap"] = str(error)
            gaps = evidence.setdefault("coverage_gaps", [])
            if str(error) not in gaps:
                gaps.append(str(error))
        else:
            if id(row) in selected:
                controls[id(row)] = control
            del control
        del case
    if not details["cases"]:
        raise CoverageGap("no_replay_cases")
    if workload == "L1_A":
        if not groups or controls.keys() != selected:
            raise CoverageGap(details.get("token_gap", "missing_token_controls"))
        _token_check.compare(
            groups, adapter["token_check"],
            lambda row, changed: _token_check.window(torch, api, controls[id(row)], changed),
            deadline, evidence,
        )
        measured.add("shape_domain_sweep")
        if plan.get("lookup_integers"):
            measured.add("lookup_neighbor_pair")
    measured.add(workload)


def _exercise(torch, api, qwen2, archive, manifest, adapter, plan, entries, paths,
              deadline, evidence):
    required = plan["required_probes"]
    observed = {}
    for workload, pair in entries.items():
        details = evidence["workloads"][workload] = {"cases": []}
        measured = observed[workload] = set()
        try:
            _exercise_workload(torch, api, qwen2, archive, manifest, adapter, plan, workload,
                               pair, deadline, details, measured, evidence)
        except (CoverageGap, LayerReplayGap) as error:
            evidence.setdefault("coverage_gaps", []).append(str(error))
    coverage = probes._covered_probes(required, plan["finding_probe_map"], paths, observed)
    evidence["executed_probes"] = sorted(coverage)
    if missing := set(required) - coverage.keys():
        gaps = evidence.setdefault("coverage_gaps", [])
        gaps.extend(sorted(missing - set(gaps)))
    if not evidence.get("coverage_gaps"):
        evidence.update(status="completed", probe_results=coverage)


def replay_paths(adapter, manifest, plan, roots, logical):
    """Only queue entries that can run, retaining the full set of obligations."""
    paths = {}
    for workload in plan["base_probes"]:
        if workload not in manifest["probes"]:
            continue
        if workload == "L1_A" and (
            "op_shape_corpus" not in manifest["assets"] or manifest.get("token_domain") == []
        ):
            continue
        try:
            name = entry_paths(adapter, [workload]).get(workload)
        except LayerReplayGap:
            continue
        if not isinstance(name, str) or not name:
            continue
        if logical and (logical != name or Path(logical).suffix in (".cpp", ".cxx", ".cc")):
            raise CoverageGap("single_file_entry_mismatch")
        files = [root if logical else service_io.safe_path(root, name) for root in roots]
        if all(path.is_file() and path.stat().st_size <= 65536 for path in files):
            paths[workload] = name
    if not paths:
        raise CoverageGap("missing_or_unsupported_tensor_entry")
    return paths


def _run(manifest, plan, roots, deadline, snapshot_ids, logical, evidence, started):
    probes._check_time(deadline)
    adapter = probes._read_json(manifest["assets"]["adapter"])
    if (not isinstance(adapter, dict) or adapter.get("schema_version") != 1
            or adapter.get("model") != "qwen2" or type(adapter.get("graph_required")) is not bool):
        raise CoverageGap("unsupported_adapter")
    backend = manifest["backend"]
    try:
        paths = replay_paths(adapter, manifest, plan, roots, logical)
    except CoverageGap:
        # Host preparation already found a runnable entry. Without it the
        # allocated worker cannot verify the snapshot boundary.
        evidence["isolation_unverified"] = True
        raise
    except (OSError, ValueError):
        # The host already found a runnable entry in these frozen inputs.
        raise probes.SnapshotChanged("probe_entry_changed") from None
    names = set(paths.values())
    snapshots = [probes._snapshot_source(root, names, expected)
                 for root, expected in zip(roots, snapshot_ids, strict=True)]
    excluded = set(plan.get("task_files", ()))
    if excluded & names:
        raise CoverageGap("single_file_entry_mismatch")
    missing = set(plan["required_probes"]) - set(manifest["probes"])
    for workload in set(plan["base_probes"]) - paths.keys():
        missing.add(workload)
        # Only files exclusively assigned to this unavailable branch can be
        # omitted from its sibling's snapshot comparison.
        excluded.update(plan.get("entry_files", {}).get(workload, ()))
    if missing:
        evidence["coverage_gaps"] = sorted(missing)
    entries, identities = {}, [{}, {}]
    for workload in paths:
        # Keep the full snapshot boundary check while loading each independent entry.
        others = (names | excluded) - {paths[workload]}
        scoped = [({k: v for k, v in members.items() if k not in others}, source)
                  for members, source in snapshots] if others else snapshots
        try:
            pair, loaded = probes._entries(scoped, paths, [workload], backend)
        except CoverageGap as error:
            if str(error) == "changes_outside_replayed_entries":
                raise
            evidence.setdefault("coverage_gaps", []).append(str(error))
            continue
        entries.update(pair)
        for target, side in zip(identities, loaded, strict=True):
            target.update(side)
    if not entries:
        raise CoverageGap("no_runnable_probe_entry")
    evidence["loaded_entry_sha256"] = dict(zip(("baseline", "candidate"), identities))
    probes._allocation(backend)
    import torch

    if backend == "npu":
        import torch_npu  # noqa: F401
    from safetensors import SafetensorError, safe_open
    from transformers.models.qwen2 import modeling_qwen2 as qwen2

    api = torch.cuda if backend == "cuda" else torch.npu
    if not api.is_available() or api.device_count() != 1:
        raise CoverageGap("single_device_unavailable")
    if api.get_device_name(0) != manifest["device_model"]:
        raise CoverageGap("device_model_mismatch")
    api.set_device(0)
    if backend == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        variables = ("CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
    else:
        api.matmul.allow_hf32 = False
        variables = ("ASCEND_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR")
    if plan["cache_invalidation"] and not all(os.environ.get(k) for k in variables):
        raise CoverageGap("unverified_scoped_cache")
    evidence.update(backend=backend, device_model=manifest["device_model"],
                    loaded_runtime=probes._fingerprints(torch, qwen2, backend))
    try:
        handle = safe_open(manifest["assets"]["layer_slice_2l"], framework="pt")
    except SafetensorError as error:
        raise CoverageGap("invalid_safetensors_archive") from error
    with torch.inference_mode(), handle as archive:
        evidence["load_seconds"] = time.perf_counter() - started
        _exercise(torch, api, qwen2, archive, manifest, adapter, plan, entries, paths,
                  deadline, evidence)


def run(manifest, plan, baseline, candidate, deadline, *, snapshot_ids, single_file_entry=None):
    started = time.perf_counter()
    evidence = {"stage": "S2", "status": "inconclusive", "device_executed": False,
                "workloads": {}, "build_seconds": 0.0, "load_seconds": None}
    manifest = {**manifest, "thresholds": {**DEFAULT_PROBE_THRESHOLDS, **manifest["thresholds"]}}
    try:
        _run(manifest, plan, (baseline, candidate), deadline, snapshot_ids,
             single_file_entry, evidence, started)
    except probes.GateFailure as error:
        evidence.update(status="failed", device_executed=True)
        evidence[str(error)] = str(error) == "readonly_mutated"
    except probes.SnapshotChanged:
        evidence["status"] = "input_changed"
    except TimeoutError:
        evidence["status"] = "timeout"
    except (ImportError, OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
        reason = (str(error) if isinstance(error, (CoverageGap, LayerReplayGap))
                  else type(error).__name__)
        evidence.setdefault("coverage_gaps", []).append(reason)
        if reason in ("unverified_scoped_cache", "changes_outside_replayed_entries",
                      "single_file_entry_mismatch", "device_model_mismatch",
                      "no_single_cuda_allocation", "no_single_ascend_allocation",
                      "single_device_unavailable", "missing_native_library_fingerprint"):
            evidence["isolation_unverified"] = True
    elapsed = time.perf_counter() - started
    if evidence["load_seconds"] is None:
        evidence["load_seconds"] = elapsed
    evidence["probe_seconds"] = max(0, elapsed - evidence["load_seconds"])
    return evidence
