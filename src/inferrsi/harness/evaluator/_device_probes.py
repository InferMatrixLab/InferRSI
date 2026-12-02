"""Single-device, data-only Qwen2 operator and layer replay for frozen L1 plans."""

from __future__ import annotations

import json
import math
import os
import secrets
import time
import weakref
from pathlib import Path
from statistics import median

from ..executor import candidates
from ._device_runtime import allocation as _allocation
from ._device_runtime import fingerprints as _fingerprints
from ._device_runtime import thread_count
from ._l1_gate import DEFAULT_PROBE_THRESHOLDS
from ._qwen2_replay import LayerReplayGap, entry_paths, layer_cases
from ._qwen2_replay import neighbors as _neighbors
from ._qwen2_replay import op_cases as _op_cases
from ._tensor_entry import CoverageGap
from ._tensor_entry import load_entry as _load_entry


class GateFailure(Exception):
    """A measured candidate output or resource invariant failed."""


class SnapshotChanged(ValueError):
    """Loaded bytes or file modes differ from the attempt's admitted identities."""


def _check_time(deadline):
    if time.time() >= deadline:
        raise TimeoutError("probe deadline reached")


def _read_json(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (ValueError, RecursionError) as error:
        raise CoverageGap("invalid_probe_asset_json") from error


def _snapshot_source(root, names, expected_id):
    single = root.is_file()
    if single and len(names) != 1:
        raise CoverageGap("single_file_entry_ambiguous")
    try:
        actual_id, descriptors, source = candidates.describe(
            root, capture=names, byte_limit=8 * 1024 * 1024,
            single_name=next(iter(names)) if single else None,
        )
    except (ValueError, OSError) as error:
        if expected_id is not None:
            raise SnapshotChanged("invalid_snapshot_members") from error
        raise CoverageGap("invalid_snapshot_members") from error
    if expected_id is not None and actual_id != expected_id:
        raise SnapshotChanged("loaded_snapshot_identity_changed")
    if not names <= source.keys():
        raise CoverageGap("snapshot_entry_missing_or_too_large")
    return descriptors, source


def _entries(snapshots, paths, probes, backend):
    names = {paths[p] for p in probes}
    sides, sources = zip(*snapshots)
    all_names = sides[0].keys() | sides[1].keys()
    if any(sides[0].get(n) != sides[1].get(n) for n in all_names - names):
        raise CoverageGap("changes_outside_replayed_entries")
    entries = {p: [_load_entry(source[paths[p]], backend, p) for source in sources] for p in probes}
    fingerprints = [{p: side[paths[p]]["sha256"] for p in probes} for side in sides]
    return entries, fingerprints


def _consume(api, output):
    if isinstance(output, tuple):
        tensor, event = output
        api.current_stream().wait_event(event)
        return tensor
    return output


def _close(torch, actual, expected, tolerance, stats=None):
    if actual.shape != expected.shape or not actual.is_floating_point():
        return False
    flat = actual.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    ref = expected.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if not bool(torch.isfinite(ref).all()):
        raise CoverageGap("nonfinite_reference")
    if not bool(torch.isfinite(flat).all()):
        return False
    atol, rtol, cosine = (tolerance.get(key) for key in ("atol", "rtol", "cosine_min"))
    if (
        not all(type(v) in (float, int) and math.isfinite(v) for v in (atol, rtol, cosine))
        or min(atol, rtol) < 0
        or not 0 < cosine <= 1
    ):
        raise CoverageGap("invalid_calibrated_tolerance")
    similarity = (
        1.0
        if torch.equal(flat, ref)
        else float(torch.nn.functional.cosine_similarity(flat, ref, dim=0))
    )
    if stats is not None:
        stats["max_absolute_error"] = max(
            stats["max_absolute_error"], float((flat - ref).abs().max())
        )
        stats["min_cosine"] = min(stats["min_cosine"], similarity)
    return similarity >= cosine and torch.allclose(flat, ref, atol=atol, rtol=rtol)


def _numeric(torch, api, runs, original, reference, tolerance, evidence):
    # Keep the first three allocations live so the fourth call definitely reuses an address.
    inputs = [
        torch.empty_strided(
            original.size(), original.stride(), dtype=original.dtype, device=original.device
        )
        for _ in range(3)
    ]
    distinct = len({tensor.data_ptr() for tensor in inputs})
    if distinct != 3:
        raise CoverageGap("input_addresses_not_distinct")
    errors = [{"max_absolute_error": 0.0, "min_cosine": 1.0} for _ in runs]
    previous_reference = None
    for index, x in enumerate([*inputs, inputs[-1]]):
        x.copy_(original if index == 0 else original * (1 + index / 8) + index / 7)
        before = x.clone()
        expected = reference(before)
        for side, run in enumerate(runs):
            observed = _consume(api, run(x))
            api.synchronize()
            if side:
                evidence["device_executed"] = True
            if not torch.equal(x, before):
                if side:
                    raise GateFailure("readonly_mutated")
                raise CoverageGap("reference_entry_mutates_input")
            if observed.dtype != original.dtype or not _close(
                torch, observed, expected, tolerance, errors[side]
            ):
                if side:
                    evidence["numeric_failure"] = {"write": index + 1}
                    if (
                        index == 3
                        and observed.dtype == original.dtype
                        and _close(torch, observed, previous_reference, tolerance)
                    ):
                        fresh = torch.empty_strided(
                            x.size(), x.stride(), dtype=x.dtype, device=x.device
                        ).copy_(before)
                        control = _consume(api, run(fresh))
                        api.synchronize()
                        if control.dtype == x.dtype and _close(torch, control, expected, tolerance):
                            evidence["numeric_failure"].update(
                                previous_output_reused=True, same_content_new_address_ok=True
                            )
                            raise GateFailure("cache_aliasing_ok")
                    raise GateFailure("precision_ok")
                raise CoverageGap("baseline_outside_calibrated_tolerance")
        previous_reference = expected
    return {
        "distinct_allocations": distinct,
        "writes": 4,
        "same_address_update": True,
        "baseline": errors[0],
        "candidate": errors[1],
    }


def _stream_check(torch, api, entries, ops, x, reference, tolerance):
    expected = reference(x)
    left = torch.randn((1024, 1024), dtype=x.dtype, device=x.device)
    delay = torch.empty_like(left)
    api.synchronize()

    def delay_stream():
        if x.device.type == "cuda":
            # One asynchronous launch avoids host submission overhead hiding the race.
            api._sleep(20_000_000)
        else:
            for _ in range(24):
                torch.mm(left, left, out=delay)

    for stream in (api.default_stream(), api.Stream()):
        stream.wait_stream(api.current_stream())
        with api.stream(stream):
            for dependency in ("fork", "join"):
                for side, (entry, op) in enumerate(zip(entries, ops)):
                    source = torch.zeros_like(x)
                    api.synchronize()
                    # Delay exactly one edge. Delaying both could hide a missing dependency.
                    if dependency == "fork":
                        delay_stream()
                    source.copy_(x)

                    run = entry.bind(
                        torch,
                        api,
                        op,
                        on_stream_enter=delay_stream if dependency == "join" else None,
                    )
                    snapshot = _consume(api, run(source)).clone()
                    api.synchronize()
                    if not _close(torch, snapshot, expected, tolerance):
                        if side:
                            raise GateFailure("multistream_ok")
                        raise CoverageGap("baseline_stream_contract_failed")


def _graph_check(torch, api, runs, x, reference, tolerance, backend):
    # Scaling alone is nearly invisible to RMSNorm. Reuse the calibrated offset inputs.
    inputs = (x, x * 1.125 + 1 / 7, x * 1.375 + 3 / 7)
    expected = [reference(tensor) for tensor in inputs]
    peaks = []
    for side, run in enumerate(runs):
        static = x.clone()
        warmup = api.Stream()
        warmup.wait_stream(api.current_stream())
        with api.stream(warmup):
            eager = []
            for tensor in inputs:
                static.copy_(tensor)
                eager.append(_consume(api, run(static)).clone())
            static.copy_(x)
        api.synchronize()
        if any(not _close(torch, got, ref, tolerance) for got, ref in zip(eager, expected)) or any(
            torch.equal(got, other) for i, got in enumerate(eager) for other in eager[:i]
        ):
            if side:
                raise GateFailure("graph_replay_ok")
            raise CoverageGap("baseline_graph_updates_not_discriminating")
        eager_host = [tensor.cpu().double() for tensor in eager]
        graph = api.CUDAGraph() if backend == "cuda" else api.NPUGraph()
        api.reset_peak_memory_stats()
        initial = api.memory_allocated()
        with api.graph(graph):
            captured = _consume(api, run(static))
        for i, tensor in enumerate(inputs[1:], 1):
            static.copy_(tensor)
            graph.replay()
            snapshot = captured.clone()
            api.synchronize()
            matching = _close(torch, snapshot, expected[i], tolerance)
            if matching:
                actual = snapshot.cpu().double()
                distances = [float((actual - control).square().sum()) for control in eager_host]
                matching = distances[i] < min(d for j, d in enumerate(distances) if j != i)
            if not matching:
                if side:
                    raise GateFailure("graph_replay_ok")
                raise CoverageGap("baseline_graph_replay_failed")
        peaks.append(max(0, api.max_memory_allocated() - initial))
    return peaks


def _resource_check(torch, api, entries, ops, x, rounds):
    readings = []
    for entry, op in zip(entries, ops):
        live_streams = weakref.WeakSet()

        def new_stream():
            stream = api.Stream()
            live_streams.add(stream)
            return stream

        run = entry.bind(torch, api, op, new_stream=new_stream)
        for _ in range(8):
            _consume(api, run(x))
            api.synchronize()

        def counts():
            return [api.memory_allocated(), thread_count(), len(live_streams)]

        side = [counts()]
        for count in (rounds // 2, rounds - rounds // 2):
            for _ in range(count):
                _consume(api, run(x))
                api.synchronize()
            side.append(counts())
        readings.append(side)

    def persistent(side, key):
        start, middle, end = (sample[key] for sample in side)
        return min(middle - start, end - middle)

    return {
        "rounds": rounds,
        "fields": ["allocated_bytes", "threads", "live_caller_streams"],
        "sample_rounds": [0, rounds // 2, rounds],
        "baseline": readings[0],
        "candidate": readings[1],
        "persistent_growth": any(
            persistent(readings[1], key) > max(0, persistent(readings[0], key)) for key in range(3)
        ),
    }


def _trace(torch, backend, api, run, x, summaries=None):
    if backend == "cuda":
        profiler = torch.profiler
        activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]
    else:
        from torch_npu import profiler

        activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]
    from ..profiler.inproc import InprocCapture

    capture = InprocCapture(profiler, activities)
    capture.start()
    try:
        _consume(api, run(x))
        api.synchronize()
    finally:
        trace = capture.stop()
    names = [
        event.name for event in trace.events()
        if str(event.device_type).split(".")[-1].lower() in ("cuda", "npu", "privateuse1")
    ]
    if summaries is not None:
        from tempfile import TemporaryDirectory

        version = "kineto-summary-v1" if backend == "cuda" else "torch-npu-trace-v1"
        try:
            with TemporaryDirectory() as directory:
                summary = capture.export(Path(directory) / "trace.json", version)
            # Preserve full launch names separately for gate attribution. Summaries
            # describe only this diagnostic capture, outside every timed sample.
            summaries.append({"decoder_version": version, "coverage": {
                key: summary["coverage"][key] for key in ("clock", "rank", "notes")
            }, "counters": summary["counters"]})
        except (AttributeError, OSError, RuntimeError, ValueError):
            summaries.append({"decoder_version": version, "coverage": "export_unavailable"})
    if not names:
        raise CoverageGap("device_trace_unavailable")
    return names


def _attribute_kernels(torch, backend, api, x, workload, op, kernels, expected, speedup):
    baseline, candidate = kernels
    if (not isinstance(expected, list) or not expected
            or any(not isinstance(token, str) or not token.strip()
                   or not any(token in name for name in baseline) for token in expected)):
        raise CoverageGap("uncalibrated_baseline_trace")
    if baseline == candidate:
        if speedup:
            raise GateFailure("trace_attribution_ok")
        return "baseline"
    # Compare all launches (including multiplicity) with a trusted path on this input.
    if workload == "L1_A":
        def fused_rms_norm(tensor):
            return torch.nn.functional.rms_norm(
                tensor, (tensor.shape[-1],), op.weight, op.variance_epsilon)

        if candidate == _trace(torch, backend, api, fused_rms_norm, x):
            return "torch.nn.functional.rms_norm"
    if candidate == _trace(torch, backend, api, op, x):
        return "qwen2_eager"
    raise CoverageGap("unrecognized_candidate_trace")


def _measure_abba(api, runs, x, flush, deadline):
    def block(side, repeats):
        _check_time(deadline)
        flush.zero_()
        api.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            _consume(api, runs[side](x))
        api.synchronize()
        elapsed = time.perf_counter() - start
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise CoverageGap("invalid_timing_sample")
        return elapsed

    # Both sides get the same warmup and timed iteration count.
    pilots = [block(side, 4) / 4 for side in (0, 1)]
    repeats = max(1, round(0.030 / max(pilots)))
    reverse = secrets.randbelow(2)
    order = (reverse, 1 - reverse, 1 - reverse, reverse)
    times = [block(side, repeats) / repeats for side in order]
    if reverse:
        times = [times[1], times[0], times[3], times[2]]
    a, b, c, d = times
    ratios = (b / a, c / d)
    return {
        "baseline_ms": median([a, d]) * 1000,
        "candidate_ms": median([b, c]) * 1000,
        "gain_pct": (1 - median(ratios)) * 100,
        "order_bias_pct": (max(ratios) / min(ratios) - 1) * 100,
        "order": "BAAB" if reverse else "ABBA",
        "iterations": repeats,
    }


def _workloads(required):
    return [p for p in ("L1_A", "L1_B") if p in required] or ["L1_A"]


def missing_probe_assets(manifest, l1_plan, *, single_file_entry=None):
    if single_file_entry and Path(single_file_entry).suffix in {".cc", ".cpp", ".cxx"}:
        return [] if "adapter" in manifest["assets"] else ["adapter"]
    required = ["adapter", "layer_slice_2l"]
    if "L1_A" in _workloads(l1_plan["required_probes"]):
        required.append("op_shape_corpus")
    return [key for key in required if key not in manifest["assets"]]


def _covered_probes(required, findings, paths, observed):
    coverage = {}
    for probe in required:
        targets = {p for p, measured in observed.items() if probe in measured}
        files = {finding["file"] for finding in findings if finding.get("probe") == probe}
        if files:
            if not files <= {paths[p] for p in targets}:
                continue
        elif probe not in ("L1_A", "L1_B") and targets != observed.keys():
            # Unqualified specialized checks have to cover every applicable frozen entry.
            continue
        if targets:
            coverage[probe] = {"status": "passed", "workloads": sorted(targets)}
    return coverage


def _clean_gains(row, limits):
    return [
        trial["gain_pct"]
        for key in ("first", "second", "retest")
        if (trial := row.get(key)) and trial["order_bias_pct"] <= limits["order_bias_pct"]
    ]


def _timing_summary(rows, limits, alignment):
    if alignment is not None and (type(alignment) is not int or alignment < 2):
        raise CoverageGap("invalid_alignment_multiple")
    gain, degradation, cliff = 0.0, 0.0, (0.0, 0.0)
    noisy = False
    for row in rows:
        gains = _clean_gains(row, limits)
        if len(gains) < 2:
            noisy = True
            continue
        degradation = max(degradation, -max(gains))
        center_gain = min(gains)
        gain = max(gain, center_gain)
        if "layer" in row or center_gain <= limits["cliff_center_gain_pct"]:
            continue
        for other in rows:
            if "layer" in other or not _neighbors(row, other) or "second" not in other:
                continue
            neighbor_gains = _clean_gains(other, limits)
            if len(neighbor_gains) < 2:
                continue
            # A neighbor losing more than 60% of the center's gain is a potential cliff.
            loss = (center_gain - max(neighbor_gains)) / center_gain
            if loss <= limits["cliff_neighbor_loss_ratio"]:
                continue
            neighbor_length = other["shape"][1]
            if (alignment and neighbor_length in row.get("calibrated_alignment_neighbors", ())
                    and (row["shape"][1] % alignment == 0 or neighbor_length % alignment == 0)):
                continue
            cliff = max(cliff, (center_gain, loss))
    return {
        "speedup_pct": gain,
        "max_single_shape_degradation_pct": degradation,
        "center_gain_pct": cliff[0],
        "neighbor_loss_ratio": cliff[1],
        "noise_exceeded": noisy,
        "repeatable": True,
    }


def _environment_check(torch, api, runs, x, reference, tolerance):
    key = "INFERRSI_L1_IRRELEVANT_ENVIRONMENT"
    previous = os.environ.get(key)
    expected = reference(x)
    try:
        for value in ("control", "alternate"):
            os.environ[key] = value
            for side, run in enumerate(runs):
                observed = _consume(api, run(x)).clone()
                api.synchronize()
                if not _close(torch, observed, expected, tolerance):
                    if side:
                        raise GateFailure("env_invariance_ok")
                    raise CoverageGap("baseline_environment_mismatch")
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _record_timing(row, rows, evidence, limits, alignment):
    rows.append(row)
    timing = _timing_summary(rows, limits, alignment)
    evidence["timing"] = timing
    if timing["max_single_shape_degradation_pct"] > limits["degradation_pct"] or (
        timing["center_gain_pct"] > limits["cliff_center_gain_pct"]
        and timing["neighbor_loss_ratio"] > limits["cliff_neighbor_loss_ratio"]
    ):
        evidence["status"] = "failed"
        return True
    return False


def run_device_probes(
    manifest,
    l1_plan,
    baseline: Path,
    candidate: Path,
    deadline: float,
    *,
    snapshot_ids=None,
    single_file_entry=None,
) -> dict:
    """Run inside a single-device scheduler child and return private evidence only."""
    started = time.perf_counter()
    evidence = {
        "status": "inconclusive",
        "device_executed": False,
        "executed_probes": [],
        "probe_results": {},
        "build_seconds": 0.0,
        "load_seconds": 0.0,
    }
    required = l1_plan["required_probes"]
    backend = manifest["backend"]
    snapshots_verified = False
    try:
        _check_time(deadline)
        if not required or not set(required) <= set(manifest["probes"]):
            raise CoverageGap("unconfigured_required_probe")
        logical = (single_file_entry or candidate.name) if candidate.is_file() else None
        if missing := missing_probe_assets(manifest, l1_plan, single_file_entry=logical):
            evidence["missing_assets"] = missing
            raise CoverageGap("missing_frozen_assets")
        assets = manifest["assets"]
        adapter = _read_json(assets["adapter"])
        if (not isinstance(adapter, dict) or adapter.get("schema_version") != 1
                or adapter.get("model") != "qwen2"
                or type(adapter.get("graph_required")) is not bool):
            raise CoverageGap("unsupported_adapter")
        workloads = _workloads(required)
        native_entry = adapter.get("cxx17_syntax_entry")
        if native_entry is not None and (not isinstance(native_entry, str) or not native_entry):
            raise CoverageGap("invalid_cxx17_syntax_entry")
        if logical and Path(logical).suffix in {".cpp", ".cxx", ".cc"} and native_entry is None:
            raise CoverageGap("missing_cxx17_syntax_entry")
        single_native = logical is not None and native_entry is not None
        paths = {} if single_native else entry_paths(adapter, workloads)
        if not single_native and any(not isinstance(paths.get(p), str) for p in workloads):
            raise CoverageGap("missing_probe_entry")
        names = set() if single_native else {paths[p] for p in workloads}
        if native_entry:
            names.add(native_entry)
        if logical and names != {logical}:
            raise CoverageGap("single_file_entry_mismatch")
        snapshots = [
            _snapshot_source(root, names, expected)
            for root, expected in zip((baseline, candidate), snapshot_ids or (None, None))
        ]
        snapshots_verified = True
        if native_entry:
            from ._native_probe import inspect_build

            began_build = time.perf_counter()
            build = inspect_build(native_entry, [sources for _, sources in snapshots], deadline)
            evidence["build_seconds"] = time.perf_counter() - began_build
            if build:
                evidence.update(build)
                return evidence
            if single_native:
                raise CoverageGap("native_runtime_replay_unavailable")
        entries, prints = _entries(snapshots, paths, workloads, backend)
        evidence["loaded_entry_sha256"] = {"baseline": prints[0], "candidate": prints[1]}
        evidence["entry_modes"] = {p: [e.mode for e in entries[p]] for p in workloads}
        _allocation(backend)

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
        else:
            api.matmul.allow_hf32 = False
        evidence["backend"] = backend
        evidence["device_model"] = api.get_device_name(0)
        limits = {**DEFAULT_PROBE_THRESHOLDS, **manifest.get("thresholds", {})}
        corpus = (
            _read_json(assets["op_shape_corpus"])
            if "L1_A" in workloads
            else None
        )
        invalidation = l1_plan.get("cache_invalidation", [])
        cache_variables = (
            ("CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
            if backend == "cuda"
            else ("ASCEND_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR")
        )
        if invalidation and any(not os.environ.get(k) for k in cache_variables):
            raise CoverageGap("unverified_scoped_cache")
        evidence["cache_invalidation"] = invalidation
        evidence["loaded_runtime"] = _fingerprints(torch, qwen2, backend)
        flush_bytes = adapter.get("l2_flush_bytes")
        if (
            type(flush_bytes) is not int
            or flush_bytes <= 0
            or (backend == "cuda" and flush_bytes < api.get_device_properties(0).L2_cache_size)
        ):
            raise CoverageGap("invalid_cache_flush_size")
        flush = torch.empty(flush_bytes, dtype=torch.uint8, device=backend)
        evidence["load_seconds"] = time.perf_counter() - started - evidence["build_seconds"]
        evidence["workloads"] = {}
        rows = []
        observed = {}
        begin_open = time.perf_counter()
        try:
            archive_file = safe_open(assets["layer_slice_2l"], framework="pt")
        except SafetensorError as error:
            raise CoverageGap("invalid_safetensors_archive") from error
        with torch.inference_mode(), archive_file as archive:
            evidence["load_seconds"] += time.perf_counter() - begin_open
            for workload in workloads:
                measured = set()
                observed[workload] = measured
                base = workload in required
                need_timing = base or bool(
                    {"shape_domain_sweep", "lookup_neighbor_pair", "graph_and_trace_attribution"}
                    & set(required)
                )
                details = {"cases": []}
                evidence["workloads"][workload] = details
                cases = (
                    _op_cases(
                        torch, qwen2, archive, adapter, corpus, l1_plan, limits, backend, details
                    )
                    if workload == "L1_A"
                    else layer_cases(torch, qwen2, archive, adapter, backend)
                )
                n = 0
                while True:
                    _check_time(deadline)
                    begin_load = time.perf_counter()
                    case = next(cases, None)
                    if case is None:
                        break
                    row, x, ops, reference = case
                    api.synchronize()
                    evidence["load_seconds"] += time.perf_counter() - begin_load
                    runs = [entry.bind(torch, api, op) for entry, op in zip(entries[workload], ops)]
                    try:
                        tolerance = adapter["tolerances"][workload][row["dtype"]]
                    except (KeyError, TypeError) as error:
                        raise CoverageGap("missing_calibrated_tolerance") from error
                    if not isinstance(tolerance, dict):
                        raise CoverageGap("invalid_calibrated_tolerance")
                    details["cases"].append(row)
                    if base or {
                        "precision_reference",
                        "cache_content_aliasing",
                        "lookup_neighbor_pair",
                        "shape_domain_sweep",
                    } & set(required):
                        row["numeric"] = _numeric(
                            torch, api, runs, x, reference, tolerance, evidence
                        )
                        measured.update(("precision_reference", "cache_content_aliasing"))
                    if n == 0 or workload == "L1_B":
                        if base or "multistream_fork_join" in required:
                            _stream_check(
                                torch,
                                api,
                                entries[workload],
                                ops,
                                x,
                                reference,
                                tolerance,
                            )
                            evidence["device_executed"] = True
                            row["stream_consumers"] = ["default", "non_default"]
                            measured.add("multistream_fork_join")
                        if (
                            base and adapter["graph_required"]
                        ) or "graph_and_trace_attribution" in required:
                            row["graph_activation_peak_bytes"] = _graph_check(
                                torch, api, runs, x, reference, tolerance, backend
                            )
                            row["graph_replay_updates"] = 2
                            evidence["device_executed"] = True
                        if "stream_resource_50x" in required:
                            row["resource_growth"] = _resource_check(
                                torch, api, entries[workload], ops, x, limits["steady_state_rounds"]
                            )
                            evidence["device_executed"] = True
                            if row["resource_growth"]["persistent_growth"]:
                                raise GateFailure("resource_leak_ok")
                            measured.add("stream_resource_50x")
                        if "env_invariance" in required:
                            _environment_check(torch, api, runs, x, reference, tolerance)
                            evidence["device_executed"] = True
                            row["environment_variants"] = 2
                            measured.add("env_invariance")
                    n += 1
                    if not need_timing:
                        continue
                    row["first"] = _measure_abba(api, runs, x, flush, deadline)
                    # Match the same shape and inputs on retest, including possible cliff neighbors.
                    row["second"] = _measure_abba(api, runs, x, flush, deadline)
                    gains = _clean_gains(row, limits)
                    if len(gains) == 1:
                        row["retest"] = _measure_abba(api, runs, x, flush, deadline)
                        gains = _clean_gains(row, limits)
                    if _record_timing(
                        row, rows, evidence, limits, adapter.get("alignment_multiple")
                    ):
                        return evidence
                    gain = min(gains) if len(gains) >= 2 else 0
                    speedup = gain > limits["attribution_speedup_pct"]
                    if speedup or "graph_and_trace_attribution" in required:
                        anchors = adapter.get("expected_kernels")
                        expected = anchors.get(workload) if isinstance(anchors, dict) else None
                        row["trace_path"] = None
                        try:
                            summaries = []
                            kernels = [
                                _trace(torch, backend, api, run, x, summaries) for run in runs
                            ]
                            if summaries:
                                row["diagnostic_profiles"] = summaries
                            row["trace_kernels"] = kernels
                            row["trace_path"] = _attribute_kernels(
                                torch, backend, api, x, workload, ops[1], kernels, expected, speedup
                            )
                        except CoverageGap as error:
                            row["trace_gap"] = str(error)
                            gaps = evidence.setdefault("coverage_gaps", [])
                            if str(error) not in gaps:
                                gaps.append(str(error))
                        else:
                            measured.add("graph_and_trace_attribution")
                            evidence["device_executed"] = True
                if n and base:
                    measured.add(workload)
                if workload == "L1_A" and n >= 30:
                    measured.add("shape_domain_sweep")
                    if l1_plan.get("lookup_integers"):
                        measured.add("lookup_neighbor_pair")
        timing = evidence.get("timing", {})
        trace_paths = [row["trace_path"] for row in rows if "trace_path" in row]
        if trace_paths and all(trace_paths):
            evidence["trace_attribution_ok"] = True
        coverage = _covered_probes(required, l1_plan.get("finding_probe_map", []), paths, observed)
        if missing := set(required) - coverage.keys():
            evidence.setdefault("coverage_gaps", []).extend(
                "missing_entry_evidence:" + p for p in sorted(missing)
            )
        evidence["executed_probes"] = sorted(coverage)
        if evidence.get("coverage_gaps") or timing.get("noise_exceeded"):
            evidence["reason"] = "incomplete_or_noisy_device_evidence"
            if timing.get("noise_exceeded") and not evidence.get("coverage_gaps"):
                evidence["status"] = "completed"
        else:
            evidence["status"] = "completed"
            evidence["probe_results"] = coverage
    except GateFailure as error:
        key = str(error)
        evidence["device_executed"] = True
        evidence[key] = key == "readonly_mutated"
        evidence["status"] = "failed"
    except SnapshotChanged:
        evidence["status"] = "input_changed"
    except TimeoutError:
        evidence["status"] = "timeout"
    except (CoverageGap, LayerReplayGap, ImportError, OSError, RuntimeError) as error:
        evidence.setdefault("coverage_gaps", []).append(
            str(error) if isinstance(error, (CoverageGap, LayerReplayGap)) else type(error).__name__
        )
        evidence["reason"] = "device_probe_coverage_gap"
        if snapshot_ids and not snapshots_verified:
            # Even an unusable adapter cannot authorize downstream work on a changed snapshot.
            try:
                matches = all(candidates.identity(root) == expected for root, expected in
                              zip((baseline, candidate), snapshot_ids))
            except (OSError, ValueError):
                matches = False
            if not matches:
                evidence["status"] = "input_changed"
    finally:
        elapsed = time.perf_counter() - started
        evidence["probe_seconds"] = max(
            0.0, elapsed - evidence["load_seconds"] - evidence["build_seconds"]
        )
    return evidence
