"""Compare tensor operations with optional isolated observations of a concrete layout."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass

from ... import artifact_sandbox
from . import _graph_worker
from ._graph_worker import _COSTS
from ._sandbox import DriverError, dependency_tree, endpoint
from .contracts import OpDeltaOverlay, graph_cliffs, normalize_dtype
from .genz_adapter import dtype_bytes as activation_bytes

_ACTIVATIONS = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
_INPUT_DTYPES = {
    *_ACTIVATIONS.values(),
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "bool",
}


@dataclass(frozen=True)
class GraphDiffReport:
    overlay: OpDeltaOverlay
    tier: str
    advice: str
    reason: str
    analysis_mode: str = "static_ast"
    conditional_ops: tuple[str, ...] = ()
    fallback_reason: str | None = None


def validate_trace(config):
    if not isinstance(config, dict) or config.keys() - {"site_packages", "inputs"}:
        raise ValueError("Invalid FakeTensor configuration")
    dependency_tree(config.get("site_packages"))
    inputs = config.get("inputs", [])
    if not isinstance(inputs, list):
        raise ValueError("Expected positional FakeTensor inputs")
    for arg in inputs:
        if isinstance(arg, (bool, int, float, str)) or arg is None:
            continue
        if not isinstance(arg, dict) or arg.keys() - {"shape", "stride", "dtype"}:
            raise ValueError("Invalid FakeTensor input")
        if "dtype" in arg and (
            not isinstance(arg["dtype"], str) or arg["dtype"] not in _INPUT_DTYPES
        ):
            raise ValueError("Invalid FakeTensor dtype")
        shape, stride = arg.get("shape"), arg.get("stride", [])
        if (
            not isinstance(shape, list)
            or not isinstance(stride, list)
            or ("stride" in arg and len(stride) != len(shape))
            or any(type(n) is not int or n < 0 for n in shape + stride)
        ):
            raise ValueError("Invalid FakeTensor shape or stride")


def _trace_pair(config, sources, job, deadline):
    """Never share interpreter state between the two submitted functions."""
    site = dependency_tree(config["site_packages"], ("torch",))
    with ExitStack() as stack:
        workers = [
            stack.enter_context(
                endpoint(
                    deadline,
                    site=site,
                    driver="_fake_trace_worker.py",
                    helpers=("_graph_worker.py",),
                )
            )
            for _ in sources
        ]
        results = []
        for worker, source in zip(workers, sources):
            worker.ready(deadline)
            (worker.work / "model.py").write_text(source, encoding="utf-8")
            data = worker.exchange(job, deadline)
            if not isinstance(data, dict) or any(type(v) is not bool for v in data.values()):
                raise DriverError
            results.append(data)
        return results


def _edits(delta):
    ops = delta.copy()
    edits = {}
    for fused, first, second, name in (
        ("silu_and_mul", "silu", "mul", "split_silu"),
        ("fused_add_rms_norm", "add", "rms_norm", "split_norm"),
    ):
        if count := -ops.pop(fused, 0):
            edits[name] = count
            ops[first] -= count
            ops[second] -= count
    for key in ("item", "synchronize", "clone", "copy_", "contiguous", "graph_break"):
        if count := ops.pop(key, 0):
            edits["copy_into" if key == "copy_" else key] = count
    return {} if any(ops.values()) else edits


def _changed_ops(args, deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError
    if deadline is None or sum(map(len, args[:2])) <= 4096:
        return _graph_worker.changed_ops(*args)
    # ast.parse cannot be interrupted in process. Bound large files by the same round deadline.
    payload = json.dumps(args, ensure_ascii=False).encode()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", _graph_worker.__file__],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=remaining,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("GPU graph analysis failed") from exc
    return json.loads(result.stdout)


def diff_graph_sources(
    parent_source,
    candidate_source,
    *,
    hidden_size=4096,
    num_tokens=1024,
    dtype_bytes=2,
    activation_dtype=None,
    entrypoint=None,
    contiguous_is_noop=False,
    fake_tensor=None,
    deadline=None,
):
    if activation_dtype is not None:
        activation_dtype = normalize_dtype(activation_dtype)
        if activation_dtype not in _ACTIVATIONS:
            raise ValueError("Unsupported activation dtype")
        dtype_bytes = activation_bytes(activation_dtype)
    if min(num_tokens, hidden_size, dtype_bytes) <= 0:
        raise ValueError("Expected positive tensor dimensions")
    if fake_tensor is not None:
        validate_trace(fake_tensor)
    args = (parent_source, candidate_source, entrypoint, contiguous_is_noop)
    changes = _changed_ops(args, deadline)
    if "error" in changes:
        return GraphDiffReport(OpDeltaOverlay(), "unclassified", "unknown", changes["error"])
    traces, fallback = None, None
    if fake_tensor is not None and changes["trace_entry"]:
        dtype = activation_dtype or ("fp32" if dtype_bytes == 4 else "fp16")
        job = dict(
            entrypoint=changes["trace_entry"],
            dtype=_ACTIVATIONS[dtype],
            inputs=fake_tensor.get("inputs", [{"shape": [num_tokens, hidden_size]}]),
        )
        now = time.monotonic()
        # Preserve enough time to merge observations and price the static fallback.
        stop = now + (min(15.0, (deadline - now) * 0.75) if deadline is not None else 15.0)
        try:
            traces = _trace_pair(fake_tensor, (parent_source, candidate_source), job, stop)
        except TimeoutError:
            fallback = "trace_timeout"
        except artifact_sandbox.SandboxUnavailable:
            fallback = "cpu_isolation_unavailable"
        except (OSError, DriverError):
            fallback = "driver_incompatible"
        else:
            changes = _changed_ops((*args, traces), deadline)
    delta = Counter(changes["delta"])
    risks = changes["risks"]
    traffic = sum(delta[k] * v[0] for k, v in _COSTS.items()) * hidden_size * dtype_bytes
    flops = sum(delta[k] * v[1] for k, v in _COSTS.items()) * hidden_size
    launches = sum(delta[k] for k in _COSTS)
    syncs = sum(delta[k] for k in ("cpu", "numpy", "tolist", "item", "synchronize"))
    breaks = delta["graph_break"]
    cliffs = graph_cliffs(syncs, breaks)
    overlay = OpDeltaOverlay(
        source="graph_diff",
        layer_edits=_edits(delta),
        reference_tokens=num_tokens,
        delta_bytes_per_token=traffic,
        delta_flops_per_token=flops,
        delta_bytes_per_layer=traffic * num_tokens,
        delta_flops_per_layer=flops * num_tokens,
        delta_kernel_launches_per_layer=launches,
        delta_host_syncs_per_step=syncs,
        delta_graph_breaks_per_step=breaks,
        cliff_reasons=cliffs,
        features={key: count for key, count in delta.items() if count},
    )

    def report(tier, advice, reason):
        return GraphDiffReport(
            overlay,
            tier,
            advice,
            reason,
            "fake_tensor" if traces else "static_ast",
            tuple(risks),
            fallback,
        )

    if cliffs:
        return report("tier_a_cliff", "regression", ",".join(cliffs))
    if risks:
        return report("tier_a_risk", "unknown", "conditional_graph_hazard")
    changes = [x for x in (traffic, flops, launches, syncs, breaks) if x]
    if not changes or min(changes) < 0 < max(changes):
        reason = "subtle_or_mixed_graph_tradeoff" if changes else "no_measurable_graph_delta"
        return report("tier_c_microarch", "unknown", reason)
    advice = "improvement" if max(changes) < 0 else "regression"
    return report("tier_b_coarse", advice, "graph_delta")
