"""Eager execution, graph refusal, and topology guards for vLLM-Omni Diffusion."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...protocol import BoxError

_PARALLEL_ATTRS = (
    "data_parallel_size",
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "sequence_parallel_size",
    "ulysses_degree",
    "ring_degree",
    "cfg_parallel_size",
)


def _has_populated_entries(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, Mapping):
        return any(_has_populated_entries(item) for item in value.values())
    if isinstance(value, (set, frozenset)):
        return len(value) > 0
    if isinstance(value, (list, tuple)):
        return any(_has_populated_entries(item) for item in value)
    return True


def _has_compiled_module(pipeline: Any) -> str | None:
    if pipeline is None:
        return None
    for attr in ("transformer", "transformer_2"):
        module = getattr(pipeline, attr, None)
        if module is None:
            continue
        if hasattr(module, "_orig_mod") or type(module).__name__ == "OptimizedModule":
            return f"pipeline.{attr} is torch.compiled"
        named_modules = getattr(module, "named_modules", None)
        if callable(named_modules):
            for name, submod in named_modules():
                forward = getattr(submod, "forward", None)
                orig = getattr(submod, "_omni_original_forward", None)
                for candidate in (forward, orig):
                    if candidate is None:
                        continue
                    mod_name = type(candidate).__module__
                    cls_name = type(candidate).__name__
                    if cls_name == "OptimizedModule" or mod_name.startswith("torch._dynamo"):
                        return f"pipeline.{attr}.{name} holds a compiled forward"
    return None


def detect_diffusion_graph_mode(worker: Any) -> str | None:
    """Return a refusal reason if any graph/compile mode is active on the diffusion worker."""
    od_config = getattr(worker, "od_config", None)
    if od_config is None:
        return "missing od_config"
    if not bool(getattr(od_config, "enforce_eager", False)):
        return "enforce_eager is false"
    if bool(getattr(od_config, "diffusion_use_graph", False)):
        return "diffusion_use_graph is enabled"
    if bool(getattr(od_config, "enable_cuda_graph", False)):
        return "enable_cuda_graph is enabled"
    if bool(getattr(od_config, "step_execution", False)):
        return "step_execution is enabled outside the request-mode eager pilot"

    runner = getattr(worker, "model_runner", None)
    for attr in ("graph_runner", "denoise_graph_runner", "aclgraph_runner", "cudagraph_runner"):
        graph_runner = getattr(runner, attr, None)
        if graph_runner is not None and (
            _has_populated_entries(getattr(graph_runner, "graphs", None))
            or _has_populated_entries(getattr(graph_runner, "_graphs", None))
        ):
            return f"model_runner.{attr} holds active captured graphs"

    pipeline = getattr(runner, "pipeline", None)
    compiled = _has_compiled_module(pipeline)
    if compiled is not None:
        return compiled
    if pipeline is not None and bool(getattr(pipeline, "enable_cuda_graph_decode", False)):
        return "pipeline.enable_cuda_graph_decode is enabled"
    return None


def validate_eager_diffusion_worker(
    worker: Any,
    *,
    expected_stage_id: int = 0,
    expected_num_gpus: int = 1,
    visible_device_count: int | None = None,
    expected_device_prefix: str = "npu",
) -> None:
    """Fail closed with ``restart_required`` unless worker matches eager pilot scope."""
    od_config = getattr(worker, "od_config", None)
    if od_config is None:
        raise BoxError("restart_required", "diffusion worker is missing od_config")

    actual_stage = getattr(worker, "stage_id", getattr(od_config, "stage_id", 0))
    if actual_stage != expected_stage_id:
        raise BoxError(
            "restart_required",
            f"diffusion worker stage_id {actual_stage} differs from expected {expected_stage_id}",
        )

    num_gpus = getattr(od_config, "num_gpus", None)
    if num_gpus != expected_num_gpus:
        raise BoxError(
            "restart_required",
            f"diffusion worker num_gpus {num_gpus} differs from expected {expected_num_gpus}",
        )

    if expected_num_gpus != 1:
        raise BoxError(
            "restart_required",
            "eager diffusion pilot admits single-device num_gpus=1 only",
        )

    parallel = getattr(od_config, "parallel_config", None)
    if parallel is not None:
        for attr in _PARALLEL_ATTRS:
            value = getattr(parallel, attr, 1)
            if value is not None and value != 1:
                raise BoxError(
                    "restart_required",
                    f"eager diffusion pilot requires {attr}=1, got {value}",
                )

    device = getattr(worker, "device", None)
    device_type = getattr(device, "type", None) or str(device).split(":", 1)[0]
    if device_type != expected_device_prefix:
        raise BoxError(
            "restart_required",
            f"diffusion worker device {device!r} != expected {expected_device_prefix!r}",
        )

    if visible_device_count is not None and visible_device_count < expected_num_gpus:
        raise BoxError(
            "restart_required",
            f"visible devices ({visible_device_count}) fewer than num_gpus ({expected_num_gpus})",
        )

    reason = detect_diffusion_graph_mode(worker)
    if reason is not None:
        raise BoxError("restart_required", f"eager diffusion guard refused worker: {reason}")
