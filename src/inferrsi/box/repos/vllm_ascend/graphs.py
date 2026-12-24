"""Eager execution and topology guards for vLLM-Ascend."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...protocol import BoxError

_SINGLE_CORE_PARALLEL_ATTRS = (
    "pipeline_parallel_size",
    "data_parallel_size",
    "prefill_context_parallel_size",
    "decode_context_parallel_size",
)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_none_mode(value: Any) -> bool:
    if value is None:
        return True
    if type(value) is int:
        return value == 0
    if isinstance(value, str):
        return value.strip().upper() == "NONE"
    enum_name = getattr(value, "name", None)
    if isinstance(enum_name, str) and enum_name.upper() == "NONE":
        return True
    enum_value = getattr(value, "value", None)
    if type(enum_value) is int and enum_value == 0:
        return True
    if isinstance(enum_value, str) and enum_value.strip().upper() == "NONE":
        return True
    return False


def _has_populated_entries(value: Any) -> bool:
    """Return True only when a graph cache container holds at least one captured entry."""
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, Mapping):
        return any(_has_populated_entries(item) for item in value.values())
    if isinstance(value, (set, frozenset)):
        return len(value) > 0
    if isinstance(value, (list, tuple)):
        return any(_has_populated_entries(item) for item in value)
    return True


def detect_graph_mode(worker: Any, *, ascend_config: Any = None) -> str | None:
    """Return a refusal reason if any graph/compilation path is enabled, else ``None``.

    Pure eager is admitted when:
    - ``enforce_eager=True`` with no conflicting graph/compilation flags or captured caches, OR
    - ``enforce_eager=False`` with explicit ``compilation_mode=NONE``, ``cudagraph_mode=NONE``,
      ``xlite`` disabled, and no active captured graph caches.

    A standalone ``ascend_compilation_config.enable_npugraph_ex`` declaration is
    accepted under compilation mode NONE. Static kernels are refused because they
    can change the worker's shutdown behavior even without active compilation.
    """
    vllm_config = getattr(worker, "vllm_config", None)
    if vllm_config is None:
        return "missing vllm_config"
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return "missing model_config"
    enforce_eager = bool(getattr(model_config, "enforce_eager", False))

    compilation = getattr(vllm_config, "compilation_config", None)
    comp_mode = _get_field(compilation, "mode", None) if compilation is not None else None
    cg_mode = _get_field(compilation, "cudagraph_mode", None) if compilation is not None else None

    if comp_mode is not None and not _is_none_mode(comp_mode):
        return f"compilation mode is active ({comp_mode})"
    if cg_mode is not None and not _is_none_mode(cg_mode):
        return f"cudagraph mode is active ({cg_mode})"
    if not enforce_eager:
        if compilation is None or comp_mode is None or cg_mode is None:
            return "enforce_eager is false without explicit NONE compilation and cudagraph modes"

    alternate = _alternate_graph_mode(vllm_config, ascend_config)
    if alternate is not None:
        return alternate

    runner = getattr(worker, "model_runner", None)
    graph_manager = getattr(runner, "cudagraph_manager", None)
    if graph_manager is not None:
        mgr_mode = getattr(graph_manager, "cudagraph_mode", None)
        if mgr_mode is not None and not _is_none_mode(mgr_mode):
            return f"cudagraph_manager has active mode ({mgr_mode})"
        if _has_populated_entries(getattr(graph_manager, "graphs", None)):
            return "cudagraph_manager holds active captured graphs"

    for attr in ("aclgraph_dispatcher", "cudagraph_dispatcher"):
        dispatcher = getattr(runner, attr, None)
        if dispatcher is not None and (
            _has_populated_entries(getattr(dispatcher, "graphs", None))
            or _has_populated_entries(getattr(dispatcher, "cudagraph_keys", None))
        ):
            return f"{attr} holds active captured graphs"

    for attr in ("graph_runners", "graphs"):
        cache = getattr(runner, attr, None)
        if _has_populated_entries(cache):
            return f"model_runner.{attr} holds active captured graphs"

    speculator = getattr(runner, "speculator", None)
    if speculator is not None:
        for attr in (
            "cudagraph_manager",
            "prefill_cudagraph_manager",
            "decode_cudagraph_manager",
            "query_cudagraph_manager",
        ):
            spec_manager = getattr(speculator, attr, None)
            if spec_manager is not None and (
                bool(getattr(spec_manager, "_graphs_captured", False))
                or _has_populated_entries(getattr(spec_manager, "graphs", None))
            ):
                return f"speculator.{attr} holds active captured graphs"

    return None


def _alternate_graph_mode(vllm_config, ascend_config):
    additional = getattr(vllm_config, "additional_config", None) or {}
    if isinstance(additional, Mapping):
        xlite_additional = additional.get("xlite_graph_config")
        if isinstance(xlite_additional, Mapping) and bool(xlite_additional.get("enabled", False)):
            return "xlite_graph_config is enabled in additional_config"
        compilation = additional.get("ascend_compilation_config")
        if _get_field(compilation, "enable_static_kernel", False):
            return "enable_static_kernel is enabled in additional_config"
    if ascend_config is not None:
        xlite_cfg = getattr(ascend_config, "xlite_graph_config", None)
        if bool(getattr(xlite_cfg, "enabled", False)):
            return "xlite_graph_config is enabled"
        compilation = getattr(ascend_config, "ascend_compilation_config", None)
        if _get_field(compilation, "enable_static_kernel", False):
            return "enable_static_kernel is enabled"
    return None


def validate_eager_worker(
    worker: Any,
    *,
    ascend_config: Any = None,
    visible_device_count: int | None = None,
    expected_tp: int = 1,
    expert_parallel: bool = False,
    ep_world_size: int | None = None,
    allow_graph: bool = False,
    pd_role: str | None = None,
) -> None:
    """Admit eager execution under one EngineCore and its declared worker ranks."""
    rank = getattr(worker, "rank", None)
    if type(rank) is not int or not 0 <= rank < expected_tp:
        raise BoxError("restart_required", "worker rank is outside the declared topology")
    device = getattr(worker, "device", None)
    if getattr(device, "type", None) != "npu":
        raise BoxError("restart_required", "worker must use an NPU device")
    if visible_device_count is not None and visible_device_count != expected_tp:
        raise BoxError("restart_required", "visible NPU count differs from the declared topology")
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        raise BoxError("restart_required", "worker has no active model_runner")

    vllm_config = getattr(worker, "vllm_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    if vllm_config is None or parallel is None:
        raise BoxError("restart_required", "worker is missing vllm_config or parallel_config")

    if (
        getattr(parallel, "tensor_parallel_size", None) != expected_tp
        or getattr(parallel, "world_size", expected_tp) != expected_tp
    ):
        raise BoxError("restart_required", "tensor parallel topology differs from the declaration")
    for name in _SINGLE_CORE_PARALLEL_ATTRS:
        default = 1 if name != "pipeline_parallel_size" else None
        if getattr(parallel, name, default) != 1:
            raise BoxError("restart_required", f"unsupported eager topology: {name} != 1")
    if bool(getattr(parallel, "enable_expert_parallel", False)) is not expert_parallel:
        raise BoxError("restart_required", "expert parallelism differs from the declaration")
    if getattr(parallel, "enable_eplb", False) or getattr(parallel, "enable_elastic_ep", False):
        raise BoxError("restart_required", "dynamic expert balancing is outside the eager profile")
    if expert_parallel and ep_world_size != expected_tp:
        raise BoxError("restart_required", "expert parallel group does not match the worker ranks")
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if pd_role is not None:
        extra = getattr(transfer, "kv_connector_extra_config", None) or {}
        model_config = getattr(vllm_config, "model_config", None)
        enforce_eager = getattr(model_config, "enforce_eager", None)
        if (
            pd_role not in ("kv_producer", "kv_consumer")
            or (allow_graph and pd_role != "kv_consumer")
            or enforce_eager is not (not allow_graph)
            or getattr(transfer, "kv_role", None) != pd_role
            or getattr(transfer, "kv_connector", None) != "MooncakeConnectorV2"
            or extra.get("use_layerwise") or extra.get("local_decode_benchmark")
            or extra.get("pull_transfer_mode", "request") != "request"
            or not extra.get("pull_receipt_dir")
            or (
                pd_role == "kv_consumer"
                and getattr(transfer, "kv_load_failure_policy", None) != "fail"
            )
        ):
            raise BoxError("restart_required", "unsupported PD worker or Mooncake pull mode")
    elif transfer is not None:
        raise BoxError("restart_required", "KV transfer is outside the single-NPU eager profile")
    if bool(getattr(runner, "is_pooling_model", False)):
        raise BoxError(
            "restart_required", "pooling models are outside the single-NPU eager profile"
        )

    graph_reason = (
        _alternate_graph_mode(vllm_config, ascend_config)
        if allow_graph
        else detect_graph_mode(worker, ascend_config=ascend_config)
    )
    if graph_reason is not None:
        raise BoxError(
            "restart_required",
            f"runtime has an unsupported graph or compilation path: {graph_reason}",
        )
