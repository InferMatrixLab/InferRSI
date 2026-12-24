"""Eager execution, graph refusal, and topology guards for vLLM-Omni Diffusion."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

from ...protocol import BoxError

_NON_DP_FACTORS = (
    "pipeline_parallel_size",
    "tensor_parallel_size",
    "sequence_parallel_size",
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


def _runner_holds_graphs(runner: Any) -> bool:
    """True when a denoise-graph runner still holds captured device graphs."""
    if runner is None:
        return False
    if getattr(runner, "num_graphs", 0):
        return True
    return _has_populated_entries(getattr(runner, "graphs", None)) or _has_populated_entries(
        getattr(runner, "_graphs", None)
    )


def _process_denoise_runners() -> tuple[Any, ...]:
    """Live denoise runners from vLLM-Omni's process-wide weak set, when that module is loaded.

    The upstream denoise-graph module keeps every live runner in ``_RUNNERS``; a worker that loaded
    it must be checked there too, because neither the runner nor the pipeline attribute is where the
    graphs actually live.
    """
    module = sys.modules.get("vllm_omni.diffusion.graph")
    if module is None:
        return ()
    return tuple(getattr(module, "_RUNNERS", ()) or ())


def detect_diffusion_graph_mode(
    worker: Any, *, admitted_profile: Any = None
) -> str | None:
    """Return a refusal reason if any graph/compile mode is active outside admitted scope."""
    od_config = getattr(worker, "od_config", None)
    if od_config is None:
        return "missing od_config"
    enforce_eager = bool(getattr(od_config, "enforce_eager", False))
    diffusion_use_graph = bool(getattr(od_config, "diffusion_use_graph", False))
    if admitted_profile is None:
        if not enforce_eager:
            return "enforce_eager is false"
        if diffusion_use_graph:
            return "diffusion_use_graph is enabled"
    else:
        if enforce_eager:
            return "enforce_eager is true while a DiT graph profile is declared"
        if not diffusion_use_graph:
            return "diffusion_use_graph is disabled while a DiT graph profile is declared"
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
    if admitted_profile is None:
        if _runner_holds_graphs(getattr(pipeline, "_denoise_graph_runner", None)):
            return "pipeline._denoise_graph_runner holds active captured graphs"
        if any(_runner_holds_graphs(item) for item in _process_denoise_runners()):
            return "vllm_omni.diffusion.graph._RUNNERS holds active captured graphs"
    else:
        hook_name = admitted_profile.graph_hook
        admitted_runner = getattr(pipeline, hook_name, None) if pipeline is not None else None
        if admitted_runner is None:
            return f"diffusion_use_graph=True but pipeline.{hook_name} is missing"
        if not bool(getattr(admitted_runner, "enabled", False)):
            return f"diffusion_use_graph=True but pipeline.{hook_name}.enabled is False"
        if any(
            item is not admitted_runner and _runner_holds_graphs(item)
            for item in _process_denoise_runners()
        ):
            return (
                "vllm_omni.diffusion.graph._RUNNERS holds active captured graphs "
                "for an unmanaged runner"
            )

    compiled = _has_compiled_module(pipeline)
    if compiled is not None:
        return compiled
    if pipeline is not None and bool(getattr(pipeline, "enable_cuda_graph_decode", False)):
        return "pipeline.enable_cuda_graph_decode is enabled"
    return None


def _parallel_dimension(parallel: Any, name: str) -> int:
    value = getattr(parallel, name, 1)
    if value is None:
        return 1
    if type(value) is not int or value < 1:
        raise BoxError(
            "restart_required",
            f"diffusion parallel {name} must be a positive integer, got {value!r}",
        )
    return value


def diffusion_parallel_dimensions(od_config: Any) -> dict[str, int]:
    """Return the vLLM-Omni parallelism factors that multiply to the world size.

    Pinned to vLLM-Omni ``06a28821`` (``vllm_omni/diffusion/data.py``):
    ``num_gpus == PP x DP x TP x SP x CFG``, where
    ``SP == ulysses_degree x ring_degree x allgather_degree``.
    ``allgather_degree > 1`` composes with ``ulysses_degree > 1`` when
    ``ring_degree == 1``, and is mutually exclusive with ``ring_degree > 1``.
    ``sequence_parallel_size`` defaults to ``None`` on ``DiffusionParallelConfig``
    and is resolved in ``__post_init__`` to that product.
    """
    parallel = getattr(od_config, "parallel_config", None)
    if parallel is None:
        return dict.fromkeys(("data_parallel_size", *_NON_DP_FACTORS), 1)
    allgather = _parallel_dimension(parallel, "allgather_degree")
    ulysses = _parallel_dimension(parallel, "ulysses_degree")
    ring = _parallel_dimension(parallel, "ring_degree")
    if allgather > 1 and ring > 1:
        raise BoxError(
            "restart_required",
            f"diffusion allgather_degree={allgather} cannot be composed with ring_degree={ring}",
        )
    sequence = ulysses * ring * allgather
    declared = getattr(parallel, "sequence_parallel_size", None)
    if declared is not None and declared != sequence:
        raise BoxError(
            "restart_required",
            f"diffusion sequence_parallel_size {declared} disagrees with Ulysses "
            f"{ulysses} x Ring {ring} x AllGather {allgather} = {sequence}",
        )
    dimensions = {name: _parallel_dimension(parallel, name) for name in _NON_DP_FACTORS}
    dimensions["sequence_parallel_size"] = sequence
    dimensions["data_parallel_size"] = _parallel_dimension(parallel, "data_parallel_size")
    return dimensions


def validate_diffusion_topology(
    od_config: Any, expected_num_gpus: int, *, hsdp_admitted: bool = False
) -> dict[str, int]:
    """Refuse topologies outside single-stage single-replica scope; return the factors."""
    parallel = getattr(od_config, "parallel_config", None)
    if parallel is None:
        if expected_num_gpus != 1:
            raise BoxError(
                "restart_required",
                f"diffusion stage has no parallel config but num_gpus={expected_num_gpus}",
            )
        return diffusion_parallel_dimensions(od_config)
    if bool(getattr(parallel, "use_hsdp", False)):
        return _validate_hsdp_topology(
            od_config, parallel, expected_num_gpus, hsdp_admitted=hsdp_admitted
        )
    dimensions = diffusion_parallel_dimensions(od_config)
    non_dp = 1
    for name in _NON_DP_FACTORS:
        non_dp *= dimensions[name]
    if expected_num_gpus % non_dp:
        raise BoxError(
            "restart_required",
            f"num_gpus {expected_num_gpus} is not a multiple of PP x TP x SP x CFG = {non_dp}",
        )
    replica = expected_num_gpus // non_dp
    if dimensions["data_parallel_size"] != replica:
        raise BoxError(
            "restart_required",
            f"data_parallel_size {dimensions['data_parallel_size']} does not match "
            f"num_gpus // (PP x TP x SP x CFG) = {replica}",
        )
    if replica != 1:
        raise BoxError(
            "restart_required",
            f"data_parallel_size {replica} is not admitted: one stage patches one replica, "
            "so request routing and the witness policy stay single-replica",
        )
    return dimensions


def _validate_hsdp_topology(
    od_config: Any, parallel: Any, expected_num_gpus: int, *, hsdp_admitted: bool
) -> dict[str, int]:
    """Admit HSDP only as a single replica whose resolved world size equals ``num_gpus``.

    The pinned upstream revision resolves ``world_size`` in
    ``DiffusionParallelConfig.__post_init__`` and replaces the ``-1`` auto-calculate sentinel in
    place, so Box reads the resolved value instead of re-multiplying the configured shard and
    replicate factors. An unresolved value is refused rather than inferred.
    """
    if not hsdp_admitted:
        raise BoxError(
            "restart_required",
            "HSDP shards weights across ranks, so the eager patch pilot cannot assume "
            "full weights on every rank",
        )
    dimensions = diffusion_parallel_dimensions(od_config)
    if dimensions["data_parallel_size"] != 1:
        raise BoxError(
            "restart_required",
            "HSDP is admitted only with data_parallel_size 1; multi-DP stays outside the "
            "single-replica routing and witness policy",
        )
    if dimensions["cfg_parallel_size"] != 1:
        raise BoxError(
            "restart_required",
            "HSDP is admitted only with cfg_parallel_size 1: two CFG branches exceed the "
            "single-replica routing and witness policy",
        )
    world_size = getattr(parallel, "world_size", None)
    if type(world_size) is not int or world_size < 1:
        raise BoxError(
            "restart_required",
            "HSDP needs the resolved parallel world_size on the pinned vLLM-Omni revision; "
            "an unresolved factor is refused rather than inferred",
        )
    if world_size != expected_num_gpus:
        raise BoxError(
            "restart_required",
            f"HSDP world size {world_size} does not match num_gpus {expected_num_gpus}",
        )
    return dimensions


def hsdp_rank_groups(parallel: Any, rank: int) -> tuple[int, int]:
    """Return ``(shard group, replicate group)`` for ``rank`` in the frozen HSDP mesh.

    Pinned to vLLM-Omni ``06a28821`` (``vllm_omni/diffusion/distributed/parallel_state.py``):
    the mesh is ``arange(world_size).reshape(replicate, shard)``, so each consecutive run of
    ``hsdp_shard_size`` ranks forms one fully sharded group and each column across the rows forms
    one replicate group. A rank therefore belongs to shard group ``rank // shard`` and replicate
    group ``rank % shard``.
    """
    if not bool(getattr(parallel, "use_hsdp", False)):
        raise BoxError("invalid_request", "rank grouping is defined only for an HSDP topology")
    shard = _parallel_dimension(parallel, "hsdp_shard_size")
    world_size = getattr(parallel, "world_size", None)
    if type(world_size) is not int or world_size < 1:
        raise BoxError("restart_required", "HSDP rank grouping needs the resolved world_size")
    if world_size % shard:
        raise BoxError(
            "restart_required",
            f"HSDP world size {world_size} is not divisible by shard size {shard}",
        )
    if type(rank) is not int or not 0 <= rank < world_size:
        raise BoxError("invalid_request", f"rank {rank!r} is outside world size {world_size}")
    return rank // shard, rank % shard


def verify_hsdp_rank_groups(parallel: Any, rank: int, reported: tuple[int, int]) -> None:
    """Refuse a rank whose reported HSDP groups differ from the frozen mapping.

    PR-2 receipts carry this binding per rank so that "all ranks agree" cannot be satisfied by
    each rank agreeing only with itself.
    """
    expected = hsdp_rank_groups(parallel, rank)
    if tuple(reported) != expected:
        raise BoxError(
            "binding_mismatch",
            f"rank {rank} reported HSDP groups {tuple(reported)}; the frozen mapping is {expected}",
        )


def validate_eager_diffusion_worker(
    worker: Any,
    *,
    expected_stage_id: int = 0,
    expected_num_gpus: int = 1,
    visible_device_count: int | None = None,
    expected_device_prefix: str = "npu",
    hsdp_admitted: bool = False,
    admitted_profile: Any = None,
) -> None:
    """Fail closed with ``restart_required`` unless worker matches eager or graph profile scope."""
    od_config = getattr(worker, "od_config", None)
    if od_config is None:
        raise BoxError("restart_required", "diffusion worker is missing od_config")

    actual_stage = getattr(worker, "stage_id", getattr(od_config, "stage_id", 0))
    if actual_stage != expected_stage_id:
        raise BoxError(
            "restart_required",
            f"diffusion worker stage_id {actual_stage} differs from expected {expected_stage_id}",
        )

    if admitted_profile is not None:
        if admitted_profile.device_prefix != expected_device_prefix:
            raise BoxError(
                "restart_required",
                f"DiT graph profile device_prefix {admitted_profile.device_prefix!r} "
                f"!= expected {expected_device_prefix!r}",
            )
        if expected_num_gpus != 1 or not bool(
            getattr(admitted_profile, "single_card_only", False)
        ):
            raise BoxError(
                "restart_required",
                "admitted DiT graph profile is single-card only",
            )

    num_gpus = getattr(od_config, "num_gpus", None)
    if num_gpus != expected_num_gpus:
        raise BoxError(
            "restart_required",
            f"diffusion worker num_gpus {num_gpus} differs from expected {expected_num_gpus}",
        )

    validate_diffusion_topology(
        od_config, expected_num_gpus, hsdp_admitted=hsdp_admitted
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

    reason = detect_diffusion_graph_mode(worker, admitted_profile=admitted_profile)
    if reason is not None:
        raise BoxError("restart_required", f"eager diffusion guard refused worker: {reason}")
