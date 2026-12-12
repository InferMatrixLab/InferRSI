"""Box worker extension and device backend for an AR/encoder stage of a vLLM-Omni pipeline.

The frozen ``minimax_h3_disaggregated`` pipeline runs stage 0 as a vLLM engine
core (``LLM_AR``), whose workers are ordinary vLLM workers rather than
``DiffusionWorker`` instances. They still own one managed-module registry and one
group-RPC lifecycle, so the stage reuses
:class:`~inferrsi.box.repos.vllm_omni.worker.DiffusionWorkerService` unchanged and
only supplies the backend that validates an eager vLLM worker.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any

from ...protocol import BoxError, Identity
from .config import VllmOmniConfig
from .stage_connector import transport_call
from .stage_state import stage_state
from .worker import DiffusionWorkerService, group_frame


def ar_worker_enforce_eager(worker: Any) -> bool:
    """Read one AR stage worker's eager flag from the level vLLM stores it on.

    ``enforce_eager`` is a ``ModelConfig`` field. ``VllmConfig`` has no such
    attribute and no proxy, so reading it from the worker's own config object
    would report ``False`` for a stage that really runs eager.
    """
    model_config = getattr(getattr(worker, "vllm_config", None), "model_config", None)
    return bool(getattr(model_config, "enforce_eager", False))


def validate_eager_ar_worker(
    worker: Any,
    *,
    expected_stage_id: int,
    expected_num_gpus: int,
    expected_device_prefix: str,
) -> None:
    """Refuse an AR stage worker that is not the enrolled eager rank."""
    if int(getattr(worker, "stage_id", -1)) != expected_stage_id:
        raise BoxError(
            "restart_required",
            f"AR stage worker reports stage {getattr(worker, 'stage_id', None)!r}, "
            f"expected {expected_stage_id}",
        )
    rank = getattr(worker, "rank", None)
    if type(rank) is not int or not 0 <= rank < expected_num_gpus:
        raise BoxError(
            "restart_required",
            f"AR stage worker rank {rank!r} is outside the enrolled 0..{expected_num_gpus - 1}",
        )
    device = str(getattr(worker, "device", ""))
    if device.split(":", 1)[0] != expected_device_prefix:
        raise BoxError(
            "restart_required",
            f"AR stage worker device {device!r} is not a {expected_device_prefix} device",
        )
    if not ar_worker_enforce_eager(worker):
        raise BoxError("restart_required", "AR stage worker is not running eager")
    if getattr(worker, "model_runner", None) is None:
        raise BoxError("restart_required", "AR stage worker has no model_runner")


class ArStageBackend:
    """Validate and synchronize one eager AR/encoder stage worker."""

    device_prefix = "npu"

    def __init__(self, *, module=None):
        self._module = module

    @property
    def accelerator(self):
        if self._module is None:
            import torch

            self._module = torch.npu if self.device_prefix == "npu" else torch.cuda
        return self._module

    def validate_worker(self, worker: Any, config: VllmOmniConfig) -> None:
        args = config.effective_engine_args(self.device_prefix)
        validate_eager_ar_worker(
            worker,
            expected_stage_id=config.stage_id,
            expected_num_gpus=int(args.get("num_gpus", 1)),
            expected_device_prefix=self.device_prefix,
        )

    @contextmanager
    def device_context(self, worker: Any):
        with self.accelerator.device(worker.device):
            if self.accelerator.current_device() != worker.device.index:
                raise BoxError("in_doubt", "AR stage worker did not bind the intended device")
            yield

    def synchronize(self, worker: Any) -> None:
        worker.synchronize_device()


class AscendArStageBackend(ArStageBackend):
    device_prefix = "npu"
    extension_cls = "inferrsi.box.repos.vllm_omni.ar_stage_worker.AscendArStageWorkerExtension"


class CudaArStageBackend(ArStageBackend):
    device_prefix = "cuda"
    extension_cls = "inferrsi.box.repos.vllm_omni.ar_stage_worker.CudaArStageWorkerExtension"


_AR_BACKENDS = {"npu": AscendArStageBackend, "cuda": CudaArStageBackend}


def resolve_ar_stage_backend(device_prefix: str) -> ArStageBackend:
    try:
        return _AR_BACKENDS[device_prefix]()
    except KeyError:
        raise BoxError(
            "restart_required",
            f"no vLLM-Omni Box AR stage backend for device prefix {device_prefix!r}",
        ) from None


class ArStageWorkerExtension:
    """Base worker_extension_cls mixed into a vLLM worker of an AR/encoder stage.

    Every RPC carries the rank the stage host addressed. vLLM's executor runs a
    collective RPC on every worker of the engine, so a worker that is not the
    addressed rank answers ``None`` without touching its stage service; otherwise
    a stage with N ranks would execute each RPC N times.
    """

    box_backend: Any
    box_config_cls = VllmOmniConfig

    def box_boot(self, rank: int, identity: dict, config_values: dict) -> dict | None:
        if rank != self.rank:
            return None
        try:
            return self.box_verify_boot(identity, config_values)
        except BaseException as exc:
            return {
                "error": {
                    "code": exc.code if isinstance(exc, BoxError) else "in_doubt",
                    "reason": str(exc) if isinstance(exc, BoxError) else "AR stage boot failed",
                }
            }

    def box_verify_boot(self, identity: dict, config_values: dict) -> dict:
        config = self.box_config_cls.from_dict(config_values)
        # The vLLM worker carries no stage identity of its own; the launch config
        # that enrolled this stage is the authority for it.
        self.stage_id = config.stage_id
        self.box_backend.validate_worker(self, config)
        expected = Identity.parse(identity)
        self.box_service = DiffusionWorkerService(self, self.box_backend, config, expected)
        self.box_service.verify_runtime()
        self.box_service.synchronize()
        return {
            "identity": asdict(expected),
            "pid": os.getpid(),
            "stage_id": self.box_service.stage_id,
            "rank": self.rank,
            "device": str(self.device),
            "device_prefix": self.box_backend.device_prefix,
            "device_sync_sequence": self.box_service.sync_sequence,
            "worker": type(self).__name__,
            "runner": type(self.model_runner).__name__,
            "runner_module": type(self.model_runner).__module__,
            "enforce_eager": ar_worker_enforce_eager(self),
            "diffusion_use_graph": False,
            "hsdp_groups": None,
            "managed_modules": sorted(self.box_service.endpoint.log.modules),
            "observed_versions": self.box_service.observed_versions,
            "observed_paths": self.box_service.observed_paths,
        }

    def box_group_rpc(self, rank: int, action: str, data: bytes, *args: Any) -> dict | None:
        if rank != self.rank:
            return None
        return group_frame(self.box_service, action, data, *args)

    def box_stage_state(self, rank: int, module: str | None = None) -> dict | None:
        if rank != self.rank:
            return None
        return stage_state(self.box_service, module)

    def box_stage_connector(
        self, rank: int, connector_id: str, action: str, request: dict
    ) -> Any:
        if rank != self.rank:
            return None
        return transport_call(connector_id, action, request)


class AscendArStageWorkerExtension(ArStageWorkerExtension):
    box_backend = resolve_ar_stage_backend("npu")


class CudaArStageWorkerExtension(ArStageWorkerExtension):
    box_backend = resolve_ar_stage_backend("cuda")


__all__ = [
    "ArStageBackend",
    "ArStageWorkerExtension",
    "AscendArStageBackend",
    "AscendArStageWorkerExtension",
    "CudaArStageBackend",
    "CudaArStageWorkerExtension",
    "ar_worker_enforce_eager",
    "resolve_ar_stage_backend",
    "validate_eager_ar_worker",
]
