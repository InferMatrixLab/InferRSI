"""Ascend NPU device backend for vLLM-Omni Diffusion workers."""

from __future__ import annotations

from contextlib import contextmanager

from ...protocol import BoxError
from .config import DEFAULT_DISTRIBUTIONS, DEFAULT_MODULE_PREFIXES
from .graphs import validate_eager_diffusion_worker


class AscendDiffusionBackend:
    """Validate and synchronize an eager Ascend NPU vLLM-Omni Diffusion worker."""

    name = "ascend_diffusion"
    device_prefix = "npu"
    default_module_prefixes = DEFAULT_MODULE_PREFIXES
    default_distributions = DEFAULT_DISTRIBUTIONS

    def __init__(self, *, npu=None, verify_profile=None):
        self._npu = npu
        self._verify_profile = verify_profile

    @property
    def npu(self):
        if self._npu is None:
            import torch

            self._npu = torch.npu
        return self._npu

    def validate_worker(self, worker, config) -> None:
        if self._verify_profile is not None:
            self._verify_profile()
            return
        from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

        if not isinstance(worker, DiffusionWorker):
            raise BoxError(
                "restart_required",
                "worker must be a vllm_omni DiffusionWorker instance or subclass",
            )
        args = config.effective_engine_args()
        validate_eager_diffusion_worker(
            worker,
            expected_stage_id=config.stage_id,
            expected_num_gpus=int(args.get("num_gpus", 1)),
            visible_device_count=self.npu.device_count(),
            expected_device_prefix=self.device_prefix,
        )

    @contextmanager
    def device_context(self, worker):
        with self.npu.device(worker.device):
            if self.npu.current_device() != worker.device.index:
                raise BoxError("in_doubt", "worker did not bind the intended NPU device")
            yield

    def synchronize(self, worker) -> None:
        worker.synchronize_device()
