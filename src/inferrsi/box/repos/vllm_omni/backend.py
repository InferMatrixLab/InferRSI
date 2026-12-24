"""Ascend NPU device backend for vLLM-Omni Diffusion workers."""

from __future__ import annotations

from contextlib import contextmanager

from ...protocol import BoxError
from .config import DEFAULT_DISTRIBUTIONS, DEFAULT_MODULE_PREFIXES, WORKER_EXTENSION_CLS
from .dit_graph import AscendDenoiseGraphOps
from .graphs import validate_eager_diffusion_worker


class AscendDiffusionBackend:
    """Validate and synchronize an eager Ascend NPU vLLM-Omni Diffusion worker."""

    name = "ascend_diffusion"
    device_prefix = "npu"
    extension_cls = WORKER_EXTENSION_CLS
    hsdp_admitted = False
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
        args = config.effective_engine_args(self.device_prefix)
        validate_eager_diffusion_worker(
            worker,
            expected_stage_id=config.stage_id,
            expected_num_gpus=int(args.get("num_gpus", 1)),
            visible_device_count=self.npu.device_count(),
            expected_device_prefix=self.device_prefix,
            hsdp_admitted=self.hsdp_admitted,
            admitted_profile=config.dit_graph_profile,
        )

    def denoise_graph_ops(self) -> AscendDenoiseGraphOps:
        return AscendDenoiseGraphOps(self)

    @contextmanager
    def device_context(self, worker):
        with self.npu.device(worker.device):
            if self.npu.current_device() != worker.device.index:
                raise BoxError("in_doubt", "worker did not bind the intended NPU device")
            yield

    def synchronize(self, worker) -> None:
        worker.synchronize_device()


class CudaDiffusionBackend:
    """Validate and synchronize an eager CUDA vLLM-Omni Diffusion worker."""

    name = "cuda_diffusion"
    device_prefix = "cuda"
    extension_cls = "inferrsi.box.repos.vllm_omni.worker.CudaDiffusionWorkerExtension"
    hsdp_admitted = True
    default_module_prefixes = DEFAULT_MODULE_PREFIXES
    default_distributions = DEFAULT_DISTRIBUTIONS

    def __init__(self, *, cuda=None, verify_profile=None):
        self._cuda = cuda
        self._verify_profile = verify_profile

    @property
    def cuda(self):
        if self._cuda is None:
            import torch

            self._cuda = torch.cuda
        return self._cuda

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
        if config.dit_graph_profile is not None:
            raise BoxError(
                "restart_required",
                "CUDA Graph recapture is not admitted in this slice; interface only",
            )
        args = config.effective_engine_args(self.device_prefix)
        validate_eager_diffusion_worker(
            worker,
            expected_stage_id=config.stage_id,
            expected_num_gpus=int(args.get("num_gpus", 1)),
            visible_device_count=self.cuda.device_count(),
            expected_device_prefix=self.device_prefix,
            hsdp_admitted=self.hsdp_admitted,
        )

    @contextmanager
    def device_context(self, worker):
        with self.cuda.device(worker.device):
            if self.cuda.current_device() != worker.device.index:
                raise BoxError("in_doubt", "worker did not bind the intended CUDA device")
            yield

    def synchronize(self, worker) -> None:
        worker.synchronize_device()


_BACKENDS = {
    "npu": AscendDiffusionBackend,
    "cuda": CudaDiffusionBackend,
}


def resolve_diffusion_backend(device_prefix: str):
    """Return the backend for a resolved device prefix; refuse anything unqualified."""
    try:
        backend_cls = _BACKENDS[device_prefix]
    except KeyError:
        raise BoxError(
            "restart_required",
            f"no vLLM-Omni Box backend for device prefix {device_prefix!r}",
        ) from None
    return backend_cls()
