"""Synchronize Ascend diffusion workers at profiler boundaries during replay."""

from functools import wraps
from importlib.machinery import PathFinder, SourceFileLoader

WORKER_MODULE = "vllm_omni.diffusion.worker.diffusion_worker"


class _WorkerLoader(SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        worker = module.DiffusionWorker
        profile = worker.profile

        @wraps(profile)
        def synchronized(self, *args, **kwargs):
            import torch

            # Drain pending SHMEM work before the transition and finish the
            # transition before the next request can enqueue a barrier.
            torch.npu.synchronize()
            result = profile(self, *args, **kwargs)
            torch.npu.synchronize()
            return result

        worker.profile = synchronized


class WorkerProfileSync:
    """Defer patching until Omni imports its worker in each spawned process."""

    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname != WORKER_MODULE:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader):
            raise ImportError(f"Expected an Omni source checkout for {fullname}")
        spec.loader = _WorkerLoader(fullname, spec.origin)
        return spec
