"""Ascend device validation and synchronization for the shared vLLM worker."""

from contextlib import contextmanager

from ...protocol import BoxError
from .config import DEFAULT_DISTRIBUTIONS, DEFAULT_MODULE_PREFIXES
from .graphs import validate_eager_worker


class AscendDeviceBackend:
    name = "ascend"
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

    def validate_worker(self, worker, config):
        if self._verify_profile is not None:
            self._verify_profile()
            return
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.worker.worker import NPUWorker

        if not isinstance(worker, NPUWorker):
            raise BoxError("restart_required", "worker must be an NPUWorker instance or subclass")
        args = config.effective_engine_args()
        expert_parallel = bool(args["enable_expert_parallel"])
        ep_world_size = None
        if expert_parallel:
            from vllm.distributed.parallel_state import get_ep_group

            try:
                ep_world_size = get_ep_group().world_size
            except (AssertionError, AttributeError):
                pass
        validate_eager_worker(
            worker,
            ascend_config=get_ascend_config(),
            visible_device_count=self.npu.device_count(),
            expected_tp=args["tensor_parallel_size"],
            expert_parallel=expert_parallel,
            ep_world_size=ep_world_size,
        )

    @contextmanager
    def device_context(self, worker):
        with self.npu.device(worker.device):
            if self.npu.current_device() != worker.device.index:
                raise BoxError("in_doubt", "worker did not bind the intended NPU device")
            yield

    def synchronize(self, worker):
        worker.synchronize_device()

    def is_stream_capturing(self):
        return self.npu.is_current_stream_capturing()

    def memory_stats(self, worker):
        return dict(self.npu.memory_stats(worker.device))
