"""vLLM worker extension for Ascend devices."""

from ..vllm_common.worker_base import WorkerExtension, WorkerService
from .backend import AscendDeviceBackend
from .config import VllmAscendConfig


class AscendWorkerExtension(WorkerExtension):
    box_backend = AscendDeviceBackend()
    box_config_cls = VllmAscendConfig


class _WorkerService(WorkerService):
    """Keep the original injectable worker constructor for existing adapter tests."""

    def __init__(self, worker, npu, config, identity, verify_profile, **kwargs):
        backend = AscendDeviceBackend(npu=npu, verify_profile=verify_profile)
        super().__init__(worker, backend, config, identity, **kwargs)
