"""vLLM-Omni Diffusion Box adapter for Ascend NPU and CUDA GPUs."""

from .admission import OmniBoxAdmissionMiddleware
from .backend import AscendDiffusionBackend, CudaDiffusionBackend
from .config import (
    DEFAULT_DISTRIBUTIONS,
    DEFAULT_MODULE_PREFIXES,
    WORKER_EXTENSION_CLS,
    WORKLOADS,
    VllmOmniConfig,
    parse_omni_workload,
)
from .graphs import (
    detect_diffusion_graph_mode,
    diffusion_parallel_dimensions,
    validate_diffusion_topology,
    validate_eager_diffusion_worker,
)
from .server_lab import NativeOmniServeLab, encode_multipart_form
from .worker import (
    AscendDiffusionWorkerExtension,
    CudaDiffusionWorkerExtension,
    DiffusionWorkerExtension,
    DiffusionWorkerService,
)

__all__ = [
    "AscendDiffusionBackend",
    "AscendDiffusionWorkerExtension",
    "CudaDiffusionBackend",
    "CudaDiffusionWorkerExtension",
    "DEFAULT_DISTRIBUTIONS",
    "DEFAULT_MODULE_PREFIXES",
    "DiffusionWorkerExtension",
    "DiffusionWorkerService",
    "NativeOmniServeLab",
    "OmniBoxAdmissionMiddleware",
    "VllmOmniConfig",
    "WORKER_EXTENSION_CLS",
    "WORKLOADS",
    "detect_diffusion_graph_mode",
    "diffusion_parallel_dimensions",
    "encode_multipart_form",
    "parse_omni_workload",
    "validate_diffusion_topology",
    "validate_eager_diffusion_worker",
]
