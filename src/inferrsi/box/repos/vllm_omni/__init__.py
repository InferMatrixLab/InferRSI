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
from .dit_graph import (
    DEFAULT_DENOISE_GRAPH_PIPELINES,
    PINNED_VLLM_OMNI_REVISION,
    AscendDenoiseGraphOps,
    DenoiseGraphDeviceOps,
    DitDenoiseGraphController,
    DitGraphBucket,
    DitGraphProfile,
    DitReplayWindowStart,
    DitReplayWitness,
    bind_dit_profile_cache_key,
    capture_dit_profile_key,
    evaluate_dit_replay_witness,
    inspect_denoise_graph_load_state,
)
from .graphs import (
    detect_diffusion_graph_mode,
    diffusion_parallel_dimensions,
    hsdp_rank_groups,
    validate_diffusion_topology,
    validate_eager_diffusion_worker,
    verify_hsdp_rank_groups,
)
from .server_lab import NativeOmniServeLab, encode_multipart_form
from .worker import (
    AscendDiffusionWorkerExtension,
    CudaDiffusionWorkerExtension,
    DiffusionWorkerExtension,
    DiffusionWorkerService,
)

__all__ = [
    "AscendDenoiseGraphOps",
    "AscendDiffusionBackend",
    "AscendDiffusionWorkerExtension",
    "CudaDiffusionBackend",
    "CudaDiffusionWorkerExtension",
    "DEFAULT_DENOISE_GRAPH_PIPELINES",
    "DEFAULT_DISTRIBUTIONS",
    "DEFAULT_MODULE_PREFIXES",
    "DenoiseGraphDeviceOps",
    "DiffusionWorkerExtension",
    "DiffusionWorkerService",
    "DitDenoiseGraphController",
    "DitGraphBucket",
    "DitGraphProfile",
    "DitReplayWindowStart",
    "DitReplayWitness",
    "NativeOmniServeLab",
    "OmniBoxAdmissionMiddleware",
    "PINNED_VLLM_OMNI_REVISION",
    "VllmOmniConfig",
    "WORKER_EXTENSION_CLS",
    "WORKLOADS",
    "bind_dit_profile_cache_key",
    "capture_dit_profile_key",
    "detect_diffusion_graph_mode",
    "diffusion_parallel_dimensions",
    "encode_multipart_form",
    "evaluate_dit_replay_witness",
    "hsdp_rank_groups",
    "inspect_denoise_graph_load_state",
    "parse_omni_workload",
    "validate_diffusion_topology",
    "validate_eager_diffusion_worker",
    "verify_hsdp_rank_groups",
]
