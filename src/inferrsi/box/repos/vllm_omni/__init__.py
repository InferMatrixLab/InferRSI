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
    hsdp_rank_groups,
    validate_diffusion_topology,
    validate_eager_diffusion_worker,
    verify_hsdp_rank_groups,
)
from .multistage import (
    FROZEN_MULTISTAGE_PIPELINE,
    MINIMAX_H3_ADMITTED_HTTP_ROUTES,
    ConnectorChunk,
    MultiStageCoordinator,
    MultiStagePipelineProfile,
    ResidencyWitness,
    StageParticipant,
    StageResetState,
    StageSpec,
    VersionedStageConnector,
    compare_residency_witnesses,
    minimax_h3_disaggregated_profile,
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
    "ConnectorChunk",
    "CudaDiffusionBackend",
    "CudaDiffusionWorkerExtension",
    "DEFAULT_DISTRIBUTIONS",
    "DEFAULT_MODULE_PREFIXES",
    "DiffusionWorkerExtension",
    "DiffusionWorkerService",
    "FROZEN_MULTISTAGE_PIPELINE",
    "MINIMAX_H3_ADMITTED_HTTP_ROUTES",
    "MultiStageCoordinator",
    "MultiStagePipelineProfile",
    "NativeOmniServeLab",
    "OmniBoxAdmissionMiddleware",
    "ResidencyWitness",
    "StageParticipant",
    "StageResetState",
    "StageSpec",
    "VersionedStageConnector",
    "VllmOmniConfig",
    "WORKER_EXTENSION_CLS",
    "WORKLOADS",
    "compare_residency_witnesses",
    "detect_diffusion_graph_mode",
    "diffusion_parallel_dimensions",
    "encode_multipart_form",
    "hsdp_rank_groups",
    "minimax_h3_disaggregated_profile",
    "parse_omni_workload",
    "validate_diffusion_topology",
    "validate_eager_diffusion_worker",
    "verify_hsdp_rank_groups",
]
