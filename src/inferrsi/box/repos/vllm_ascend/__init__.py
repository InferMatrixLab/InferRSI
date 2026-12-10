"""Unified vLLM-Ascend Box adapter (single-NPU eager baseline and opt-in Zygote)."""

from .adapter import VllmAscendLab
from .config import WORKER_EXTENSION_CLS, VllmAscendConfig
from .forksafe_npu import (
    ForksafeGuardHandle,
    NpuProbeResult,
    ProbedNpuProperties,
    assert_npu_uninitialized,
    install_forksafe_npu_guards,
    is_npu_initialized,
    probe_npu_properties,
)
from .graphs import detect_graph_mode, validate_eager_worker
from .runtime import VllmAscendFrontend
from .worker import AscendWorkerExtension
from .zygote_campaign import (
    CampaignCleanupReceipt,
    ZygoteCampaign,
    ZygoteCampaignConfig,
    ZygoteProcessDomain,
    reconcile_campaign,
)
from .zygote_protocol import (
    DEFAULT_FROZEN_BASE_MODULES,
    DEFAULT_HOT_ZONE_PREFIXES,
    RouteDecision,
    ZygotePreloadPolicy,
    decide_launch_route,
    snapshot_loaded_modules,
    zygote_rpc,
)

__all__ = [
    "AscendWorkerExtension",
    "CampaignCleanupReceipt",
    "DEFAULT_FROZEN_BASE_MODULES",
    "DEFAULT_HOT_ZONE_PREFIXES",
    "ForksafeGuardHandle",
    "NpuProbeResult",
    "ProbedNpuProperties",
    "RouteDecision",
    "VllmAscendConfig",
    "VllmAscendFrontend",
    "VllmAscendLab",
    "WORKER_EXTENSION_CLS",
    "ZygoteCampaign",
    "ZygoteCampaignConfig",
    "ZygotePreloadPolicy",
    "ZygoteProcessDomain",
    "assert_npu_uninitialized",
    "decide_launch_route",
    "detect_graph_mode",
    "install_forksafe_npu_guards",
    "is_npu_initialized",
    "probe_npu_properties",
    "reconcile_campaign",
    "snapshot_loaded_modules",
    "validate_eager_worker",
    "zygote_rpc",
]
