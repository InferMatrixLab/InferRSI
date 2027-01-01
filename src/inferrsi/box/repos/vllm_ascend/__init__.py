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
    DEFAULT_HBM_TOLERANCE_MB,
    CampaignCleanupReceipt,
    ZygoteCampaign,
    ZygoteCampaignConfig,
    ZygoteProcessDomain,
    discover_ascend_container_devices,
    parse_npu_smi_hbm_mb,
    parse_visible_device_env,
    probe_ascend_hbm_mb,
    query_ascend_hbm_snapshot,
    reconcile_campaign,
    resolve_ascend_physical_devices,
    zygote_platform_capabilities,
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
    "DEFAULT_HBM_TOLERANCE_MB",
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
    "discover_ascend_container_devices",
    "install_forksafe_npu_guards",
    "is_npu_initialized",
    "parse_npu_smi_hbm_mb",
    "parse_visible_device_env",
    "probe_ascend_hbm_mb",
    "probe_npu_properties",
    "query_ascend_hbm_snapshot",
    "reconcile_campaign",
    "resolve_ascend_physical_devices",
    "snapshot_loaded_modules",
    "validate_eager_worker",
    "zygote_platform_capabilities",
    "zygote_rpc",
]
