"""Unified vLLM-Ascend Box adapter (single-NPU eager baseline)."""

from .adapter import VllmAscendLab
from .config import WORKER_EXTENSION_CLS, VllmAscendConfig
from .graphs import detect_graph_mode, validate_eager_worker
from .runtime import VllmAscendFrontend
from .worker import AscendWorkerExtension

__all__ = [
    "AscendWorkerExtension",
    "VllmAscendConfig",
    "VllmAscendFrontend",
    "VllmAscendLab",
    "WORKER_EXTENSION_CLS",
    "detect_graph_mode",
    "validate_eager_worker",
]
