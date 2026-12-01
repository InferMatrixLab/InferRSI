"""Ascend defaults for the common vLLM Box configuration."""

from dataclasses import dataclass
from typing import Any

from ..vllm_common.config import VllmConfig
from ..vllm_common.config import parse_workload as parse_workload

WORKER_EXTENSION_CLS = "inferrsi.box.repos.vllm_ascend.worker.AscendWorkerExtension"
DEFAULT_MODULE_PREFIXES = ("vllm_ascend.", "vllm.")
DEFAULT_DISTRIBUTIONS = ("vllm", "vllm-ascend", "torch", "torch-npu")


@dataclass(frozen=True)
class VllmAscendConfig(VllmConfig):
    module_prefixes: tuple[str, ...] = DEFAULT_MODULE_PREFIXES
    observed_distributions: tuple[str, ...] = DEFAULT_DISTRIBUTIONS

    def effective_engine_args(self) -> dict[str, Any]:
        merged = super().effective_engine_args()
        merged.setdefault("worker_extension_cls", WORKER_EXTENSION_CLS)
        if merged.get("enforce_eager", True):
            merged.setdefault(
                "additional_config",
                {"ascend_compilation_config": {"enable_npugraph_ex": False}},
            )
        return merged
