"""Ascend defaults for the common vLLM Box configuration."""

import json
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

    @property
    def runtime_graph_binding(self) -> bool:
        """Dynamic instrumentation is safe only with a managed decode graph and no cache."""
        args = self.engine_args
        compilation = args.get("compilation_config")
        additional = args.get("additional_config")
        ascend = (additional.get("ascend_compilation_config")
                  if isinstance(additional, dict) else None)
        return (
            self.auto_bind_modules and args.get("enforce_eager") is False
            and args.get("enable_prefix_caching") is False
            and isinstance(compilation, dict) and type(compilation.get("mode")) is int
            and compilation["mode"] == 0
            and compilation.get("cudagraph_mode") == "FULL_DECODE_ONLY"
            and compilation.get("cudagraph_mm_encoder") is False
            and isinstance(ascend, dict)
            and all(ascend.get(key) is False for key in (
                "enable_npugraph_ex", "enable_static_kernel", "enable_super_kernel"
            ))
        )

    def effective_engine_args(self) -> dict[str, Any]:
        merged = super().effective_engine_args()
        merged.setdefault("worker_extension_cls", WORKER_EXTENSION_CLS)
        if merged["enforce_eager"]:
            additional = merged.get("additional_config")
            if isinstance(additional, str):
                additional = json.loads(additional)
            additional = dict(additional or {})
            compilation = dict(additional.get("ascend_compilation_config") or {})
            compilation["enable_npugraph_ex"] = False
            compilation.pop("enable_static_kernel", None)
            compilation.pop("enable_super_kernel", None)
            additional["ascend_compilation_config"] = compilation
            additional.pop("xlite_graph_config", None)
            merged["additional_config"] = additional
        return merged
