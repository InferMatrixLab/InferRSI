"""Pluggable open-source base physics backend protocol for GPU S1.

Pure Python standard library only. Checks optional extra availability without
importing heavy numerical or plotting packages until an estimate is needed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Protocol

from .contracts import DeploymentSpec, HardwareSpec, ModelSpec, StepSpec

OP_FAMILIES: tuple[str, ...] = (
    "gemm",
    "attention",
    "norm",
    "rope",
    "moe",
    "kv_cache",
    "comm",
    "other",
)

DEFAULT_BACKEND = "genz"


class BackendUnavailableError(RuntimeError):
    """Raised when the configured open-source GPU S1 base model extra is not installed."""


class StepPhysicsBackend(Protocol):
    """Minimal contract any open-source theoretical LLM estimator must satisfy."""

    name: str

    def predict_raw_step(self, step: StepSpec) -> dict[str, Any]:
        """Return uncalibrated per-step physics components and op-family breakdown."""
        ...

    def kv_capacity_blocks(self) -> int:
        """Return maximum KV cache blocks fitting in GPU VRAM for this deployment."""
        ...


def backend_available(backend: str = DEFAULT_BACKEND) -> bool:
    """Fast, import-free check for whether the optional base estimator extra is installed."""
    key = (backend or DEFAULT_BACKEND).strip().casefold()
    if key == "genz":
        return importlib.util.find_spec("GenZ") is not None
    return False


def create_backend(
    deployment: DeploymentSpec,
    hardware: HardwareSpec,
    model: ModelSpec,
    *,
    backend: str = DEFAULT_BACKEND,
    cache_path: Path | None = None,
) -> StepPhysicsBackend:
    """Instantiate the configured open-source theoretical base model backend."""
    key = (backend or DEFAULT_BACKEND).strip().casefold()
    if key == "genz":
        if not backend_available("genz"):
            raise BackendUnavailableError(
                "GPU S1 requires the optional 'gpu-s1' extra (genz-llm). "
                "Install with: pip install 'inferrsi[gpu-s1]'"
            )
        from .genz_adapter import GenZStepBackend

        return GenZStepBackend(
            deployment=deployment,
            hardware=hardware,
            model=model,
            cache_path=cache_path,
        )
    raise ValueError(f"Unsupported GPU S1 base backend: {backend!r}")
