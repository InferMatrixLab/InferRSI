"""GPU S1 physics backend protocol and lazy selection."""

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
    """The optional physics backend is absent or cannot load its dependencies."""


# Some dependencies are imported lazily by the first native operation.
BACKEND_ERRORS = (BackendUnavailableError, ImportError)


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
    """Check discoverability only. Loading native dependencies belongs to prediction."""
    key = (backend or DEFAULT_BACKEND).strip().casefold()
    if key != "genz":
        return False
    try:
        return importlib.util.find_spec("GenZ") is not None
    except (ImportError, OSError, ValueError):
        return False


def create_backend(
    deployment: DeploymentSpec,
    hardware: HardwareSpec,
    model: ModelSpec,
    *,
    backend: str = DEFAULT_BACKEND,
    cache_path: Path | None = None,
) -> StepPhysicsBackend:
    key = (backend or DEFAULT_BACKEND).strip().casefold()
    if key == "genz":
        from .genz_adapter import GenZStepBackend

        return GenZStepBackend(
            deployment=deployment,
            hardware=hardware,
            model=model,
            cache_path=cache_path,
        )
    raise ValueError(f"Unsupported GPU S1 base backend: {backend!r}")
