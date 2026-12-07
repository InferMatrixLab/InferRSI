"""Device operations used by the shared vLLM worker."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Protocol

from .config import VllmConfig


class DeviceBackend(Protocol):
    name: str
    device_prefix: str
    default_module_prefixes: tuple[str, ...]
    default_distributions: tuple[str, ...]

    def validate_worker(self, worker: Any, config: VllmConfig) -> None: ...
    def device_context(self, worker: Any) -> AbstractContextManager[None]: ...
    def synchronize(self, worker: Any) -> None: ...
    def is_stream_capturing(self) -> bool: ...
    def memory_stats(self, worker: Any) -> dict[str, int]: ...
