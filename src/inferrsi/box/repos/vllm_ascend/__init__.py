"""Single-worker eager vLLM-Ascend profile."""

from .adapter import AscendEagerLab
from .profile import RuntimeProfile

__all__ = ["AscendEagerLab", "RuntimeProfile"]
