"""Shared vLLM serving and worker integration for Box."""

from .config import VllmConfig
from .http_lab import NativeHttpVllmLab

__all__ = ["NativeHttpVllmLab", "VllmConfig"]
