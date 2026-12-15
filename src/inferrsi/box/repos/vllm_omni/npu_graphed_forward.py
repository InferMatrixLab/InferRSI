"""Ascend NPU denoise graphs for the Box DiT profile, installed at runtime.

vLLM-Omni ``06a28821`` ships ``GraphedForward`` (``diffusion/cuda_graph.py``,
CUDA) and ``XPUGraphedForward`` (``diffusion/xpu_graph.py``, XPU) but no NPU
analogue, and ``NPUOmniPlatform`` overrides ``get_graph_wrapper_cls()`` (the
LLM decode wrapper) without overriding ``get_graphed_forward_cls()``. The
interface default therefore hands :func:`build_denoise_graph_runner` the CUDA
class, whose ``_graphs_supported()`` is ``self.device.type == "cuda"``. On
``npu:0`` that is ``False``, so the runner is constructed disabled,
``build_denoise_graph_runner`` logs a warning and returns ``None``, and every
denoise step runs eager while the produced image still matches a graph run.

The device capability is already present in the same revision:
``platforms/npu/graph_tools.py::NPUExactGraphRunner.capture`` records
``torch.npu.NPUGraph()`` under ``npu.graph(graph, pool=...)``. This module adds
the missing graphed-forward class over those same primitives and installs it on
the platform class at runtime, so the pinned upstream tree stays untouched.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from ...protocol import BoxError

NPU_PLATFORM_MODULE = "vllm_omni.platforms.npu.platform"
NPU_PLATFORM_CLS = "NPUOmniPlatform"
_INSTALLED_FLAG = "_inferrsi_npu_graphed_forward_installed"

# Mirrors ``NPUExactGraphRunner.is_supported`` at the pinned revision.
_REQUIRED_NPU_ATTRS = ("NPUGraph", "graph", "is_current_stream_capturing", "synchronize")

_CACHED_CLS: type | None = None


def npu_graphed_forward_cls() -> type:
    """Return the NPU graphed-forward class, defining it once per process.

    The class derives from upstream ``GraphedForward``, so it is built on first
    use rather than at import time: importing this module must not require
    ``vllm_omni`` or ``torch.npu`` (the CPU contract tests import it with
    neither).
    """
    global _CACHED_CLS
    if _CACHED_CLS is not None:
        return _CACHED_CLS

    from vllm_omni.diffusion.cuda_graph import GraphedForward

    class NPUGraphedForward(GraphedForward):
        """``GraphedForward`` that captures Ascend NPU graphs.

        Overrides only the three device hooks the CUDA implementation refuses
        on ``npu``: ``_graphs_supported``, ``_warmup_stream`` and
        ``_capture_graph``. Call keying, static input buffers, output cloning,
        replay, LRU eviction and rank agreement are inherited unchanged, so the
        Box DiT lifecycle (``dit_graph.py``) sees the same runner surface it
        sees on CUDA.
        """

        graph_kind = "NPU"
        # torch.npu has no sync debug mode to probe the first capture with; a
        # capture that fails still turns graphs off on every rank of ``group``
        # through the inherited ``_agree()``.
        _sync_probe = False

        def _graphs_supported(self) -> bool:
            import torch

            npu = getattr(torch, "npu", None)
            return (
                self.device.type == "npu"
                and npu is not None
                and all(hasattr(npu, name) for name in _REQUIRED_NPU_ATTRS)
            )

        @contextmanager
        def _warmup_stream(self) -> Iterator[None]:
            """Run the warm-up forwards on an NPU side stream, ordered after current work."""
            import torch

            npu = torch.npu
            side = npu.Stream(device=self.device)
            side.wait_stream(npu.current_stream(self.device))
            with npu.stream(side):
                yield
            npu.current_stream(self.device).wait_stream(side)

        def _capture_graph(self, body: Callable[[], Any]) -> tuple[Any, Any]:
            """Capture ``body`` into an ``NPUGraph``; return the graph and its outputs.

            ``torch.npu.graph`` synchronizes, optionally collects and empties the
            cache before ``capture_begin``, so no extra device sync is needed
            here. ``self._pool`` is honoured as-is: Box's
            ``DitDenoiseGraphController`` installs a freshly allocated pool
            handle before a recapture and never reuses a retired one, while the
            first capture in a process binds the graph's own private pool.
            """
            import torch

            npu = torch.npu
            graph = npu.NPUGraph()
            with npu.graph(graph, pool=self._pool):
                outputs = body()
            if self._pool is None:
                self._pool = graph.pool()
            return graph, outputs

    _CACHED_CLS = NPUGraphedForward
    return _CACHED_CLS


def install_npu_graphed_forward(platform_module: Any = None) -> dict[str, Any]:
    """Make ``NPUOmniPlatform.get_graphed_forward_cls()`` return the NPU class.

    Idempotent. Refuses when the platform class already defines its own
    ``get_graphed_forward_cls``: this slice exists because the pinned revision
    has none, and shadowing a real upstream implementation would silently
    change which class the denoise runner is built from.
    """
    if platform_module is None:
        platform_module = sys.modules.get(NPU_PLATFORM_MODULE)
    if platform_module is None:
        import importlib

        platform_module = importlib.import_module(NPU_PLATFORM_MODULE)
    platform_cls = getattr(platform_module, NPU_PLATFORM_CLS, None)
    if platform_cls is None:
        raise BoxError(
            "restart_required",
            f"{NPU_PLATFORM_MODULE} does not define {NPU_PLATFORM_CLS}",
        )
    graphed_cls = npu_graphed_forward_cls()
    if platform_cls.__dict__.get(_INSTALLED_FLAG):
        return {
            "installed": False,
            "platform_cls": f"{platform_cls.__module__}.{platform_cls.__qualname__}",
            "graphed_forward_cls": graphed_cls.__name__,
            "graphed_forward_module": graphed_cls.__module__,
            "graph_kind": graphed_cls.graph_kind,
        }
    if "get_graphed_forward_cls" in platform_cls.__dict__:
        raise BoxError(
            "restart_required",
            f"{NPU_PLATFORM_CLS} already overrides get_graphed_forward_cls; refusing to "
            "shadow an upstream implementation",
        )

    def get_graphed_forward_cls(cls: type) -> type:
        return npu_graphed_forward_cls()

    platform_cls.get_graphed_forward_cls = classmethod(get_graphed_forward_cls)
    setattr(platform_cls, _INSTALLED_FLAG, True)
    return {
        "installed": True,
        "platform_cls": f"{platform_cls.__module__}.{platform_cls.__qualname__}",
        "graphed_forward_cls": graphed_cls.__name__,
        "graphed_forward_module": graphed_cls.__module__,
        "graph_kind": graphed_cls.graph_kind,
    }


__all__ = [
    "NPU_PLATFORM_CLS",
    "NPU_PLATFORM_MODULE",
    "install_npu_graphed_forward",
    "npu_graphed_forward_cls",
]
