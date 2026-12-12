"""Opt-in import hook injecting the Box worker extension and engine host into vLLM-Omni."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from importlib.abc import Loader, MetaPathFinder
from pathlib import Path
from time import monotonic
from typing import Any

_DIFFUSION_ENGINE_MODULE = "vllm_omni.diffusion.diffusion_engine"
_DIFFUSION_DATA_MODULE = "vllm_omni.diffusion.data"
_NPU_PLATFORM_MODULE = "vllm_omni.platforms.npu.platform"
SOCKET_ENV = "INFERRSI_OMNI_BOX_SOCKET"


def remaining(deadline: float) -> float:
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Box operation expired")
    return seconds


def _load_launch_config() -> dict | None:
    socket_path = os.environ.get(SOCKET_ENV)
    if not socket_path:
        return None
    launch_file = Path(socket_path).with_name("launch.json")
    if not launch_file.is_file():
        return None
    return json.loads(launch_file.read_text(encoding="utf-8"))


def _patch_diffusion_engine(module) -> None:
    cls = module.DiffusionEngine
    if cls.__dict__.get("_inferrsi_omni_box_hook"):
        return

    original_init = cls.__init__
    original_close = cls.close

    def patched_init(self, od_config, *args, **kwargs):
        socket_path = os.environ.get(SOCKET_ENV)
        launch = _load_launch_config() if socket_path else None
        if launch is not None:
            from ...protocol import BoxError
            from .config import VllmOmniConfig

            prefix = launch.get("device_prefix")
            if not isinstance(prefix, str):
                raise BoxError(
                    "restart_required",
                    "launch.json does not record the device the engine was launched for",
                )
            cfg = VllmOmniConfig.from_dict(launch["config"])
            engine_args = cfg.effective_engine_args(prefix)
            extension = engine_args.get("worker_extension_cls")
            if extension and getattr(od_config, "worker_extension_cls", None) is None:
                od_config.worker_extension_cls = extension
            backend = engine_args.get("distributed_executor_backend")
            if backend and getattr(od_config, "distributed_executor_backend", None) is None:
                od_config.distributed_executor_backend = backend
        original_init(self, od_config, *args, **kwargs)
        if socket_path and launch is not None:
            expected_stage = int(launch["config"].get("stage_id", 0))
            actual_stage = int(getattr(od_config, "stage_id", 0))
            if actual_stage == expected_stage:
                from .host import DiffusionEngineHost

                host = DiffusionEngineHost(self, socket_path)
                host.start()
                self._inferrsi_omni_box_host = host

    def patched_close(self, *args, **kwargs):
        host = getattr(self, "_inferrsi_omni_box_host", None)
        if host is not None:
            self._inferrsi_omni_box_host = None
            try:
                host.stop()
            except Exception:
                pass
        return original_close(self, *args, **kwargs)

    cls.__init__ = patched_init
    cls.close = patched_close
    cls._inferrsi_omni_box_hook = True


def _patch_npu_platform(module) -> None:
    """Install the Box NPU denoise-graph class before any pipeline is built.

    ``NPUOmniPlatform`` at the pinned revision overrides ``get_graph_wrapper_cls``
    (the LLM decode wrapper) but not ``get_graphed_forward_cls``, so the DiT
    denoise runner is built from the CUDA class and refuses ``npu``.
    """
    from .npu_graphed_forward import install_npu_graphed_forward

    install_npu_graphed_forward(module)


class _Loader(Loader):
    def __init__(self, original, patch: Callable[[Any], None]):
        self.original = original
        self.patch = patch

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        self.patch(module)

    def __getattr__(self, name):
        return getattr(self.original, name)


class _AfterImport(MetaPathFinder):
    """Patch ``fullname`` right after it is imported, or now when it already is."""

    def __init__(self, fullname: str, patch: Callable[[Any], None]):
        self.fullname = fullname
        self.patch = patch

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.fullname:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader, self.patch)
                return spec
        return None


def _install_after_import(fullname: str, patch: Callable[[Any], None]) -> None:
    module = sys.modules.get(fullname)
    if module is not None:
        patch(module)
        return
    if not any(
        isinstance(finder, _AfterImport) and finder.fullname == fullname
        for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _AfterImport(fullname, patch))


def install() -> None:
    if not os.environ.get(SOCKET_ENV):
        return
    _install_after_import(_DIFFUSION_ENGINE_MODULE, _patch_diffusion_engine)
    _install_after_import(_NPU_PLATFORM_MODULE, _patch_npu_platform)
