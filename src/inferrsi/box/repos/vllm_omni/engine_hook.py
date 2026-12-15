"""Opt-in import hook injecting the Box worker extension and engine host into vLLM-Omni."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from pathlib import Path
from time import monotonic
from typing import Any

_DIFFUSION_ENGINE_MODULE = "vllm_omni.diffusion.diffusion_engine"
_DIFFUSION_DATA_MODULE = "vllm_omni.diffusion.data"
_NPU_PLATFORM_MODULE = "vllm_omni.platforms.npu.platform"
_STAGE_ENGINE_CORE_MODULE = "vllm_omni.engine.stage_engine_core_proc"
_CONNECTOR_FACTORY_MODULE = "vllm_omni.distributed.omni_connectors.factory"
SOCKET_ENV = "INFERRSI_OMNI_BOX_SOCKET"

# The stage id ``run_stage_core`` was launched with, recorded inside the stage
# engine core process before its engine is constructed.
_AR_STAGE_ID: int | None = None

# The upstream ``StageEngineCoreProc.run_stage_core`` this module replaced,
# captured when the class is patched.
_original_run_stage_core = None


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


def stage_config(launch: dict, stage_id: int | None) -> dict | None:
    """Return the enrolled configuration of one stage of a multi-stage launch.

    A single-stage launch records one ``config`` and no ``stage_configs``, so this
    returns ``None`` and the caller keeps the single-stage path unchanged.
    """
    configs = launch.get("stage_configs")
    if not isinstance(configs, dict) or stage_id is None:
        return None
    config = configs.get(str(stage_id))
    return config if isinstance(config, dict) else None


def _device_prefix(launch: dict) -> str:
    from ...protocol import BoxError

    prefix = launch.get("device_prefix")
    if not isinstance(prefix, str):
        raise BoxError(
            "restart_required",
            "launch.json does not record the device the engine was launched for",
        )
    return prefix


def _patch_diffusion_engine(module) -> None:
    cls = module.DiffusionEngine
    if cls.__dict__.get("_inferrsi_omni_box_hook"):
        return

    original_init = cls.__init__
    original_close = cls.close

    def patched_init(self, od_config, *args, **kwargs):
        socket_path = os.environ.get(SOCKET_ENV)
        launch = _load_launch_config() if socket_path else None
        enrolled = None
        if launch is not None:
            from .config import VllmOmniConfig

            enrolled = stage_config(launch, int(getattr(od_config, "stage_id", 0)))
            raw = enrolled if enrolled is not None else launch["config"]
            cfg = VllmOmniConfig.from_dict(raw)
            engine_args = cfg.effective_engine_args(_device_prefix(launch))
            extension = engine_args.get("worker_extension_cls")
            if extension and getattr(od_config, "worker_extension_cls", None) is None:
                od_config.worker_extension_cls = extension
            backend = engine_args.get("distributed_executor_backend")
            if backend and getattr(od_config, "distributed_executor_backend", None) is None:
                od_config.distributed_executor_backend = backend
        original_init(self, od_config, *args, **kwargs)
        if socket_path and launch is not None:
            raw = enrolled if enrolled is not None else launch["config"]
            expected_stage = int(raw.get("stage_id", 0))
            actual_stage = int(getattr(od_config, "stage_id", 0))
            if actual_stage == expected_stage:
                if enrolled is None:
                    from .host import DiffusionEngineHost

                    host = DiffusionEngineHost(self, socket_path)
                else:
                    from .stage_host import StageBoxHost

                    host = StageBoxHost(
                        self,
                        {**launch, "config": enrolled},
                        stage_id=actual_stage,
                        directory=Path(socket_path).parent,
                    )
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


def _run_stage_core(*args, **kwargs):
    """Spawn-safe replacement for ``StageEngineCoreProc.run_stage_core``.

    ``StageEngineCoreProcManager`` hands this to ``multiprocessing.Process`` as
    the spawn target, so it must pickle by reference: a module-level function
    does, a closure defined inside the patch does not. The spawned child is a
    fresh interpreter that only imports this module to unpickle the target, so
    the replacement re-applies the class patch itself before delegating to the
    upstream entry point it replaced.
    """
    global _AR_STAGE_ID
    _AR_STAGE_ID = kwargs.get("omni_stage_id")
    _patch_stage_engine_core(import_module(_STAGE_ENGINE_CORE_MODULE))
    return _original_run_stage_core(*args, **kwargs)


def _patch_stage_engine_core(module) -> None:
    """Mount Box on the vLLM engine core that runs an AR/encoder stage.

    ``run_stage_core`` is the subprocess entry point, so wrapping it records the
    ``omni_stage_id`` this process was launched with before the engine exists.
    ``__init__`` then injects the AR worker extension and starts the stage host.
    """
    global _original_run_stage_core
    cls = module.StageEngineCoreProc
    if cls.__dict__.get("_inferrsi_omni_box_hook"):
        return

    original_init = cls.__init__
    _original_run_stage_core = cls.run_stage_core

    def patched_init(self, *args, **kwargs):
        global _AR_STAGE_ID
        socket_path = os.environ.get(SOCKET_ENV)
        launch = _load_launch_config() if socket_path else None
        enrolled = stage_config(launch, _AR_STAGE_ID) if launch is not None else None
        if enrolled is not None:
            from .config import VllmOmniConfig

            cfg = VllmOmniConfig.from_dict(enrolled)
            extension = cfg.effective_engine_args(_device_prefix(launch)).get(
                "worker_extension_cls"
            )
            vllm_config = kwargs.get("vllm_config", args[0] if args else None)
            # ``WorkerWrapperBase`` mixes the extension into the worker class
            # from ``parallel_config``; ``VllmConfig`` itself has no such field.
            if (
                extension
                and vllm_config is not None
                and not vllm_config.parallel_config.worker_extension_cls
            ):
                vllm_config.parallel_config.worker_extension_cls = extension
        original_init(self, *args, **kwargs)
        if enrolled is not None:
            from .stage_host import StageBoxHost, executor_rank_rpc

            host = StageBoxHost(
                self,
                {**launch, "config": enrolled},
                stage_id=_AR_STAGE_ID,
                directory=Path(socket_path).parent,
                rank_rpc=executor_rank_rpc(self),
            )
            host.start()
            self._inferrsi_omni_box_host = host

    cls.__init__ = patched_init
    cls.run_stage_core = staticmethod(_run_stage_core)
    cls._inferrsi_omni_box_hook = True


def _patch_connector_factory(module, bindings: dict) -> None:
    from .stage_connector import install_factory_hook

    install_factory_hook(bindings)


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
    launch = _load_launch_config()
    if launch is None or "stage_configs" not in launch:
        return
    _install_after_import(_STAGE_ENGINE_CORE_MODULE, _patch_stage_engine_core)
    bindings = launch.get("connector_bindings")
    if isinstance(bindings, dict) and bindings:
        _install_after_import(
            _CONNECTOR_FACTORY_MODULE, lambda module: _patch_connector_factory(module, bindings)
        )
