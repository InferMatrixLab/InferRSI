"""Native V2 Ascend graph ownership, selective capture, and parameter restoration."""

from __future__ import annotations

import gc
import inspect
import sys
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

from ...protocol import BoxError
from ..vllm_common.graph_guard import StaleGraphReplayError
from .graphs import _has_populated_entries, _is_none_mode

_GRAPH_FIELDS = (
    "graphs",
    "pool",
    "_graphs_captured",
    "_capture_descs",
    "_candidates",
    "_decode_descs",
    "capture_stream",
    "hidden_states",
    "aux_hidden_states",
    "intermediate_tensors",
    "use_aux_hidden_state_outputs",
)
_PARAMS_FIELDS = ("events", "workspaces", "handles", "attn_params")
_OPTIONAL_MODEL_MANAGER_RESET_FIELDS = (
    ("hidden_states", None),
    ("aux_hidden_states", ()),
    ("intermediate_tensors", None),
)
_FLASH_DFLY_MODULE = "vllm_ascend.models.hy_v4_flash.dfly_speculator"
_FLASH_DFLY_CLASS = "FlashDFlySpeculator"
_TARGET_DEPENDENT_AR_SPECULATORS = frozenset(
    {
        (
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator",
            "AscendTargetDependentARSpeculator",
        ),
        (
            "vllm_ascend.worker.v2.spec_decode.mtp.speculator",
            "AscendMTPSpeculator",
        ),
        (
            "vllm_ascend.worker.v2.spec_decode.eagle.speculator",
            "AscendEagleSpeculator",
        ),
        (
            "vllm_ascend.worker.v2.spec_decode.gemma4.speculator",
            "AscendGemma4Speculator",
        ),
    }
)
_SPECULATOR_GRAPH_MANAGER_ATTRS = (
    "cudagraph_manager",
    "prefill_cudagraph_manager",
    "decode_cudagraph_manager",
    "query_cudagraph_manager",
)
_MISSING = object()


def _has_captured_speculator_graphs(runner, *, managed_managers: Iterable[Any] = ()) -> bool:
    """Return True if any unmanaged speculator graph manager holds captured graphs."""
    speculator = getattr(runner, "speculator", None)
    if speculator is None:
        return False
    managed = tuple(managed_managers)
    for attr in _SPECULATOR_GRAPH_MANAGER_ATTRS:
        spec_manager = getattr(speculator, attr, None)
        if spec_manager is None:
            continue
        if any(spec_manager is manager for manager in managed):
            continue
        if bool(getattr(spec_manager, "_graphs_captured", False)) or _has_populated_entries(
            getattr(spec_manager, "graphs", None)
        ):
            return True
    return False


def _draft_workspace_context(runner: Any):
    """Enter vLLM's draft workspace lane when configured on the model runner.

    When ``vllm.v1.worker.workspace`` itself is absent (older vLLM builds without workspace
    lanes), lane ``0`` degrades to ``nullcontext()`` while any non-zero lane fails closed with
    ``rebuild_failed``. If the module fails to import an internal dependency or exists without
    a callable ``use_workspace_lane`` export, fail closed for any configured lane (including
    ``0``) because the upstream API shape is unexpected.
    """
    draft_lane = getattr(runner, "_draft_workspace_lane", None)
    if draft_lane is None:
        return nullcontext()
    try:
        import vllm.v1.worker.workspace as workspace_mod
    except ModuleNotFoundError as exc:
        if (
            exc.name in ("vllm.v1.worker.workspace", "vllm.v1.worker", "vllm.v1", "vllm")
            and type(draft_lane) is int
            and draft_lane == 0
        ):
            return nullcontext()
        raise BoxError(
            "rebuild_failed",
            "runner._draft_workspace_lane requires vllm.v1.worker.workspace.use_workspace_lane",
        ) from exc
    except ImportError as exc:
        raise BoxError(
            "rebuild_failed",
            "failed to import vllm.v1.worker.workspace for runner._draft_workspace_lane",
        ) from exc
    use_workspace_lane = getattr(workspace_mod, "use_workspace_lane", _MISSING)
    if use_workspace_lane is _MISSING or not callable(use_workspace_lane):
        raise BoxError(
            "rebuild_failed",
            "vllm.v1.worker.workspace.use_workspace_lane must be callable",
        )
    return use_workspace_lane(draft_lane)


def _accepts_zero_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ) and param.default is inspect.Parameter.empty:
            return False
    return True


def _reset_optional_manager_buffers(manager: Any) -> None:
    for attr, default in _OPTIONAL_MODEL_MANAGER_RESET_FIELDS:
        if hasattr(manager, attr):
            setattr(manager, attr, [] if default == () else default)


@dataclass
class _ManagedGraphTarget:
    name: str
    manager: Any
    capture_fn: Callable[[Any], None]
    descriptors: frozenset[Any]
    omitted: frozenset[Any]
    pool: Any
    params: Any = None
    stream: Any = None
    owner_getter: Callable[[], Any] | None = None
    rebuild_with_target: bool = False
    batch_capture_fn: (
        Callable[[tuple[Any, ...], Callable[[Any, Callable[[], None]], None]], None] | None
    ) = None
    extra_state_attrs: tuple[tuple[Any, str], ...] = ()
    select_descriptors: Callable[[tuple[Any, ...], bool], tuple[Any, ...]] | None = None
    allow_shared_initial_pool: bool = False


def _resolve_graph_update_mode():
    """Return ``(use_updatable_graph_fn, updatable_graph_cls)`` for this vllm_ascend build.

    Older vllm_ascend builds expose ``vllm_ascend.utils.use_updatable_graph(backend_cls)``
    to select between global ``GraphParams`` and self-contained ``UpdatableGraph`` instances.
    Newer builds removed ``use_updatable_graph`` and ``get_graph_params`` once V2 ACLGraph
    managers switched unconditionally to ``vllm_ascend.compilation.updatable_graph.UpdatableGraph``.
    """
    ascend_utils = sys.modules.get("vllm_ascend.utils")
    if ascend_utils is None:
        try:
            import vllm_ascend.utils as ascend_utils
        except ImportError as exc:
            raise BoxError(
                "restart_required", "vllm_ascend.utils is unavailable for ACLGraph admission"
            ) from exc

    use_updatable = getattr(ascend_utils, "use_updatable_graph", _MISSING)
    if use_updatable is not _MISSING:
        if callable(use_updatable):
            return use_updatable, None
        raise BoxError(
            "restart_required", "vllm_ascend.utils.use_updatable_graph must be callable"
        )

    updatable_mod = sys.modules.get("vllm_ascend.compilation.updatable_graph")
    if updatable_mod is None:
        try:
            import vllm_ascend.compilation.updatable_graph as updatable_mod
        except ImportError as exc:
            raise BoxError(
                "restart_required",
                "vllm_ascend exposes neither use_updatable_graph nor UpdatableGraph",
            ) from exc
    updatable_graph_cls = getattr(updatable_mod, "UpdatableGraph", _MISSING)
    if updatable_graph_cls is _MISSING:
        raise BoxError(
            "restart_required",
            "vllm_ascend exposes neither use_updatable_graph nor UpdatableGraph",
        )
    if not isinstance(updatable_graph_cls, type):
        raise BoxError(
            "restart_required",
            "vllm_ascend.compilation.updatable_graph.UpdatableGraph must be a class",
        )
    return None, updatable_graph_cls


def _all_updatable_graphs(manager: Any, updatable_graph_cls: type) -> bool:
    graphs = getattr(manager, "graphs", None)
    return (
        isinstance(graphs, dict)
        and bool(graphs)
        and all(isinstance(graph, updatable_graph_cls) for graph in graphs.values())
    )


class AscendGraphEngine:
    def __init__(
        self,
        backend,
        worker,
        config,
        *,
        extra_targets: Iterable[_ManagedGraphTarget] = (),
    ):
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
        from vllm.v1.worker.gpu.model_states.interface import ModelState

        use_updatable_graph, updatable_graph_cls = _resolve_graph_update_mode()
        self._updatable_graph_cls = updatable_graph_cls

        self.backend = backend
        self.worker = worker
        self.config = config
        self.runner = worker.model_runner
        manager = getattr(self.runner, "cudagraph_manager", None)
        state = getattr(self.runner, "model_state", None)
        encoder = getattr(state, "encoder_runner", None)
        inner = getattr(type(state), "capture_inner_cudagraphs", None)
        compilation = worker.vllm_config.compilation_config
        extra_list = list(extra_targets)
        cuda_graph_manager_cls = getattr(
            sys.modules.get("vllm.v1.worker.gpu.cudagraph_utils"), "CudaGraphManager", None
        )
        auto_speculators: list[_ManagedGraphTarget] = []
        flash_dfly = self._maybe_enroll_flash_dfly_speculator(
            manager,
            extra_list,
            CUDAGraphMode,
            cuda_graph_manager_cls,
        )
        if flash_dfly is not None:
            auto_speculators.append(flash_dfly)
        else:
            auto_speculators.extend(
                self._maybe_enroll_target_dependent_ar_speculator(
                    manager,
                    extra_list,
                    CUDAGraphMode,
                    cuda_graph_manager_cls,
                    use_updatable_graph,
                    updatable_graph_cls,
                )
            )
        prospective_managers = [
            *(
                extra.manager
                for extra in extra_list
                if isinstance(extra, _ManagedGraphTarget) and extra.manager is not None
            ),
            *(entry.manager for entry in auto_speculators),
        ]
        if _has_captured_speculator_graphs(
            self.runner, managed_managers=prospective_managers
        ):
            raise BoxError(
                "restart_required", "unmanaged speculator graph manager requires restart"
            )
        if (
            not _is_none_mode(compilation.mode)
            or compilation.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or not isinstance(manager, ModelCudaGraphManager)
            or not manager.graphs
            or not manager._graphs_captured
            or getattr(manager, "ubatch_runner", None) is not None
            or getattr(manager, "breakable_cg_runner", None) is not None
            or getattr(self.runner, "lora_config", None) is not None
            or getattr(encoder, "cudagraph_manager", None) is not None
            or inner is not getattr(ModelState, "capture_inner_cudagraphs", None)
            or any(desc.cg_mode != CUDAGraphMode.FULL for desc in manager.graphs)
        ):
            raise BoxError("restart_required", "Box requires plain V2 FULL_DECODE_ONLY ACLGraph")

        if use_updatable_graph is None:
            assert updatable_graph_cls is not None
            if not _all_updatable_graphs(manager, updatable_graph_cls):
                raise BoxError(
                    "restart_required",
                    "Box requires UpdatableGraph instances when use_updatable_graph is absent",
                )
            uses_global_params = False
        else:
            from vllm_ascend.worker.v2.aclgraph_utils import _get_graph_update_backend

            with set_current_vllm_config(worker.vllm_config):
                backend_cls = _get_graph_update_backend(self.runner.attn_groups)
                uses_global_params = not use_updatable_graph(backend_cls)
        params = None
        if uses_global_params:
            acl_graph_mod = sys.modules.get("vllm_ascend.compilation.acl_graph")
            if acl_graph_mod is None:
                try:
                    import vllm_ascend.compilation.acl_graph as acl_graph_mod
                except ImportError as exc:
                    raise BoxError(
                        "restart_required", "ACLGraph attention parameters are unavailable"
                    ) from exc
            get_graph_params = getattr(acl_graph_mod, "get_graph_params", None)
            params = get_graph_params() if callable(get_graph_params) else None
        if uses_global_params and params is None:
            raise BoxError("restart_required", "ACLGraph attention parameters are unavailable")
        self.none_mode = CUDAGraphMode.NONE
        if config is not None and hasattr(config, "reuse_graph_pool"):
            raise BoxError(
                "invalid_request",
                "reuse_graph_pool is not supported; graph recapture always allocates a fresh pool",
            )
        self._teardown_epoch = 0

        target_entry = _ManagedGraphTarget(
            name="target",
            manager=manager,
            capture_fn=self._capture_target,
            descriptors=frozenset(manager.graphs),
            omitted=frozenset(),
            pool=manager.pool,
            params=params,
            stream=getattr(manager, "capture_stream", None),
            owner_getter=lambda: getattr(self.runner, "cudagraph_manager", None),
        )
        entries: list[_ManagedGraphTarget] = [target_entry]
        seen = {"target"}
        all_extras = [*extra_list, *auto_speculators]
        for extra in all_extras:
            if not isinstance(extra, _ManagedGraphTarget):
                raise BoxError(
                    "invalid_request", "extra_targets entries must be _ManagedGraphTarget"
                )
            if not isinstance(extra.name, str) or not extra.name or extra.name in seen:
                raise BoxError(
                    "invalid_request", f"invalid or duplicate managed target name {extra.name!r}"
                )
            if extra.manager is None or not getattr(extra.manager, "graphs", None):
                raise BoxError(
                    "invalid_request", f"managed target {extra.name!r} has no captured graphs"
                )
            if any(extra.manager is existing.manager for existing in entries):
                raise BoxError(
                    "invalid_request",
                    f"managed target {extra.name!r} shares a graph manager with another target",
                )
            if extra.pool is not None:
                for existing in entries:
                    if extra.pool is not existing.pool:
                        continue
                    if (
                        extra.allow_shared_initial_pool
                        and extra.rebuild_with_target
                        and (existing.name == "target" or existing.rebuild_with_target)
                    ):
                        continue
                    raise BoxError(
                        "invalid_request",
                        f"managed target {extra.name!r} shares a graph pool with another target",
                    )
            if not extra.descriptors or not set(extra.manager.graphs) <= set(extra.descriptors):
                raise BoxError(
                    "invalid_request",
                    f"managed target {extra.name!r} descriptors do not cover its captured graphs",
                )
            if not set(extra.omitted) <= set(extra.descriptors):
                raise BoxError(
                    "invalid_request",
                    f"managed target {extra.name!r} omitted set must be a subset of descriptors",
                )
            if any(desc.cg_mode != CUDAGraphMode.FULL for desc in extra.manager.graphs):
                raise BoxError(
                    "restart_required",
                    f"managed target {extra.name!r} requires plain FULL ACLGraph buckets",
                )
            if not callable(extra.capture_fn):
                raise BoxError(
                    "invalid_request", f"managed target {extra.name!r} capture_fn must be callable"
                )
            if extra.batch_capture_fn is not None and not callable(extra.batch_capture_fn):
                raise BoxError(
                    "invalid_request",
                    f"managed target {extra.name!r} batch_capture_fn must be callable",
                )
            if type(extra.rebuild_with_target) is not bool:
                raise BoxError(
                    "invalid_request",
                    f"managed target {extra.name!r} rebuild_with_target must be a bool",
                )
            seen.add(extra.name)
            entries.append(extra)
        self._entries: tuple[_ManagedGraphTarget, ...] = tuple(entries)
        self._entries_by_name: dict[str, _ManagedGraphTarget] = {
            entry.name: entry for entry in self._entries
        }
        self.verify()

    def _maybe_enroll_flash_dfly_speculator(
        self,
        target_manager: Any,
        extra_targets: Iterable[Any],
        cuda_graph_mode: Any,
        cuda_graph_manager_cls: Any,
    ) -> _ManagedGraphTarget | None:
        speculator = getattr(self.runner, "speculator", None)
        spec_manager = getattr(speculator, "cudagraph_manager", None)
        if speculator is None or spec_manager is None:
            return None
        if not getattr(spec_manager, "_graphs_captured", False) or not _has_populated_entries(
            getattr(spec_manager, "graphs", None)
        ):
            return None
        if any(
            isinstance(extra, _ManagedGraphTarget)
            and (extra.manager is spec_manager or extra.name == "speculator")
            for extra in extra_targets
        ):
            return None
        spec_cls = type(speculator)
        if (
            spec_cls.__name__ != _FLASH_DFLY_CLASS
            or getattr(spec_cls, "__module__", None) != _FLASH_DFLY_MODULE
        ):
            return None
        spec_cfg = getattr(self.worker.vllm_config, "speculative_config", None)
        if spec_cfg is not None and bool(getattr(spec_cfg, "enforce_eager", False)):
            return None
        if (
            not isinstance(cuda_graph_manager_cls, type)
            or not isinstance(spec_manager, cuda_graph_manager_cls)
            or spec_manager is target_manager
            or getattr(spec_manager, "cudagraph_mode", None) != cuda_graph_mode.FULL_DECODE_ONLY
            or getattr(spec_manager, "pool", None) is None
            or (
                target_manager is not None
                and spec_manager.pool is getattr(target_manager, "pool", None)
            )
            or getattr(spec_manager, "ubatch_runner", None) is not None
            or getattr(spec_manager, "breakable_cg_runner", None) is not None
            or not hasattr(spec_manager, "_capture_descs")
            or not isinstance(getattr(spec_manager, "graphs", None), dict)
            or not callable(getattr(spec_manager, "capture", None))
            or not callable(getattr(spec_manager, "run_fullgraph", None))
            or not callable(getattr(spec_manager, "dispatch", None))
            or any(desc.cg_mode != cuda_graph_mode.FULL for desc in spec_manager.graphs)
        ):
            return None
        capture_method = getattr(speculator, "capture", None)
        if not callable(capture_method) or not _accepts_zero_args(capture_method):
            return None

        def capture_batch(
            selected: tuple[Any, ...],
            on_desc: Callable[[Any, Callable[[], None]], None],
        ) -> None:
            if getattr(self.runner, "speculator", None) is not speculator:
                raise BoxError("in_doubt", "enrolled speculator instance changed (speculator)")
            orig_capture = spec_manager.capture
            orig_descs = spec_manager._capture_descs
            invoked = False

            def wrapped_capture(create_forward_fn, *args, **kwargs):
                nonlocal invoked
                if invoked:
                    raise BoxError(
                        "rebuild_failed",
                        "speculator.capture() invoked cudagraph_manager.capture() more than once",
                    )
                invoked = True
                for desc in selected:

                    def _run_one(current_desc=desc):
                        spec_manager._capture_descs = {current_desc.cg_mode: [current_desc]}
                        orig_capture(create_forward_fn, *args, **kwargs)

                    on_desc(desc, _run_one)

            spec_manager.capture = wrapped_capture
            try:
                with _draft_workspace_context(self.runner):
                    speculator.capture()
                if not invoked:
                    raise BoxError(
                        "rebuild_failed",
                        "speculator.capture() did not invoke cudagraph_manager.capture()",
                    )
            finally:
                spec_manager.capture = orig_capture
                spec_manager._capture_descs = orig_descs

        def capture_one(desc: Any) -> None:
            capture_batch((desc,), lambda _d, run: run())

        return _ManagedGraphTarget(
            name="speculator",
            manager=spec_manager,
            capture_fn=capture_one,
            descriptors=frozenset(spec_manager.graphs),
            omitted=frozenset(),
            pool=spec_manager.pool,
            params=None,
            stream=getattr(spec_manager, "capture_stream", None),
            owner_getter=lambda _spec=speculator: (
                getattr(_spec, "cudagraph_manager", None)
                if getattr(self.runner, "speculator", None) is _spec
                else None
            ),
            rebuild_with_target=True,
            batch_capture_fn=capture_batch,
            extra_state_attrs=((speculator, "graph_block_tables"),),
        )

    def _maybe_enroll_target_dependent_ar_speculator(
        self,
        target_manager: Any,
        extra_targets: Iterable[Any],
        cuda_graph_mode: Any,
        cuda_graph_manager_cls: Any,
        use_updatable_graph_fn: Callable[[Any], bool] | None,
        updatable_graph_cls: type | None = None,
    ) -> tuple[_ManagedGraphTarget, ...]:
        speculator = getattr(self.runner, "speculator", None)
        if speculator is None:
            return ()
        if not any(
            (getattr(base, "__module__", None), base.__name__) in _TARGET_DEPENDENT_AR_SPECULATORS
            for base in type(speculator).__mro__
        ):
            return ()
        spec_cfg = getattr(self.worker.vllm_config, "speculative_config", None)
        if spec_cfg is not None and bool(getattr(spec_cfg, "enforce_eager", False)):
            return ()
        prefill_mgr = getattr(speculator, "prefill_cudagraph_manager", None)
        decode_mgr = getattr(speculator, "decode_cudagraph_manager", None)
        if prefill_mgr is None and decode_mgr is None:
            return ()

        prefill_captured = prefill_mgr is not None and (
            bool(getattr(prefill_mgr, "_graphs_captured", False))
            or _has_populated_entries(getattr(prefill_mgr, "graphs", None))
        )
        decode_captured = decode_mgr is not None and (
            bool(getattr(decode_mgr, "_graphs_captured", False))
            or _has_populated_entries(getattr(decode_mgr, "graphs", None))
        )
        if not prefill_captured and not decode_captured:
            return ()

        num_spec_steps = getattr(speculator, "num_speculative_steps", None)
        if num_spec_steps is None and spec_cfg is not None:
            num_spec_steps = getattr(spec_cfg, "num_speculative_tokens", None)
        if type(num_spec_steps) is not int or num_spec_steps < 1:
            return ()
        if num_spec_steps == 1 and decode_captured:
            return ()

        capture_method = getattr(speculator, "capture", None)
        if not callable(capture_method) or not _accepts_zero_args(capture_method):
            return ()
        if not isinstance(cuda_graph_manager_cls, type):
            return ()

        extra_managers = {
            id(extra.manager)
            for extra in extra_targets
            if isinstance(extra, _ManagedGraphTarget) and extra.manager is not None
        }
        extra_names = {
            extra.name for extra in extra_targets if isinstance(extra, _ManagedGraphTarget)
        }
        if (
            (prefill_mgr is not None and id(prefill_mgr) in extra_managers)
            or (decode_mgr is not None and id(decode_mgr) in extra_managers)
            or "speculator_prefill" in extra_names
            or "speculator_decode" in extra_names
        ):
            return ()

        active_specs: list[tuple[str, str, Any, Any]] = []
        if prefill_captured:
            active_specs.append(
                ("speculator_prefill", "prefill_cudagraph_manager", prefill_mgr, decode_mgr)
            )
        if decode_captured:
            active_specs.append(
                ("speculator_decode", "decode_cudagraph_manager", decode_mgr, prefill_mgr)
            )

        seen_managers: list[Any] = [target_manager] if target_manager is not None else []
        for _name, _attr, mgr, _other in active_specs:
            if (
                not isinstance(mgr, cuda_graph_manager_cls)
                or not bool(getattr(mgr, "_graphs_captured", False))
                or not _has_populated_entries(getattr(mgr, "graphs", None))
                or any(mgr is existing for existing in seen_managers)
                or getattr(mgr, "cudagraph_mode", None) != cuda_graph_mode.FULL_DECODE_ONLY
                or getattr(mgr, "pool", None) is None
                or getattr(mgr, "ubatch_runner", None) is not None
                or getattr(mgr, "breakable_cg_runner", None) is not None
                or not hasattr(mgr, "_capture_descs")
                or not isinstance(getattr(mgr, "graphs", None), dict)
                or not callable(getattr(mgr, "capture", None))
                or not callable(getattr(mgr, "run_fullgraph", None))
                or not callable(getattr(mgr, "dispatch", None))
                or any(desc.cg_mode != cuda_graph_mode.FULL for desc in mgr.graphs)
            ):
                return ()
            seen_managers.append(mgr)

        if use_updatable_graph_fn is None:
            if updatable_graph_cls is None or not all(
                _all_updatable_graphs(mgr, updatable_graph_cls)
                for _name, _attr, mgr, _other in active_specs
            ):
                return ()
            uses_global_params = False
        else:
            attn_backend = getattr(speculator, "attn_backend", None)
            uses_global_params = not (
                attn_backend is not None and bool(use_updatable_graph_fn(attn_backend))
            )
        prefill_params = None
        decode_params = None
        if uses_global_params:
            acl_graph_mod = sys.modules.get("vllm_ascend.compilation.acl_graph")
            if acl_graph_mod is None:
                try:
                    import vllm_ascend.compilation.acl_graph as acl_graph_mod
                except ImportError:
                    return ()
            if prefill_captured:
                getter = getattr(acl_graph_mod, "get_draft_graph_prefill_params", None)
                prefill_params = getter() if callable(getter) else None
                if prefill_params is None:
                    return ()
            if decode_captured:
                getter = getattr(acl_graph_mod, "get_draft_graph_params", None)
                decode_params = getter() if callable(getter) else None
                if decode_params is None:
                    return ()

        def _make_batch_capture(active_mgr: Any, peer_mgr: Any, label: str):
            def capture_batch(
                selected: tuple[Any, ...],
                on_desc: Callable[[Any, Callable[[], None]], None],
            ) -> None:
                if getattr(self.runner, "speculator", None) is not speculator:
                    raise BoxError("in_doubt", f"enrolled speculator instance changed ({label})")
                orig_capture = active_mgr.capture
                orig_descs = active_mgr._capture_descs
                orig_peer_capture = peer_mgr.capture if peer_mgr is not None else None
                had_eplb_flag = hasattr(speculator, "_eplb_dummy_run")
                orig_eplb_flag = getattr(speculator, "_eplb_dummy_run", False)
                invoked = False

                def wrapped_capture(*args, **kwargs):
                    nonlocal invoked
                    if invoked:
                        raise BoxError(
                            "rebuild_failed",
                            f"speculator.capture() invoked {label}.capture() more than once",
                        )
                    invoked = True
                    for desc in selected:

                        def _run_one(current_desc=desc):
                            active_mgr._capture_descs = {current_desc.cg_mode: [current_desc]}
                            orig_capture(*args, **kwargs)

                        on_desc(desc, _run_one)

                def noop_peer(*_args, **_kwargs):
                    return None

                active_mgr.capture = wrapped_capture
                if peer_mgr is not None:
                    peer_mgr.capture = noop_peer
                try:
                    with _draft_workspace_context(self.runner):
                        speculator.capture()
                    if not invoked:
                        raise BoxError(
                            "rebuild_failed",
                            f"speculator.capture() did not invoke {label}.capture()",
                        )
                finally:
                    active_mgr.capture = orig_capture
                    active_mgr._capture_descs = orig_descs
                    if peer_mgr is not None:
                        peer_mgr.capture = orig_peer_capture
                    if had_eplb_flag:
                        speculator._eplb_dummy_run = orig_eplb_flag

            return capture_batch

        query_len = num_spec_steps + 1

        def _make_selector(descs: frozenset[Any], *, is_decode: bool):
            def _select(target_descs: tuple[Any, ...], full_rebuild: bool) -> tuple[Any, ...]:
                if full_rebuild:
                    return tuple(sorted(descs, key=lambda d: (-d.num_tokens, repr(d))))
                if not is_decode:
                    wanted = {d.num_tokens for d in target_descs}
                    matched = (d for d in descs if d.num_tokens in wanted)
                else:
                    wanted_reqs: set[int] = set()
                    for d in target_descs:
                        req_count = getattr(d, "num_reqs", None)
                        if type(req_count) is int and req_count > 0:
                            wanted_reqs.add(req_count)
                        elif d.num_tokens % query_len == 0:
                            wanted_reqs.add(d.num_tokens // query_len)
                        else:
                            wanted_reqs.add(d.num_tokens)
                    matched = (
                        d
                        for d in descs
                        if d.num_tokens in wanted_reqs
                        or getattr(d, "num_reqs", None) in wanted_reqs
                    )
                return tuple(sorted(matched, key=lambda d: (-d.num_tokens, repr(d))))

            return _select

        enrolled: list[_ManagedGraphTarget] = []
        for name, attr, mgr, peer_mgr in active_specs:
            descs = frozenset(mgr.graphs)
            batch_fn = _make_batch_capture(mgr, peer_mgr, name)

            def _capture_one(desc: Any, _batch=batch_fn) -> None:
                _batch((desc,), lambda _d, run: run())

            enrolled.append(
                _ManagedGraphTarget(
                    name=name,
                    manager=mgr,
                    capture_fn=_capture_one,
                    descriptors=descs,
                    omitted=frozenset(),
                    pool=mgr.pool,
                    params=prefill_params if name == "speculator_prefill" else decode_params,
                    stream=getattr(mgr, "capture_stream", None),
                    owner_getter=lambda _attr=attr, _spec=speculator: (
                        getattr(_spec, _attr, None)
                        if getattr(self.runner, "speculator", None) is _spec
                        else None
                    ),
                    rebuild_with_target=True,
                    batch_capture_fn=batch_fn,
                    select_descriptors=_make_selector(
                        descs, is_decode=(name == "speculator_decode")
                    ),
                    allow_shared_initial_pool=True,
                )
            )
        return tuple(enrolled)

    def _ensure_entries(self) -> tuple[_ManagedGraphTarget, ...]:
        entries = self.__dict__.get("_entries")
        if entries is None:
            target = _ManagedGraphTarget(
                name="target",
                manager=None,
                capture_fn=self._capture_target,
                descriptors=frozenset(),
                omitted=frozenset(),
                pool=None,
                params=None,
                stream=None,
                owner_getter=None,
            )
            entries = (target,)
            self._entries = entries
            self._entries_by_name = {"target": target}
            self.__dict__.setdefault("_teardown_epoch", 0)
        return entries

    @property
    def _target_entry(self) -> _ManagedGraphTarget:
        return self._ensure_entries()[0]

    @property
    def managed_entries(self) -> tuple[_ManagedGraphTarget, ...]:
        return self._ensure_entries()

    @property
    def managed_names(self) -> tuple[str, ...]:
        return tuple(entry.name for entry in self.managed_entries)

    def entry(self, name: str = "target") -> _ManagedGraphTarget:
        self._ensure_entries()
        target = self._entries_by_name.get(name)
        if target is None:
            raise BoxError("invalid_request", f"unknown managed graph target {name!r}")
        return target

    @property
    def manager(self):
        return self._target_entry.manager

    @manager.setter
    def manager(self, value):
        self._target_entry.manager = value

    @property
    def descriptors(self):
        return self._target_entry.descriptors

    @descriptors.setter
    def descriptors(self, value):
        self._target_entry.descriptors = value

    @property
    def omitted(self):
        return self._target_entry.omitted

    @omitted.setter
    def omitted(self, value):
        self._target_entry.omitted = value

    @property
    def pool(self):
        return self._target_entry.pool

    @pool.setter
    def pool(self, value):
        self._target_entry.pool = value

    @property
    def params(self):
        return self._target_entry.params

    @params.setter
    def params(self, value):
        self._target_entry.params = value

    @property
    def stream(self):
        return self._target_entry.stream

    @stream.setter
    def stream(self, value):
        self._target_entry.stream = value

    @property
    def graphs(self):
        return self.manager.graphs

    def verify(self):
        self.backend.validate_worker(self.worker, self.config, allow_graph=True)
        updatable_cls = self.__dict__.get("_updatable_graph_cls")
        for entry in self.managed_entries:
            if entry.owner_getter is not None and entry.owner_getter() is not entry.manager:
                raise BoxError(
                    "in_doubt", f"the enrolled ACLGraph manager or pool changed ({entry.name})"
                )
            if entry.manager.pool is not entry.pool:
                raise BoxError(
                    "in_doubt", f"the enrolled ACLGraph manager or pool changed ({entry.name})"
                )
            if (
                updatable_cls is not None
                and entry.manager.graphs
                and not _all_updatable_graphs(entry.manager, updatable_cls)
            ):
                raise BoxError(
                    "in_doubt",
                    f"managed target {entry.name!r} holds non-UpdatableGraph entry",
                )
        if _has_captured_speculator_graphs(
            self.runner,
            managed_managers=tuple(entry.manager for entry in self.managed_entries),
        ):
            raise BoxError(
                "restart_required", "unmanaged speculator graph manager requires restart"
            )

    def _attach_entry(self, entry: _ManagedGraphTarget, guard) -> None:
        original_replay = entry.manager.run_fullgraph
        original_dispatch = entry.manager.dispatch

        def run_fullgraph(desc):
            if entry.manager.pool is not entry.pool:
                raise StaleGraphReplayError(
                    f"ACLGraph manager pool changed before replay ({entry.name})"
                )
            return guard.replay(
                desc.cg_mode,
                desc,
                entry.manager.graphs.get(desc),
                lambda: original_replay(desc),
                manager_id=entry.name,
            )

        def dispatch(num_reqs, num_tokens, *args, **kwargs):
            desc = original_dispatch(num_reqs, num_tokens, *args, **kwargs)
            if desc in entry.omitted:
                return replace(
                    desc, cg_mode=self.none_mode, num_reqs=num_reqs, num_tokens=num_tokens
                )
            return desc

        entry.manager.run_fullgraph = run_fullgraph
        entry.manager.dispatch = dispatch

    def attach(self, guard):
        for entry in self.managed_entries:
            self._attach_entry(entry, guard)

    @staticmethod
    def _entry_param_maps(entry: _ManagedGraphTarget):
        if entry.params is None:
            return ()
        return tuple(getattr(entry.params, name) for name in _PARAMS_FIELDS)

    def _param_maps(self):
        return self._entry_param_maps(self._target_entry)

    def snapshot(self, sizes):
        self._ensure_entries()
        entry_states: dict[str, tuple[dict[str, Any], tuple, frozenset[Any], Any, tuple]] = {}
        for entry in self.managed_entries:
            fields = {
                name: getattr(entry.manager, name)
                for name in _GRAPH_FIELDS
                if hasattr(entry.manager, name)
            }
            entry_sizes = (
                sizes if entry.name == "target" else {desc.num_tokens for desc in entry.descriptors}
            )
            aux = tuple(
                (mapping, size, mapping.get(size, _MISSING))
                for mapping in self._entry_param_maps(entry)
                for size in entry_sizes
            )
            extra_attrs = tuple(
                (owner, attr, getattr(owner, attr, _MISSING))
                for owner, attr in entry.extra_state_attrs
            )
            entry_states[entry.name] = (fields, aux, entry.omitted, entry.pool, extra_attrs)
        return entry_states, self.__dict__.get("_teardown_epoch", 0)

    def restore(self, state):
        entry_states, snap_teardown_epoch = state
        if snap_teardown_epoch != self.__dict__.get("_teardown_epoch", 0):
            raise BoxError("in_doubt", "cannot restore a graph snapshot across a pool teardown")
        entries = self.managed_entries
        for entry in entries:
            if entry.name not in entry_states:
                raise BoxError(
                    "in_doubt", f"graph snapshot is missing managed target {entry.name!r}"
                )
            fields, _aux, _omitted, snap_pool, *_rest = entry_states[entry.name]
            if entry.pool is None and (snap_pool is not None or fields.get("pool") is not None):
                raise BoxError(
                    "in_doubt",
                    f"cannot rebind torn-down pool for managed target {entry.name!r}",
                )
        for entry in entries:
            fields, aux, omitted, _pool, *rest = entry_states[entry.name]
            extra_attrs = rest[0] if rest else ()
            for name, value in fields.items():
                setattr(entry.manager, name, value)
            for mapping, size, value in aux:
                if value is _MISSING:
                    mapping.pop(size, None)
                else:
                    mapping[size] = value
            for owner, attr, value in extra_attrs:
                if value is _MISSING:
                    if hasattr(owner, attr):
                        delattr(owner, attr)
                else:
                    setattr(owner, attr, value)
            entry.omitted = omitted
            entry.pool = entry.manager.pool

    def _reset_entry_for_capture(
        self,
        entry: _ManagedGraphTarget,
        selected: Iterable[Any],
        sizes: set[int],
    ) -> None:
        with self.backend.device_context(self.worker):
            entry.pool = entry.manager.pool = self.backend.npu.graph_pool_handle()
        entry.omitted = entry.descriptors.difference(selected)
        entry.manager.graphs = {}
        entry.manager._graphs_captured = False
        _reset_optional_manager_buffers(entry.manager)
        for mapping, name in zip(self._entry_param_maps(entry), _PARAMS_FIELDS):
            for size in sizes:
                mapping[size] = None if name == "workspaces" else []

    def start(
        self,
        descriptors,
        sizes,
        *,
        extra_descriptors: Mapping[str, Iterable[Any]] | None = None,
    ):
        validated_extra: dict[str, tuple[Any, ...]] = {}
        if extra_descriptors is not None:
            for name, raw_descs in extra_descriptors.items():
                if name == "target":
                    raise BoxError("invalid_request", "extra_descriptors must not name 'target'")
                entry = self.entry(name)
                selected = tuple(raw_descs)
                if any(desc not in entry.descriptors for desc in selected):
                    raise BoxError(
                        "invalid_request",
                        f"selected descriptors for {name!r} must belong to its enrolled buckets",
                    )
                validated_extra[name] = selected

        self._reset_entry_for_capture(self._target_entry, descriptors, sizes)
        for name, selected in validated_extra.items():
            entry = self.entry(name)
            entry_sizes = {desc.num_tokens for desc in selected}
            self._reset_entry_for_capture(entry, selected, entry_sizes)

    def start_extend(self, descriptors, sizes):
        if self.manager.pool is not self.pool:
            raise BoxError("in_doubt", "the enrolled ACLGraph manager or pool changed")
        if self.pool is None:
            raise BoxError("invalid_request", "cannot extend graphs without an active graph pool")
        selected = tuple(descriptors)
        if not selected or any(desc not in self.descriptors for desc in selected):
            raise BoxError("invalid_request", "extend descriptors must belong to engine buckets")
        if any(desc in self.manager.graphs for desc in selected):
            raise BoxError("invalid_request", "extend descriptors must currently be omitted")
        self.omitted = self.omitted.difference(selected)
        for mapping, name in zip(self._param_maps(), _PARAMS_FIELDS):
            for size in sizes:
                mapping[size] = None if name == "workspaces" else []

    def drop_descriptors(self, descriptors):
        if self.manager.pool is not self.pool:
            raise BoxError("in_doubt", "the enrolled ACLGraph manager or pool changed")
        target_descs = tuple(descriptors)
        target_sizes = {desc.num_tokens for desc in target_descs}
        dropped: list[object] = []
        for desc in target_descs:
            graph = self.manager.graphs.pop(desc, None)
            if graph is not None:
                dropped.append(graph)
        graph = None
        self.omitted = self.omitted.union(target_descs)
        self.manager._graphs_captured = bool(self.manager.graphs)
        for mapping, name in zip(self._param_maps(), _PARAMS_FIELDS):
            for size in target_sizes:
                mapping[size] = None if name == "workspaces" else []
        if dropped:
            self.release(dropped)

    @contextmanager
    def session(self):
        from vllm.config import set_current_vllm_config
        from vllm.v1.worker.gpu import cudagraph_utils
        from vllm_ascend.worker.v2 import utils as ascend_v2_utils

        comm_switch = getattr(ascend_v2_utils, "communicator_switch", _MISSING)
        if comm_switch is not _MISSING and not callable(comm_switch):
            raise BoxError(
                "rebuild_failed",
                "vllm_ascend.worker.v2.utils.communicator_switch must be callable",
            )
        with (
            self.backend.device_context(self.worker),
            set_current_vllm_config(self.worker.vllm_config),
            ascend_v2_utils.torch_cuda_wrapper(),
            comm_switch() if comm_switch is not _MISSING else nullcontext(),
        ):
            if self.stream is None:
                self.stream = self.backend.npu.Stream(device=self.worker.device)
            capture = cudagraph_utils.graph_capture
            cudagraph_utils.graph_capture = lambda device, stream=None: capture(
                device, self.stream if stream is None else stream
            )
            try:
                yield
            finally:
                cudagraph_utils.graph_capture = capture

    def _capture_target(self, desc):
        saved = self.manager._capture_descs
        self.manager._capture_descs = {desc.cg_mode: [desc]}
        runner = self.runner
        try:
            self.manager.capture(
                runner.model,
                runner.model_state,
                runner.input_buffers,
                runner.intermediate_tensors,
                runner.block_tables,
                runner.attn_groups,
                runner.kv_cache_config,
                use_aux_hidden_state_outputs=runner.use_aux_hidden_state_outputs,
            )
        finally:
            self.manager._capture_descs = saved

    def capture(self, desc, *, manager_id: str = "target"):
        self.entry(manager_id).capture_fn(desc)

    def is_recording(self):
        return self.backend.is_stream_capturing()

    def synchronize(self):
        with self.backend.device_context(self.worker):
            if self.backend.is_stream_capturing():
                raise BoxError("in_doubt", "ACLGraph stream is still capturing")
            self.backend.synchronize(self.worker)
            if self.backend.is_stream_capturing():
                raise BoxError("in_doubt", "ACLGraph stream is still capturing")

    def memory(self):
        with self.backend.device_context(self.worker):
            npu = self.backend.npu
            return {
                "allocated": npu.memory_allocated(self.worker.device),
                "reserved": npu.memory_reserved(self.worker.device),
            }

    def teardown(self, extra_graphs, sizes):
        mem_before = self.memory()
        to_free_map: dict[int, object] = {}
        for entry in self.managed_entries:
            for graph in entry.manager.graphs.values():
                to_free_map[id(graph)] = graph
        for graph in extra_graphs:
            to_free_map[id(graph)] = graph
        if isinstance(extra_graphs, list):
            extra_graphs.clear()
        to_free = list(to_free_map.values())
        freed_count = len(to_free)
        to_free_map.clear()
        graph = None

        self._teardown_epoch = self.__dict__.get("_teardown_epoch", 0) + 1
        for entry in self.managed_entries:
            entry.omitted = entry.descriptors
            entry.manager.graphs = {}
            entry.manager._graphs_captured = False
            _reset_optional_manager_buffers(entry.manager)
            for owner, attr in entry.extra_state_attrs:
                if hasattr(owner, attr):
                    setattr(owner, attr, ())
            entry_sizes = (
                sizes if entry.name == "target" else {desc.num_tokens for desc in entry.descriptors}
            )
            for mapping, name in zip(self._entry_param_maps(entry), _PARAMS_FIELDS):
                for size in entry_sizes:
                    mapping[size] = None if name == "workspaces" else []
            entry.pool = entry.manager.pool = None

        self.release(to_free)
        mem_after = self.memory()
        return {
            "freed_graphs_count": freed_count,
            "teardown_memory_before": mem_before,
            "teardown_memory_after": mem_after,
        }

    def release(self, graphs):
        pending = list(graphs)
        if isinstance(graphs, list):
            graphs.clear()
        with self.backend.device_context(self.worker):
            self.backend.synchronize(self.worker)
            while pending:
                graph = pending.pop()
                for attr in ("tasks", "provider_sizes", "capture_resources"):
                    container = getattr(graph, attr, None)
                    clear = getattr(container, "clear", None)
                    if callable(clear):
                        clear()
                    container = clear = None
                reset = getattr(graph, "reset", None)
                if callable(reset):
                    reset()
                graph = reset = None
            gc.collect()
            self.backend.npu.empty_cache()
