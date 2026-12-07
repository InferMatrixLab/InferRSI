"""Native V2 Ascend graph ownership, selective capture, and parameter restoration."""

from __future__ import annotations

import gc
import importlib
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
_MISSING = object()


def _has_captured_speculator_graphs(runner, *, managed_managers: Iterable[Any] = ()) -> bool:
    """Return True if an unmanaged speculator graph manager holds captured graphs."""
    speculator = getattr(runner, "speculator", None)
    spec_manager = getattr(speculator, "cudagraph_manager", None)
    if spec_manager is None:
        return False
    if any(spec_manager is manager for manager in managed_managers):
        return False
    return bool(getattr(spec_manager, "_graphs_captured", False)) or _has_populated_entries(
        getattr(spec_manager, "graphs", None)
    )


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
        workspace_mod = importlib.import_module("vllm.v1.worker.workspace")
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
        from vllm_ascend.compilation.acl_graph import get_graph_params
        from vllm_ascend.utils import use_updatable_graph
        from vllm_ascend.worker.v2.aclgraph_utils import _get_graph_update_backend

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
        auto_speculator = self._maybe_enroll_flash_dfly_speculator(
            manager,
            extra_list,
            CUDAGraphMode,
            cuda_graph_manager_cls,
        )
        prospective_managers = [
            *(
                extra.manager
                for extra in extra_list
                if isinstance(extra, _ManagedGraphTarget) and extra.manager is not None
            ),
            *(
                (auto_speculator.manager,)
                if auto_speculator is not None
                else ()
            ),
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

        with set_current_vllm_config(worker.vllm_config):
            backend_cls = _get_graph_update_backend(self.runner.attn_groups)
            uses_global_params = not use_updatable_graph(backend_cls)
        params = get_graph_params() if uses_global_params else None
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
        all_extras = [*extra_list, *((auto_speculator,) if auto_speculator is not None else ())]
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
            if extra.pool is not None and any(extra.pool is existing.pool for existing in entries):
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
            owner_getter=lambda: getattr(
                getattr(self.runner, "speculator", None), "cudagraph_manager", None
            ),
            rebuild_with_target=True,
            batch_capture_fn=capture_batch,
            extra_state_attrs=((speculator, "graph_block_tables"),),
        )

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
        for entry in self.managed_entries:
            if entry.owner_getter is not None and entry.owner_getter() is not entry.manager:
                raise BoxError(
                    "in_doubt", f"the enrolled ACLGraph manager or pool changed ({entry.name})"
                )
            if entry.manager.pool is not entry.pool:
                raise BoxError(
                    "in_doubt", f"the enrolled ACLGraph manager or pool changed ({entry.name})"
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
