"""Native V2 Ascend graph ownership, selective capture, and parameter restoration."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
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
_MISSING = object()


def _has_captured_speculator_graphs(runner) -> bool:
    """Return True if an unmanaged speculator graph manager holds captured graphs."""
    speculator = getattr(runner, "speculator", None)
    spec_manager = getattr(speculator, "cudagraph_manager", None)
    if spec_manager is None:
        return False
    return bool(getattr(spec_manager, "_graphs_captured", False)) or _has_populated_entries(
        getattr(spec_manager, "graphs", None)
    )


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
        if _has_captured_speculator_graphs(self.runner):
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
        reuse_graph_pool = getattr(config, "reuse_graph_pool", False)
        if type(reuse_graph_pool) is not bool:
            raise BoxError("invalid_request", "reuse_graph_pool must be a bool")
        self.reuse_graph_pool = reuse_graph_pool
        self.last_pool_reused = False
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
        for extra in extra_targets:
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
            seen.add(extra.name)
            entries.append(extra)
        self._entries: tuple[_ManagedGraphTarget, ...] = tuple(entries)
        self._entries_by_name: dict[str, _ManagedGraphTarget] = {
            entry.name: entry for entry in self._entries
        }
        self.verify()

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
        if _has_captured_speculator_graphs(self.runner):
            raise BoxError(
                "restart_required", "unmanaged speculator graph manager requires restart"
            )
        for entry in self.managed_entries:
            if entry.owner_getter is not None and entry.owner_getter() is not entry.manager:
                raise BoxError(
                    "in_doubt", f"the enrolled ACLGraph manager or pool changed ({entry.name})"
                )
            if entry.manager.pool is not entry.pool:
                raise BoxError(
                    "in_doubt", f"the enrolled ACLGraph manager or pool changed ({entry.name})"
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
        entry_states: dict[str, tuple[dict[str, Any], tuple, frozenset[Any], Any]] = {}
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
            entry_states[entry.name] = (fields, aux, entry.omitted, entry.pool)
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
            fields, _aux, _omitted, snap_pool = entry_states[entry.name]
            if entry.pool is None and (snap_pool is not None or fields.get("pool") is not None):
                raise BoxError(
                    "in_doubt",
                    f"cannot rebind torn-down pool for managed target {entry.name!r}",
                )
        for entry in entries:
            fields, aux, omitted, _pool = entry_states[entry.name]
            for name, value in fields.items():
                setattr(entry.manager, name, value)
            for mapping, size, value in aux:
                if value is _MISSING:
                    mapping.pop(size, None)
                else:
                    mapping[size] = value
            entry.omitted = omitted
            entry.pool = entry.manager.pool
        self.last_pool_reused = False

    def _reset_entry_for_capture(
        self,
        entry: _ManagedGraphTarget,
        selected: Iterable[Any],
        sizes: set[int],
        *,
        allow_pool_reuse: bool,
    ) -> bool:
        if allow_pool_reuse and self.reuse_graph_pool and entry.pool is not None:
            if entry.manager.pool is not entry.pool:
                raise BoxError(
                    "in_doubt", f"the enrolled ACLGraph manager or pool changed ({entry.name})"
                )
            reused = True
        else:
            with self.backend.device_context(self.worker):
                entry.pool = entry.manager.pool = self.backend.npu.graph_pool_handle()
            reused = False
        entry.omitted = entry.descriptors.difference(selected)
        entry.manager.graphs = {}
        entry.manager._graphs_captured = False
        entry.manager.hidden_states = None
        entry.manager.aux_hidden_states = []
        entry.manager.intermediate_tensors = None
        for mapping, name in zip(self._entry_param_maps(entry), _PARAMS_FIELDS):
            for size in sizes:
                mapping[size] = None if name == "workspaces" else []
        return reused

    def start(
        self,
        descriptors,
        sizes,
        *,
        allow_pool_reuse: bool = False,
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

        self.last_pool_reused = self._reset_entry_for_capture(
            self._target_entry,
            descriptors,
            sizes,
            allow_pool_reuse=allow_pool_reuse,
        )
        for name, selected in validated_extra.items():
            entry = self.entry(name)
            entry_sizes = {desc.num_tokens for desc in selected}
            self._reset_entry_for_capture(
                entry,
                selected,
                entry_sizes,
                allow_pool_reuse=False,
            )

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
        from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

        with (
            self.backend.device_context(self.worker),
            set_current_vllm_config(self.worker.vllm_config),
            torch_cuda_wrapper(),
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

    def teardown(self, extra_graphs, sizes, *, keep_pool: bool = False):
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
        keep_target_pool = bool(keep_pool and getattr(self, "reuse_graph_pool", False))
        for entry in self.managed_entries:
            entry.omitted = entry.descriptors
            entry.manager.graphs = {}
            entry.manager._graphs_captured = False
            entry.manager.hidden_states = None
            entry.manager.aux_hidden_states = []
            entry.manager.intermediate_tensors = None
            entry_sizes = (
                sizes if entry.name == "target" else {desc.num_tokens for desc in entry.descriptors}
            )
            for mapping, name in zip(self._entry_param_maps(entry), _PARAMS_FIELDS):
                for size in entry_sizes:
                    mapping[size] = None if name == "workspaces" else []
            if entry.name != "target" or not keep_target_pool:
                entry.pool = entry.manager.pool = None
        self.last_pool_reused = False

        self.release(to_free)
        mem_after = self.memory()
        return {
            "pool_reused": False,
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
