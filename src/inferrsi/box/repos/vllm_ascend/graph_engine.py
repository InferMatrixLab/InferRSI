"""Native V2 Ascend graph ownership, selective capture, and parameter restoration."""

from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import replace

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


class AscendGraphEngine:
    def __init__(self, backend, worker, config):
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
        self.manager = getattr(self.runner, "cudagraph_manager", None)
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
            or not isinstance(self.manager, ModelCudaGraphManager)
            or not self.manager.graphs
            or not self.manager._graphs_captured
            or getattr(self.manager, "ubatch_runner", None) is not None
            or getattr(self.manager, "breakable_cg_runner", None) is not None
            or getattr(self.runner, "lora_config", None) is not None
            or getattr(encoder, "cudagraph_manager", None) is not None
            or inner is not getattr(ModelState, "capture_inner_cudagraphs", None)
            or any(desc.cg_mode != CUDAGraphMode.FULL for desc in self.manager.graphs)
        ):
            raise BoxError("restart_required", "Box requires plain V2 FULL_DECODE_ONLY ACLGraph")

        with set_current_vllm_config(worker.vllm_config):
            backend_cls = _get_graph_update_backend(self.runner.attn_groups)
            uses_global_params = not use_updatable_graph(backend_cls)
        self.params = get_graph_params() if uses_global_params else None
        if uses_global_params and self.params is None:
            raise BoxError("restart_required", "ACLGraph attention parameters are unavailable")
        self.none_mode = CUDAGraphMode.NONE
        self.descriptors = frozenset(self.manager.graphs)
        self.omitted = frozenset()
        self.pool = self.manager.pool
        reuse_graph_pool = getattr(config, "reuse_graph_pool", False)
        if type(reuse_graph_pool) is not bool:
            raise BoxError("invalid_request", "reuse_graph_pool must be a bool")
        self.reuse_graph_pool = reuse_graph_pool
        self.last_pool_reused = False
        self.stream = getattr(self.manager, "capture_stream", None)
        self.verify()

    @property
    def graphs(self):
        return self.manager.graphs

    def verify(self):
        self.backend.validate_worker(self.worker, self.config, allow_graph=True)
        if _has_captured_speculator_graphs(self.runner):
            raise BoxError(
                "restart_required", "unmanaged speculator graph manager requires restart"
            )
        if self.runner.cudagraph_manager is not self.manager or self.manager.pool is not self.pool:
            raise BoxError("in_doubt", "the enrolled ACLGraph manager or pool changed")

    def attach(self, guard):
        original_replay = self.manager.run_fullgraph
        original_dispatch = self.manager.dispatch

        def run_fullgraph(desc):
            if self.manager.pool is not self.pool:
                raise StaleGraphReplayError("ACLGraph manager pool changed before replay")
            return guard.replay(
                desc.cg_mode,
                desc,
                self.graphs.get(desc),
                lambda: original_replay(desc),
            )

        def dispatch(num_reqs, num_tokens, *args, **kwargs):
            desc = original_dispatch(num_reqs, num_tokens, *args, **kwargs)
            if desc in self.omitted:
                return replace(
                    desc, cg_mode=self.none_mode, num_reqs=num_reqs, num_tokens=num_tokens
                )
            return desc

        self.manager.run_fullgraph = run_fullgraph
        self.manager.dispatch = dispatch

    def snapshot(self, sizes):
        fields = {
            name: getattr(self.manager, name)
            for name in _GRAPH_FIELDS
            if hasattr(self.manager, name)
        }
        aux = tuple(
            (mapping, size, mapping.get(size, _MISSING))
            for mapping in self._param_maps()
            for size in sizes
        )
        return fields, aux, self.omitted

    def restore(self, state):
        fields, aux, self.omitted = state
        for name, value in fields.items():
            setattr(self.manager, name, value)
        for mapping, size, value in aux:
            if value is _MISSING:
                mapping.pop(size, None)
            else:
                mapping[size] = value
        self.pool = self.manager.pool
        self.last_pool_reused = False

    def _param_maps(self):
        if self.params is None:
            return ()
        return tuple(getattr(self.params, name) for name in _PARAMS_FIELDS)

    def start(self, descriptors, sizes, *, allow_pool_reuse: bool = False):
        if allow_pool_reuse and self.reuse_graph_pool and self.pool is not None:
            if self.manager.pool is not self.pool:
                raise BoxError("in_doubt", "the enrolled ACLGraph manager or pool changed")
            self.last_pool_reused = True
        else:
            with self.backend.device_context(self.worker):
                self.pool = self.manager.pool = self.backend.npu.graph_pool_handle()
            self.last_pool_reused = False
        self.omitted = self.descriptors.difference(descriptors)
        self.manager.graphs = {}
        self.manager._graphs_captured = False
        self.manager.hidden_states = None
        self.manager.aux_hidden_states = []
        self.manager.intermediate_tensors = None
        for mapping, name in zip(self._param_maps(), _PARAMS_FIELDS):
            for size in sizes:
                mapping[size] = None if name == "workspaces" else []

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

    def capture(self, desc):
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
        to_free_map = {id(graph): graph for graph in self.manager.graphs.values()}
        for graph in extra_graphs:
            to_free_map[id(graph)] = graph
        if isinstance(extra_graphs, list):
            extra_graphs.clear()
        to_free = list(to_free_map.values())
        freed_count = len(to_free)
        to_free_map.clear()
        graph = None

        self.omitted = self.descriptors
        self.manager.graphs = {}
        self.manager._graphs_captured = False
        self.manager.hidden_states = None
        self.manager.aux_hidden_states = []
        self.manager.intermediate_tensors = None
        for mapping, name in zip(self._param_maps(), _PARAMS_FIELDS):
            for size in sizes:
                mapping[size] = None if name == "workspaces" else []
        if not keep_pool:
            self.pool = self.manager.pool = None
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
