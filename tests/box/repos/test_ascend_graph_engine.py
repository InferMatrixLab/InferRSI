"""CPU unit tests for AscendGraphEngine fail-closed admission guards."""

from __future__ import annotations

import sys
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import count
from time import monotonic
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_ascend.graph_engine import AscendGraphEngine, _ManagedGraphTarget
from inferrsi.box.repos.vllm_common.graph_guard import StaleGraphReplayError
from inferrsi.box.repos.vllm_common.recapture import Recapture


class _FakeCUDAGraphMode:
    NONE = "NONE"
    FULL = "FULL"
    FULL_DECODE_ONLY = "FULL_DECODE_ONLY"


@dataclass(frozen=True)
class _FakeDesc:
    cg_mode: str
    num_tokens: int


class _FakeModelCudaGraphManager:
    def __init__(self, graphs):
        self.graphs = graphs
        self._graphs_captured = True
        self.pool = ("pool", 1)
        self.capture_stream = object()
        self.ubatch_runner = None
        self.breakable_cg_runner = None


class _FakeModelState:
    def capture_inner_cudagraphs(self):
        return None


def _install_vllm_stubs(monkeypatch):
    modules = {}

    def make_pkg(name):
        mod = ModuleType(name)
        mod.__path__ = []
        modules[name] = mod
        return mod

    make_pkg("vllm")
    vllm_config = ModuleType("vllm.config")
    vllm_config.CUDAGraphMode = _FakeCUDAGraphMode
    vllm_config.set_current_vllm_config = lambda _cfg: nullcontext()
    modules["vllm.config"] = vllm_config

    make_pkg("vllm.v1")
    make_pkg("vllm.v1.worker")
    make_pkg("vllm.v1.worker.gpu")
    cg_utils = ModuleType("vllm.v1.worker.gpu.cudagraph_utils")
    cg_utils.ModelCudaGraphManager = _FakeModelCudaGraphManager
    cg_utils.graph_capture = lambda _device, _stream=None: nullcontext()
    modules["vllm.v1.worker.gpu.cudagraph_utils"] = cg_utils

    make_pkg("vllm.v1.worker.gpu.model_states")
    ms_iface = ModuleType("vllm.v1.worker.gpu.model_states.interface")
    ms_iface.ModelState = _FakeModelState
    modules["vllm.v1.worker.gpu.model_states.interface"] = ms_iface

    make_pkg("vllm_ascend")
    make_pkg("vllm_ascend.compilation")
    acl_graph = ModuleType("vllm_ascend.compilation.acl_graph")
    acl_graph.get_graph_params = lambda: SimpleNamespace(
        events={}, workspaces={}, handles={}, attn_params={}
    )
    modules["vllm_ascend.compilation.acl_graph"] = acl_graph

    va_utils = ModuleType("vllm_ascend.utils")
    va_utils.use_updatable_graph = lambda _cls: True
    modules["vllm_ascend.utils"] = va_utils

    make_pkg("vllm_ascend.worker")
    make_pkg("vllm_ascend.worker.v2")
    aclgraph_utils = ModuleType("vllm_ascend.worker.v2.aclgraph_utils")
    aclgraph_utils._get_graph_update_backend = lambda _groups: object
    modules["vllm_ascend.worker.v2.aclgraph_utils"] = aclgraph_utils

    v2_utils = ModuleType("vllm_ascend.worker.v2.utils")
    v2_utils.torch_cuda_wrapper = nullcontext
    modules["vllm_ascend.worker.v2.utils"] = v2_utils

    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _make_worker(*, speculator=None):
    desc = _FakeDesc(cg_mode=_FakeCUDAGraphMode.FULL, num_tokens=1)
    manager = _FakeModelCudaGraphManager({desc: object()})
    state = _FakeModelState()
    state.encoder_runner = None
    runner = SimpleNamespace(
        cudagraph_manager=manager,
        model_state=state,
        lora_config=None,
        attn_groups=(),
        speculator=speculator,
    )
    compilation = SimpleNamespace(
        mode="NONE",
        cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY,
    )
    return SimpleNamespace(
        model_runner=runner,
        vllm_config=SimpleNamespace(compilation_config=compilation),
    )


class _FakeBackend:
    def validate_worker(self, worker, config, *, allow_graph=False):
        assert allow_graph is True


@pytest.mark.parametrize(
    "spec_manager",
    [
        SimpleNamespace(graphs={1: object()}, _graphs_captured=True),
        SimpleNamespace(graphs={1: object()}, _graphs_captured=False),
        SimpleNamespace(graphs={}, _graphs_captured=True),
        SimpleNamespace(graphs={"decode": [object()]}, _graphs_captured=False),
    ],
)
def test_rejects_unmanaged_captured_speculator_graph_manager(monkeypatch, spec_manager):
    _install_vllm_stubs(monkeypatch)
    worker = _make_worker(speculator=SimpleNamespace(cudagraph_manager=spec_manager))
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc:
        AscendGraphEngine(_FakeBackend(), worker, config=SimpleNamespace())
    assert exc.value.code == "restart_required"


@pytest.mark.parametrize(
    "speculator",
    [
        None,
        SimpleNamespace(cudagraph_manager=None),
        SimpleNamespace(cudagraph_manager=SimpleNamespace(graphs={}, _graphs_captured=False)),
        SimpleNamespace(
            cudagraph_manager=SimpleNamespace(graphs={"decode": []}, _graphs_captured=False)
        ),
    ],
)
def test_admits_without_captured_speculator_graphs(monkeypatch, speculator):
    _install_vllm_stubs(monkeypatch)
    worker = _make_worker(speculator=speculator)
    engine = AscendGraphEngine(_FakeBackend(), worker, config=SimpleNamespace())
    assert engine.pool == ("pool", 1)
    engine.verify()


def test_verify_fails_closed_if_speculator_captures_graphs_after_init(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    spec_manager = SimpleNamespace(graphs={}, _graphs_captured=False)
    worker = _make_worker(speculator=SimpleNamespace(cudagraph_manager=spec_manager))
    engine = AscendGraphEngine(_FakeBackend(), worker, config=SimpleNamespace())

    spec_manager.graphs[1] = object()
    spec_manager._graphs_captured = True
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc:
        engine.verify()
    assert exc.value.code == "restart_required"


def test_synchronize_fails_closed_when_stream_still_capturing(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    worker = _make_worker()
    sync_calls = []

    class _CapturingBackend(_FakeBackend):
        def device_context(self, _worker):
            return nullcontext()

        def is_stream_capturing(self):
            return True

        def synchronize(self, _worker):
            sync_calls.append(True)

    engine = AscendGraphEngine(_CapturingBackend(), worker, config=SimpleNamespace())
    with pytest.raises(BoxError, match="ACLGraph stream is still capturing") as exc:
        engine.synchronize()
    assert exc.value.code == "in_doubt"
    assert sync_calls == []


def test_ascend_graph_engine_rejects_removed_reuse_graph_pool_config(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    worker = _make_worker()
    default_engine = AscendGraphEngine(_FakeBackend(), worker, config=SimpleNamespace())
    assert not hasattr(default_engine, "reuse_graph_pool")
    assert not hasattr(default_engine, "last_pool_reused")

    for val in (True, False, 1, 0, "true", None):
        with pytest.raises(BoxError, match="reuse_graph_pool is not supported") as exc:
            AscendGraphEngine(_FakeBackend(), worker, config=SimpleNamespace(reuse_graph_pool=val))
        assert exc.value.code == "invalid_request"


@dataclass(frozen=True)
class _MultiDesc:
    cg_mode: str
    num_tokens: int
    num_reqs: int


class _FakeGraph:
    def __init__(self, label: str, value: int):
        self.label = label
        self.value = value
        self.released = False
        self.tasks = [object()]
        self.provider_sizes = {1: value}
        self.capture_resources = {"res": object()}

    def reset(self):
        assert self.tasks == []
        assert self.provider_sizes == {}
        assert self.capture_resources == {}
        self.released = True


class _PoolHandle:
    _seq = count(1)

    def __init__(self):
        self.token = next(self._seq)


class _MultiFakeManager(_FakeModelCudaGraphManager):
    def __init__(self, label: str, sizes: tuple[int, ...], value: int):
        graphs = {
            _MultiDesc(_FakeCUDAGraphMode.FULL, size, size): _FakeGraph(label, value)
            for size in sizes
        }
        super().__init__(graphs)
        self.label = label
        self.next_value = value
        self.pool = _PoolHandle()
        self._decode_descs = {desc.num_tokens: desc for desc in graphs}
        self._capture_descs = {_FakeCUDAGraphMode.FULL: list(graphs)}
        self.hidden_states = object()
        self.aux_hidden_states = [object()]
        self.intermediate_tensors = object()

    def dispatch(self, num_reqs, num_tokens, *_args, **_kwargs):
        return self._decode_descs[num_tokens]

    def run_fullgraph(self, desc):
        graph = self.graphs[desc]
        assert not graph.released
        return (self.label, graph.value)

    def capture(self, *_args, **_kwargs):
        for descs in self._capture_descs.values():
            for desc in descs:
                self.graphs[desc] = _FakeGraph(self.label, self.next_value)
        self._graphs_captured = True


class _MultiFakeBackend(_FakeBackend):
    def __init__(self, *, on_empty_cache=None):
        self.allocated_pools: list[_PoolHandle] = []
        self.empty_cache_calls = 0
        self._on_empty_cache = on_empty_cache

    def device_context(self, _worker):
        return nullcontext()

    def synchronize(self, _worker):
        return None

    def is_stream_capturing(self):
        return False

    @property
    def npu(self):
        backend = self

        def alloc_pool():
            pool = _PoolHandle()
            backend.allocated_pools.append(pool)
            return pool

        def empty_cache():
            backend.empty_cache_calls += 1
            if backend._on_empty_cache is not None:
                backend._on_empty_cache()

        return SimpleNamespace(
            graph_pool_handle=alloc_pool,
            empty_cache=empty_cache,
            memory_allocated=lambda _dev: 100,
            memory_reserved=lambda _dev: 200,
            Stream=lambda device=None: SimpleNamespace(device=device),
        )


def _make_multimanager_setup(
    monkeypatch,
    *,
    on_empty_cache=None,
    runner_speculator=None,
    spec_sizes: tuple[int, ...] = (1, 3),
):
    _install_vllm_stubs(monkeypatch)
    target_mgr = _MultiFakeManager("target", (1, 2), value=10)
    spec_mgr = _MultiFakeManager("speculator", spec_sizes, value=20)
    spec_owner = SimpleNamespace(manager=spec_mgr)
    spec_params = SimpleNamespace(
        events={size: [object()] for size in spec_sizes},
        workspaces={size: object() for size in spec_sizes},
        handles={size: [object()] for size in spec_sizes},
        attn_params={size: [object()] for size in spec_sizes},
    )

    def capture_spec(desc):
        spec_mgr.graphs[desc] = _FakeGraph("speculator", spec_mgr.next_value)
        spec_mgr._graphs_captured = True

    spec_target = _ManagedGraphTarget(
        name="speculator",
        manager=spec_mgr,
        capture_fn=capture_spec,
        descriptors=frozenset(spec_mgr.graphs),
        omitted=frozenset(),
        pool=spec_mgr.pool,
        params=spec_params,
        stream=spec_mgr.capture_stream,
        owner_getter=lambda: spec_owner.manager,
    )
    state = _FakeModelState()
    state.encoder_runner = None
    runner = SimpleNamespace(
        cudagraph_manager=target_mgr,
        model_state=state,
        lora_config=None,
        attn_groups=(),
        speculator=runner_speculator,
        model=object(),
        input_buffers=object(),
        intermediate_tensors=None,
        block_tables=object(),
        kv_cache_config=object(),
        use_aux_hidden_state_outputs=False,
    )
    compilation = SimpleNamespace(
        mode="NONE",
        cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY,
    )
    worker = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=runner,
        vllm_config=SimpleNamespace(compilation_config=compilation),
    )
    backend = _MultiFakeBackend(on_empty_cache=on_empty_cache)
    config = SimpleNamespace()
    engine = AscendGraphEngine(backend, worker, config, extra_targets=(spec_target,))
    graphs = Recapture(engine)
    return backend, worker, engine, graphs, target_mgr, spec_mgr, spec_owner, spec_params


def test_ascend_graph_engine_multimanager_dual_isolation_heterogeneous_descriptors_and_pools(
    monkeypatch,
):
    _, _, engine, graphs, target_mgr, spec_mgr, spec_owner, spec_params = (
        _make_multimanager_setup(monkeypatch)
    )
    assert engine.managed_names == ("target", "speculator")
    target_d1 = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    target_d2 = _MultiDesc(_FakeCUDAGraphMode.FULL, 2, 2)
    spec_d1 = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    spec_d3 = _MultiDesc(_FakeCUDAGraphMode.FULL, 3, 3)
    assert target_d1 == spec_d1
    assert target_d2 in engine.entry("target").descriptors
    assert target_d2 not in engine.entry("speculator").descriptors
    assert spec_d3 not in engine.entry("target").descriptors

    # Initial dual replay: same descriptor key on both managers routes independently
    # and keeps non-target buckets out of target's replay_buckets.
    assert target_mgr.run_fullgraph(target_d1) == ("target", 10)
    assert spec_mgr.run_fullgraph(spec_d1) == ("speculator", 20)
    assert graphs.guard.replay_buckets == {"1": 1}
    assert graphs.guard.manager_replay_buckets == {
        "target": {"1": 1},
        "speculator": {"1": 1},
    }

    # Selective target rebuild leaves speculator graphs, pool, omitted set, and replay untouched.
    snap0 = graphs.snapshot()
    orig_target_pool = engine.entry("target").pool
    orig_spec_pool = engine.entry("speculator").pool
    assert orig_target_pool.token != orig_spec_pool.token
    orig_target_g1 = target_mgr.graphs[target_d1]
    orig_spec_g1 = spec_mgr.graphs[spec_d1]

    target_mgr.next_value = 11
    receipt = graphs.rebuild((target_d1,), (), monotonic() + 5)
    assert receipt["captured_sizes"] == [1]
    assert receipt["eager_sizes"] == [2]
    assert engine.entry("target").pool.token != orig_target_pool.token
    assert engine.entry("speculator").pool is orig_spec_pool
    assert target_mgr.dispatch(2, 2).cg_mode == _FakeCUDAGraphMode.NONE
    assert spec_mgr.dispatch(1, 1).cg_mode == _FakeCUDAGraphMode.FULL
    assert spec_mgr.dispatch(3, 3).cg_mode == _FakeCUDAGraphMode.FULL
    assert target_mgr.run_fullgraph(target_d1) == ("target", 11)
    assert spec_mgr.run_fullgraph(spec_d1) == ("speculator", 20)
    assert spec_mgr.run_fullgraph(spec_d3) == ("speculator", 20)

    # Stale target graph fails closed while speculator's identical descriptor stays live.
    candidate = graphs.snapshot()
    new_target_g1 = target_mgr.graphs[target_d1]
    target_mgr.graphs[target_d1] = orig_target_g1
    with pytest.raises(StaleGraphReplayError):
        target_mgr.run_fullgraph(target_d1)
    assert spec_mgr.run_fullgraph(spec_d1) == ("speculator", 20)
    target_mgr.graphs[target_d1] = new_target_g1

    # Restore and release: target candidate graphs are released; speculator stays alive.
    graphs.restore(snap0)
    graphs.release((candidate,), (snap0,))
    assert new_target_g1.released is True
    assert orig_target_g1.released is False
    assert orig_spec_g1.released is False
    assert target_mgr.run_fullgraph(target_d1) == ("target", 10)
    assert spec_mgr.run_fullgraph(spec_d1) == ("speculator", 20)

    # Heterogeneous start(..., extra_descriptors=...) resets each entry independently
    # with distinct fresh pools (#870) and independent omitted sets.
    spec_events_before = spec_params.events[3]
    target_mgr.next_value = 12
    spec_mgr.next_value = 22
    engine.start((target_d1,), {1}, extra_descriptors={"speculator": (spec_d3,)})
    graphs.guard.advance({_FakeCUDAGraphMode.FULL}, manager_id="target")
    graphs.guard.advance({_FakeCUDAGraphMode.FULL}, manager_id="speculator")
    target_pool_2 = engine.entry("target").pool
    spec_pool_2 = engine.entry("speculator").pool
    assert target_pool_2 is not spec_pool_2
    assert target_pool_2.token != spec_pool_2.token
    assert target_pool_2.token != orig_target_pool.token
    assert spec_pool_2.token != orig_spec_pool.token
    assert spec_params.events[3] is not spec_events_before

    assert target_mgr.dispatch(1, 1).cg_mode == _FakeCUDAGraphMode.FULL
    assert target_mgr.dispatch(2, 2).cg_mode == _FakeCUDAGraphMode.NONE
    assert spec_mgr.dispatch(1, 1).cg_mode == _FakeCUDAGraphMode.NONE
    assert spec_mgr.dispatch(3, 3).cg_mode == _FakeCUDAGraphMode.FULL

    engine.capture(target_d1)
    engine.capture(spec_d3, manager_id="speculator")
    graphs.guard.stamp(_FakeCUDAGraphMode.FULL, target_d1, target_mgr.graphs[target_d1])
    graphs.guard.stamp(
        _FakeCUDAGraphMode.FULL,
        spec_d3,
        spec_mgr.graphs[spec_d3],
        manager_id="speculator",
    )
    assert target_mgr.run_fullgraph(target_d1) == ("target", 12)
    assert spec_mgr.run_fullgraph(spec_d3) == ("speculator", 22)

    # Cross-manager graph swap and stale speculator descriptor both fail closed.
    spec_mgr.graphs[spec_d1] = target_mgr.graphs[target_d1]
    with pytest.raises(StaleGraphReplayError):
        spec_mgr.run_fullgraph(spec_d1)
    del spec_mgr.graphs[spec_d1]

    # Per-entry verify checks pool drift and owner_getter drift on non-target entries too.
    engine.verify()
    saved_spec_pool = spec_mgr.pool
    spec_mgr.pool = _PoolHandle()
    with pytest.raises(BoxError, match="speculator") as exc:
        engine.verify()
    assert exc.value.code == "in_doubt"
    with pytest.raises(StaleGraphReplayError, match="speculator"):
        spec_mgr.run_fullgraph(spec_d3)
    spec_mgr.pool = saved_spec_pool
    engine.verify()

    spec_owner.manager = object()
    with pytest.raises(BoxError, match="speculator") as exc:
        engine.verify()
    assert exc.value.code == "in_doubt"
    spec_owner.manager = spec_mgr
    engine.verify()


def test_ascend_graph_engine_multimanager_teardown_drops_refs_forbids_pool_rebind(monkeypatch):
    tracked: dict[str, weakref.ref] = {}
    alive_at_empty_cache: list[dict[str, bool]] = []

    def record_alive():
        alive_at_empty_cache.append({k: ref() is not None for k, ref in tracked.items()})

    # 1. Teardown unconditionally clears ALL managers' pools and collects all graph
    #    references before npu.empty_cache().
    backend, _, engine, graphs, target_mgr, spec_mgr, _, _ = _make_multimanager_setup(
        monkeypatch, on_empty_cache=record_alive
    )
    for idx, graph in enumerate(target_mgr.graphs.values()):
        tracked[f"target_{idx}"] = weakref.ref(graph)
    for idx, graph in enumerate(spec_mgr.graphs.values()):
        tracked[f"spec_{idx}"] = weakref.ref(graph)
    graph = None

    teardown_info = graphs.teardown()
    assert teardown_info["freed_graphs_count"] == 4
    assert "pool_reused" not in teardown_info
    assert backend.empty_cache_calls == 1
    assert alive_at_empty_cache == [
        {"target_0": False, "target_1": False, "spec_0": False, "spec_1": False}
    ]
    assert engine.entry("target").pool is None
    assert target_mgr.pool is None
    assert engine.entry("speculator").pool is None
    assert spec_mgr.pool is None
    assert target_mgr.graphs == {}
    assert spec_mgr.graphs == {}

    # Recapture.restore(released_state) refuses to restore after teardown.
    with pytest.raises(BoxError, match="released graph snapshot") as exc:
        graphs.restore(graphs.released_state())
    assert exc.value.code == "in_doubt"

    # 2. Direct engine.restore() with a pre-teardown native snapshot MUST NOT rebind
    #    torn-down pools.
    _, _, eng2, graphs2, target_mgr2, spec_mgr2, _, _ = _make_multimanager_setup(monkeypatch)
    pre_teardown_native = eng2.snapshot({1, 2})
    graphs2.teardown()
    assert eng2.entry("target").pool is None
    assert target_mgr2.pool is None
    assert eng2.entry("speculator").pool is None
    assert spec_mgr2.pool is None
    with pytest.raises(BoxError, match="pool teardown") as exc:
        eng2.restore(pre_teardown_native)
    assert exc.value.code == "in_doubt"
    assert eng2.entry("target").pool is None
    assert target_mgr2.pool is None
    assert eng2.entry("speculator").pool is None
    assert spec_mgr2.pool is None

    # Stale graph reinjection on either manager after teardown fails closed.
    d1 = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    target_mgr2.graphs[d1] = _FakeGraph("target", 99)
    spec_mgr2.graphs[d1] = _FakeGraph("speculator", 99)
    with pytest.raises(StaleGraphReplayError):
        target_mgr2.run_fullgraph(d1)
    with pytest.raises(StaleGraphReplayError):
        spec_mgr2.run_fullgraph(d1)


def test_ascend_graph_engine_multimanager_validation_and_unmanaged_speculator_guard(monkeypatch):
    # 1. Unmanaged runner.speculator.cudagraph_manager STILL fails closed in __init__ and verify
    #    even when extra_targets is supplied.
    unmanaged_spec = SimpleNamespace(graphs={1: object()}, _graphs_captured=True)
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc:
        _make_multimanager_setup(
            monkeypatch,
            runner_speculator=SimpleNamespace(cudagraph_manager=unmanaged_spec),
        )
    assert exc.value.code == "restart_required"

    live_spec = SimpleNamespace(graphs={}, _graphs_captured=False)
    _, worker, engine, _, target_mgr, spec_mgr, _, _ = _make_multimanager_setup(
        monkeypatch,
        runner_speculator=SimpleNamespace(cudagraph_manager=live_spec),
    )
    live_spec.graphs[1] = object()
    live_spec._graphs_captured = True
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc:
        engine.verify()
    assert exc.value.code == "restart_required"
    live_spec.graphs.clear()
    live_spec._graphs_captured = False
    engine.verify()

    # 2. Invalid extra_descriptors in start() fail closed BEFORE mutating target.
    orig_target_pool = engine.pool
    orig_target_graphs = target_mgr.graphs
    target_d1 = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    bad_spec_desc = _MultiDesc(_FakeCUDAGraphMode.FULL, 99, 99)
    for bad_extra in (
        {"target": (target_d1,)},
        {"nonexistent": (target_d1,)},
        {"speculator": (bad_spec_desc,)},
    ):
        with pytest.raises(BoxError) as exc:
            engine.start((target_d1,), {1}, extra_descriptors=bad_extra)
        assert exc.value.code == "invalid_request"
        assert engine.pool is orig_target_pool
        assert target_mgr.graphs is orig_target_graphs

    # 3. Invalid extra_targets rejected at __init__.
    backend = _MultiFakeBackend()
    cfg = SimpleNamespace()
    valid_spec = _MultiFakeManager("aux", (1,), value=30)
    bad_targets = [
        ("not-a-target",),
        (
            _ManagedGraphTarget(
                name="target",
                manager=valid_spec,
                capture_fn=lambda _d: None,
                descriptors=frozenset(valid_spec.graphs),
                omitted=frozenset(),
                pool=valid_spec.pool,
            ),
        ),
        (
            _ManagedGraphTarget(
                name="dup",
                manager=valid_spec,
                capture_fn=lambda _d: None,
                descriptors=frozenset(valid_spec.graphs),
                omitted=frozenset(),
                pool=valid_spec.pool,
            ),
            _ManagedGraphTarget(
                name="dup",
                manager=_MultiFakeManager("aux2", (1,), value=31),
                capture_fn=lambda _d: None,
                descriptors=frozenset(valid_spec.graphs),
                omitted=frozenset(),
                pool=_PoolHandle(),
            ),
        ),
        (
            _ManagedGraphTarget(
                name="shared_mgr",
                manager=target_mgr,
                capture_fn=lambda _d: None,
                descriptors=frozenset(target_mgr.graphs),
                omitted=frozenset(),
                pool=_PoolHandle(),
            ),
        ),
        (
            _ManagedGraphTarget(
                name="shared_pool",
                manager=valid_spec,
                capture_fn=lambda _d: None,
                descriptors=frozenset(valid_spec.graphs),
                omitted=frozenset(),
                pool=target_mgr.pool,
            ),
        ),
        (
            _ManagedGraphTarget(
                name="bad_capture",
                manager=valid_spec,
                capture_fn=None,
                descriptors=frozenset(valid_spec.graphs),
                omitted=frozenset(),
                pool=valid_spec.pool,
            ),
        ),
        (
            _ManagedGraphTarget(
                name="bad_descs",
                manager=valid_spec,
                capture_fn=lambda _d: None,
                descriptors=frozenset(),
                omitted=frozenset(),
                pool=valid_spec.pool,
            ),
        ),
    ]
    for extras in bad_targets:
        with pytest.raises(BoxError) as exc:
            AscendGraphEngine(backend, worker, cfg, extra_targets=extras)
        assert exc.value.code == "invalid_request"
    assert spec_mgr.pool is not None


def test_ascend_graph_engine_multimanager_drop_extend_preserves_same_descriptor_auxiliary(
    monkeypatch,
):
    _, _, engine, graphs, target_mgr, spec_mgr, _, _ = _make_multimanager_setup(
        monkeypatch, spec_sizes=(1, 2, 3)
    )
    target_d1 = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    target_d2 = _MultiDesc(_FakeCUDAGraphMode.FULL, 2, 2)
    spec_d2 = _MultiDesc(_FakeCUDAGraphMode.FULL, 2, 2)
    assert target_d2 == spec_d2

    orig_spec_pool = engine.entry("speculator").pool
    orig_spec_g2 = spec_mgr.graphs[spec_d2]
    orig_spec_stamp = graphs.guard.stamps[("speculator", spec_d2)]

    # 1. Selectively rebuild target on [1] (omitting 2); speculator keeps FULL(2) live.
    target_mgr.next_value = 11
    graphs.rebuild((target_d1,), (), monotonic() + 5)
    assert target_d2 not in target_mgr.graphs
    assert spec_mgr.graphs[spec_d2] is orig_spec_g2
    assert spec_mgr.run_fullgraph(spec_d2) == ("speculator", 20)

    # 2. Extend target with shared descriptor FULL(2), then drop_extend():
    #    target FULL(2) is dropped/invalidated while speculator FULL(2) stamp, graph,
    #    pool, and replay remain completely untouched.
    target_mgr.next_value = 15
    receipt, ext_state = graphs.extend((target_d2,), (), monotonic() + 5)
    assert receipt["extended_sizes"] == [2]
    assert target_mgr.run_fullgraph(target_d2) == ("target", 15)
    assert spec_mgr.run_fullgraph(spec_d2) == ("speculator", 20)

    dropped_target_g2 = target_mgr.graphs[target_d2]
    graphs.drop_extend(ext_state)
    assert dropped_target_g2.released is True
    assert target_d2 not in target_mgr.graphs
    assert target_d2 in engine.entry("target").omitted
    assert target_mgr.dispatch(2, 2).cg_mode == _FakeCUDAGraphMode.NONE
    assert target_mgr.run_fullgraph(target_d1) == ("target", 11)
    target_mgr.graphs[target_d2] = dropped_target_g2
    with pytest.raises(StaleGraphReplayError):
        target_mgr.run_fullgraph(target_d2)
    del target_mgr.graphs[target_d2]

    assert graphs.guard.stamps[("speculator", spec_d2)] == orig_spec_stamp
    assert spec_mgr.graphs[spec_d2] is orig_spec_g2
    assert orig_spec_g2.released is False
    assert engine.entry("speculator").pool is orig_spec_pool
    assert spec_mgr.pool is orig_spec_pool
    assert spec_mgr.dispatch(2, 2).cg_mode == _FakeCUDAGraphMode.FULL
    assert spec_mgr.run_fullgraph(spec_d2) == ("speculator", 20)

    # 3. Mid-extend failure rollback on target FULL(2) also leaves speculator FULL(2) intact.
    orig_capture = target_mgr.capture

    def failing_capture(*args, **kwargs):
        orig_capture(*args, **kwargs)
        raise RuntimeError("injected target extend failure")

    target_mgr.capture = failing_capture
    try:
        with pytest.raises(BoxError) as exc:
            graphs.extend((target_d2,), (), monotonic() + 5)
        assert exc.value.code == "rebuild_failed"
    finally:
        target_mgr.capture = orig_capture

    assert target_d2 not in target_mgr.graphs
    assert target_mgr.run_fullgraph(target_d1) == ("target", 11)
    assert graphs.guard.stamps[("speculator", spec_d2)] == orig_spec_stamp
    assert spec_mgr.graphs[spec_d2] is orig_spec_g2
    assert orig_spec_g2.released is False
    assert engine.entry("speculator").pool is orig_spec_pool
    assert spec_mgr.pool is orig_spec_pool
    assert spec_mgr.run_fullgraph(spec_d2) == ("speculator", 20)

    # 4. Advancing speculator's epoch does not invalidate target's active ExtendState.
    target_mgr.next_value = 16
    _, ext_state2 = graphs.extend((target_d2,), (), monotonic() + 5)
    graphs.guard.advance({_FakeCUDAGraphMode.FULL}, manager_id="speculator")
    graphs.drop_extend(ext_state2)
    assert target_d2 not in target_mgr.graphs
    assert target_mgr.run_fullgraph(target_d1) == ("target", 11)


class _BlockTableTensor:
    def __init__(self, generation: int, layer: int):
        self.generation = generation
        self.layer = layer


class _FakeBaseCudaGraphManager:
    """Plain CudaGraphManager stand-in (without ModelCudaGraphManager buffers)."""

    def __init__(
        self,
        sizes: tuple[int, ...],
        *,
        cudagraph_mode: str = _FakeCUDAGraphMode.FULL_DECODE_ONLY,
        pool=None,
    ):
        self.cudagraph_mode = cudagraph_mode
        self.pool = _PoolHandle() if pool is None else pool
        self.capture_stream = object()
        self.ubatch_runner = None
        self.breakable_cg_runner = None
        self._graphs_captured = True
        self._decode_descs = {
            size: _MultiDesc(_FakeCUDAGraphMode.FULL, size, size) for size in sizes
        }
        self._capture_descs = {_FakeCUDAGraphMode.FULL: list(self._decode_descs.values())}
        self.graphs: dict[_MultiDesc, Any] = {}
        self.capture_invocations: list[tuple[_MultiDesc, ...]] = []

    def dispatch(self, num_reqs, num_tokens, *_args, **_kwargs):
        return self._decode_descs[num_tokens]

    def run_fullgraph(self, desc):
        graph = self.graphs[desc]
        assert not graph.released
        return graph.payload

    def capture(self, create_forward_fn, progress_bar_desc: str = "", stream=None):
        descs = tuple(self._capture_descs.get(_FakeCUDAGraphMode.FULL, ()))
        self.capture_invocations.append(descs)
        for desc in descs:
            forward_fn = create_forward_fn(desc, False)
            graph = forward_fn(_FakeCUDAGraphMode.FULL)
            self.graphs[desc] = graph
        self._graphs_captured = bool(self.graphs)


class _RecordedSpecGraph:
    def __init__(self, value: int, block_tables: tuple[_BlockTableTensor, ...]):
        self.value = value
        self.block_tables = block_tables
        self.released = False

    @property
    def payload(self):
        return (self.value, self.block_tables)

    def reset(self):
        self.released = True
        self.block_tables = ()


def _make_flash_dfly_class(
    *,
    name: str = "FlashDFlySpeculator",
    module: str = "vllm_ascend.models.hy_v4_flash.dfly_speculator",
    capture_override=None,
):
    class _Speculator:
        def __init__(self, cudagraph_manager, *, on_forward=None):
            self.cudagraph_manager = cudagraph_manager
            self.on_forward = on_forward
            self.next_value = 100
            self.capture_calls = 0
            self.generation = 0
            self.graph_block_tables = (
                _BlockTableTensor(0, 0),
                _BlockTableTensor(0, 1),
            )
            for desc in cudagraph_manager._decode_descs.values():
                cudagraph_manager.graphs[desc] = _RecordedSpecGraph(
                    self.next_value, self.graph_block_tables
                )
            cudagraph_manager._graphs_captured = bool(cudagraph_manager.graphs)

        def capture(self):
            self.capture_calls += 1
            if self.cudagraph_manager is None:
                return
            self.generation += 1
            tables = (
                _BlockTableTensor(self.generation, 0),
                _BlockTableTensor(self.generation, 1),
            )
            self.graph_block_tables = tables

            def prepare(desc, _warmup):
                bound_tables = self.graph_block_tables

                def forward(_mode):
                    if self.on_forward is not None:
                        self.on_forward(desc)
                    return _RecordedSpecGraph(self.next_value, bound_tables)

                return forward

            self.cudagraph_manager.capture(
                prepare, progress_bar_desc="Capturing HYV4 DFly ACLGraphs"
            )

    if capture_override is not None:
        _Speculator.capture = capture_override
    _Speculator.__name__ = name
    _Speculator.__qualname__ = name
    _Speculator.__module__ = module
    return _Speculator


def _make_flash_dfly_setup(
    monkeypatch,
    *,
    target_sizes: tuple[int, ...] = (6, 12),
    spec_sizes: tuple[int, ...] = (6, 12),
    on_empty_cache=None,
    on_spec_forward=None,
    spec_enforce_eager: bool = False,
):
    _install_vllm_stubs(monkeypatch)
    sys.modules["vllm.v1.worker.gpu.cudagraph_utils"].CudaGraphManager = (
        _FakeBaseCudaGraphManager
    )
    target_mgr = _MultiFakeManager("target", target_sizes, value=10)
    spec_mgr = _FakeBaseCudaGraphManager(spec_sizes)
    spec_cls = _make_flash_dfly_class()
    speculator = spec_cls(spec_mgr, on_forward=on_spec_forward)
    state = _FakeModelState()
    state.encoder_runner = None
    runner = SimpleNamespace(
        cudagraph_manager=target_mgr,
        model_state=state,
        lora_config=None,
        attn_groups=(),
        speculator=speculator,
        model=object(),
        input_buffers=object(),
        intermediate_tensors=None,
        block_tables=object(),
        kv_cache_config=object(),
        use_aux_hidden_state_outputs=False,
    )
    compilation = SimpleNamespace(
        mode="NONE",
        cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY,
    )
    speculative_config = SimpleNamespace(enforce_eager=spec_enforce_eager)
    worker = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=runner,
        vllm_config=SimpleNamespace(
            compilation_config=compilation,
            speculative_config=speculative_config,
        ),
    )
    backend = _MultiFakeBackend(on_empty_cache=on_empty_cache)
    config = SimpleNamespace()
    engine = AscendGraphEngine(backend, worker, config)
    graphs = Recapture(engine)
    return backend, worker, engine, graphs, target_mgr, spec_mgr, speculator


def test_flash_dfly_speculator_auto_enrollment_joint_rebuild_shared_block_tables_and_undo(
    monkeypatch,
):
    from inferrsi.box.kernel.witness import WitnessWindow, record_hit

    draft_target = "vllm_ascend.models.hy_v4_flash.dfly:forward"
    recording = False

    def on_spec_forward(_desc):
        nonlocal recording
        recording = True
        try:
            record_hit(draft_target)
        finally:
            recording = False

    backend, _, engine, graphs, target_mgr, spec_mgr, speculator = _make_flash_dfly_setup(
        monkeypatch,
        target_sizes=(6, 12),
        spec_sizes=(6, 12),
        on_spec_forward=on_spec_forward,
    )
    backend.is_stream_capturing = lambda: recording

    assert engine.managed_names == ("target", "speculator")
    assert engine.entry("speculator").rebuild_with_target is True
    assert not hasattr(spec_mgr, "hidden_states")
    assert not hasattr(spec_mgr, "aux_hidden_states")
    assert not hasattr(spec_mgr, "intermediate_tensors")

    d6 = _MultiDesc(_FakeCUDAGraphMode.FULL, 6, 6)
    d12 = _MultiDesc(_FakeCUDAGraphMode.FULL, 12, 12)
    orig_tables = speculator.graph_block_tables
    orig_target_pool = engine.entry("target").pool
    orig_spec_pool = engine.entry("speculator").pool
    assert orig_target_pool is not orig_spec_pool

    assert target_mgr.run_fullgraph(d6) == ("target", 10)
    assert spec_mgr.run_fullgraph(d6) == (100, orig_tables)
    assert graphs.guard.replay_buckets == {"6": 1}
    assert graphs.guard.manager_replay_buckets == {"target": {"6": 1}, "speculator": {"6": 1}}

    snap0 = graphs.snapshot()
    target_mgr.next_value = 11
    speculator.next_value = 200
    receipt = graphs.rebuild((d6, d12), (draft_target,), monotonic() + 5)

    # Single speculator.capture() invocation shares one graph_block_tables across all buckets,
    # capturing largest-first matching vLLM pool allocation order.
    assert speculator.capture_calls == 1
    assert spec_mgr.capture_invocations == [(d12,), (d6,)]
    new_tables = speculator.graph_block_tables
    assert new_tables is not orig_tables
    assert spec_mgr.graphs[d6].block_tables is new_tables
    assert spec_mgr.graphs[d12].block_tables is new_tables
    assert not hasattr(spec_mgr, "hidden_states")
    assert not hasattr(spec_mgr, "aux_hidden_states")
    assert not hasattr(spec_mgr, "intermediate_tensors")

    assert engine.entry("speculator").pool is not orig_spec_pool
    assert engine.entry("speculator").pool is not engine.entry("target").pool
    assert receipt["captured_sizes"] == [6, 12]
    assert receipt["recorded_capture_calls"][draft_target] == 2
    assert receipt["managed_graphs"] == {
        "speculator": {
            "captured_sizes": [6, 12],
            "eager_sizes": [],
            "code_epoch": graphs.guard.code_epochs["speculator"],
        }
    }
    assert graphs.describe()["managed_graphs"] == receipt["managed_graphs"]

    # Replay witness attribution works for speculator without polluting target replay_buckets.
    window = WitnessWindow((draft_target,), track_graphs=True)
    assert target_mgr.run_fullgraph(d6) == ("target", 11)
    assert spec_mgr.run_fullgraph(d6) == (200, new_tables)
    assert spec_mgr.run_fullgraph(d12) == (200, new_tables)
    _, witness_counts = window.finish()
    assert witness_counts[draft_target]["hit"] is True
    assert witness_counts[draft_target]["calls"] == 2
    assert graphs.guard.replay_buckets == {"6": 2}
    assert graphs.guard.manager_replay_buckets["speculator"] == {"6": 2, "12": 1}

    # Zero-recapture restore puts back BOTH managers' graphs, pools, and graph_block_tables.
    graphs.restore(snap0)
    assert speculator.graph_block_tables is orig_tables
    assert engine.entry("target").pool is orig_target_pool
    assert engine.entry("speculator").pool is orig_spec_pool
    assert target_mgr.run_fullgraph(d6) == ("target", 10)
    assert spec_mgr.run_fullgraph(d6) == (100, orig_tables)
    assert spec_mgr.run_fullgraph(d12) == (100, orig_tables)


def test_flash_dfly_speculator_selective_disjoint_release_old_and_capture_failures(monkeypatch):
    # 1. Partial selective sizes=[6] omits 12 on both target and speculator.
    _, _, engine, graphs, target_mgr, spec_mgr, speculator = _make_flash_dfly_setup(
        monkeypatch, target_sizes=(6, 12), spec_sizes=(6, 12)
    )
    d6 = _MultiDesc(_FakeCUDAGraphMode.FULL, 6, 6)
    d12 = _MultiDesc(_FakeCUDAGraphMode.FULL, 12, 12)
    old_spec_g12 = spec_mgr.graphs[d12]
    target_mgr.next_value = 12
    speculator.next_value = 202

    receipt = graphs.rebuild((d6,), (), monotonic() + 5)
    assert speculator.capture_calls == 1
    assert set(target_mgr.graphs) == {d6}
    assert set(spec_mgr.graphs) == {d6}
    assert spec_mgr.dispatch(12, 12).cg_mode == _FakeCUDAGraphMode.NONE
    assert receipt["managed_graphs"]["speculator"]["captured_sizes"] == [6]
    assert receipt["managed_graphs"]["speculator"]["eager_sizes"] == [12]
    spec_mgr.graphs[d12] = old_spec_g12
    with pytest.raises(StaleGraphReplayError):
        spec_mgr.run_fullgraph(d12)
    del spec_mgr.graphs[d12]

    # 2. Disjoint sizes (target selects [1], speculator only has [6, 12]):
    #    speculator.capture() is skipped and all draft buckets run eager (no stale replay).
    _, _, eng_disj, graphs_disj, _, spec_mgr_disj, spec_disj = _make_flash_dfly_setup(
        monkeypatch, target_sizes=(1, 6), spec_sizes=(6, 12)
    )
    d1 = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    stale_spec_g6 = spec_mgr_disj.graphs[d6]
    receipt_disj = graphs_disj.rebuild((d1,), (), monotonic() + 5)
    assert spec_disj.capture_calls == 0
    assert spec_mgr_disj.graphs == {}
    assert eng_disj.entry("speculator").omitted == frozenset({d6, d12})
    assert receipt_disj["managed_graphs"]["speculator"]["captured_sizes"] == []
    assert receipt_disj["managed_graphs"]["speculator"]["eager_sizes"] == [6, 12]
    spec_mgr_disj.graphs[d6] = stale_spec_g6
    with pytest.raises(StaleGraphReplayError):
        spec_mgr_disj.run_fullgraph(d6)
    del spec_mgr_disj.graphs[d6]

    # 3. release_old=True drops old graphs AND old graph_block_tables before npu.empty_cache(),
    #    and allocates distinct fresh pools for BOTH target and speculator.
    tracked: dict[str, weakref.ref] = {}
    alive_at_empty_cache: list[dict[str, bool]] = []

    def record_alive():
        alive_at_empty_cache.append({k: r() is not None for k, r in tracked.items()})

    _, _, eng_ro, graphs_ro, target_ro, spec_ro, speculator_ro = _make_flash_dfly_setup(
        monkeypatch,
        target_sizes=(6, 12),
        spec_sizes=(6, 12),
        on_empty_cache=record_alive,
    )
    orig_target_pool = eng_ro.entry("target").pool
    orig_spec_pool = eng_ro.entry("speculator").pool
    tracked["target_6"] = weakref.ref(target_ro.graphs[d6])
    tracked["spec_6"] = weakref.ref(spec_ro.graphs[d6])
    tracked["block_table_0"] = weakref.ref(speculator_ro.graph_block_tables[0])

    receipt_ro = graphs_ro.rebuild((d6,), (), monotonic() + 5, release_old=True)
    assert alive_at_empty_cache == [
        {"target_6": False, "spec_6": False, "block_table_0": False}
    ]
    assert receipt_ro["release_old"] is True
    assert "pool_reused" not in receipt_ro
    assert eng_ro.entry("target").pool is not orig_target_pool
    assert eng_ro.entry("speculator").pool is not orig_spec_pool
    assert eng_ro.entry("speculator").pool is not eng_ro.entry("target").pool
    assert eng_ro.entry("speculator").pool is not orig_target_pool
    assert spec_ro.run_fullgraph(d6) == (100, speculator_ro.graph_block_tables)

    # 4. Mid-speculator-capture failure restores spec_manager.capture/_capture_descs and
    #    allows full snapshot restore (including original graph_block_tables).
    _, _, eng_fail, graphs_fail, target_fail, spec_fail, speculator_fail = (
        _make_flash_dfly_setup(monkeypatch, target_sizes=(6, 12), spec_sizes=(6, 12))
    )
    snap_fail = graphs_fail.snapshot()
    orig_fail_tables = speculator_fail.graph_block_tables
    orig_mgr_capture = spec_fail.capture
    orig_mgr_descs = spec_fail._capture_descs
    seen_buckets = []

    def fail_on_second(desc):
        seen_buckets.append(desc)
        if len(seen_buckets) == 2:
            raise RuntimeError("injected speculator second-bucket failure")

    speculator_fail.on_forward = fail_on_second
    with pytest.raises(BoxError) as exc:
        graphs_fail.rebuild((d6, d12), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert spec_fail.capture == orig_mgr_capture
    assert spec_fail._capture_descs == orig_mgr_descs
    graphs_fail.restore(snap_fail)
    assert speculator_fail.graph_block_tables is orig_fail_tables
    assert target_fail.run_fullgraph(d6) == ("target", 10)
    assert spec_fail.run_fullgraph(d6) == (100, orig_fail_tables)

    # 5. speculator.capture() that skips or double-invokes cudagraph_manager.capture()
    #    fails closed with rebuild_failed and restores wrapper/descs.
    speculator_fail.on_forward = None
    speculator_fail.capture = lambda: None
    with pytest.raises(BoxError) as exc:
        graphs_fail.rebuild((d6,), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert spec_fail.capture == orig_mgr_capture
    assert spec_fail._capture_descs == orig_mgr_descs

    def double_capture():
        spec_fail.capture(lambda _d, _w: (lambda _m: _RecordedSpecGraph(1, ())))
        spec_fail.capture(lambda _d, _w: (lambda _m: _RecordedSpecGraph(2, ())))

    speculator_fail.capture = double_capture
    with pytest.raises(BoxError) as exc:
        graphs_fail.rebuild((d6,), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert spec_fail.capture == orig_mgr_capture
    assert spec_fail._capture_descs == orig_mgr_descs


@pytest.mark.parametrize(
    "drift",
    [
        "wrong_class",
        "wrong_module",
        "enforce_eager",
        "wrong_manager_type",
        "wrong_cg_mode",
        "shared_pool",
        "none_pool",
        "ubatch_runner",
        "breakable_cg",
        "non_full_desc",
        "partial_capture_flag",
        "capture_requires_arg",
    ],
)
def test_flash_dfly_speculator_fail_closed_on_contract_drift(monkeypatch, drift):
    _install_vllm_stubs(monkeypatch)
    sys.modules["vllm.v1.worker.gpu.cudagraph_utils"].CudaGraphManager = (
        _FakeBaseCudaGraphManager
    )
    target_mgr = _MultiFakeManager("target", (6,), value=10)
    spec_mgr: Any = _FakeBaseCudaGraphManager((6,))
    spec_cls = _make_flash_dfly_class()
    if drift == "wrong_class":
        spec_cls = _make_flash_dfly_class(name="AscendEagleSpeculator")
    elif drift == "wrong_module":
        spec_cls = _make_flash_dfly_class(module="vllm_ascend.worker.v2.spec_decode.eagle")
    elif drift == "capture_requires_arg":
        spec_cls = _make_flash_dfly_class(capture_override=lambda self, required: None)
    speculator = spec_cls(spec_mgr)
    if drift == "wrong_manager_type":
        speculator.cudagraph_manager = SimpleNamespace(
            graphs=spec_mgr.graphs, _graphs_captured=True, pool=_PoolHandle()
        )
    elif drift == "wrong_cg_mode":
        spec_mgr.cudagraph_mode = "PIECEWISE"
    elif drift == "shared_pool":
        spec_mgr.pool = target_mgr.pool
    elif drift == "none_pool":
        spec_mgr.pool = None
    elif drift == "ubatch_runner":
        spec_mgr.ubatch_runner = object()
    elif drift == "breakable_cg":
        spec_mgr.breakable_cg_runner = object()
    elif drift == "non_full_desc":
        spec_mgr.graphs = {_MultiDesc("PIECEWISE", 6, 6): _RecordedSpecGraph(1, ())}
    elif drift == "partial_capture_flag":
        spec_mgr._graphs_captured = False

    state = _FakeModelState()
    state.encoder_runner = None
    runner = SimpleNamespace(
        cudagraph_manager=target_mgr,
        model_state=state,
        lora_config=None,
        attn_groups=(),
        speculator=speculator,
    )
    worker = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=runner,
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode="NONE", cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY
            ),
            speculative_config=SimpleNamespace(enforce_eager=(drift == "enforce_eager")),
        ),
    )
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc:
        AscendGraphEngine(_MultiFakeBackend(), worker, SimpleNamespace())
    assert exc.value.code == "restart_required"


def test_flash_dfly_speculator_verify_detects_post_enrollment_manager_swap(monkeypatch):
    _, worker, engine, _, _, _, speculator = _make_flash_dfly_setup(monkeypatch)
    engine.verify()
    speculator.cudagraph_manager = _FakeBaseCudaGraphManager((6,))
    with pytest.raises(BoxError, match=r"speculator") as exc:
        engine.verify()
    assert exc.value.code == "in_doubt"


def test_session_enters_and_exits_communicator_switch_and_fails_closed(monkeypatch):
    from contextlib import contextmanager

    _, _, engine, graphs, target_mgr, spec_mgr, speculator = _make_flash_dfly_setup(
        monkeypatch, target_sizes=(6,), spec_sizes=(6,)
    )
    events: list[str] = []

    @contextmanager
    def fake_comm_switch():
        events.append("comm_enter")
        try:
            yield
        finally:
            events.append("comm_exit")

    v2_utils = sys.modules["vllm_ascend.worker.v2.utils"]
    monkeypatch.setattr(v2_utils, "communicator_switch", fake_comm_switch, raising=False)
    speculator.on_forward = lambda _desc: events.append("spec_capture")

    d6 = _MultiDesc(_FakeCUDAGraphMode.FULL, 6, 6)
    graphs.rebuild((d6,), (), monotonic() + 5)
    assert events == ["comm_enter", "spec_capture", "comm_exit"]

    # Context also exits cleanly if capture fails inside session().
    events.clear()

    def raise_during_spec(_desc):
        events.append("spec_fail")
        raise RuntimeError("boom")

    speculator.on_forward = raise_during_spec
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((d6,), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert events == ["comm_enter", "spec_fail", "comm_exit"]

    # Present non-callable communicator_switch (including explicit None) fails closed.
    speculator.on_forward = None
    for bad_hook in ("not-callable", None):
        monkeypatch.setattr(v2_utils, "communicator_switch", bad_hook, raising=False)
        with pytest.raises(BoxError) as exc:
            with engine.session():
                pass
        assert exc.value.code == "rebuild_failed"
        assert "communicator_switch" in str(exc.value)

    # Absent communicator_switch attribute falls back cleanly to nullcontext().
    monkeypatch.delattr(v2_utils, "communicator_switch", raising=False)
    receipt = graphs.rebuild((d6,), (), monotonic() + 5)
    assert receipt["managed_graphs"]["speculator"]["captured_sizes"] == [6]


def test_flash_dfly_speculator_draft_workspace_lane_context_and_fail_closed(monkeypatch):
    from contextlib import contextmanager

    _, worker, _, graphs, _, spec_mgr, speculator = _make_flash_dfly_setup(
        monkeypatch, target_sizes=(6,), spec_sizes=(6,)
    )
    d6 = _MultiDesc(_FakeCUDAGraphMode.FULL, 6, 6)

    lane_events: list[tuple[str, Any]] = []
    active_lanes: list[Any] = []

    @contextmanager
    def fake_use_workspace_lane(lane):
        lane_events.append(("enter", lane))
        active_lanes.append(lane)
        try:
            yield
        finally:
            active_lanes.pop()
            lane_events.append(("exit", lane))

    workspace_mod = ModuleType("vllm.v1.worker.workspace")
    workspace_mod.use_workspace_lane = fake_use_workspace_lane
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.workspace", workspace_mod)

    # Non-zero lane (1) enters and exits around speculator.capture().
    worker.model_runner._draft_workspace_lane = 1
    observed_during_capture: list[list[Any]] = []
    speculator.on_forward = lambda _desc: observed_during_capture.append(list(active_lanes))
    graphs.rebuild((d6,), (), monotonic() + 5)
    assert observed_during_capture == [[1]]
    assert lane_events == [("enter", 1), ("exit", 1)]
    assert active_lanes == []

    # Lane 0 also uses use_workspace_lane(0) when available.
    lane_events.clear()
    observed_during_capture.clear()
    worker.model_runner._draft_workspace_lane = 0
    graphs.rebuild((d6,), (), monotonic() + 5)
    assert observed_during_capture == [[0]]
    assert lane_events == [("enter", 0), ("exit", 0)]

    # Exception inside speculator.capture() exits lane context and restores wrapper/descs.
    lane_events.clear()
    worker.model_runner._draft_workspace_lane = 1
    orig_capture = spec_mgr.capture
    orig_descs = spec_mgr._capture_descs
    speculator.on_forward = lambda _desc: (_ for _ in ()).throw(RuntimeError("spec boom"))
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((d6,), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert lane_events == [("enter", 1), ("exit", 1)]
    assert active_lanes == []
    assert spec_mgr.capture == orig_capture
    assert spec_mgr._capture_descs == orig_descs

    # Non-callable use_workspace_lane (including explicit None, even for lane 0) fails closed
    # and still restores wrapper/descs.
    speculator.on_forward = None
    for lane, bad_fn in ((1, "bad-lane-fn"), (0, None)):
        worker.model_runner._draft_workspace_lane = lane
        monkeypatch.setattr(workspace_mod, "use_workspace_lane", bad_fn)
        with pytest.raises(BoxError) as exc:
            graphs.rebuild((d6,), (), monotonic() + 5)
        assert exc.value.code == "rebuild_failed"
        assert spec_mgr.capture == orig_capture
        assert spec_mgr._capture_descs == orig_descs

    # Module present without use_workspace_lane export fails closed even for lane 0.
    worker.model_runner._draft_workspace_lane = 0
    monkeypatch.delattr(workspace_mod, "use_workspace_lane")
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((d6,), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert spec_mgr.capture == orig_capture
    assert spec_mgr._capture_descs == orig_descs

    # Module import failing on an internal dependency fails closed even for lane 0.
    import builtins

    real_import = builtins.__import__

    def fail_internal_dep(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.v1.worker.workspace":
            raise ModuleNotFoundError("No module named 'internal_dep'", name="internal_dep")
        return real_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "__import__", fail_internal_dep)
        worker.model_runner._draft_workspace_lane = 0
        with pytest.raises(BoxError) as exc:
            graphs.rebuild((d6,), (), monotonic() + 5)
        assert exc.value.code == "rebuild_failed"
        assert spec_mgr.capture == orig_capture
        assert spec_mgr._capture_descs == orig_descs

    # Genuinely absent vllm.v1.worker.workspace fails closed for non-zero lane, degrades for lane 0.
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.workspace", None)
    worker.model_runner._draft_workspace_lane = 1
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((d6,), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert spec_mgr.capture == orig_capture
    assert spec_mgr._capture_descs == orig_descs

    worker.model_runner._draft_workspace_lane = 0
    receipt = graphs.rebuild((d6,), (), monotonic() + 5)
    assert receipt["managed_graphs"]["speculator"]["captured_sizes"] == [6]


def _make_mtp_speculator_class(
    *,
    name: str = "AscendMTPSpeculator",
    module: str = "vllm_ascend.worker.v2.spec_decode.mtp.speculator",
    capture_override=None,
):
    class _MTPSpeculator:
        def __init__(
            self,
            prefill_mgr,
            decode_mgr,
            *,
            num_speculative_steps: int = 3,
            attn_backend=object,
            on_prefill=None,
            on_decode=None,
        ):
            self.prefill_cudagraph_manager = prefill_mgr
            self.decode_cudagraph_manager = decode_mgr
            self.num_speculative_steps = num_speculative_steps
            self.attn_backend = attn_backend
            self.on_prefill = on_prefill
            self.on_decode = on_decode
            self.prefill_value = 300
            self.decode_value = 400
            self.capture_calls = 0
            if prefill_mgr is not None:
                for desc in prefill_mgr._decode_descs.values():
                    prefill_mgr.graphs[desc] = _RecordedSpecGraph(self.prefill_value, ())
                prefill_mgr._graphs_captured = bool(prefill_mgr.graphs)
            if decode_mgr is not None and num_speculative_steps > 1:
                for desc in decode_mgr._decode_descs.values():
                    decode_mgr.graphs[desc] = _RecordedSpecGraph(self.decode_value, ())
                decode_mgr._graphs_captured = bool(decode_mgr.graphs)

        def capture(self):
            self.capture_calls += 1
            self._eplb_dummy_run = True
            if self.prefill_cudagraph_manager is not None:

                def prep_prefill(desc, _warmup):
                    def forward(_mode):
                        if self.on_prefill is not None:
                            self.on_prefill(desc)
                        return _RecordedSpecGraph(self.prefill_value, ())

                    return forward

                self.prefill_cudagraph_manager.capture(
                    prep_prefill, progress_bar_desc="Capturing prefill CUDA graphs"
                )
            if self.num_speculative_steps == 1:
                return
            if self.decode_cudagraph_manager is not None:

                def prep_decode(desc, _warmup):
                    def forward(_mode):
                        if self.on_decode is not None:
                            self.on_decode(desc)
                        return _RecordedSpecGraph(self.decode_value, ())

                    return forward

                self.decode_cudagraph_manager.capture(
                    prep_decode, progress_bar_desc="Capturing decode CUDA graphs"
                )

    if capture_override is not None:
        _MTPSpeculator.capture = capture_override
    _MTPSpeculator.__name__ = name
    _MTPSpeculator.__qualname__ = name
    _MTPSpeculator.__module__ = module
    return _MTPSpeculator


def _make_mtp_setup(
    monkeypatch,
    *,
    target_reqs: tuple[int, ...] = (1, 2),
    num_speculative_steps: int = 3,
    use_updatable: bool = True,
    on_empty_cache=None,
    on_prefill=None,
    on_decode=None,
    spec_enforce_eager: bool = False,
):
    _install_vllm_stubs(monkeypatch)
    sys.modules["vllm.v1.worker.gpu.cudagraph_utils"].CudaGraphManager = (
        _FakeBaseCudaGraphManager
    )
    monkeypatch.setattr(
        sys.modules["vllm_ascend.utils"],
        "use_updatable_graph",
        lambda _cls: use_updatable,
    )
    query_len = num_speculative_steps + 1
    target_descs = {
        r * query_len: _MultiDesc(_FakeCUDAGraphMode.FULL, r * query_len, r)
        for r in target_reqs
    }
    prefill_descs = {
        r * query_len: _MultiDesc(_FakeCUDAGraphMode.FULL, r * query_len, r)
        for r in target_reqs
    }
    decode_descs = {
        r: _MultiDesc(_FakeCUDAGraphMode.FULL, r, r) for r in target_reqs
    }

    target_mgr = _MultiFakeManager("target", tuple(target_descs), value=10)
    target_mgr._decode_descs = dict(target_descs)
    target_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: list(target_descs.values())}
    target_mgr.graphs = {d: _FakeGraph("target", 10) for d in target_descs.values()}

    prefill_mgr = _FakeBaseCudaGraphManager(tuple(prefill_descs))
    prefill_mgr._decode_descs = dict(prefill_descs)
    prefill_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: list(prefill_descs.values())}

    decode_mgr = _FakeBaseCudaGraphManager(tuple(decode_descs))
    decode_mgr._decode_descs = dict(decode_descs)
    decode_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: list(decode_descs.values())}
    if num_speculative_steps == 1:
        decode_mgr.graphs = {}
        decode_mgr._graphs_captured = False

    prefill_params = SimpleNamespace(
        events={s: ["p0"] for s in prefill_descs},
        workspaces={s: "wp0" for s in prefill_descs},
        handles={s: ["hp0"] for s in prefill_descs},
        attn_params={s: ["ap0"] for s in prefill_descs},
    )
    decode_params = SimpleNamespace(
        events={s: ["d0"] for s in decode_descs},
        workspaces={s: "wd0" for s in decode_descs},
        handles={s: ["hd0"] for s in decode_descs},
        attn_params={s: ["ad0"] for s in decode_descs},
    )
    acl_graph = sys.modules["vllm_ascend.compilation.acl_graph"]
    acl_graph.get_draft_graph_prefill_params = lambda: prefill_params
    acl_graph.get_draft_graph_params = lambda: decode_params

    spec_cls = _make_mtp_speculator_class()
    speculator = spec_cls(
        prefill_mgr,
        decode_mgr,
        num_speculative_steps=num_speculative_steps,
        on_prefill=on_prefill,
        on_decode=on_decode,
    )
    speculator._eplb_dummy_run = False
    state = _FakeModelState()
    state.encoder_runner = None
    runner = SimpleNamespace(
        cudagraph_manager=target_mgr,
        model_state=state,
        lora_config=None,
        attn_groups=(),
        speculator=speculator,
        model=object(),
        input_buffers=object(),
        intermediate_tensors=None,
        block_tables=object(),
        kv_cache_config=object(),
        use_aux_hidden_state_outputs=False,
    )
    worker = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=runner,
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode="NONE", cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY
            ),
            speculative_config=SimpleNamespace(
                enforce_eager=spec_enforce_eager,
                num_speculative_tokens=num_speculative_steps,
            ),
        ),
    )
    backend = _MultiFakeBackend(on_empty_cache=on_empty_cache)
    engine = AscendGraphEngine(backend, worker, SimpleNamespace())
    graphs = Recapture(engine)
    return (
        backend,
        worker,
        engine,
        graphs,
        target_mgr,
        prefill_mgr,
        decode_mgr,
        speculator,
        prefill_params,
        decode_params,
    )


@pytest.mark.parametrize(
    "attr",
    ["prefill_cudagraph_manager", "decode_cudagraph_manager", "query_cudagraph_manager"],
)
def test_rejects_unmanaged_non_default_speculator_graph_managers(monkeypatch, attr):
    _install_vllm_stubs(monkeypatch)
    unmanaged = SimpleNamespace(graphs={_FakeDesc(_FakeCUDAGraphMode.FULL, 1): object()})
    worker = _make_worker(speculator=SimpleNamespace(**{attr: unmanaged}))
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc:
        AscendGraphEngine(_FakeBackend(), worker, SimpleNamespace())
    assert exc.value.code == "restart_required"


def test_ascend_mtp_dual_manager_enrollment_rebuild_selective_undo_and_release_old(monkeypatch):
    from inferrsi.box.kernel.witness import WitnessWindow, record_hit

    mtp_target = "vllm_ascend.models.qwen4_exp.mtp:forward"
    recording = False

    def hit_mtp(_desc):
        nonlocal recording
        recording = True
        try:
            record_hit(mtp_target)
        finally:
            recording = False

    (
        backend,
        _worker,
        engine,
        graphs,
        target_mgr,
        prefill_mgr,
        decode_mgr,
        speculator,
        prefill_params,
        decode_params,
    ) = _make_mtp_setup(
        monkeypatch,
        target_reqs=(1, 2),
        num_speculative_steps=3,
        use_updatable=False,
        on_prefill=hit_mtp,
        on_decode=hit_mtp,
    )
    backend.is_stream_capturing = lambda: recording

    assert engine.managed_names == ("target", "speculator_prefill", "speculator_decode")
    assert engine.entry("speculator_prefill").params is prefill_params
    assert engine.entry("speculator_decode").params is decode_params

    d4 = _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)
    d8 = _MultiDesc(_FakeCUDAGraphMode.FULL, 8, 2)
    dd1 = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    dd2 = _MultiDesc(_FakeCUDAGraphMode.FULL, 2, 2)

    orig_pools = {
        name: engine.entry(name).pool
        for name in ("target", "speculator_prefill", "speculator_decode")
    }
    assert len({id(p) for p in orig_pools.values()}) == 3

    # Full rebuild preserves speculator_decode buckets (1, 2) even though target sizes are (4, 8).
    snap0 = graphs.snapshot()
    target_mgr.next_value = 11
    speculator.prefill_value = 301
    speculator.decode_value = 401
    receipt = graphs.rebuild((d8, d4), (mtp_target,), monotonic() + 5)

    assert receipt["captured_sizes"] == [4, 8]
    assert receipt["recorded_capture_calls"][mtp_target] == 4
    assert receipt["managed_graphs"]["speculator_prefill"]["captured_sizes"] == [4, 8]
    assert receipt["managed_graphs"]["speculator_prefill"]["eager_sizes"] == []
    assert receipt["managed_graphs"]["speculator_decode"]["captured_sizes"] == [1, 2]
    assert receipt["managed_graphs"]["speculator_decode"]["eager_sizes"] == []
    assert prefill_mgr.capture_invocations == [(d8,), (d4,)]
    assert decode_mgr.capture_invocations == [(dd2,), (dd1,)]
    assert speculator._eplb_dummy_run is False
    assert len({id(engine.entry(n).pool) for n in orig_pools}) == 3
    for name, old_pool in orig_pools.items():
        assert engine.entry(name).pool is not old_pool

    window = WitnessWindow((mtp_target,), track_graphs=True)
    assert target_mgr.run_fullgraph(d4) == ("target", 11)
    assert prefill_mgr.run_fullgraph(d4) == (301, ())
    assert decode_mgr.run_fullgraph(dd1) == (401, ())
    _, counts = window.finish()
    assert counts[mtp_target]["hit"] is True
    assert counts[mtp_target]["calls"] == 2
    assert graphs.guard.replay_buckets == {"4": 1}
    assert graphs.guard.manager_replay_buckets["speculator_prefill"] == {"4": 1}
    assert graphs.guard.manager_replay_buckets["speculator_decode"] == {"1": 1}

    # Zero-recapture restore restores all 3 managers, pools, and global draft param tables.
    graphs.restore(snap0)
    for name, old_pool in orig_pools.items():
        assert engine.entry(name).pool is old_pool
    assert prefill_params.events[4] == ["p0"]
    assert decode_params.events[1] == ["d0"]
    assert prefill_mgr.run_fullgraph(d4) == (300, ())
    assert decode_mgr.run_fullgraph(dd1) == (400, ())

    # Selective rebuild on target d4 (num_reqs=1) rebuilds prefill {4} and decode {1}, omitting 8/2.
    old_decode_g2 = decode_mgr.graphs[dd2]
    target_mgr.next_value = 12
    speculator.prefill_value = 302
    speculator.decode_value = 402
    sel_receipt = graphs.rebuild((d4,), (), monotonic() + 5)
    assert sel_receipt["managed_graphs"]["speculator_prefill"]["captured_sizes"] == [4]
    assert sel_receipt["managed_graphs"]["speculator_prefill"]["eager_sizes"] == [8]
    assert sel_receipt["managed_graphs"]["speculator_decode"]["captured_sizes"] == [1]
    assert sel_receipt["managed_graphs"]["speculator_decode"]["eager_sizes"] == [2]
    assert decode_mgr.dispatch(2, 2).cg_mode == _FakeCUDAGraphMode.NONE
    decode_mgr.graphs[dd2] = old_decode_g2
    with pytest.raises(StaleGraphReplayError):
        decode_mgr.run_fullgraph(dd2)
    del decode_mgr.graphs[dd2]

    # release_old=True frees all 3 managers' graphs before npu.empty_cache().
    tracked: dict[str, weakref.ref] = {}
    alive_at_empty: list[dict[str, bool]] = []
    (
        _b2,
        _w2,
        eng_ro,
        graphs_ro,
        target_ro,
        prefill_ro,
        decode_ro,
        spec_ro,
        _pp2,
        _dp2,
    ) = _make_mtp_setup(
        monkeypatch,
        target_reqs=(1, 2),
        num_speculative_steps=3,
        on_empty_cache=lambda: alive_at_empty.append(
            {k: r() is not None for k, r in tracked.items()}
        ),
    )
    tracked["target_4"] = weakref.ref(target_ro.graphs[d4])
    tracked["prefill_4"] = weakref.ref(prefill_ro.graphs[d4])
    tracked["decode_1"] = weakref.ref(decode_ro.graphs[dd1])
    ro_receipt = graphs_ro.rebuild((d8, d4), (), monotonic() + 5, release_old=True)
    assert alive_at_empty == [{"target_4": False, "prefill_4": False, "decode_1": False}]
    assert ro_receipt["release_old"] is True
    assert decode_ro.run_fullgraph(dd1) == (400, ())

    # Mid-decode-capture failure restores BOTH managers' capture/_capture_descs and allows undo.
    snap_f = graphs_ro.snapshot()
    orig_p_cap, orig_p_descs = prefill_ro.capture, prefill_ro._capture_descs
    orig_d_cap, orig_d_descs = decode_ro.capture, decode_ro._capture_descs
    spec_ro.on_decode = lambda _d: (_ for _ in ()).throw(RuntimeError("decode capture boom"))
    with pytest.raises(BoxError) as exc:
        graphs_ro.rebuild((d8, d4), (), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert prefill_ro.capture == orig_p_cap
    assert prefill_ro._capture_descs == orig_p_descs
    assert decode_ro.capture == orig_d_cap
    assert decode_ro._capture_descs == orig_d_descs
    graphs_ro.restore(snap_f)
    assert decode_ro.run_fullgraph(dd1) == (400, ())


def test_ascend_mtp_single_step_enrolls_prefill_only_and_rejects_drift(monkeypatch):
    # num_speculative_steps=1 enrolls only target + speculator_prefill.
    _b, _w, eng1, graphs1, _t, prefill_mgr, _d, _s, _pp, _dp = _make_mtp_setup(
        monkeypatch, target_reqs=(1,), num_speculative_steps=1
    )
    assert eng1.managed_names == ("target", "speculator_prefill")
    d2 = _MultiDesc(_FakeCUDAGraphMode.FULL, 2, 1)
    receipt = graphs1.rebuild((d2,), (), monotonic() + 5)
    assert list(receipt["managed_graphs"]) == ["speculator_prefill"]
    assert prefill_mgr.run_fullgraph(d2) == (300, ())

    # Fail closed if post-enrollment manager swaps on either prefill or decode.
    _b2, _w2, eng2, _g2, _t2, _p2, _d2, spec2, _pp2, _dp2 = _make_mtp_setup(
        monkeypatch, target_reqs=(1,), num_speculative_steps=3
    )
    eng2.verify()
    spec2.decode_cudagraph_manager = _FakeBaseCudaGraphManager((1,))
    with pytest.raises(BoxError, match="speculator_decode") as exc:
        eng2.verify()
    assert exc.value.code == "in_doubt"

    # Fail closed if runner.speculator is swapped to a new instance retaining the same managers.
    _b3, w3, eng3, graphs3, _t3, p3, d3, spec3, _pp3, _dp3 = _make_mtp_setup(
        monkeypatch, target_reqs=(1,), num_speculative_steps=3
    )
    eng3.verify()
    w3.model_runner.speculator = type(spec3)(p3, d3, num_speculative_steps=3)
    with pytest.raises(BoxError, match="speculator_prefill") as exc_owner:
        eng3.verify()
    assert exc_owner.value.code == "in_doubt"
    calls_before = spec3.capture_calls
    d4_owner = _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)
    with pytest.raises(BoxError, match="enrolled speculator instance changed") as exc_rebuild:
        graphs3.rebuild((d4_owner,), (), monotonic() + 5)
    assert exc_rebuild.value.code == "in_doubt"
    assert spec3.capture_calls == calls_before

    # Upstream CudaGraphManager initializes target/prefill/decode on the shared global graph pool.
    # Verify auto-enrollment succeeds when all 3 start on one pool, rebuild allocates 3 distinct
    # fresh pools, zero-recapture restore returns all 3 to the shared initial pool, and
    # release_old=True tears down all 3 together.
    _install_vllm_stubs(monkeypatch)
    sys.modules["vllm.v1.worker.gpu.cudagraph_utils"].CudaGraphManager = (
        _FakeBaseCudaGraphManager
    )
    monkeypatch.setattr(sys.modules["vllm_ascend.utils"], "use_updatable_graph", lambda _c: True)
    shared_pool = _PoolHandle()
    target_shared = _MultiFakeManager("target", (4,), value=10)
    target_shared._decode_descs = {4: _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)}
    target_shared._capture_descs = {
        _FakeCUDAGraphMode.FULL: [_MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)]
    }
    target_shared.graphs = {
        _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1): _FakeGraph("target", 10)
    }
    target_shared.pool = shared_pool
    prefill_shared = _FakeBaseCudaGraphManager((4,))
    prefill_shared._decode_descs = {4: _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)}
    prefill_shared._capture_descs = {
        _FakeCUDAGraphMode.FULL: [_MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)]
    }
    prefill_shared.graphs = {
        _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1): _RecordedSpecGraph(300, ())
    }
    prefill_shared.pool = shared_pool
    decode_shared = _FakeBaseCudaGraphManager((1,))
    decode_shared._decode_descs = {1: _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)}
    decode_shared._capture_descs = {
        _FakeCUDAGraphMode.FULL: [_MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)]
    }
    decode_shared.graphs = {
        _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1): _RecordedSpecGraph(400, ())
    }
    decode_shared.pool = shared_pool
    spec_cls = _make_mtp_speculator_class()
    spec_shared = spec_cls(prefill_shared, decode_shared, num_speculative_steps=3)
    state_shared = _FakeModelState()
    state_shared.encoder_runner = None
    worker_shared = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=SimpleNamespace(
            cudagraph_manager=target_shared,
            model_state=state_shared,
            lora_config=None,
            attn_groups=(),
            speculator=spec_shared,
            model=object(),
            input_buffers=object(),
            intermediate_tensors=None,
            block_tables=object(),
            kv_cache_config=object(),
            use_aux_hidden_state_outputs=False,
        ),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode="NONE", cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY
            ),
            speculative_config=SimpleNamespace(enforce_eager=False, num_speculative_tokens=3),
        ),
    )
    eng_shared = AscendGraphEngine(_MultiFakeBackend(), worker_shared, SimpleNamespace())
    graphs_shared = Recapture(eng_shared)
    assert eng_shared.managed_names == ("target", "speculator_prefill", "speculator_decode")
    assert (
        eng_shared.entry("target").pool
        is eng_shared.entry("speculator_prefill").pool
        is eng_shared.entry("speculator_decode").pool
        is shared_pool
    )
    snap_shared = graphs_shared.snapshot()
    d4_shared = _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)
    dd1_shared = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)
    graphs_shared.rebuild((d4_shared,), (), monotonic() + 5)
    rebuilt_pools = [
        eng_shared.entry(n).pool
        for n in ("target", "speculator_prefill", "speculator_decode")
    ]
    assert len({id(p) for p in rebuilt_pools}) == 3
    assert all(p is not shared_pool for p in rebuilt_pools)
    graphs_shared.restore(snap_shared)
    assert (
        eng_shared.entry("target").pool
        is eng_shared.entry("speculator_prefill").pool
        is eng_shared.entry("speculator_decode").pool
        is shared_pool
    )
    graphs_shared.rebuild((d4_shared,), (), monotonic() + 5, release_old=True)
    assert decode_shared.run_fullgraph(dd1_shared) == (400, ())

    # Fail closed if a non-joint target (rebuild_with_target=False) tries to share a pool even
    # with allow_shared_initial_pool=True, or if global draft params are missing.
    _install_vllm_stubs(monkeypatch)
    sys.modules["vllm.v1.worker.gpu.cudagraph_utils"].CudaGraphManager = (
        _FakeBaseCudaGraphManager
    )
    monkeypatch.setattr(sys.modules["vllm_ascend.utils"], "use_updatable_graph", lambda _c: False)
    target_bad = _MultiFakeManager("target", (4,), value=10)
    extra_bad = _FakeBaseCudaGraphManager((4,))
    extra_bad.graphs = {_MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1): _RecordedSpecGraph(1, ())}
    extra_bad.pool = target_bad.pool
    state_bad = _FakeModelState()
    state_bad.encoder_runner = None
    worker_bad_extra = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=SimpleNamespace(
            cudagraph_manager=target_bad,
            model_state=state_bad,
            lora_config=None,
            attn_groups=(),
            speculator=None,
        ),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode="NONE", cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY
            ),
        ),
    )
    with pytest.raises(BoxError, match="shares a graph pool") as exc_non_joint:
        AscendGraphEngine(
            _MultiFakeBackend(),
            worker_bad_extra,
            SimpleNamespace(),
            extra_targets=(
                _ManagedGraphTarget(
                    name="non_joint_shared",
                    manager=extra_bad,
                    capture_fn=lambda _d: None,
                    descriptors=frozenset(extra_bad.graphs),
                    omitted=frozenset(),
                    pool=extra_bad.pool,
                    rebuild_with_target=False,
                    allow_shared_initial_pool=True,
                ),
            ),
        )
    assert exc_non_joint.value.code == "invalid_request"

    prefill_missing_params = _FakeBaseCudaGraphManager((4,))
    decode_missing_params = _FakeBaseCudaGraphManager((1,))
    spec_bad = spec_cls(prefill_missing_params, decode_missing_params, num_speculative_steps=3)
    worker_bad = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=SimpleNamespace(
            cudagraph_manager=target_bad,
            model_state=state_bad,
            lora_config=None,
            attn_groups=(),
            speculator=spec_bad,
        ),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode="NONE", cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY
            ),
            speculative_config=SimpleNamespace(enforce_eager=False, num_speculative_tokens=3),
        ),
    )
    acl_graph = sys.modules["vllm_ascend.compilation.acl_graph"]
    acl_graph.get_draft_graph_prefill_params = lambda: None
    acl_graph.get_draft_graph_params = lambda: None
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc_params:
        AscendGraphEngine(_MultiFakeBackend(), worker_bad, SimpleNamespace())
    assert exc_params.value.code == "restart_required"


def _install_updatable_graph_only_stubs(monkeypatch):
    """Simulate UpdatableGraph-only vllm-ascend without legacy graph-param exports."""
    _install_vllm_stubs(monkeypatch)
    sys.modules["vllm.v1.worker.gpu.cudagraph_utils"].CudaGraphManager = (
        _FakeBaseCudaGraphManager
    )
    va_utils = ModuleType("vllm_ascend.utils")
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", va_utils)
    monkeypatch.delitem(sys.modules, "vllm_ascend.compilation.acl_graph", raising=False)
    monkeypatch.delitem(sys.modules, "vllm_ascend.worker.v2.aclgraph_utils", raising=False)

    class _FakeUpdatableGraph(_FakeGraph):
        pass

    ug_mod = ModuleType("vllm_ascend.compilation.updatable_graph")
    ug_mod.UpdatableGraph = _FakeUpdatableGraph
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation.updatable_graph", ug_mod)
    return _FakeUpdatableGraph


def test_updatable_graph_only_build_admits_target_and_mtp_without_legacy_exports(monkeypatch):
    updatable_cls = _install_updatable_graph_only_stubs(monkeypatch)
    shared_pool = _PoolHandle()
    desc_t = _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)
    desc_p = _MultiDesc(_FakeCUDAGraphMode.FULL, 4, 1)
    desc_d = _MultiDesc(_FakeCUDAGraphMode.FULL, 1, 1)

    target_mgr = _MultiFakeManager("target", (4,), value=10)
    target_mgr._decode_descs = {4: desc_t}
    target_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: [desc_t]}
    target_mgr.graphs = {desc_t: updatable_cls("target", 10)}
    target_mgr.pool = shared_pool

    prefill_mgr = _FakeBaseCudaGraphManager((4,))
    prefill_mgr._decode_descs = {4: desc_p}
    prefill_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: [desc_p]}
    prefill_mgr.graphs = {desc_p: updatable_cls("prefill", 300)}
    prefill_mgr.pool = shared_pool

    decode_mgr = _FakeBaseCudaGraphManager((1,))
    decode_mgr._decode_descs = {1: desc_d}
    decode_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: [desc_d]}
    decode_mgr.graphs = {desc_d: updatable_cls("decode", 400)}
    decode_mgr.pool = shared_pool

    spec_cls = _make_mtp_speculator_class()
    spec = spec_cls(prefill_mgr, decode_mgr, num_speculative_steps=3)
    prefill_mgr.graphs = {desc_p: updatable_cls("prefill", 300)}
    decode_mgr.graphs = {desc_d: updatable_cls("decode", 400)}
    state = _FakeModelState()
    state.encoder_runner = None
    worker = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=SimpleNamespace(
            cudagraph_manager=target_mgr,
            model_state=state,
            lora_config=None,
            attn_groups=(),
            speculator=spec,
            model=object(),
            input_buffers=object(),
            intermediate_tensors=None,
            block_tables=object(),
            kv_cache_config=object(),
            use_aux_hidden_state_outputs=False,
        ),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode="NONE", cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY
            ),
            speculative_config=SimpleNamespace(enforce_eager=False, num_speculative_tokens=3),
        ),
    )

    engine = AscendGraphEngine(_MultiFakeBackend(), worker, SimpleNamespace())
    assert engine.managed_names == ("target", "speculator_prefill", "speculator_decode")
    assert all(entry.params is None for entry in engine.managed_entries)
    engine.verify()

    teardown_info = engine.teardown([], {1, 4})
    assert teardown_info["freed_graphs_count"] == 3
    assert target_mgr.graphs == {} and prefill_mgr.graphs == {} and decode_mgr.graphs == {}

    # Non-UpdatableGraph inserted after admission is caught fail-closed by verify().
    target_mgr.graphs = {desc_t: _FakeGraph("target", 99)}
    with pytest.raises(BoxError, match="non-UpdatableGraph") as exc_verify:
        engine.verify()
    assert exc_verify.value.code == "in_doubt"


def test_updatable_graph_only_build_rejects_non_updatable_target_or_speculator_graphs(monkeypatch):
    updatable_cls = _install_updatable_graph_only_stubs(monkeypatch)
    desc = _FakeDesc(cg_mode=_FakeCUDAGraphMode.FULL, num_tokens=1)

    # Non-UpdatableGraph target fails closed.
    worker_bad_target = _make_worker()
    with pytest.raises(BoxError, match="UpdatableGraph") as exc_target:
        AscendGraphEngine(_MultiFakeBackend(), worker_bad_target, SimpleNamespace())
    assert exc_target.value.code == "restart_required"

    # UpdatableGraph target + non-UpdatableGraph speculator fails closed.
    shared_pool = _PoolHandle()
    target_mgr = _MultiFakeManager("target", (4,), value=10)
    target_mgr._decode_descs = {4: desc}
    target_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: [desc]}
    target_mgr.graphs = {desc: updatable_cls("target", 10)}
    target_mgr.pool = shared_pool

    prefill_mgr = _FakeBaseCudaGraphManager((4,))
    prefill_mgr._decode_descs = {4: desc}
    prefill_mgr._capture_descs = {_FakeCUDAGraphMode.FULL: [desc]}
    prefill_mgr.graphs = {desc: _RecordedSpecGraph(300, ())}
    prefill_mgr.pool = shared_pool

    spec_cls = _make_mtp_speculator_class()
    spec = spec_cls(prefill_mgr, None, num_speculative_steps=1)
    state = _FakeModelState()
    state.encoder_runner = None
    worker_bad_spec = SimpleNamespace(
        device=SimpleNamespace(type="npu", index=0),
        model_runner=SimpleNamespace(
            cudagraph_manager=target_mgr,
            model_state=state,
            lora_config=None,
            attn_groups=(),
            speculator=spec,
        ),
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                mode="NONE", cudagraph_mode=_FakeCUDAGraphMode.FULL_DECODE_ONLY
            ),
            speculative_config=SimpleNamespace(enforce_eager=False, num_speculative_tokens=1),
        ),
    )
    with pytest.raises(
        BoxError, match="unmanaged speculator graph manager requires restart"
    ) as exc_spec:
        AscendGraphEngine(_MultiFakeBackend(), worker_bad_spec, SimpleNamespace())
    assert exc_spec.value.code == "restart_required"


def test_missing_or_invalid_updatable_graph_exports_fail_closed(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    worker = _make_worker()

    # Non-callable use_updatable_graph fails closed.
    monkeypatch.setattr(sys.modules["vllm_ascend.utils"], "use_updatable_graph", "not-callable")
    with pytest.raises(BoxError, match="use_updatable_graph must be callable") as exc1:
        AscendGraphEngine(_MultiFakeBackend(), worker, SimpleNamespace())
    assert exc1.value.code == "restart_required"

    # Explicit use_updatable_graph=None must NOT fall through to UpdatableGraph-only mode
    # even when a valid UpdatableGraph class and captured UpdatableGraph instances coexist.
    updatable_cls = _install_updatable_graph_only_stubs(monkeypatch)
    sys.modules["vllm_ascend.utils"].use_updatable_graph = None
    desc = _FakeDesc(cg_mode=_FakeCUDAGraphMode.FULL, num_tokens=1)
    worker_explicit_none = _make_worker()
    worker_explicit_none.model_runner.cudagraph_manager.graphs = {
        desc: updatable_cls("target", 1)
    }
    with pytest.raises(BoxError, match="use_updatable_graph must be callable") as exc_none:
        AscendGraphEngine(_MultiFakeBackend(), worker_explicit_none, SimpleNamespace())
    assert exc_none.value.code == "restart_required"

    # Neither use_updatable_graph nor UpdatableGraph fails closed.
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", ModuleType("vllm_ascend.utils"))
    monkeypatch.delitem(sys.modules, "vllm_ascend.compilation.updatable_graph", raising=False)
    with pytest.raises(BoxError, match="neither use_updatable_graph nor UpdatableGraph") as exc2:
        AscendGraphEngine(_MultiFakeBackend(), worker, SimpleNamespace())
    assert exc2.value.code == "restart_required"

    # Module present without UpdatableGraph attribute fails closed with the missing-export reason.
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.compilation.updatable_graph",
        ModuleType("vllm_ascend.compilation.updatable_graph"),
    )
    with pytest.raises(BoxError, match="neither use_updatable_graph nor UpdatableGraph") as exc_abs:
        AscendGraphEngine(_MultiFakeBackend(), worker, SimpleNamespace())
    assert exc_abs.value.code == "restart_required"

    # Non-class UpdatableGraph fails closed.
    bad_ug = ModuleType("vllm_ascend.compilation.updatable_graph")
    bad_ug.UpdatableGraph = object()
    monkeypatch.setitem(sys.modules, "vllm_ascend.compilation.updatable_graph", bad_ug)
    with pytest.raises(BoxError, match="UpdatableGraph must be a class") as exc3:
        AscendGraphEngine(_MultiFakeBackend(), worker, SimpleNamespace())
    assert exc3.value.code == "restart_required"


def test_legacy_global_params_mode_without_get_graph_params_fails_closed(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    worker = _make_worker()
    monkeypatch.setattr(sys.modules["vllm_ascend.utils"], "use_updatable_graph", lambda _c: False)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.compilation.acl_graph",
        ModuleType("vllm_ascend.compilation.acl_graph"),
    )
    with pytest.raises(BoxError, match="ACLGraph attention parameters are unavailable") as exc:
        AscendGraphEngine(_MultiFakeBackend(), worker, SimpleNamespace())
    assert exc.value.code == "restart_required"
