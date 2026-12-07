"""CPU unit tests for AscendGraphEngine fail-closed admission guards."""

from __future__ import annotations

import sys
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import count
from time import monotonic
from types import ModuleType, SimpleNamespace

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


def test_ascend_graph_engine_reuse_graph_pool_flag_validation_and_default(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    worker = _make_worker()
    default_engine = AscendGraphEngine(_FakeBackend(), worker, config=SimpleNamespace())
    assert default_engine.reuse_graph_pool is False
    assert default_engine.last_pool_reused is False

    opt_in_engine = AscendGraphEngine(
        _FakeBackend(), worker, config=SimpleNamespace(reuse_graph_pool=True)
    )
    assert opt_in_engine.reuse_graph_pool is True
    assert opt_in_engine.last_pool_reused is False

    for bad in (1, 0, "true", None):
        with pytest.raises(BoxError, match="reuse_graph_pool must be a bool") as exc:
            AscendGraphEngine(_FakeBackend(), worker, config=SimpleNamespace(reuse_graph_pool=bad))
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
    reuse_graph_pool: bool = False,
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
    config = SimpleNamespace(reuse_graph_pool=reuse_graph_pool)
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

    # 1. With reuse_graph_pool=True and keep_pool=True (install-side opt-in):
    #    target keeps its pool, while non-target MUST still clear entry.pool and manager.pool,
    #    and ALL managers' graph references must already be collected before empty_cache().
    backend, _, engine, graphs, target_mgr, spec_mgr, _, _ = _make_multimanager_setup(
        monkeypatch, reuse_graph_pool=True, on_empty_cache=record_alive
    )
    orig_target_pool = engine.entry("target").pool
    for idx, graph in enumerate(target_mgr.graphs.values()):
        tracked[f"target_{idx}"] = weakref.ref(graph)
    for idx, graph in enumerate(spec_mgr.graphs.values()):
        tracked[f"spec_{idx}"] = weakref.ref(graph)
    graph = None

    teardown_info = graphs.teardown(keep_pool=True)
    assert teardown_info["freed_graphs_count"] == 4
    assert backend.empty_cache_calls == 1
    assert alive_at_empty_cache == [
        {"target_0": False, "target_1": False, "spec_0": False, "spec_1": False}
    ]
    assert engine.entry("target").pool is orig_target_pool
    assert target_mgr.pool is orig_target_pool
    assert engine.entry("speculator").pool is None
    assert spec_mgr.pool is None
    assert target_mgr.graphs == {}
    assert spec_mgr.graphs == {}

    # Recapture.restore(released_state) refuses to restore after teardown.
    with pytest.raises(BoxError, match="released graph snapshot") as exc:
        graphs.restore(graphs.released_state())
    assert exc.value.code == "in_doubt"

    # 2. Direct engine.restore() with a pre-teardown native snapshot MUST NOT rebind
    #    torn-down pools after either keep_pool=True or eager keep_pool=False teardown.
    _, _, eng2, graphs2, target_mgr2, spec_mgr2, _, _ = _make_multimanager_setup(
        monkeypatch, reuse_graph_pool=True
    )
    pre_teardown_native = eng2.snapshot({1, 2})
    graphs2.teardown(keep_pool=True)
    assert eng2.entry("speculator").pool is None
    assert spec_mgr2.pool is None
    with pytest.raises(BoxError, match="pool teardown") as exc:
        eng2.restore(pre_teardown_native)
    assert exc.value.code == "in_doubt"
    assert eng2.entry("speculator").pool is None
    assert spec_mgr2.pool is None

    # Eager teardown (keep_pool=False, as used by uninstall & group_rollback) clears ALL pools.
    graphs2.teardown(keep_pool=False)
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

    # 3. With reuse_graph_pool=False, even direct teardown(keep_pool=True) clears ALL pools.
    _, _, default_engine, default_graphs, default_target, default_spec, _, _ = (
        _make_multimanager_setup(monkeypatch, reuse_graph_pool=False)
    )
    default_snap = default_engine.snapshot({1, 2})
    default_graphs.teardown(keep_pool=True)
    assert default_engine.entry("target").pool is None
    assert default_target.pool is None
    assert default_engine.entry("speculator").pool is None
    assert default_spec.pool is None
    with pytest.raises(BoxError, match="pool teardown") as exc:
        default_engine.restore(default_snap)
    assert exc.value.code == "in_doubt"
    assert default_engine.entry("target").pool is None
    assert default_engine.entry("speculator").pool is None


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
