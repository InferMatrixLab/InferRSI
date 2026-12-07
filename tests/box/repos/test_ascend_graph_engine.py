"""CPU unit tests for AscendGraphEngine fail-closed admission guards."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_ascend.graph_engine import AscendGraphEngine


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
