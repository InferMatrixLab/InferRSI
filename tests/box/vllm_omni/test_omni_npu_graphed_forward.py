"""CPU contract tests for the runtime-installed NPU denoise-graph class."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_omni import engine_hook, npu_graphed_forward


class _FakeStream:
    def __init__(self, device=None):
        self.device = device
        self.waited_on = []

    def wait_stream(self, other):
        self.waited_on.append(other)


class _FakeNPUGraph:
    def __init__(self):
        self.replay_calls = 0
        self._pool = ("private", 0)

    def pool(self):
        return self._pool

    def replay(self):
        self.replay_calls += 1


class _FakeNpu:
    """Stand-in for ``torch.npu`` recording the capture/warm-up stream contract.

    The four capability attributes are instance attributes so a test can remove
    one and watch ``_graphs_supported`` decline, the way a partial torch_npu
    would.
    """

    def __init__(self):
        self.NPUGraph = _FakeNPUGraph
        self.is_current_stream_capturing = lambda: False
        self.synchronize = lambda: None
        self.captures = []
        self.side_streams = []
        self.default_stream = _FakeStream("default")
        self.current_stream_target = None

        @contextmanager
        def graph(npu_graph, pool=None):
            self.captures.append({"graph": npu_graph, "pool": pool})
            npu_graph.captured_pool = pool
            yield

        self.graph = graph

    def Stream(self, device=None):  # noqa: N802 - mirrors torch.npu.Stream
        side = _FakeStream(device)
        self.side_streams.append(side)
        return side

    def current_stream(self, device=None):
        return self.default_stream

    @contextmanager
    def stream(self, target):
        self.current_stream_target = target
        yield


class _StubGraphedForward:
    """Stand-in for upstream ``vllm_omni/diffusion/cuda_graph.py:GraphedForward``."""

    graph_kind = "CUDA"
    _sync_probe = True

    def __init__(self, module=None, *, device=None, **kwargs):
        self.module = module
        self.device = device
        self.kwargs = kwargs
        self._entries = {}
        self._pool = None
        self.enabled = True

    def _graphs_supported(self):
        return self.device.type == "cuda"

    def _warmup_stream(self):
        raise AssertionError("CUDA warm-up stream must be overridden on NPU")

    def _capture_graph(self, body):
        raise AssertionError("CUDA capture must be overridden on NPU")


@pytest.fixture
def npu_cls(monkeypatch):
    monkeypatch.setattr(npu_graphed_forward, "_CACHED_CLS", None)
    module = ModuleType("vllm_omni.diffusion.cuda_graph")
    module.GraphedForward = _StubGraphedForward
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.cuda_graph", module)
    return npu_graphed_forward.npu_graphed_forward_cls()


@pytest.fixture
def fake_torch(monkeypatch):
    torch = ModuleType("torch")
    torch.npu = _FakeNpu()
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


@contextmanager
def _restored_meta_path():
    before = list(sys.meta_path)
    try:
        yield
    finally:
        sys.meta_path[:] = before


def test_npu_class_overrides_only_the_device_hooks(npu_cls):
    assert issubclass(npu_cls, _StubGraphedForward)
    assert npu_cls.graph_kind == "NPU"
    # torch.npu has no sync debug mode, so the inherited probe must stay off.
    assert npu_cls._sync_probe is False
    overridden = {name for name in npu_cls.__dict__ if not name.startswith("__")}
    assert overridden == {
        "graph_kind",
        "_sync_probe",
        "_graphs_supported",
        "_warmup_stream",
        "_capture_graph",
    }
    # Defining the class twice in one process must not hand out two identities.
    assert npu_graphed_forward.npu_graphed_forward_cls() is npu_cls


def test_graphs_supported_requires_npu_device_and_torch_npu(npu_cls, fake_torch):
    npu = fake_torch.npu
    npu_device = SimpleNamespace(type="npu")
    assert npu_cls(SimpleNamespace(), device=npu_device)._graphs_supported() is True
    assert (
        npu_cls(SimpleNamespace(), device=SimpleNamespace(type="cuda"))._graphs_supported()
        is False
    )
    for missing in npu_graphed_forward._REQUIRED_NPU_ATTRS:
        saved = getattr(npu, missing)
        delattr(npu, missing)
        try:
            assert npu_cls(SimpleNamespace(), device=npu_device)._graphs_supported() is False
        finally:
            setattr(npu, missing, saved)


def test_capture_binds_a_private_pool_first_then_honours_the_installed_pool(npu_cls, fake_torch):
    npu = fake_torch.npu
    runner = npu_cls(SimpleNamespace(), device=SimpleNamespace(type="npu"))

    graph, outputs = runner._capture_graph(lambda: "outputs")
    assert outputs == "outputs"
    assert npu.captures[0]["pool"] is None
    # A private pool is only adopted when the runner has none; Box installs a
    # fresh handle before every recapture and that handle must survive.
    assert runner._pool == ("private", 0)

    fresh = (0, 7)
    runner._pool = fresh
    runner._capture_graph(lambda: "second")
    assert npu.captures[1]["pool"] == fresh
    assert runner._pool == fresh
    assert graph.pool() == ("private", 0)


def test_warmup_runs_on_a_side_stream_ordered_after_current_work(npu_cls, fake_torch):
    npu = fake_torch.npu
    runner = npu_cls(SimpleNamespace(), device=SimpleNamespace(type="npu"))
    with runner._warmup_stream():
        assert npu.current_stream_target is npu.side_streams[-1]
    side = npu.side_streams[-1]
    assert side.waited_on == [npu.default_stream]
    assert npu.default_stream.waited_on == [side]


def _platform_module(with_override: bool = False) -> ModuleType:
    module = ModuleType("vllm_omni.platforms.npu.platform")

    class NPUOmniPlatform:
        @classmethod
        def get_graph_wrapper_cls(cls):
            return "ACLGraphWrapper"

    if with_override:

        def _upstream(cls):
            return "UpstreamGraphedForward"

        NPUOmniPlatform.get_graphed_forward_cls = classmethod(_upstream)

    module.NPUOmniPlatform = NPUOmniPlatform
    return module


def test_install_overrides_the_platform_once(npu_cls):
    module = _platform_module()
    first = npu_graphed_forward.install_npu_graphed_forward(module)
    assert first["installed"] is True
    assert first["graphed_forward_cls"] == npu_cls.__name__
    assert module.NPUOmniPlatform.get_graphed_forward_cls() is npu_cls

    second = npu_graphed_forward.install_npu_graphed_forward(module)
    assert second["installed"] is False
    assert module.NPUOmniPlatform.get_graphed_forward_cls() is npu_cls


def test_install_refuses_to_shadow_an_upstream_override(npu_cls):
    module = _platform_module(with_override=True)
    with pytest.raises(BoxError) as exc_info:
        npu_graphed_forward.install_npu_graphed_forward(module)
    assert exc_info.value.code == "restart_required"
    assert module.NPUOmniPlatform.get_graphed_forward_cls() == "UpstreamGraphedForward"


def test_install_refuses_a_platform_module_without_the_npu_class(npu_cls):
    module = ModuleType("vllm_omni.platforms.npu.platform")
    with pytest.raises(BoxError) as exc_info:
        npu_graphed_forward.install_npu_graphed_forward(module)
    assert exc_info.value.code == "restart_required"


def test_engine_hook_install_patches_an_imported_platform(monkeypatch, npu_cls):
    module = _platform_module()
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu.platform", module)
    monkeypatch.setenv(engine_hook.SOCKET_ENV, "/tmp/inferrsi-box.sock")
    with _restored_meta_path():
        engine_hook.install()
        assert module.NPUOmniPlatform.get_graphed_forward_cls() is npu_cls


def test_engine_hook_registers_one_post_import_finder_for_an_unimported_platform(monkeypatch):
    monkeypatch.delitem(sys.modules, "vllm_omni.platforms.npu.platform", raising=False)
    monkeypatch.setenv(engine_hook.SOCKET_ENV, "/tmp/inferrsi-box.sock")

    def registered() -> list:
        return [
            finder
            for finder in sys.meta_path
            if isinstance(finder, engine_hook._AfterImport)
            and finder.fullname == "vllm_omni.platforms.npu.platform"
        ]

    with _restored_meta_path():
        engine_hook.install()
        assert len(registered()) == 1
        # Installing again must not stack a second finder for the same module.
        engine_hook.install()
        assert len(registered()) == 1
