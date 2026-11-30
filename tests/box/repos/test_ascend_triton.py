import gc
import json
import sys
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic, sleep
from types import CellType, FunctionType, ModuleType, SimpleNamespace
from uuid import uuid4

import pytest

from inferrsi.box.group_endpoint import GroupEndpoint
from inferrsi.box.group_protocol import (
    CompoundPatch,
    GroupCommand,
    Member,
    ScopedPatch,
    group_receipt,
)
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Identity, decode, source_hash
from inferrsi.box.repos.vllm_ascend import triton_profile
from inferrsi.box.repos.vllm_ascend.aclgraph_group import graph_write
from inferrsi.box.repos.vllm_ascend.group_profile import DISTRIBUTIONS, GroupProfile
from inferrsi.box.repos.vllm_ascend.group_witness import external_id
from inferrsi.box.repos.vllm_ascend.triton_group import TritonBox, TritonGraphBox, TritonWitness
from inferrsi.box.repos.vllm_ascend.triton_ihc import RegisteredIHC
from inferrsi.box.repos.vllm_ascend.triton_profile import (
    IHC_CALL,
    IHC_IMAGE,
    IHC_KERNEL,
    IHC_MODULE,
    IHC_PROMPT,
    TritonArtifact,
    TritonBinary,
    TritonProfile,
    TritonReference,
    TritonRuntime,
    kernel_source,
    output_hash,
)
from inferrsi.box.repos.vllm_ascend.triton_runtime import NativeTriton

PARENT = """@triton.jit
def _ihc_post_kernel(hidden, residual, gates, output, HIDDEN_SIZE: tl.constexpr,
                     CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    channel = tl.program_id(1)
    tl.store(output, 1)


def fused_ihc_post(hidden, residual, gates):
    output = [None]
    _ihc_post_kernel[(hidden, 4, 3)](
        hidden, residual, gates, output, 3072, 4, 1024,
        num_warps=1, enable_fp_fusion=False,
    )
    return output


class FlashHCLayer:
    def post(self, hidden, residual, gates):
        return fused_ihc_post(hidden, residual, gates)
"""
CANDIDATE = PARENT.replace("gates, output, HIDDEN_SIZE", "gates, output, marker, HIDDEN_SIZE")
CANDIDATE = CANDIDATE.replace(
    "    tl.store(output, 1)\n",
    "    tl.store(output, 1)\n"
    "    if token == 0 and channel == 0 and tl.program_id(2) == 0:\n"
    "        tl.store(marker, 17)\n",
)
NATIVE_FALLBACK = PARENT.split("\n\nclass FlashHCLayer:", 1)[0] + """


class BaseHCLayer:
    def post(self, hidden, residual, gates):
        return "fallback"


class FlashHCLayer(BaseHCLayer):
    enable_ihc = True

    def post(self, hidden, residual, gates):
        if HAS_TRITON and self.enable_ihc and gates is not None:
            return fused_ihc_post(hidden, residual, gates)
        return super().post(hidden, residual, gates)
"""


class FakeJIT:
    def __init__(self, fn, runtime):
        self.fn = fn
        self.runtime = runtime
        self.src = Path(fn.__code__.co_filename).read_text()
        self.device_caches = defaultdict(self.create_binder)

    def create_binder(self):
        return {}, {}, "native-target", "native-backend", None

    def __getitem__(self, grid):
        return lambda *args, **options: self.run(*args, grid=grid, **options)

    def run(self, *args, grid, **_options):
        return self.runtime.launch(self, grid, args)


class FakeTriton:
    def __init__(self):
        self.active_cache = None
        self.torch = object()
        self.triton = SimpleNamespace(language=SimpleNamespace(constexpr=int), jit=self.jit)
        self.suppress_write = False
        self.specialization = "layout"
        self.compiles = 0
        self.released = []

    def jit(self, fn):
        return FakeJIT(fn, self)

    def verify_context(self):
        pass

    def verify_compiler(self):
        pass

    def is_capturing(self):
        return bool(self.subject_graph and self.subject_graph.api.npu.is_current_stream_capturing())

    def verify_jit(self, jit):
        if type(jit) is not FakeJIT:
            raise BoxError("restart_required", "test requires bare JIT")

    @contextmanager
    def compilation_cache(self, directory):
        assert self.active_cache is None
        directory.mkdir()
        self.active_cache = directory
        try:
            yield
        finally:
            self.active_cache = None

    def clone(self, path, source, name):
        path.write_text(source)
        module = ModuleType(name)
        vars(module).update(triton=self.triton, tl=self.triton.language, torch=self.torch)
        exec(compile(source, str(path), "exec"), vars(module))
        return module, vars(module)[IHC_KERNEL]

    def caches(self, jit, *, initialize=False):
        return jit.device_caches[0] if initialize else jit.device_caches.get(0)

    def empty_marker(self):
        return [0]

    def example(self, tokens):
        return (tokens, 0, 0)

    def arguments(self, hidden, residual, gates, marker):
        output = [None]
        args = (hidden, residual, gates, output)
        if marker is not None:
            args += (marker,)
        return output, args + (3072, 4, 1024), (hidden, 4, 3)

    def binding(self, jit, row, args, *, candidate):
        return ((self.specialization, candidate),)

    @staticmethod
    def expected(candidate):
        return TritonBinary(
            "1" * 64,
            ("3" if candidate else "2") * 64,
            ("5" if candidate else "4") * 64,
            IHC_KERNEL,
        )

    def warmup(self, jit, grid, args):
        self.compiles += 1
        candidate = "tl.store(marker, 17)" in jit.src
        kernels, keys, *_ = self.caches(jit)
        selector = self.binding(jit, jit.device_caches[0], args, candidate=candidate)[0]
        key = keys.setdefault(selector, repr(selector))
        handle = (1000 + self.compiles, 2000 + self.compiles)

        def launch(_a, _b, _c, _d, _f, values):
            values[3][0] = "model output"
            if candidate and not self.suppress_write:
                recording = (
                    getattr(self.subject_graph.api.npu, "recording", None)
                    if self.subject_graph is not None
                    else None
                )
                if recording is None:
                    values[4][0] = 17
                else:
                    recording.append(lambda: values[4].__setitem__(0, 17))

        metadata = {}
        if self.active_cache is not None:
            path = self.active_cache / "test.npubin"
            path.write_bytes(b"compiled test")
            metadata["test.npubin"] = path
        compiled = SimpleNamespace(
            src=SimpleNamespace(fn=jit),
            receipt=self.expected(candidate),
            handles=handle,
            _run=launch,
            metadata_group=metadata,
        )
        kernels[key] = compiled
        return compiled

    def binary(self, jit, compiled, _binding):
        assert compiled.src.fn is jit
        return compiled.receipt

    def preload(self, compiled, *, candidate=False):
        return self.handles(compiled)

    def verify_disk_binary(self, compiled):
        assert Path(compiled.metadata_group["test.npubin"]).read_bytes() == b"compiled test"

    def handles(self, compiled):
        return compiled.handles

    def launch(self, jit, grid, args):
        candidate = len(args) == 8
        row = self.caches(jit)
        kernels, keys, *_ = row
        selector = self.binding(jit, row, args, candidate=candidate)[0]
        compiled = kernels[keys[selector]]
        compiled._run(*grid, "stream", compiled.handles[1], args)
        return compiled

    def launch_compiled(self, compiled, item, grid, args):
        item.launcher(*grid, "stream", compiled.handles[1], args)

    def unload(self, compiled, handles):
        assert compiled.handles == handles
        self.released.append(handles)
        compiled.handles = (0, 0)

    def synchronize(self):
        pass

    def nd_marker(self, marker, *, clear=False):
        if clear:
            marker[0] = 0
        return marker[0]


def _profile(runtime, *, graph=False, soc="Ascend950DT_9581"):
    parent = TritonArtifact(source_hash(PARENT), "1" * 40, 0, (runtime.expected(False),))
    candidate = TritonArtifact(source_hash(CANDIDATE), "2" * 40, 17, (runtime.expected(True),))
    profile = TritonProfile(
        IHC_IMAGE,
        "e" * 64,
        TritonRuntime(soc, "1" * 64, "2" * 64, "9.3.0", "3.6.0.post2", "test-version"),
        parent,
        (candidate,),
        (1,),
        "aclgraph" if graph else "eager",
        (),
    )
    return replace(
        profile,
        references=tuple(
            TritonReference(
                instance_id=str(index) * 32,
                profile_sha256=profile.reference_key(artifact),
                output_sha256=output_hash({"token_ids": [1, 2, 3, 4], "text": "model output"}),
            )
            for index, artifact in enumerate((parent, candidate), start=1)
        ),
    )


@pytest.mark.parametrize(
    ("mode", "live_name", "backend", "error"),
    [
        ("aclgraph", "Ascend950DT", "hccl", None),
        ("aclgraph", "Ascend950DT_9574", "hccl", None),
        ("triton", "Ascend950DT_9574", "hccl", None),
        ("aclgraph", "Ascend950DT_9582", "hccl", "enrolled Ascend runtime"),
        ("triton", "Ascend950DT_9574-other", "hccl", "enrolled Ascend runtime"),
        ("generic", "Ascend950DT_9574", "hccl", "enrolled Ascend runtime"),
        ("aclgraph", "Ascend950DT_9574", "gloo", "live communication group"),
    ],
)
def test_enrolled_hy4_worker_checks_product_name_and_communication_groups(
    monkeypatch, mode, live_name, backend, error
):
    graph = mode == "aclgraph"
    triton = _profile(FakeTriton(), soc="Ascend950DT_9574") if mode == "triton" else None
    profile = GroupProfile(
        "/fixture/model",
        "/fixture/vllm",
        "/fixture/ascend",
        dict.fromkeys(DISTRIBUTIONS, "test-version"),
        "Ascend950DT",
        8,
        True,
        {},
        aclgraph=graph,
        triton=triton,
    )
    monkeypatch.setattr(triton_profile, "IHC_SOURCE", source_hash(PARENT))
    monkeypatch.setattr(GroupProfile, "validate_config", lambda self, config: None)
    profile.validate()

    group = SimpleNamespace(
        ranks=tuple(range(8)), rank_in_group=0, rank=0, world_size=8, device_group=object()
    )
    torch = ModuleType("torch")
    torch.npu = SimpleNamespace(get_device_name=lambda device: live_name, device_count=lambda: 8)
    torch.distributed = SimpleNamespace(get_rank=lambda: 0, get_backend=lambda group: backend)
    vllm_parallel = ModuleType("vllm.distributed.parallel_state")
    for name in ("get_world_group", "get_tp_group", "get_ep_group", "get_etp_group"):
        setattr(vllm_parallel, name, lambda: group)
    ascend_parallel = ModuleType("vllm_ascend.distributed.parallel_state")
    ascend_parallel.get_mc2_group = lambda: group
    for module in (torch, vllm_parallel, ascend_parallel):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    worker = SimpleNamespace(
        vllm_config=object(),
        device=SimpleNamespace(type="npu"),
        rank=0,
        local_rank=0,
        model_runner=SimpleNamespace(
            is_pooling_model=False,
            ascend_config=SimpleNamespace(
                eplb_config=SimpleNamespace(dynamic_eplb=False),
                ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=graph),
            ),
        ),
        get_model=lambda: SimpleNamespace(named_parameters=lambda: []),
    )
    if error:
        with pytest.raises(BoxError, match=error):
            profile.worker_proof(worker)
    else:
        proof = profile.worker_proof(worker)
        assert proof["rank"] == proof["local_rank"] == 0
        assert set(proof["groups"]) == {"world", "tp", "ep", "mc2", "etp"}
        for item in proof["groups"].values():
            assert item == {"ranks": list(range(8)), "index": 0, "backend": "hccl"}


@pytest.fixture
def registered(tmp_path, monkeypatch):
    def make(graph=None, *, source=PARENT, change_owner=None):
        runtime = FakeTriton()
        runtime.subject_graph = graph
        profile = _profile(runtime, graph=graph is not None)
        path = tmp_path.joinpath(*IHC_MODULE.split(".")).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = source_hash(source)
        if source != PARENT:
            profile = replace(
                profile, parent=replace(profile.parent, source_sha256=digest), references=()
            )
        monkeypatch.setattr(triton_profile, "IHC_SOURCE", digest)
        profile.validate()
        module, _ = runtime.clone(path, source, IHC_MODULE)
        module.__file__ = str(path)
        module.HAS_TRITON = True
        monkeypatch.setitem(sys.modules, IHC_MODULE, module)
        del _
        if change_owner is not None:
            change_owner(module.FlashHCLayer)
        request_guard = None if graph is not None else lambda command: None
        return RegisteredIHC(tmp_path, module, profile, runtime, graph, request_guard)

    return make


def test_native_post_accepts_its_declaring_class_cell_for_super(registered):
    subject = registered(source=NATIVE_FALLBACK)
    owner = subject.module.FlashHCLayer
    assert owner.post.__code__.co_freevars == ("__class__",)
    assert owner.post.__closure__[0].cell_contents is owner
    subject.verify(quiescent=True)
    layer = owner()
    assert layer.post(1, 0, 0) == ["model output"]
    assert layer.post(1, 0, None) == "fallback"


@pytest.mark.parametrize("fault", ["wrong", "empty", "missing", "extra"])
def test_native_post_rejects_altered_class_closure_at_enrollment(registered, fault):
    def change_owner(owner):
        native = owner.post
        code = native.__code__
        if fault == "wrong":
            closure = (CellType(owner.__base__),)
        elif fault == "empty":
            closure = (CellType(),)
        elif fault == "missing":
            code, closure = code.replace(co_freevars=()), None
        else:
            code = code.replace(co_freevars=("__class__", "extra"))
            closure = (*native.__closure__, CellType(None))
        owner.post = FunctionType(code, native.__globals__, closure=closure)

    with pytest.raises(BoxError, match="iHC call or kernel owner") as rejection:
        registered(source=NATIVE_FALLBACK, change_owner=change_owner)
    assert rejection.value.code == "binding_mismatch"


@pytest.mark.parametrize("rebound_class", [False, True])
def test_native_post_rechecks_the_class_cell_after_enrollment(registered, rebound_class):
    subject = registered(source=NATIVE_FALLBACK)
    owner = subject.module.FlashHCLayer
    if rebound_class:
        native = owner.post
        replacement = type("FlashHCLayer", (owner.__base__,), {})
        replacement.post = FunctionType(
            native.__code__, native.__globals__, closure=(CellType(replacement),)
        )
        subject.module.FlashHCLayer = replacement
    else:
        owner.post.__closure__[0].cell_contents = owner.__base__
    with pytest.raises(BoxError, match="live iHC source or call ownership changed"):
        subject.verify()


def command(phase="observe"):
    return GroupCommand(
        "check",
        "operation",
        "transaction",
        monotonic() + 30,
        Identity("owned", "lease", "profile", 0, "activation"),
        "activation",
        phase,
        {},
    )


def patch(subject, **changes):
    return replace(
        PatchSpec(
            "patch-id",
            IHC_MODULE,
            "owned",
            0,
            source_hash(subject.source),
            (IHC_CALL, IHC_KERNEL),
            CANDIDATE,
            "1" * 40,
            "2" * 40,
        ),
        **changes,
    )


def install(subject):
    subject.apply(subject.prepare(patch(subject)))
    subject.source = CANDIDATE
    subject.verify(quiescent=True)


def invoke(subject, tokens=1):
    return subject.module.FlashHCLayer().post(tokens, 0, 0)


def test_private_jit_and_cache_restore_with_eager_device_witness(registered):
    subject = registered()
    original = subject.parent
    original_callable = id(original.function)
    original_kernel = id(original.jit)
    old_proof = subject.describe()
    request = command()
    subject.arm(replace(request, phase="arm"))
    assert invoke(subject, tokens=7) == ["model output"]
    assert subject.finish(request)["binaries"] == [vars(subject.runtime.expected(False))]
    assert subject.describe() == old_proof

    install(subject)
    first = subject.active
    assert first.jit is not original.jit and first.module is not original.module
    assert all(first.row[i] is not original.row[i] for i in (0, 1))
    assert subject.runtime.active_cache is None
    assert subject.runtime.compiles == 2
    for _ in range(2):
        subject.arm(replace(request, phase="arm"))
        assert invoke(subject) == ["model output"]
        proof = subject.finish(request)
        assert proof["marker"] == 17 and proof["python_launches"] == 1
        assert proof["binaries"] == [vars(subject.runtime.expected(True))]
        assert proof["stale_launches"] == 0
    assert subject.runtime.compiles == 2
    subject.apply({IHC_CALL: original, IHC_KERNEL: original})
    subject.source = PARENT
    assert id(subject.module.fused_ihc_post) == original_callable
    assert id(vars(subject.module)[IHC_KERNEL]) == original_kernel
    assert subject.describe() == old_proof


@pytest.mark.parametrize("where", ["module-alias", "kernel-alias", "raw-owner", "disk"])
def test_unknown_owners_and_aliases_fail_before_write(registered, where):
    subject = registered()
    if where == "module-alias":
        subject.module.other = subject.module.fused_ihc_post
    elif where == "kernel-alias":
        subject.module.other = vars(subject.module)[IHC_KERNEL]
    elif where == "raw-owner":
        subject.module.FlashHCLayer.post = lambda *args: None
    else:
        subject.path.write_text(PARENT + "# changed\n")
    with pytest.raises(BoxError, match="source|owner|alias"):
        subject.prepare(patch(subject))


@pytest.mark.parametrize("live_alias", [False, True])
def test_fresh_compile_collects_dead_jit_refs_and_rejects_live_refs(
    registered, monkeypatch, live_alias
):
    warmup = FakeTriton.warmup
    retained = []

    def compile_with_cycle(runtime, jit, grid, args):
        compiled = warmup(runtime, jit, grid, args)
        compiler = SimpleNamespace(jit_fn=jit, globals={IHC_KERNEL: jit})
        compiler.cycle = compiler
        if live_alias and "tl.store(marker, 17)" in jit.src:
            retained.append(compiler)
        return compiled

    monkeypatch.setattr(FakeTriton, "warmup", compile_with_cycle)
    automatic = gc.isenabled()
    gc.disable()
    try:
        subject = registered()
        if live_alias:
            with pytest.raises(BoxError, match="unregistered iHC kernel dependency or alias"):
                install(subject)
        else:
            install(subject)
            assert invoke(subject) == ["model output"]
            assert subject.active.marker == [17]
        assert subject.runtime.compiles == 2
    finally:
        retained.clear()
        gc.collect()
        if automatic:
            gc.enable()


def test_wrong_source_revision_candidate_binary_and_retained_cache_rejected(registered):
    subject = registered()
    with pytest.raises(BoxError, match="trusted"):
        subject.prepare(patch(subject, candidate_revision="3" * 40))
    with pytest.raises(BoxError, match="trusted"):
        subject.prepare(patch(subject, source=CANDIDATE + "\n"))
    with pytest.raises(BoxError, match="ABI"):
        kernel_source(PARENT, CANDIDATE.replace("gates):", "gates, extra):"), 17)
    subject.runtime.expected = lambda candidate: TritonBinary(
        "9" * 64, "2" * 64, "3" * 64, IHC_KERNEL
    )
    with pytest.raises(BoxError, match="npubin"):
        subject.prepare(patch(subject))
    assert subject.runtime.active_cache is None
    assert subject.active is subject.parent
    subject.active.row[1][("alien specialization", False)] = "alien key"
    with pytest.raises(BoxError, match="cache"):
        subject.verify()


def test_rejecting_a_shared_candidate_cache_keeps_the_old_owner(registered):
    subject = registered()
    before = subject.describe()
    clone = subject.runtime.clone

    def shared(*args):
        module, jit = clone(*args)
        jit.device_caches = subject.parent.cache_owner
        return module, jit

    subject.runtime.clone = shared
    with pytest.raises(BoxError, match="reused"):
        subject.prepare(patch(subject))
    assert subject.describe() == before
    assert not subject.runtime.released


@pytest.mark.parametrize("failure", ["stale-request", "zero-marker", "unregistered-specialization"])
def test_eager_proof_fails_closed(registered, failure):
    subject = registered()
    install(subject)
    request = command()
    subject.arm(replace(request, phase="arm"))
    if failure == "unregistered-specialization":
        subject.runtime.specialization = "other"
        with pytest.raises(BoxError, match="stale or unknown"):
            invoke(subject)
        assert subject.runtime.compiles == 2
        return
    if failure == "zero-marker":
        subject.runtime.suppress_write = True
    else:
        request = replace(request, activation_id="stale")
    assert invoke(subject) == ["model output"]
    with pytest.raises(BoxError, match="stale|did not write"):
        subject.finish(request)


class FakeGraph:
    def __init__(self):
        self.capture_active = False
        self.decode_step = False
        self.generation = 0
        self.api = SimpleNamespace(
            npu=SimpleNamespace(
                is_current_stream_capturing=lambda: self.capture_active,
            )
        )

    @contextmanager
    def capture(self):
        self.capture_active = True
        try:
            yield
        finally:
            self.capture_active = False
            self.generation += 1

    def inventory(self):
        return {
            "graph_id": f"graph-{self.generation}",
            "generation": self.generation,
            "native_replays": 1,
        }


@pytest.mark.parametrize("failure", [None, "eager", "wrong-graph", "missing-device-mark"])
def test_capture_proof_uses_actual_binary_and_replay_bound_marker(registered, failure):
    graph = FakeGraph()
    subject = registered(graph)
    with subject.trace_capture(), graph.capture():
        assert invoke(subject) == ["model output"]
    request = command()
    subject.arm(request)
    assert subject.finish(request, graph.inventory())["binaries"] == [
        vars(subject.runtime.expected(False))
    ]
    install(subject)
    with subject.trace_capture(), graph.capture():
        assert invoke(subject) == ["model output"]
    subject.arm(request)
    # Normal prefill stays on the original kernel and leaves the marker clear.
    assert invoke(subject, tokens=7) == ["model output"]
    assert subject.active.marker == [0]
    if failure != "missing-device-mark":
        # Simulate the captured device node writing after the launcher was gone.
        subject.active.marker[0] = 17
    if failure == "eager":
        graph.decode_step = True
        with pytest.raises(BoxError, match="outside its graph"):
            invoke(subject)
    result = graph.inventory()
    if failure == "wrong-graph":
        result["generation"] -= 1
    with pytest.raises(BoxError) if failure else nullcontext():
        proof = subject.finish(request, result)
        assert proof["mode"] == "aclgraph"
        assert proof["marker"] == 17 and proof["python_launches"] == 0
        assert proof["binaries"] == [vars(subject.runtime.expected(True))]


def test_prefill_token_extent_does_not_bypass_pointer_abi():
    runtime = object.__new__(NativeTriton)
    device = object()
    runtime.worker = SimpleNamespace(device=device)
    runtime.profile = SimpleNamespace(token_counts=(1,))
    runtime.torch = SimpleNamespace(bfloat16="bfloat16", float32="float32", empty_like=lambda t: t)

    def tensor(shape, dtype):
        return SimpleNamespace(
            shape=shape,
            dtype=dtype,
            device=device,
            is_contiguous=lambda: True,
        )

    inputs = (
        tensor((7, 3072), "bfloat16"),
        tensor((7, 4, 3072), "bfloat16"),
        tensor((7, 4), "float32"),
    )
    assert runtime.arguments(*inputs, None)[2] == (7, 4, 3)
    with pytest.raises(BoxError, match="ABI"):
        runtime.arguments(*inputs, object())


def test_raw_old_jit_and_changed_loaded_function_fail_before_launch(registered):
    subject = registered()
    install(subject)
    stale = subject.parent.jit
    with pytest.raises(BoxError, match="bypassed"):
        stale[(1, 4, 3)](1, 0, 0, [None], 3072, 4, 1024)
    assert subject.active.marker == [0] and subject.active.launches == 0

    del stale
    subject.active.stale_launches = 0
    request = command()
    subject.arm(request)
    next(iter(subject.active.resident.values())).compiled.handles = (91, 99)
    with pytest.raises(BoxError, match="device artifact"):
        invoke(subject)
    assert subject.active.marker == [0] and subject.active.launches == 0


@pytest.mark.parametrize("kind", ["raw", "bound-jit", "loaded-launcher", "suspended"])
def test_prepare_rejects_fast_local_and_suspended_launch_capabilities(registered, kind):
    subject = registered()
    source = subject.source
    row = subject.parent.row

    def suspend():
        launcher = next(iter(subject.parent.resident.values())).compiled._run
        yield
        return launcher

    if kind == "raw":
        foreign = subject.parent.jit
    elif kind == "bound-jit":
        foreign = subject.parent.jit.run
    elif kind == "loaded-launcher":
        foreign = next(iter(subject.parent.resident.values())).compiled._run
    else:
        foreign = suspend()
        next(foreign)
    with pytest.raises(BoxError, match="capability|alias"):
        subject.prepare(patch(subject))
    assert foreign is not None
    if kind == "suspended":
        foreign.close()
    assert subject.runtime.compiles == 1
    assert subject.source == source and subject.active is subject.parent
    assert subject.active.row is row and not subject.runtime.released


@pytest.mark.parametrize("parent", [True, False])
def test_bad_eager_request_is_rejected_before_any_device_launch(registered, parent):
    subject = registered()
    if not parent:
        install(subject)

    def reject(_command):
        raise BoxError("in_doubt", "bad admitted request")

    subject.request_guard = reject
    subject.arm(command())
    with pytest.raises(BoxError, match="admitted"):
        invoke(subject)
    assert subject.active.launches == 0
    if not parent:
        assert subject.active.marker == [0]


@pytest.mark.parametrize("bad", [("specialization", []), ("instance_id", None), ("mode", [])])
def test_malformed_trusted_receipts_use_typed_rejection(bad):
    key, value = bad
    data = json.loads(json.dumps(asdict(_profile(FakeTriton()))))
    if key == "specialization":
        data["candidates"][0]["binaries"][0][key] = value
    if key == "instance_id":
        data["references"][0][key] = value
    if key == "mode":
        data[key] = value
    with pytest.raises(BoxError):
        TritonProfile.parse(data)


class _State:
    reset_items = ("test_state",)

    def __init__(self):
        self.fail = False

    def snapshot(self):
        return self.reset_items

    def reset(self):
        if self.fail:
            self.fail = False
            raise RuntimeError("injected apply failure after local write")
        return self.reset_items

    def restore(self, previous):
        assert previous == self.reset_items


class _CoreItem:
    source = "cpu core fixture"

    def __init__(self):
        self.bindings = {"complete": self}

    def verify(self, *, quiescent=False):
        pass

    def describe(self):
        return {"binding_id": "cpu-core", "code_hash": "cpu-core", "verified_aliases": 0}


class _RankLab:
    cold = False

    def __init__(self, make, monkeypatch, fault):
        self.make, self.monkeypatch, self.fault = make, monkeypatch, fault
        self.profile = SimpleNamespace(triton=_profile(FakeTriton()))
        self.resumes = []
        self.members = {}
        self.ranks = {}

    def start(self, deadline):
        identity = Identity(uuid4().hex, "test-lease", "cpu-triton", 0, uuid4().hex)
        core = _CoreItem()

        def core_finish(cmd, targets, output):
            return {
                "request_id": cmd.operation_id,
                "internal_id": output["internal_id"],
                "completed": True,
                "output": output,
                "witnesses": {
                    name: {**item.describe(), "hit": True, "calls": 1}
                    for name, item in targets.items()
                },
            }

        self.core = GroupEndpoint(
            identity,
            lambda: self.member("core", 0),
            {"core": core},
            _State(),
            lambda: None,
            core_finish,
        )
        self.members = {"core": self.core.member}
        for rank in range(2):
            subject = self.make()
            witness = TritonWitness(subject)
            name = f"worker-{rank}"
            state = _State()
            if self.fault == "partial" and rank == 1:
                state.fail = True
            endpoint = GroupEndpoint(
                identity,
                lambda name=name, rank=rank: self.member(name, rank),
                {IHC_MODULE: subject},
                state,
                lambda: None,
                witness.finish,
                witness.arm,
            )
            self.ranks[name] = (endpoint, subject, witness)
            self.members[name] = endpoint.member
        return identity, [
            Member.parse(json.loads(json.dumps(asdict(member)))) for member in self.members.values()
        ]

    def member(self, name, rank):
        role = "core" if name == "core" else "worker"
        return Member(
            name,
            role,
            {
                "process": 100 if role == "core" else 110 + rank,
                "rank": rank,
                "triton_runtime": asdict(self.profile.triton.runtime),
                "reset_items": list(_State.reset_items),
            },
        )

    def cleanup(self, deadline):
        return True

    def resume(self, command, _cancellation):
        self.resumes.append(command.activation_id)

    def exchange(self, data, deadline, _cancellation):
        cmd = GroupCommand.parse(data)
        output = {
            "external_id": external_id(cmd),
            "internal_id": external_id(cmd) + "-a0b1c2d3",
            "token_ids": [1, 2, 3, 4],
            "text": "model output",
        }
        rows = [self.core.handle(data, output if cmd.operation == "check" else None)]
        decoded = {}
        for name, (endpoint, subject, witness) in self.ranks.items():
            with self.monkeypatch.context() as patcher:
                patcher.setitem(sys.modules, IHC_MODULE, subject.module)
                if cmd.operation == "check":
                    endpoint.handle(replace(cmd, phase="arm").wire())
                    invoke(subject)
                row = decode(
                    endpoint.handle(data, output if cmd.operation == "check" else None),
                    schema_version=2,
                )
                if row["code"] == "ok" and graph_write(cmd):
                    witness.last_write = cmd
                decoded[name] = row
        if graph_write(cmd) and all(row["code"] == "ok" for row in decoded.values()):
            for name, (endpoint, subject, witness) in self.ranks.items():
                with self.monkeypatch.context() as patcher:
                    patcher.setitem(sys.modules, IHC_MODULE, subject.module)
                    arm = witness.eager_probe(endpoint, cmd, "triton_arm", None)
                    assert decode(arm, schema_version=2)["code"] == "ok"
                    invoke(subject)
                    finish = witness.eager_probe(endpoint, cmd, "triton_finish", output)
                    decoded[name]["details"]["triton_probe"] = decode(finish, schema_version=2)[
                        "details"
                    ]
            if self.fault == "wrong-artifact":
                decoded["worker-1"]["details"]["triton_probe"]["triton"]["binaries"] *= 2
            if self.fault == "cold-mismatch":
                decoded["worker-1"]["details"]["triton_probe"]["output"]["text"] = "other"
        for name, (endpoint, subject, _witness) in self.ranks.items():
            row = decoded[name]
            if row["code"] == "ok" and cmd.phase in {"commit", "discard", "rollback"}:
                subject.retire_unreferenced(endpoint.retained_codes(subject))
            rows.append(group_receipt(cmd, self.members[name], row["code"], row["details"]))
        if self.fault == "late" and cmd.phase == "apply":
            sleep(max(0, deadline - monotonic()) + 0.005)
        return rows


@pytest.mark.parametrize("fault", [None, "partial", "late", "wrong-artifact", "cold-mismatch"])
def test_group_rank_witnesses_restore_or_isolate(registered, monkeypatch, fault):
    lab = _RankLab(registered, monkeypatch, fault)
    box = TritonBox(lab, {"core": "core", "worker-0": "worker", "worker-1": "worker"}, timeout=0.5)
    before = box.source(IHC_MODULE)
    identity = box.identity
    part = replace(patch(lab.ranks["worker-0"][1]), instance_id=identity.instance_id)
    compound = CompoundPatch((ScopedPatch("worker", part),))
    result = box.install(compound, operation_id="install")
    if fault in {"late", "wrong-artifact", "cold-mismatch"}:
        assert result["code"] == "in_doubt" and box.isolated
        assert not lab.resumes
        return
    assert result["code"] == ("rolled_back" if fault == "partial" else "ok"), result
    assert result == box.install(compound, operation_id="install")
    assert len(lab.resumes) == 1
    active = box.check("generate", {"prompt": IHC_PROMPT})
    assert active["code"] == "ok" and box.accept_evidence(active)
    if fault is None:
        assert box.uninstall()["code"] == "ok"
        assert not box.accept_evidence(active)
    assert box.source(IHC_MODULE)["details"]["source"] == before["details"]["source"]
    for _, subject, _ in lab.ranks.values():
        assert subject.active is subject.parent
        assert len(subject.runtime.released) == 1


def test_private_graph_group_ingress_installs_and_recaptures_original(
    tmp_path,
    monkeypatch,
    registered,
):
    from test_ascend_aclgraph import (
        GraphWorker,
        Lab,
        RegisteredMoE,
        Worker,
        _WorkerState,
        files,
        graph_for,
    )

    from inferrsi.box.repos.vllm_ascend.aclgraph_profile import MOE_MODULE, MOE_WITNESS

    base_layer, moe = files(tmp_path)
    profile = _profile(FakeTriton(), graph=True)
    profile = replace(
        profile,
        references=tuple(
            replace(ref, output_sha256=output_hash({"token_ids": [8, 9], "text": "x"}))
            for ref in profile.references
        ),
    )

    class Layer(base_layer):
        def __call__(self):
            with monkeypatch.context() as patcher:
                patcher.setitem(sys.modules, IHC_MODULE, self.subject.module)
                prefill = bool(self.graph.observation and not self.graph.decode_step)
                invoke(self.subject, tokens=7 if prefill else 1)
            return super().__call__()

    def make_worker(path, module, layer_type, rank, npu, trace, identity):
        layer = layer_type()
        worker = Worker(npu, layer, rank, trace)
        graph = layer.graph = graph_for(worker, npu, layer_type)
        subject = layer.subject = registered(graph)
        subject.profile = profile
        with subject.trace_capture():
            graph.startup()
        state = _WorkerState(worker, check_slots=True)
        service = object.__new__(GraphWorker)
        service.graph, service.state = graph, state
        service.module = RegisteredMoE(path, module, path, graph.layer, graph.candidate_forward)
        service.targets = {MOE_WITNESS: service.module.binding}
        service.enrolled = graph.inventory()
        service.last_write = None
        witness = TritonWitness(subject, graph)
        service.register_triton(witness)
        worker.inferrsi_box_group_graph_service = service
        worker.inferrsi_box_group_triton_service = witness

        def member():
            return Member(
                f"worker-{rank}",
                "worker",
                {
                    "process": rank + 100,
                    "rank": rank,
                    "reset_items": list(state.reset_items),
                    "aclgraph": service.enrolled,
                    "triton_runtime": asdict(profile.runtime),
                },
            )

        worker.inferrsi_box_group_endpoint = GroupEndpoint(
            identity,
            member,
            {MOE_MODULE: service.module, IHC_MODULE: subject},
            state,
            state.synchronize,
            service.finish,
            service.arm,
        )

        def with_rank(call):
            def dispatch(*args):
                with monkeypatch.context() as patcher:
                    patcher.setitem(sys.modules, IHC_MODULE, subject.module)
                    return call(*args)

            return dispatch

        worker.inferrsi_box_group_exchange = with_rank(worker.inferrsi_box_group_exchange)
        worker.inferrsi_box_group_graph = with_rank(worker.inferrsi_box_group_graph)
        return worker

    monkeypatch.setattr("test_ascend_aclgraph.make_worker", make_worker)

    class TritonLab(Lab):
        cold = False

        def start(self, deadline):
            result = super().start(deadline)
            self.core._inferrsi_box_group_service.triton_profile = self.profile.triton
            return result

    lab = TritonLab(tmp_path, moe, Layer, monkeypatch)
    lab.profile = SimpleNamespace(triton=profile)
    membership = {"core": "core", **{f"worker-{rank}": "worker" for rank in range(8)}}
    box = TritonGraphBox(lab, membership, timeout=4)
    try:
        request = {"prompt": IHC_PROMPT}
        parent = box.check("generate", request)
        assert parent["code"] == "ok", parent
        subject = lab.workers[0].model_runner.layer.subject
        part = replace(patch(subject), instance_id=box.identity.instance_id)
        result = box.install(CompoundPatch((ScopedPatch("worker", part),)))
        assert result["code"] == "ok", result
        candidate = box.check("generate", request)
        assert candidate["code"] == "ok", candidate
        assert box.uninstall()["code"] == "ok"
        restored = box.check("generate", request)
        assert restored["code"] == "ok", restored
        for rank in range(8):
            key = f"worker-{rank}"
            proofs = [row["details"]["participants"][key] for row in (parent, candidate, restored)]
            assert [proof["triton"]["marker"] for proof in proofs] == [0, 17, 0]
            assert [proof["graph"]["generation"] for proof in proofs] == [1, 2, 3]
            assert all(proof["graph"]["candidate"] is None for proof in proofs)
            assert all(proof["triton"]["python_launches"] == 0 for proof in proofs)
            assert proofs[0]["triton"]["binaries"] == proofs[-1]["triton"]["binaries"]
            assert proofs[0]["triton"]["generation_id"] == proofs[-1]["triton"]["generation_id"]
            assert len(lab.workers[rank].model_runner.layer.subject.runtime.released) == 1
    finally:
        box.close()
