"""Exercise the actual group ingress with controlled MRV2 and NPU surfaces."""

import asyncio
import os
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest
import run_ascend_aclgraph as qualification_runner

from inferrsi.box import group_protocol
from inferrsi.box.group_endpoint import GroupEndpoint
from inferrsi.box.group_protocol import (
    GROUP_SCHEMA_VERSION,
    CompoundPatch,
    GroupCommand,
    Member,
    ScopedPatch,
)
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Identity, decode, source_hash
from inferrsi.box.repos.vllm_ascend.aclgraph import NativeGraph
from inferrsi.box.repos.vllm_ascend.aclgraph_group import GraphBox, GraphCoordinator, GraphWorker
from inferrsi.box.repos.vllm_ascend.aclgraph_hot_qualification import (
    FAULT_RANK,
    FAULTS,
    INCOMPLETE_RECEIPTS,
    MISSING_RANK,
    RESOURCES,
    UNDO_CAPTURE,
    HotQualification,
)
from inferrsi.box.repos.vllm_ascend.aclgraph_profile import (
    MOE_MODULE,
    MOE_PATH,
    MOE_TARGET,
    RegisteredMoE,
    candidate_source,
)
from inferrsi.box.repos.vllm_ascend.adapter import exchange_on_socket
from inferrsi.box.repos.vllm_ascend.group_engine import (
    AscendGroupWorkerExtension,
    _CoreService,
    _CoreState,
    _utility,
    _WorkerState,
)
from inferrsi.box.repos.vllm_ascend.group_runtime import Frontend, frame
from inferrsi.box.repos.vllm_ascend.group_witness import GroupWitness, request_ids_from_core


class SimulatedNPU:
    def __init__(self):
        self.index = None
        self.recording = None
        self.pools = count(2)

    @contextmanager
    def device(self, device):
        previous, self.index = self.index, device.index
        try:
            yield
        finally:
            self.index = previous

    def current_device(self):
        return self.index

    def is_current_stream_capturing(self):
        return self.recording is not None

    def graph_pool_handle(self):
        assert self.index is not None
        return 0, next(self.pools)

    def zeros(self, _shape, *, device, dtype):
        assert device.index == self.index and dtype == "i32"
        return Marker(self)


class Marker:
    def __init__(self, npu):
        self.npu = npu
        self.value = 0

    def fill_(self, value):
        if self.npu.recording is not None:
            self.npu.recording.append(lambda: self.fill_(value))
        else:
            self.value = value

    def zero_(self):
        self.fill_(0)

    def item(self):
        return self.value


class Graph:
    def __init__(self, pool, operations):
        self._pool = pool
        self.operations = operations
        self.capture_token = None
        self.skip_operations = False

    def pool(self):
        return self._pool

    def replay(self):
        if not self.skip_operations:
            for operation in self.operations:
                operation()


class Cleanup:
    @staticmethod
    def clear_attention_workspaces(params):
        params.workspaces[1] = None

    @staticmethod
    def reset_graph_params(params):
        for field in ("events", "handles", "attn_params"):
            getattr(params, field)[1] = []


FULL = object()
EAGER = object()
FULL_DECODE = object()


@dataclass(frozen=True)
class Descriptor:
    cg_mode: object = FULL
    num_reqs: int = 1
    num_tokens: int = 1
    uniform_token_count: int = 1
    max_query_len: int | None = None
    num_active_loras: int = 0
    num_ubatches: int = 1


class Manager:
    def __init__(self, runner):
        self.model_runner = runner
        self.descriptor = Descriptor()
        self._capture_descs = {FULL: [self.descriptor]}
        self.capture_sizes = [1]
        self.cudagraph_mode = FULL_DECODE
        self.breakable_cg_runner = self.ubatch_runner = None
        self.use_breakable_cg = self.varlen_decode = False
        self.pool = (0, 1)
        self.graphs = {}
        self._graphs_captured = False

    def dispatch(self, reqs, tokens, uniform, loras, max_query_len=None, num_ubatches=1):
        if uniform is None:
            return Descriptor(cg_mode=EAGER, num_reqs=reqs, num_tokens=tokens)
        assert (reqs, tokens, uniform, loras, num_ubatches) == (1, 1, 1, 0, 1)
        return self.descriptor

    def release_graphs(self):
        assert self.model_runner.npu.index == self.model_runner.rank
        assert self.model_runner.params.workspaces[1] is None
        assert self.model_runner.params.handles[1] == []
        binding = self.model_runner.layer.forward
        self.model_runner.trace.append(("release", self.model_runner.rank, binding.__qualname__))
        self.graphs.clear()
        self._graphs_captured = False


class State:
    def capture_inner_cudagraphs(self):
        pass


class Model:
    def __init__(self, layer):
        self.layer = layer

    def get_submodule(self, path):
        assert path == MOE_PATH
        return self.layer


class Runner:
    def __init__(self, npu, layer, rank, trace):
        self.npu = npu
        self.layer = layer
        self.rank = rank
        self.trace = trace
        self.model_state = State()
        self.cudagraph_manager = Manager(self)
        self.speculator = self.adaptive_verification = self.pcp_manager = None
        self.use_aux_hidden_state_outputs = False
        self.execute_model_state = None
        self.req_states = SimpleNamespace(req_id_to_index={})
        self.params = SimpleNamespace(
            events={1: []}, workspaces={1: None}, handles={1: []}, attn_params={1: []}
        )
        self.fail_capture = False
        self.skip_replay = False
        self.eager = False
        self.eager_and_replay = False

    def capture_model(self):
        self.trace.append(("capture", self.rank, self.layer.forward.__qualname__))
        if self.fail_capture:
            raise RuntimeError("mock native capture did not settle")
        self.layer()
        operations = []
        self.npu.recording = operations
        try:
            self.layer()
        finally:
            self.npu.recording = None
        manager = self.cudagraph_manager
        manager.graphs[manager.descriptor] = Graph(manager.pool, operations)
        manager._graphs_captured = True
        self.params.workspaces[1] = object()
        self.params.handles[1] = [object()]
        return 0

    def gather_batch_req_state(self, scheduler_output, dummy_run):
        assert not dummy_run
        sizes = scheduler_output.num_scheduled_tokens
        return SimpleNamespace(
            req_ids=list(sizes),
            has_prefill=scheduler_output.prefill,
            num_tokens=sum(sizes.values()),
            num_scheduled_tokens=list(sizes.values()),
        ), None if scheduler_output.prefill else 1

    def execute_model(self, scheduler_output):
        batch, uniform = self.gather_batch_req_state(scheduler_output, False)
        manager = self.cudagraph_manager
        descriptor = manager.dispatch(1, batch.num_tokens, uniform, 0)
        if descriptor.cg_mode is EAGER or self.eager or self.eager_and_replay:
            self.layer()
        if descriptor.cg_mode is FULL and not self.eager:
            graph = manager.graphs[manager.descriptor]
            graph.skip_operations = self.skip_replay
            graph.replay()
        return 10


class Worker(AscendGroupWorkerExtension):
    def __init__(self, npu, layer, rank, trace):
        self.model_runner = Runner(npu, layer, rank, trace)
        self.model = Model(layer)
        self.device = SimpleNamespace(index=rank)
        self.vllm_config = object()

    def get_model(self):
        return self.model

    def synchronize_device(self):
        runner = self.model_runner
        assert runner.npu.index == runner.rank
        runner.trace.append(("sync", runner.rank, ""))


def files(path):
    original = path / "original.py"
    text = """
class Original:
    def forward(self):
        return Value()

class Value:
    def contiguous(self):
        return self

    def clone(self):
        return self
"""
    original.write_text(text, encoding="utf-8")
    namespace = {}
    exec(compile(text, str(original), "exec"), namespace)

    class Layer(namespace["Original"]):
        def __init__(self):
            self.hook = None

        def register_forward_hook(self, hook):
            self.hook = hook
            return hook

        def __call__(self):
            result = self.forward()
            if self.hook is not None:
                self.hook(self, (), result)
            return result

    module = path.joinpath(*MOE_MODULE.split(".")).with_suffix(".py")
    module.parent.mkdir(parents=True)
    module.write_text("# fixed MoE module\n", encoding="utf-8")
    return Layer, SimpleNamespace(__file__=str(module))


def graph_api(worker, npu, layer_type, *, wrappers=None):
    runner = worker.model_runner
    return SimpleNamespace(
        npu=npu,
        zeros=npu.zeros,
        int32="i32",
        current_config=nullcontext,
        manager=Manager,
        model_state=State,
        model=Model,
        moe=layer_type,
        graph=Graph,
        full=FULL,
        eager=EAGER,
        full_decode=FULL_DECODE,
        graph_params=lambda: runner.params,
        graph_wrapper_registries=([] if wrappers is None else wrappers,),
        has_compiled_submodule=lambda _: False,
        draft_params=lambda: None,
        draft_prefill_params=lambda: None,
        inner_stub=State.capture_inner_cudagraphs,
        cleanup=Cleanup,
    )


def graph_for(worker, npu, layer_type, *, wrappers=None):
    return NativeGraph(worker, graph_api(worker, npu, layer_type, wrappers=wrappers))


def make_worker(path, module, layer_type, rank, npu, trace, identity):
    worker = Worker(npu, layer_type(), rank, trace)
    graph = graph_for(worker, npu, layer_type)
    graph.startup()
    state = _WorkerState(worker, check_slots=True)
    service = object.__new__(GraphWorker)
    service.graph = graph
    service.state = state
    service.module = RegisteredMoE(path, module, path, graph.layer, graph.candidate_forward)
    service.targets = {f"{MOE_MODULE}:{MOE_TARGET}": service.module.binding}
    service.enrolled = graph.inventory()
    service.last_write = None
    worker.inferrsi_box_group_graph_service = service

    def enrollment():
        return Member(
            f"worker-{rank}",
            "worker",
            {
                "process": rank + 100,
                "rank": rank,
                "reset_items": list(state.reset_items),
                "aclgraph": service.enrolled,
            },
        )

    endpoint = GroupEndpoint(
        identity,
        enrollment,
        {MOE_MODULE: service.module},
        state,
        state.synchronize,
        service.finish,
        service.arm,
    )
    worker.inferrsi_box_group_endpoint = endpoint
    return worker


class Core:
    def __init__(self, workers, trace):
        self.workers = workers
        self.trace = trace
        self.paused = self.reject_new_requests = False
        self.drop = self.drop_phase = None
        self.fail_rollback_capture = False

    def is_running(self):
        return True

    def has_work(self):
        return False

    def is_scheduler_paused(self):
        return self.paused

    def reset_prefix_cache(self):
        assert self.paused
        self.trace.append(("prefix", -1, ""))
        return True

    def collective_rpc(self, method, timeout, args):
        assert timeout > 0
        command = GroupCommand.parse(args[0])
        if (
            method == "inferrsi_box_group_graph"
            and args[1] == "capture"
            and command.phase == "rollback"
            and self.fail_rollback_capture
        ):
            self.workers[3].model_runner.fail_capture = True
        rows = [getattr(worker, method)(*args) for worker in self.workers]
        if method == self.drop and command.phase == self.drop_phase:
            rows.pop()
        return rows

    def target(self, outputs):
        return outputs


class CoreBinding:
    def __init__(self):
        self.function = Core.target

    def describe(self):
        return {"code_hash": "a" * 64, "binding_id": "core-fixture", "verified_aliases": 1}


class CoreModule:
    source = "# core fixture\n"
    bindings = {"target": CoreBinding()}

    def verify(self, *, quiescent=False):
        pass


class Collector:
    def __init__(self, issued, internal_id, tokens):
        self.request_id = internal_id
        self.result = SimpleNamespace(
            finished=True,
            request_id=issued,
            outputs=[SimpleNamespace(token_ids=tokens, text="x", weight_versions=None)],
        )

    async def get(self):
        return self.result

    def close(self):
        pass


class Engine:
    def __init__(self, core):
        self.core = core
        self.engine_core = self

    async def call_utility_async(self, _method, value):
        return _utility(self.core, value)

    async def pause_generation(self, *, mode, clear_cache):
        assert mode == "wait" and clear_cache is False
        self.core.paused = self.core.reject_new_requests = True

    async def resume_generation(self):
        self.core.paused = self.core.reject_new_requests = False

    async def is_paused(self):
        return self.core.paused

    def get_num_unfinished_requests(self):
        return 0

    async def reset_prefix_cache(self):
        return self.core.reset_prefix_cache()

    async def add_request(self, issued, _prompt, _params):
        assert not self.core.paused
        internal_id = issued + "-a0b1c2d3"
        request = SimpleNamespace(request_id=internal_id)
        output = self.core.target({0: SimpleNamespace(outputs=[request])})
        assert output[0].outputs[0] == request
        for worker in self.core.workers:
            for prefill in (True, False):
                scheduler_output = SimpleNamespace(
                    num_scheduled_tokens={internal_id: 2 if prefill else 1},
                    prefill=prefill,
                )
                assert worker.model_runner.execute_model(scheduler_output) == 10
        return Collector(issued, internal_id, [8, 9])


class Lab:
    def __init__(self, path, module, layer, monkeypatch):
        self.path = path
        self.module = module
        self.layer = layer
        self.monkeypatch = monkeypatch
        self.trace = []
        self.ready = Event()
        self.started = 0
        self.late = False
        self.thread = self.loop = self.stop = self.directory = None

    def start(self, deadline):
        from inferrsi.box.repos.vllm_ascend.group_engine import OPT_IN

        assert monotonic() < deadline
        self.started += 1
        self.identity = Identity(uuid4().hex, "lease", "graph", 0, uuid4().hex)
        self.monkeypatch.setenv(OPT_IN, self.identity.instance_id)
        npu = SimulatedNPU()
        self.workers = [
            make_worker(self.path, self.module, self.layer, rank, npu, self.trace, self.identity)
            for rank in range(8)
        ]
        self.monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=npu))
        self.core = core = Core(self.workers, self.trace)
        state = _CoreState(core)
        service = object.__new__(_CoreService)
        service.core = core
        service.state = state
        service.witness = GroupWitness(core, request_ids_from_core)
        service.endpoint = GroupEndpoint(
            self.identity,
            lambda: Member("core", "core", {"process": 1, "reset_items": list(state.reset_items)}),
            {"core": CoreModule()},
            state,
            state.snapshot,
            service.witness.finish,
            service.witness.arm,
        )
        workers = {
            f"worker-{rank}": worker.inferrsi_box_group_endpoint.member
            for rank, worker in enumerate(self.workers)
        }
        service.graph = GraphCoordinator(core, workers, state)
        core._inferrsi_box_group_service = service
        self.members = [service.endpoint.member, *workers.values()]
        self.frontend = Frontend(Engine(core), None, self.identity, self.members, aclgraph=True)
        self.ready.clear()
        self.directory = TemporaryDirectory(prefix="bx-")
        self.socket = Path(self.directory.name) / "test.sock"
        self.thread = Thread(target=lambda: asyncio.run(self._serve()), daemon=True)
        self.thread.start()
        assert self.ready.wait(3)
        return self.identity, self.members

    async def _serve(self):
        self.loop, self.stop = asyncio.get_running_loop(), asyncio.Event()
        async with await asyncio.start_unix_server(self.frontend.connection, path=self.socket):
            self.ready.set()
            await self.stop.wait()

    def cleanup(self, deadline):
        if self.thread is not None:
            if self.thread.is_alive():
                self.loop.call_soon_threadsafe(self.stop.set)
                self.thread.join(max(0, deadline - monotonic()))
                assert not self.thread.is_alive()
            self.thread = None
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None
        return True

    def _route(self, data, action, deadline, cancellation):
        return decode(
            exchange_on_socket(
                self.socket, frame(action=action, data=data.decode("ascii")), deadline, cancellation
            ),
            schema_version=GROUP_SCHEMA_VERSION,
        )

    def exchange(self, data, deadline, cancellation):
        result = self._route(data, "exchange", deadline, cancellation)
        command = GroupCommand.parse(data)
        if self.late and command.phase == "apply":
            import time

            time.sleep(max(0, deadline - monotonic()) + 0.01)
        return [row.encode("ascii") for row in result["rows"]]

    def resume(self, command, cancellation):
        assert self._route(command.wire(), "resume", command.deadline, cancellation)["resumed"]


@pytest.fixture
def managed(tmp_path, monkeypatch):
    layer, module = files(tmp_path)
    lab = Lab(tmp_path, module, layer, monkeypatch)
    box = GraphBox(
        lab, {"core": "core", **{f"worker-{rank}": "worker" for rank in range(8)}}, timeout=2
    )
    yield lab, box
    box.close()


def patch(box, source, proposed, patch_id):
    identity = box.identity
    return CompoundPatch(
        (
            ScopedPatch(
                "worker",
                PatchSpec(
                    patch_id,
                    MOE_MODULE,
                    identity.instance_id,
                    identity.generation,
                    source_hash(source),
                    (MOE_TARGET,),
                    proposed,
                ),
            ),
        )
    )


def install(box, variant="clone", patch_id="a"):
    current = box.source(MOE_MODULE)["details"]["source"]
    base = current.split("# Box HY4 decode forward: ")[0]
    if base != current:
        base = base.rstrip("\n") + "\n"
    return box.install(patch(box, current, candidate_source(base, variant), patch_id))


def check(box):
    return box.check("generate", {"prompt": "a multi-token prompt"})


def worker_proofs(receipt):
    return [
        value
        for key, value in receipt["details"]["participants"].items()
        if key.startswith("worker-")
    ]


def test_private_ingress_installs_restores_and_proves_real_replay(managed):
    lab, box = managed
    parent = check(box)
    assert parent["code"] == "ok"
    assert box.accept_evidence(parent)
    baseline = box.source(MOE_MODULE)["details"]["source"]
    lab.trace.clear()
    result = install(box)
    assert result["code"] == "ok"
    last_release = max(i for i, item in enumerate(lab.trace) if item[0] == "release")
    first_capture = min(i for i, item in enumerate(lab.trace) if item[0] == "capture")
    assert lab.trace[0][0] == "sync"  # Native rank preflight.
    assert any(item[0] == "prefix" for item in lab.trace[:last_release])
    assert last_release < first_capture
    assert [entry[2] for entry in lab.trace if entry[0] == "release"] == ["Original.forward"] * 8
    assert all(
        entry[2].endswith("<locals>.forward") for entry in lab.trace if entry[0] == "capture"
    )
    assert not box.accept_evidence(parent)
    candidate = check(box)
    assert candidate["code"] == "ok"
    for original, current in zip(worker_proofs(parent), worker_proofs(candidate)):
        assert original["graph"]["candidate"] is None
        graph = current["graph"]
        assert graph["candidate"] == "clone"
        assert graph["pool"] != original["graph"]["pool"]
        assert graph["generation"] == graph["device_marker"] == 2
        assert graph["native_replays"] == graph["candidate_marker"] == 1
        assert graph["candidate_python_launches"] == 0
    assert candidate["details"]["output"]["token_ids"] == parent["details"]["output"]["token_ids"]

    assert install(box, variant="contiguous_clone", patch_id="b")["code"] == "ok"
    assert box.uninstall()["code"] == "ok"
    restored_a = check(box)
    assert {proof["graph"]["candidate"] for proof in worker_proofs(restored_a)} == {"clone"}
    assert {proof["graph"]["generation"] for proof in worker_proofs(restored_a)} == {4}
    assert box.uninstall("a")["code"] == "ok"
    assert box.source(MOE_MODULE)["details"]["source"] == baseline
    assert all("forward" not in vars(worker.model.layer) for worker in lab.workers)
    assert box.reset("state")["code"] == "ok"
    assert {proof["graph"]["generation"] for proof in worker_proofs(check(box))} == {5}


def test_prepare_rejects_unknown_candidate_without_releasing_graph(managed):
    lab, box = managed
    current = box.source(MOE_MODULE)["details"]["source"]
    pools = [worker.model_runner.cudagraph_manager.pool for worker in lab.workers]
    lab.trace.clear()
    result = box.install(patch(box, current, current + "\nprint('untrusted')", "bad"))
    assert result["code"] == "restart_required"
    assert not box.isolated
    assert not {item[0] for item in lab.trace} & {"capture", "release", "prefix"}
    assert [worker.model_runner.cudagraph_manager.pool for worker in lab.workers] == pools
    assert check(box)["code"] == "ok"


@pytest.mark.parametrize("fault", ["shared", "bucket", "draft"])
def test_enrollment_refuses_unregistered_graph_domain(tmp_path, fault):
    layer, _module = files(tmp_path)
    npu = SimulatedNPU()
    worker = Worker(npu, layer(), 0, [])
    manager = worker.model_runner.cudagraph_manager
    wrappers = []
    if fault == "shared":
        wrappers.append(object())
    elif fault == "bucket":
        manager._capture_descs[FULL].append(Descriptor(num_reqs=2, num_tokens=2))
    else:
        worker.model_runner.speculator = object()
    with pytest.raises(BoxError, match="unknown or shared"):
        graph_for(worker, npu, layer, wrappers=wrappers)
    assert manager.pool == (0, 1)
    assert worker.model_runner.trace == []


@pytest.mark.parametrize("fault", ["eager", "skip_replay", "eager_and_replay"])
def test_same_output_cannot_replace_native_replay(managed, fault):
    lab, box = managed
    assert check(box)["code"] == "ok"
    assert install(box)["code"] == "ok"
    setattr(lab.workers[4].model_runner, fault, True)
    refusal = check(box)
    assert refusal["code"] == "in_doubt"
    assert refusal["details"]["old_domain_empty"] is True
    assert box.isolated and lab.thread is None


def test_capture_failure_blocks_admission_until_respawn(managed):
    lab, box = managed
    old = box.identity
    lab.workers[3].model_runner.fail_capture = True
    assert install(box)["code"] == "in_doubt"
    assert lab.core.paused and box.isolated
    assert check(box)["code"] == "in_doubt"
    assert box.reset("respawn")["code"] == "ok"
    assert box.identity.instance_id != old.instance_id
    assert check(box)["code"] == "ok"


def test_partial_release_never_enters_collective_capture(managed):
    lab, box = managed
    lab.core.drop = "inferrsi_box_group_graph"
    lab.core.drop_phase = "apply"
    lab.trace.clear()
    assert install(box)["code"] == "in_doubt"
    assert not any(event[0] == "capture" for event in lab.trace)
    assert lab.core.paused and box.isolated


@pytest.mark.parametrize("rollback_fault", [False, True])
def test_binding_failure_rebuilds_prior_graph_or_quarantines_failed_undo(
    managed,
    monkeypatch,
    rollback_fault,
):
    lab, box = managed
    lab.core.fail_rollback_capture = rollback_fault
    module = lab.workers[3].inferrsi_box_group_graph_service.module
    apply = module.apply

    def fail_candidate(codes):
        if codes[MOE_TARGET] is not None:
            raise RuntimeError("mock binding write failure")
        apply(codes)

    monkeypatch.setattr(module, "apply", fail_candidate)
    result = install(box)
    if rollback_fault:
        assert result["code"] == "in_doubt"
        assert lab.core.paused and box.isolated
    else:
        assert result["code"] == "rolled_back"
        restored = check(box)
        assert restored["code"] == "ok"
        assert {row["graph"]["candidate"] for row in worker_proofs(restored)} == {None}


def test_late_success_never_publishes_the_graph_activation(managed):
    lab, box = managed
    old = box.identity
    lab.late = True
    assert install(box)["code"] == "in_doubt"
    assert box.isolated and lab.core.paused and box.identity == old
    assert box.diagnostics[-1]["reason"] == "late_receipts"


def test_restores_prior_instance_attribute_exactly(tmp_path):
    layer_type, module = files(tmp_path)
    layer = layer_type()
    original = layer.forward
    layer.forward = original
    source = RegisteredMoE(tmp_path, module, tmp_path, layer, lambda _, value: value)
    source.apply({MOE_TARGET: "clone"})
    assert layer.forward is not original
    source.apply({MOE_TARGET: None})
    assert vars(layer)["forward"] is original


def test_retired_pool_reuse_is_refused_before_native_capture(managed, monkeypatch):
    lab, box = managed
    graph = lab.workers[0].inferrsi_box_group_graph_service.graph
    first_pool = graph.pool
    assert install(box)["code"] == "ok"
    second_pool = graph.pool
    assert first_pool != second_pool
    next_pool = graph.api.npu.graph_pool_handle

    def retired_pool():
        if graph.api.npu.current_device() == 0:
            return first_pool
        return next_pool()

    monkeypatch.setattr(graph.api.npu, "graph_pool_handle", retired_pool)
    lab.trace.clear()
    refused = box.uninstall()
    assert refused["code"] == "in_doubt"
    assert refused["details"]["old_domain_empty"] is True
    assert not any(event[0] == "capture" for event in lab.trace)
    assert graph.used_pools >= {first_pool, second_pool}


def test_a_retained_graph_reference_blocks_recapture(managed):
    lab, box = managed
    manager = lab.workers[0].model_runner.cudagraph_manager
    retained = manager.graphs[manager.descriptor]
    lab.trace.clear()
    refusal = install(box)
    assert refusal["code"] == "in_doubt"
    assert refusal["details"]["old_domain_empty"] is True
    assert retained.pool() is not None
    assert not any(event[0] == "capture" for event in lab.trace)


def test_unproven_cleanup_does_not_report_empty_or_allow_next_request(managed, monkeypatch):
    lab, box = managed
    lab.workers[3].model_runner.fail_capture = True
    cleanup = lab.cleanup
    monkeypatch.setattr(lab, "cleanup", lambda _: False)
    try:
        first = install(box)
        assert first["code"] == "in_doubt" and box.isolated
        assert first["details"]["old_domain_empty"] is False
        assert first["details"]["cleanup_required"] is True
        assert box.reset("respawn")["code"] == "in_doubt"
    finally:
        monkeypatch.setattr(lab, "cleanup", cleanup)


@pytest.fixture
def runner_lab(managed, monkeypatch, tmp_path):
    lab, box = managed
    domain = os.getpgrp()
    original_cleanup = lab.cleanup

    def cleanup(deadline):
        empty = original_cleanup(deadline)
        lab.cleanup_proof = {"domain_empty": empty, "process_group_id": domain}
        return empty

    monkeypatch.setattr(lab, "cleanup", cleanup)

    @contextmanager
    def owned_box(_profile, _plan, _args, evidence, arm, selection):
        lab.core._inferrsi_box_group_service.graph.qualification = selection
        for worker in lab.workers:
            worker.inferrsi_box_group_graph_service.qualification = selection
        # The fixture runs the Core and rank delegates in one process.
        members = [asdict(member) for member in lab.members]
        for member in members:
            member["proof"]["process"] = os.getpid()
        history = {
            "identity": asdict(box.identity),
            "startup": {"members": members, "process_group_id": domain},
            "receipts": {},
            "checks": {},
        }
        evidence["arms"][arm] = history
        try:
            yield lab, box, history
        finally:
            assert box.close()
            evidence["cleanup"][arm] = lab.cleanup_proof

    monkeypatch.setattr(qualification_runner, "owned_box", owned_box)
    plan = {"lease_id": "lease", "candidate_sha256": {}}
    evidence = {"arms": {}, "cleanup": {}}
    for variant in ("parent", "clone"):
        worker = make_worker(lab.path, lab.module, lab.layer, 0, SimulatedNPU(), [], box.identity)
        bound = worker.inferrsi_box_group_graph_service.module
        if variant != "parent":
            bound.apply({MOE_TARGET: variant})
            bound.source = candidate_source(bound.base_source, variant)
        bound_proof = bound.describe()
        plan["candidate_sha256"][variant] = bound_proof["source_hash"]
        evidence["arms"][variant] = {
            "output": {"token_ids": [8, 9], "text": "x"},
            "startup": [
                {
                    "rank": rank,
                    "graph": {"candidate": bound.binding.code},
                    "binding": bound_proof["bindings"][MOE_TARGET],
                    "source_hash": bound_proof["source_hash"],
                }
                for rank in range(8)
            ],
        }
    args = SimpleNamespace(output=tmp_path, plan_sha256="1" * 64)
    return lab, box, plan, args, evidence


@pytest.mark.parametrize("arm", FAULTS)
def test_qualification_fault_runs_after_native_capture_and_isolates(runner_lab, arm):
    lab, box, plan, args, evidence = runner_lab
    qualification_runner.run_fault(None, plan, args, evidence, arm)
    history = evidence["arms"][arm]
    assert history["trace"]["core"]["details"]["withheld"] == (
        f"worker-{FAULT_RANK}" if arm == MISSING_RANK else None
    )
    if arm == MISSING_RANK:
        collector = history["trace"]["collector"]
        assert collector["transaction_id"] == history["receipts"]["fault"]["transaction_id"]
        assert collector["phase"] == "apply"
        assert collector["details"]["reason"] == INCOMPLETE_RECEIPTS
        assert collector["details"]["received"] == [f"worker-{rank}" for rank in range(7)]
        assert collector["details"]["observed_monotonic"] < history["receipts"]["fault"]["deadline"]
    assert (
        history["receipts"]["fault"]["identity"]
        == history["checks"]["clone" if arm == UNDO_CAPTURE else "parent"]["identity"]
    )
    assert evidence["cleanup"][arm]["domain_empty"] and lab.core.paused and box.isolated
    assert lab.thread is None
    assert [rank for event, rank, _ in lab.trace if event == "capture"] == list(range(8)) * (
        3 if arm == UNDO_CAPTURE else 2
    )
    # Only the publication fault leaves an actual native graph unregistered at its rank.
    fault = lab.workers[FAULT_RANK].inferrsi_box_group_graph_service.graph
    assert fault.manager._graphs_captured and fault.recorded is (arm == MISSING_RANK)


@pytest.mark.parametrize("failure", ["expiry", "interruption"])
def test_missing_rank_requires_rejection_after_the_prepared_omission(
    runner_lab, monkeypatch, failure
):
    lab, box, plan, args, evidence = runner_lab
    capture_receipts = HotQualification.capture_receipts

    def interrupt(self, command, workers, rows):
        omitted = capture_receipts(self, command, workers, rows)
        assert len(omitted) == 7
        if failure == "interruption":
            raise RuntimeError("fixture interrupted receipt delivery")
        monkeypatch.setattr(group_protocol, "monotonic", lambda: command.deadline + 1)
        return omitted

    monkeypatch.setattr(HotQualification, "capture_receipts", interrupt)
    with pytest.raises(RuntimeError, match="lacks its correlated capture evidence"):
        qualification_runner.run_fault(None, plan, args, evidence, MISSING_RANK)
    history = evidence["arms"][MISSING_RANK]
    assert set(history["trace"]) == {"core"}
    assert history["trace"]["core"]["details"]["withheld"] == f"worker-{FAULT_RANK}"
    assert history["receipts"]["fault"]["code"] == "in_doubt"
    assert evidence["cleanup"][MISSING_RANK]["domain_empty"] and lab.core.paused and box.isolated


@pytest.mark.parametrize(
    "growth,status", [(None, "unfrozen"), (0, "within_limits"), (1, "exceeded")]
)
def test_qualification_samples_live_and_released_memory_for_every_rank(runner_lab, growth, status):
    lab, _, plan, args, evidence = runner_lab
    npu = lab.workers[0].model_runner.npu
    npu.mem_get_info = lambda: (500 + npu.current_device(), 1000)
    npu.memory_reserved = lambda: 300

    def allocated():
        graph = lab.workers[npu.current_device()].inferrsi_box_group_graph_service.graph
        return 200 + npu.current_device() + (growth or 0) * (graph.generation - 1)

    npu.memory_allocated = allocated
    plan["resources"] = {"cycles": 3}
    if growth is not None:
        plan["resources"]["max_restored_growth_bytes"] = dict.fromkeys(
            qualification_runner.MEMORY_GROWTH, 0
        )
    if status == "exceeded":
        with pytest.raises(RuntimeError, match="frozen rank growth gate"):
            qualification_runner.run_resources(None, plan, args, evidence)
    else:
        qualification_runner.run_resources(None, plan, args, evidence)
    resource = evidence["arms"][RESOURCES]
    assert resource["memory_gates"] == status
    assert evidence["cleanup"][RESOURCES]["domain_empty"]
    for rank in range(8):
        last = resource["checks"]["cycle-3-parent"]["details"]["participants"][f"worker-{rank}"]
        assert last["graph"]["generation"] == 7
        assert last["resources"]["allocated_bytes"] == 200 + rank + 6 * (growth or 0)
        assert last["resources"]["device_used_bytes"] == 500 - rank
        apply = resource["receipts"]["cycle-3-parent"]["details"]["apply"]
        released = apply[f"worker-{rank}"]["details"]["aclgraph_probe"]["release"]
        assert released["retired_graph"]["generation"] == 6
        assert released["remaining_graphs"] == 0
        assert released["reserved_pool"] == last["graph"]["pool"]
        assert released["resources"]["device_index"] == rank
