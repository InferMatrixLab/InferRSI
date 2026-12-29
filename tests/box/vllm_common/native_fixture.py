"""Worker, graph, and fault-injection fixtures for native HTTP Box tests."""

import gc
import multiprocessing as mp
import os
import signal
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace

from fake_jit import FakeJit

from inferrsi.box.protocol import BoxError, Command, decode, encode, receipt
from inferrsi.box.repos.vllm_ascend.backend import AscendDeviceBackend
from inferrsi.box.repos.vllm_ascend.graph_engine import AscendGraphEngine
from inferrsi.box.repos.vllm_ascend.worker import AscendWorkerExtension
from inferrsi.box.repos.vllm_common.recapture import Recapture
from inferrsi.box.repos.vllm_common.worker_base import WorkerExtension


def render_token(value):
    if "unreachable" in {"x", "y", "z"}:
        return -1
    return value + 1


@FakeJit
def render_kernel(value):
    return 1 + value


def core_value(value):
    return value


def stop_on_term():
    def stop(*_):
        raise SystemExit

    signal.signal(signal.SIGTERM, stop)


class FakeNPU:
    def __init__(self):
        self._current = 0

    @contextmanager
    def device(self, device):
        previous = self._current
        self._current = getattr(device, "index", device)
        try:
            yield
        finally:
            self._current = previous

    def current_device(self):
        return self._current


class FakeCudaBackend:
    name = "cuda"
    device_prefix = "cuda"
    default_module_prefixes = ("vllm.",)
    default_distributions = ("vllm", "torch")

    def validate_worker(self, worker, config):
        assert worker.device.type == "cuda"

    def device_context(self, worker):
        return nullcontext()

    def synchronize(self, worker):
        worker.synchronize_device()

    def graph_recapture(self, worker, config):
        if config.effective_engine_args()["enforce_eager"]:
            return None
        worker.graph_engine = FakeGraphEngine(self, worker, config)
        return Recapture(worker.graph_engine)

    @property
    def npu(self):
        return SimpleNamespace(graph_pool_handle=object, empty_cache=lambda: None)


@dataclass(frozen=True)
class FakeDescriptor:
    cg_mode: str
    num_tokens: int
    num_reqs: int


class Captured:
    def __init__(self, offset):
        self.offset = offset
        self.released = False

    def reset(self):
        self.released = True


class FakeManager:
    def __init__(self):
        self.graphs = {FakeDescriptor("FULL", size, size): Captured(1) for size in (1, 2)}
        self._decode_descs = {key.num_tokens: key for key in self.graphs}
        self._capture_descs = {"FULL": list(self.graphs)}
        self._graphs_captured = True
        self.pool = object()

    def dispatch(self, num_reqs, num_tokens, *_):
        return self._decode_descs[num_tokens]

    def run_fullgraph(self, desc):
        graph = self.graphs[desc]
        assert not graph.released
        return graph.offset


class FakeGraphEngine(AscendGraphEngine):
    def __init__(self, backend, worker, config=None):
        self.backend = backend
        self.worker = worker
        self.config = config
        self.manager = FakeManager()
        self.descriptors = frozenset(self.manager.graphs)
        self.params = SimpleNamespace(
            **{
                name: {1: [object()], 2: [object()]}
                for name in ("events", "workspaces", "handles", "attn_params")
            }
        )
        self.omitted = frozenset()
        self.pool = self.manager.pool
        self.none_mode = "NONE"
        self.failure = None
        self.stream_stuck = False

    def verify(self):
        assert self.manager.pool is self.pool

    def session(self):
        return nullcontext()

    def capture(self, desc):
        offset = render_kernel.run(0) if getattr(self.worker, "use_jit", False) else render_token(0)
        self.manager.graphs[desc] = Captured(offset)
        self.params.events[desc.num_tokens].append(object())
        self.manager._graphs_captured = True
        if self.failure is not None:
            raise self.failure

    def is_recording(self):
        return True

    def synchronize(self):
        if self.stream_stuck:
            raise BoxError("in_doubt", "ACLGraph stream is still capturing")

    def memory(self):
        return {"allocated": len(self.manager.graphs)}


class FakeDevice:
    def __init__(self, kind, index):
        self.type = kind
        self.index = index

    def __str__(self):
        return f"{self.type}:{self.index}"


class TokenLayer:
    def __init__(self):
        self.base_offset = 0

    def adjust(self, token):
        return token + self.base_offset


@dataclass
class TokenMetadata:
    offset: int = field(default=0)

    def adjust(self, token):
        return token + self.offset


class InheritedTokenLayer(TokenLayer):
    def adjust(self, token):
        return super().adjust(token)


# The dependent subtype exists in the repaired hierarchy only on the rank serving it.
DependentBase = (
    TokenLayer
    if mp.current_process().name == "fixture-worker-1"
    and os.environ.get("BOX_FIXTURE_DERIVED_LAYER") == "dependent"
    else object
)


class DependentTokenLayer(DependentBase):
    def __init__(self):
        super().__init__()
        self.cached_offset = getattr(self, "extra", 0)


class FakeWorker:
    def __init__(self, caching, rank):
        self.rank = rank
        self.use_jit = os.environ.get("BOX_FIXTURE_USE_JIT") == "1"
        self.device = FakeDevice(self.box_backend.device_prefix, rank)
        layer_type = TokenLayer
        if rank == 1:
            layer_type = {
                "inherited": InheritedTokenLayer,
                "dependent": DependentTokenLayer,
            }.get(os.environ.get("BOX_FIXTURE_DERIVED_LAYER"), TokenLayer)
        self.model_runner = SimpleNamespace(
            execute_model_state=None, layer=layer_type(), metadata=TokenMetadata()
        )
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=caching)
        )

    def synchronize_device(self):
        pass

    def execute_model(self, scheduler_output=None):
        return None

    def infer(self, index, sparse, graph_size):
        if sparse and self.rank % 2 == 0:
            return index
        if graph_size and hasattr(self, "graph_engine"):
            manager = self.graph_engine.manager
            desc = manager.dispatch(graph_size, graph_size)
            if desc.cg_mode == "FULL":
                return index + manager.run_fullgraph(desc)
        index = self.model_runner.layer.adjust(index)
        index = self.model_runner.metadata.adjust(index)
        return render_kernel.run(index) if self.use_jit else render_token(index)

    def box_boot(self, *args):
        reply = super().box_boot(*args)
        if "error" in reply:
            return reply
        if self.box_service.config.allow_frozen_captures:
            gc.freeze()
        commit = self.box_service.group_commit
        if self.rank == 0:

            def commit_fault(data, cache_cleared):
                command = Command.parse(data)
                patch_id = command.payload.get("patch_id")
                if patch_id in {"commit-fault", "undo-loss"} or command.operation_id in (
                    "uninstall-fault", "malformed-rollback",
                ):
                    raise RuntimeError("injected worker commit failure")
                if patch_id == "commit-timeout":
                    raise TimeoutError("injected rank timeout")
                return commit(data, cache_cleared)

            self.box_service.group_commit = commit_fault
        if self.rank in (2, 3) and hasattr(self, "graph_engine"):

            def capture_fault(data, cache_cleared):
                patch_id = Command.parse(data).payload.get("patch_id")
                if patch_id == "graph-fault" and self.rank == 2:
                    self.graph_engine.failure = RuntimeError("capture failed")
                if patch_id == "graph-stream-stuck" and self.rank == 2:
                    self.graph_engine.failure = RuntimeError("capture failed")
                    self.graph_engine.stream_stuck = True
                if patch_id == "graph-timeout" and self.rank == 3:
                    self.graph_engine.failure = TimeoutError("capture timed out")
                try:
                    return commit(data, cache_cleared)
                finally:
                    self.graph_engine.failure = None

            self.box_service.group_commit = capture_fault
        if self.rank == 1:
            prepare = self.box_service.prepare

            def prepare_fault(data, *, grouped=False):
                command = Command.parse(data)
                if command.operation_id == "stale-delta":
                    managed = self.box_service.endpoint.log.modules[__name__]
                    previous = managed.source
                    managed.source += "# drift outside the edit\n"
                    try:
                        return prepare(data, grouped=grouped)
                    finally:
                        managed.source = previous
                if command.operation_id == "dependent-store":
                    # On this rank the downstream assignment can run application code.
                    TokenLayer.base_offset = property(
                        lambda obj: vars(obj)["base_offset"],
                        lambda obj, value: vars(obj).update(base_offset=value + obj.extra),
                    )
                    try:
                        return prepare(data, grouped=grouped)
                    finally:
                        del TokenLayer.base_offset
                if command.operation_id in {"preflight-no", "cancel-fault", "inner-in-doubt"}:
                    in_doubt = command.operation_id == "inner-in-doubt"
                    return {
                        "rejection": encode(
                            receipt(
                                command,
                                self.box_service.endpoint.identity,
                                "in_doubt" if in_doubt else "restart_required",
                                phase="in_doubt" if in_doubt else "rejected",
                                details={"reason": "injected rank refusal"},
                            )
                        )
                    }
                result = prepare(data, grouped=grouped)
                if command.operation_id == "release-old-mismatch" and "authorized" in result:
                    result = dict(result)
                    result["release_old"] = not bool(result.get("release_old", False))
                return result

            self.box_service.prepare = prepare_fault
        return reply

    def box_group_rpc(self, action, data, *args):
        if self.rank == 1 and action == "rollback":
            if Command.parse(data).payload.get("patch_id") == "undo-loss":
                globals()["STRUCTURAL_TABLE"] = frozenset({"changed"})
        frame = super().box_group_rpc(action, data, *args)
        if self.rank != 1:
            return frame
        case = Command.parse(data).operation_id
        if case == "repeated-rank" or (case == "late-rollback" and action == "rollback"):
            frame["rank"] = 0
        if case == "stale-transaction":
            frame["transaction_id"] = "previous-transaction"
        if case == "wrong-pid":
            frame["pid"] = 1
        if action == "commit" and case == "inner-mismatch":
            reply = decode(frame["result"])
            reply["transaction_id"] = "unrelated-transaction"
            reply["operation_id"] = "unrelated-operation"
            frame["result"] = encode(reply)
        if action == "commit" and case == "inner-decode":
            frame["result"] = b"invalid"
        if action == "rollback" and case == "malformed-rollback":
            reply = decode(frame["result"])
            bindings = next(iter(reply["details"]["bindings"].values()))
            del next(iter(bindings.values()))["code_hash"]
            frame["result"] = encode(reply)
        if action == "cancel_prepare" and case == "cancel-fault":
            frame["result"] = True
        if action == "finalize" and case == "finalize-fault":
            frame["result"] = False
        return frame


class AscendExtension(FakeWorker, AscendWorkerExtension):
    box_backend = AscendDeviceBackend(npu=FakeNPU(), verify_profile=lambda: None)


class CudaExtension(FakeWorker, WorkerExtension):
    box_backend = FakeCudaBackend()


def worker_main(pipe, extension, caching, rank):
    worker = globals()[extension.rsplit(".", 1)[-1]](caching, rank)
    while True:
        method, args = pipe.recv()
        try:
            pipe.send((True, getattr(worker, method)(*args)))
        except Exception as exc:
            pipe.send((False, str(exc)))
