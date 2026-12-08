"""A native-serving stand-in with real API, engine, and worker processes."""

import asyncio
import json
import multiprocessing as mp
import os
import queue
import signal
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread, current_thread, main_thread
from time import monotonic, sleep
from types import SimpleNamespace

from fake_jit import FakeJit

from inferrsi.box.protocol import BoxError, Command, encode, receipt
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
    def device(self, device):
        return nullcontext()

    def current_device(self):
        return 0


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
        self.model_runner = SimpleNamespace(execute_model_state=None, layer=layer_type())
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
        return render_kernel.run(index) if self.use_jit else render_token(index)

    def box_boot(self, *args):
        reply = super().box_boot(*args)
        if "error" in reply:
            return reply
        commit = self.box_service.group_commit
        if self.rank == 0:

            def commit_fault(data, cache_cleared):
                command = Command.parse(data)
                patch_id = command.payload.get("patch_id")
                if patch_id in {"commit-fault", "undo-loss"} or (
                    command.operation_id == "uninstall-fault"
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
                if command.operation_id == "preflight-no":
                    return {
                        "rejection": encode(
                            receipt(
                                command,
                                self.box_service.endpoint.identity,
                                "restart_required",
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
        if case == "repeated-rank":
            frame["rank"] = 0
        if case == "stale-transaction":
            frame["transaction_id"] = "previous-transaction"
        if case == "wrong-pid":
            frame["pid"] = 1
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


class Scheduler:
    def __init__(self):
        self.requests = deque()

    def has_requests(self):
        return bool(self.requests)

    def has_unfinished_requests(self):
        return self.has_requests()


class EngineCoreProc:
    def __init__(self, incoming, outgoing, extension, caching, ranks):
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.workers = []
        for rank in range(ranks):
            parent, child = ctx.Pipe()
            self.pipes.append(parent)
            process = ctx.Process(
                name=f"fixture-worker-{rank}",
                target=worker_main,
                args=(child, extension, caching, rank),
            )
            self.workers.append(process)
            os.environ["PYTHONHASHSEED"] = str((0, 1, 42, 99999)[rank % 4])
            process.start()
            child.close()
        self.outgoing = outgoing
        self.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                world_size=ranks,
                tensor_parallel_size=ranks,
            )
        )
        self.input_queue = queue.Queue()
        self.scheduler = Scheduler()
        self.batch_queue = deque()
        Thread(target=self.forward, args=(incoming,), daemon=True).start()

    def forward(self, incoming):
        while True:
            self.input_queue.put(("ADD", incoming.get()))

    def collective_rpc(self, method, args=(), timeout=None):
        assert current_thread() is main_thread()
        deadline = None if timeout is None else monotonic() + timeout
        for pipe in self.pipes:
            pipe.send((method, args))
        results = []
        for pipe in self.pipes:
            if deadline is not None and not pipe.poll(max(0, deadline - monotonic())):
                raise TimeoutError("fixture worker timed out")
            ok, value = pipe.recv()
            if not ok:
                raise RuntimeError(value)
            results.append(value)
        if method == "box_group_rpc" and Command.parse(args[1]).operation_id == "missing-rank":
            return results[:-1]
        return results

    def reset_prefix_cache(self):
        return not self.scheduler.has_requests() and not self.batch_queue

    def _handle_client_request(self, name, request):
        assert name == "ADD"
        self.scheduler.requests.append(request)

    def _process_engine_step(self):
        if self.batch_queue:
            request_id, index, count, sparse, graph_size = self.batch_queue.popleft()
            rank_tokens = self.collective_rpc("infer", args=(core_value(index), sparse, graph_size))
            token = rank_tokens[-1]
            done = index + 1 == count
            self.outgoing.put((request_id, token, done))
            if not done:
                self.scheduler.requests.append((request_id, index + 1, count, sparse, graph_size))
        elif self.scheduler.has_requests():
            self.batch_queue.append(self.scheduler.requests.popleft())

    def run_busy_loop(self):
        while True:
            if not self.scheduler.has_requests() and not self.batch_queue:
                self._handle_client_request(*self.input_queue.get())
            while not self.input_queue.empty():
                self._handle_client_request(*self.input_queue.get())
            self._process_engine_step()


def engine_main(incoming, outgoing, extension, caching, ranks):
    from vllm.v1.engine.core import EngineCoreProc as NativeCore

    stop_on_term()
    core = NativeCore(incoming, outgoing, extension, caching, ranks)
    try:
        core.run_busy_loop()
    finally:
        for process in core.workers:
            process.terminate()
        for process in core.workers:
            process.join(timeout=1)


def serve(argv):
    from inferrsi.box.repos.vllm_common.admission import BoxAdmissionMiddleware

    assert argv[0] == "serve"
    assert "--config" not in argv
    assert os.environ.get("VLLM_SERVER_DEV_MODE") == "0"
    assert os.environ.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING") == "0"
    assert os.environ.get("DOWNSTREAM_SITECUSTOMIZE") == "loaded"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--distributed-executor-backend") + 1] == "mp"
    port = int(argv[argv.index("--port") + 1])
    extension = argv[argv.index("--worker-extension-cls") + 1]
    ranks = int(argv[argv.index("--tensor-parallel-size") + 1])
    stop_on_term()
    ctx = mp.get_context("spawn")
    incoming, outgoing = ctx.Queue(), ctx.Queue()
    core = ctx.Process(
        target=engine_main,
        args=(
            incoming,
            outgoing,
            extension,
            "--enable-prefix-caching" in argv,
            ranks,
        ),
    )
    core.start()
    requests = {}

    def dispatch():
        while True:
            request_id, token, done = outgoing.get()
            requests[request_id].put((token, done))

    Thread(target=dispatch, daemon=True).start()

    def hold_request(prompt):
        hold = Path(prompt)
        hold.with_suffix(".waiting").touch()
        deadline = monotonic() + 10
        while not hold.with_suffix(".release").is_file() and monotonic() < deadline:
            sleep(0.01)

    async def app(scope, receive, send):
        route = scope["path"]
        if route in {"/health", "/metrics", "/v1/models"}:
            payload = b"healthy"
        elif route not in {"/tokenize", "/v1/completions", "/v1/chat/completions"}:
            Path("management-reached").touch()
            middleware.gate.set_mode(b"closed")
            payload = b"management changed the gate"
        else:
            request = json.loads((await receive())["body"])
            prompt = request["prompt"]
            if route == "/tokenize":
                payload = json.dumps({"tokens": list(map(ord, prompt))}).encode()
            else:
                request_id = request.get("request_id", str(monotonic()))
                stream = request.get("stream")
                requests[request_id] = result = queue.Queue()
                try:
                    if prompt.startswith("queue-"):
                        hold_request(prompt)
                    if stream:
                        await send(
                            {
                                "type": "http.response.start",
                                "status": 200,
                                "headers": [(b"content-type", b"text/event-stream")],
                            }
                        )
                    graph_size = {"graph-narrow": 1, "graph-wide": 2}.get(prompt, 0)
                    incoming.put(
                        (
                            request_id,
                            0,
                            request.get("max_tokens", 4),
                            prompt == "sparse",
                            graph_size,
                        )
                    )
                    tokens = []
                    while True:
                        token, done = result.get(timeout=10)
                        tokens.append(token)
                        if stream:
                            if prompt == "stall-after-first":
                                if len(tokens) == 1:
                                    sleep(0.9)
                                else:
                                    sleep(5)
                            frame = json.dumps(
                                {
                                    "id": f"cmpl-{request_id}",
                                    "choices": [
                                        {
                                            "text": str(token),
                                            "token_ids": [token],
                                            "finish_reason": "stop" if done else None,
                                        }
                                    ],
                                }
                            )
                            await send(
                                {
                                    "type": "http.response.body",
                                    "body": f"data: {frame}\n\n".encode(),
                                    "more_body": True,
                                }
                            )
                        if done:
                            break
                    if stream:
                        if prompt.startswith("hold"):
                            hold_request(prompt)
                        await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
                        return
                    payload = json.dumps(
                        {
                            "id": f"cmpl-{request_id}",
                            "choices": [{"text": " ".join(map(str, tokens)), "token_ids": tokens}],
                        }
                    ).encode()
                finally:
                    del requests[request_id]
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    middleware = BoxAdmissionMiddleware(app)

    class HttpHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            async def receive():
                count = int(self.headers.get("Content-Length", 0))
                return {"type": "http.request", "body": self.rfile.read(count)}

            async def send(message):
                if message["type"] == "http.response.start":
                    self.send_response(message["status"])
                    for key, value in message["headers"]:
                        self.send_header(key.decode(), value.decode())
                    self.end_headers()
                else:
                    self.wfile.write(message.get("body", b""))
                    self.wfile.flush()

            scope = {
                "type": "http",
                "method": self.command,
                "path": self.path,
                "headers": [
                    (key.lower().encode(), value.encode()) for key, value in self.headers.items()
                ],
            }
            asyncio.run(middleware(scope, receive, send))

        do_POST = do_GET
        do_HEAD = do_GET

        def log_message(self, *_):
            pass

    try:
        with ThreadingHTTPServer(("127.0.0.1", port), HttpHandler) as server:
            server.serve_forever()
    finally:
        core.terminate()
        core.join(timeout=2)
