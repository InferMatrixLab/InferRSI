"""Multi-process native ``vllm serve --omni`` stand-in for Box CPU contract tests.

Mirrors the real vLLM-Omni architecture:
- API server process serving ``/health``, ``/v1/models``, and multipart ``/v1/videos/sync``
  behind ``OmniBoxAdmissionMiddleware``.
- ``StageDiffusionProc`` subprocess hosting ``DiffusionEngine`` (hooked by
  ``engine_hook.install()`` via ``sitecustomize.py``).
- Independent ``DiffusionWorker`` subprocess (``mp`` executor) mixed with
  ``worker_extension_cls`` and running a registered DiT denoising helper.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import re
import signal
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Lock
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

from inferrsi.box.protocol import Command
from inferrsi.box.repos.vllm_omni.admission import OmniBoxAdmissionMiddleware
from inferrsi.box.repos.vllm_omni.graphs import validate_eager_diffusion_worker
from inferrsi.box.repos.vllm_omni.worker import DiffusionWorkerExtension


def minimax_h3_rf_v_to_x0(xt: float, v: float, timestep: float) -> float:
    """Registered DiT denoising target (matches the H3 v->x0 math shape)."""
    sigma_t = 1.0 - timestep
    return xt + sigma_t * v


def unentered_dit_helper(value: float) -> float:
    """Target that is never called during T2VA requests (zero-hit control)."""
    return value * 2.0


def stop_on_term() -> None:
    def stop(*_):
        raise SystemExit

    signal.signal(signal.SIGTERM, stop)


class FakeNPU:
    def device(self, device):
        return nullcontext()

    def current_device(self):
        return 0

    def device_count(self):
        return 1


class FakeAscendDiffusionBackend:
    name = "ascend_diffusion_fixture"
    device_prefix = "npu"

    def validate_worker(self, worker, config) -> None:
        args = config.effective_engine_args()
        num_gpus = int(args.get("num_gpus", 1))
        validate_eager_diffusion_worker(
            worker,
            expected_stage_id=config.stage_id,
            expected_num_gpus=num_gpus,
            visible_device_count=num_gpus,
            expected_device_prefix=self.device_prefix,
        )

    def device_context(self, worker):
        return nullcontext()

    def synchronize(self, worker) -> None:
        worker.synchronize_device()


class FixtureDiffusionExtension(DiffusionWorkerExtension):
    box_backend = FakeAscendDiffusionBackend()

    def box_boot(self, identity: dict, config_values: dict) -> dict:
        reply = super().box_boot(identity, config_values)
        if "error" in reply or not hasattr(self, "box_service"):
            return reply
        service = self.box_service
        commit = service.group_commit

        def maybe_fault_commit(data):
            command = Command.parse(data) if isinstance(data, bytes) else data
            if (
                os.environ.get("OMNI_FIXTURE_ROLLBACK_COMMIT_RANK") == str(self.rank)
                and command.payload.get("patch_id") == "p-rollback-fault"
            ):
                raise RuntimeError("injected worker commit error")
            return commit(data)

        service.group_commit = maybe_fault_commit
        return reply


class FakeDevice:
    def __init__(self, index: int = 0):
        self.type = "npu"
        self.index = index

    def __str__(self) -> str:
        return f"npu:{self.index}"


class FakeModelRunner:
    def __init__(self, od_config):
        self.od_config = od_config
        self.pipeline = SimpleNamespace(enable_cuda_graph_decode=False)


class FakeDiffusionWorker:
    def __init__(self, rank: int, od_config):
        self.rank = rank
        self.local_rank = rank
        self.stage_id = getattr(od_config, "stage_id", 0)
        self.od_config = od_config
        self.device = FakeDevice(rank)
        self.model_runner = FakeModelRunner(od_config)
        self.sync_calls = 0

    def synchronize_device(self, timeout: float | None = None) -> None:
        self.sync_calls += 1

    def generate_t2va(self, prompt: str, seed: int, steps: int, delay_s: float) -> dict:
        if delay_s > 0:
            sleep(delay_s)
        xt = float(seed % 17) * 0.1
        v = 0.25
        values: list[float] = []
        for step in range(steps):
            t = (step + 1) / float(steps + 1)
            # Both video and audio streams invoke the registered helper per step.
            xt = minimax_h3_rf_v_to_x0(xt, v, t)
            values.append(round(xt, 6))
            xt = minimax_h3_rf_v_to_x0(xt, v * 0.5, t)
            values.append(round(xt, 6))
        payload = json.dumps(
            {"prompt": prompt, "seed": seed, "steps": steps, "values": values},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return {
            "bytes": b"FAKE_MP4:" + payload,
            "values": values,
            "steps": steps,
        }


def _worker_main(rank: int, od_config_dict: dict, extension_path: str, req_q, res_q) -> None:
    stop_on_term()
    mod_name, _, cls_name = extension_path.rpartition(".")
    ext_cls = getattr(__import__(mod_name, fromlist=[cls_name]), cls_name)
    worker_cls = type(
        f"FakeDiffusionWorkerWith{ext_cls.__name__}", (ext_cls, FakeDiffusionWorker), {}
    )
    od_config = SimpleNamespace(**od_config_dict)
    worker = worker_cls(rank, od_config)
    res_q.put({"ready": True, "pid": os.getpid()})

    while True:
        item = req_q.get()
        if item is None:
            return
        method, args, kwargs = item
        try:
            if method == "box_group_rpc" and os.environ.get("OMNI_FIXTURE_FAIL_COMMIT") == "1":
                if args and args[0] == "commit":
                    raise RuntimeError("injected commit failure")
            if (
                method == "box_group_rpc"
                and os.environ.get("OMNI_FIXTURE_FAIL_COMMIT_RANK") == str(rank)
                and args
                and args[0] == "commit"
            ):
                raise RuntimeError("injected commit failure")
            if method == "box_group_rpc" and os.environ.get("OMNI_FIXTURE_HANG_COMMIT") == "1":
                if args and args[0] == "commit":
                    sleep(30.0)
            fn = getattr(worker, method)
            result = fn(*args, **kwargs)
            res_q.put({"ok": True, "result": result})
        except BaseException as exc:
            res_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


class FakeScheduler:
    def __init__(self):
        self._lock = Lock()
        self._active = 0

    def enter(self) -> None:
        with self._lock:
            self._active += 1

    def leave(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)

    def has_requests(self) -> bool:
        with self._lock:
            return self._active > 0


class DiffusionEngine:
    """Stand-in ``vllm_omni.diffusion.diffusion_engine.DiffusionEngine`` hooked by Box."""

    def __init__(self, od_config):
        self.od_config = od_config
        self.scheduler = FakeScheduler()
        self._rpc_lock = Lock()
        ctx = mp.get_context("spawn")
        world_size = int(getattr(od_config, "num_gpus", 1) or 1)
        od_dict = {
            "stage_id": getattr(od_config, "stage_id", 0),
            "num_gpus": world_size,
            "enforce_eager": getattr(od_config, "enforce_eager", True),
            "diffusion_use_graph": getattr(od_config, "diffusion_use_graph", False),
            "distributed_executor_backend": getattr(
                od_config, "distributed_executor_backend", "mp"
            ),
            "step_execution": getattr(od_config, "step_execution", False),
            "parallel_config": SimpleNamespace(
                data_parallel_size=1,
                tensor_parallel_size=world_size,
                pipeline_parallel_size=1,
                sequence_parallel_size=1,
                ulysses_degree=1,
                ring_degree=1,
                cfg_parallel_size=1,
            ),
        }
        ext_cls = getattr(od_config, "worker_extension_cls", None) or (
            "omni_native_fixture.FixtureDiffusionExtension"
        )
        self._workers: list[tuple] = []
        for rank in range(world_size):
            req_q, res_q = ctx.Queue(), ctx.Queue()
            proc = ctx.Process(
                target=_worker_main,
                args=(rank, od_dict, ext_cls, req_q, res_q),
                daemon=True,
            )
            proc.start()
            self._workers.append((proc, req_q, res_q))
        for _, _, res_q in self._workers:
            ready = res_q.get(timeout=15.0)
            assert ready.get("ready") is True

    def _await(self, rank: int, method: str, timeout: float | None):
        try:
            reply = self._workers[rank][2].get(timeout=timeout)
        except Exception as exc:
            raise TimeoutError(f"RPC {method} timed out on rank {rank}") from exc
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "worker error"))
        return reply["result"]

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        unique_reply_rank: int | None = None,
    ):
        with self._rpc_lock:
            if unique_reply_rank is not None:
                self._workers[unique_reply_rank][1].put((method, args, kwargs or {}))
                return self._await(unique_reply_rank, method, timeout)
            for _, req_q, _ in self._workers:
                req_q.put((method, args, kwargs or {}))
            return [self._await(rank, method, timeout) for rank in range(len(self._workers))]

    def generate(self, prompt: str, seed: int, steps: int, delay_s: float) -> dict:
        self.scheduler.enter()
        try:
            results = self.collective_rpc("generate_t2va", args=(prompt, seed, steps, delay_s))
        finally:
            self.scheduler.leave()
        return results[0]

    def close(self) -> None:
        for _, req_q, _ in self._workers:
            try:
                req_q.put(None)
            except Exception:
                pass
        for proc, _, _ in self._workers:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)


def _stage_proc_main(od_config_dict: dict, api_req_q, api_res_q) -> None:
    stop_on_term()
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine as HookedEngine

    od_config = SimpleNamespace(**od_config_dict)
    engine = HookedEngine(od_config)
    api_res_q.put({"ready": True, "pid": os.getpid()})
    try:
        while True:
            item = api_req_q.get()
            if item is None:
                return
            req_id, prompt, seed, steps, delay_s = item
            try:
                out = engine.generate(prompt, seed, steps, delay_s)
                api_res_q.put({"req_id": req_id, "ok": True, "out": out})
            except Exception as exc:
                api_res_q.put({"req_id": req_id, "ok": False, "error": str(exc)})
    finally:
        engine.close()


def _parse_multipart(content_type: str, raw: bytes) -> dict[str, str]:
    match = re.search(r"boundary=([^\s;]+)", content_type or "")
    if not match:
        return {}
    boundary = ("--" + match.group(1).strip('"')).encode("utf-8")
    parsed: dict[str, str] = {}
    for part in raw.split(boundary):
        if b"Content-Disposition" not in part:
            continue
        header_bytes, _, body_bytes = part.partition(b"\r\n\r\n")
        name_match = re.search(rb'name="([^"]+)"', header_bytes)
        if name_match:
            parsed[name_match.group(1).decode("utf-8")] = body_bytes.rstrip(b"\r\n").decode("utf-8")
    return parsed


def _parse_cli(argv: list[str]) -> SimpleNamespace:
    port = 8091
    model = "fixture-h3"
    enforce_eager = False
    num_gpus = 1
    idx = 0
    if idx < len(argv) and argv[idx] == "serve":
        idx += 1
    if idx < len(argv) and not argv[idx].startswith("-"):
        model = argv[idx]
        idx += 1
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--port":
            port = int(argv[idx + 1])
            idx += 2
        elif arg == "--num-gpus":
            num_gpus = int(argv[idx + 1])
            idx += 2
        elif arg == "--enforce-eager":
            enforce_eager = True
            idx += 1
        elif arg.startswith("--") and idx + 1 < len(argv) and not argv[idx + 1].startswith("--"):
            idx += 2
        else:
            idx += 1
    return SimpleNamespace(
        model=model,
        port=port,
        enforce_eager=enforce_eager,
        num_gpus=num_gpus,
    )


def serve(argv: list[str]) -> None:
    stop_on_term()
    args = _parse_cli(argv)
    ctx = mp.get_context("spawn")
    api_req_q = ctx.Queue()
    api_res_q = ctx.Queue()
    inflight_lock = Lock()
    pending_events: dict[str, tuple[Event, dict]] = {}

    od_dict = {
        "stage_id": 0,
        "num_gpus": args.num_gpus,
        "enforce_eager": args.enforce_eager,
        "diffusion_use_graph": os.environ.get("OMNI_FIXTURE_USE_GRAPH") == "1",
        "distributed_executor_backend": None,
        "worker_extension_cls": None,
        "step_execution": False,
    }
    stage_proc = ctx.Process(
        target=_stage_proc_main,
        args=(od_dict, api_req_q, api_res_q),
        daemon=False,
    )
    stage_proc.start()
    def _close_stage() -> None:
        try:
            api_req_q.put(None)
        except Exception:
            pass
        stage_proc.join(timeout=2.0)
        if stage_proc.is_alive():
            stage_proc.terminate()
            stage_proc.join(timeout=2.0)

    def _on_term(*_):
        _close_stage()
        raise SystemExit

    signal.signal(signal.SIGTERM, _on_term)

    ready = api_res_q.get(timeout=15.0)
    assert ready.get("ready") is True

    def call_stage(prompt: str, seed: int, steps: int, delay_s: float) -> dict:
        req_id = f"video_sync-{uuid4().hex[:12]}"
        with inflight_lock:
            api_req_q.put((req_id, prompt, seed, steps, delay_s))
            reply = api_res_q.get(timeout=20.0)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "stage failure"))
        return {"request_id": req_id, **reply["out"]}

    async def asgi_app(scope, receive, send):
        method = scope["method"]
        path = scope["path"]
        if method == "GET" and path == "/health":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})
            return
        if method == "GET" and path == "/v1/models":
            body = json.dumps({"data": [{"id": args.model}]}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        if method == "POST" and path == "/v1/videos":
            # Unqualified async route: middleware must refuse this before it reaches the app.
            # Write a sentinel file if reached so tests can directly verify zero dispatch.
            sentinel = os.environ.get("OMNI_FIXTURE_ASYNC_SENTINEL")
            if sentinel:
                with open(sentinel, "a", encoding="utf-8") as fh:
                    fh.write("dispatched\n")
            await asyncio.to_thread(call_stage, "async-should-not-run", 0, 1, 0.0)
            await send({"type": "http.response.start", "status": 202, "headers": []})
            await send({"type": "http.response.body", "body": b'{"id":"async-job"}'})
            return
        if method == "POST" and path == "/v1/videos/sync":
            chunks = []
            while True:
                msg = await receive()
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
            raw = b"".join(chunks)
            headers_map = {k.lower(): v.decode("utf-8") for k, v in scope["headers"]}
            form = _parse_multipart(headers_map.get(b"content-type", ""), raw)
            prompt = form.get("prompt", "")
            if prompt == "__FAIL__":
                await send({"type": "http.response.start", "status": 500, "headers": []})
                await send({"type": "http.response.body", "body": b"simulated failure"})
                return
            if prompt == "__BAD_HEADER__":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"video/mp4"),
                            (b"x-request-id", b"video_sync-badhdr"),
                            (b"x-inference-time-s", b"not-a-number"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": b"FAKE_MP4:bad-header"})
                return
            seed = int(form.get("seed", "1101"))
            steps = int(form.get("num_inference_steps", "4"))
            delay_s = float(form.get("delay_s", "0.0"))
            post_delay_s = float(form.get("post_worker_delay_s", "0.0"))
            started = monotonic()
            out = await asyncio.to_thread(call_stage, prompt, seed, steps, delay_s)
            if post_delay_s > 0:
                await asyncio.sleep(post_delay_s)
            elapsed = monotonic() - started
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"video/mp4"),
                        (b"x-request-id", out["request_id"].encode("ascii")),
                        (b"x-inference-time-s", f"{elapsed:.3f}".encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": out["bytes"]})
            return
        await send({"type": "http.response.start", "status": 404, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    wrapped = OmniBoxAdmissionMiddleware(asgi_app)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            headers = [
                (k.lower().encode("latin-1"), v.encode("latin-1"))
                for k, v in self.headers.items()
            ]
            scope = {
                "type": "http",
                "method": method,
                "path": self.path.split("?", 1)[0],
                "root_path": "",
                "headers": headers,
            }
            sent_body = False
            resp_status = 500
            resp_headers: list[tuple[bytes, bytes]] = []
            resp_chunks: list[bytes] = []

            async def receive():
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(event):
                nonlocal resp_status, resp_headers
                if event["type"] == "http.response.start":
                    resp_status = event["status"]
                    resp_headers = list(event.get("headers") or ())
                elif event["type"] == "http.response.body":
                    resp_chunks.append(event.get("body", b""))

            asyncio.run(wrapped(scope, receive, send))
            payload = b"".join(resp_chunks)
            self.send_response(resp_status)
            for k, v in resp_headers:
                self.send_header(k.decode("latin-1"), v.decode("latin-1"))
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):  # noqa: N802
            self._dispatch("GET")

        def do_POST(self):  # noqa: N802
            self._dispatch("POST")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        _close_stage()
        _ = pending_events
