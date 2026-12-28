"""A CPU engine whose ordinary HTTP and private Box routes share loaded code."""

import json
import math
import os
import runpy
import socketserver
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

from inferrsi.box.protocol import MAX_MESSAGE_BYTES, BoxError, Command, Identity, decode, encode
from inferrsi.box.serving import ServingAdmission
from inferrsi.harness.records.atomic_json import atomic_write_json


class State:
    reset_items = ("requests",)

    def __init__(self):
        self.requests = 0
        self.fail_next_reset = False

    def snapshot(self):
        return self.requests

    def reset(self):
        self.requests = 0
        if self.fail_next_reset:
            self.fail_next_reset = False
            raise RuntimeError("synthetic partial installation failure")
        return self.reset_items

    def restore(self, snapshot):
        self.requests = snapshot


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def service(workspace, receipt_path, binding, mode):
    matrix = (workspace / "scheduler.py").is_file()
    if matrix:
        import scheduler as engine
    else:
        import engine

    from inferrsi.box.endpoint import Endpoint
    from inferrsi.box.kernel.swap import ManagedModule

    loaded_root = Path(engine.__file__).resolve().parent
    if loaded_root != workspace.resolve():
        raise ValueError("HTTP process imported outside its materialized workspace")
    admission = None
    private_server = None
    state = State()

    def execute(value):
        result = engine.predict(value)
        state.requests += 1
        return result

    if bootstrap_path := os.environ.get("INFERRSI_BOX_SERVICE"):
        bootstrap = load(Path(bootstrap_path))
        identity = Identity.parse(bootstrap["identity"])
        if mode == "wrong_activation":
            identity = replace(identity, activation_id="another-activation")
        module = ManagedModule(loaded_root, engine, {"predict": ()})
        modules = {engine.__name__: module}
        admission_options = {"parent_hash": module.describe()["source_hash"]}
        endpoint_options = {}
        if bootstrap.get("allow_compound"):
            from scoring import ops

            modules["scoring.ops"] = ManagedModule(loaded_root, ops, {"adjust": ()})
            admission_options = {
                "allow_compound": True, "parent_hash": bootstrap["parent_hash"],
                "baseline_modules": {
                    key: value.describe()["source_hash"] for key, value in modules.items()
                },
            }

            def create_path(name):
                if name != "scoring.extra":
                    raise BoxError("restart_required", "helper outside the fixture profile")
                return loaded_root / "scoring/extra.py"

            endpoint_options["create_module_policy"] = create_path
        endpoint = Endpoint(identity, modules, {"predict": execute}, state, **endpoint_options)
        admission = ServingAdmission(
            endpoint, profile=bootstrap["profile"], loaded_root=loaded_root,
            loaded_revision=binding["revision"],
            **admission_options,
        )

        class Control(socketserver.StreamRequestHandler):
            def handle(self):
                frame = self.rfile.readline(MAX_MESSAGE_BYTES + 2)
                if not frame.endswith(b"\n"):
                    return
                document = decode(frame[:-1])
                command = (
                    Command.parse(encode(document["command"]))
                    if document.get("action") == "transaction" else None
                )
                if command is not None and command.operation == "install":
                    if mode in ("timeout", "cancelled", "lost_owner"):
                        (receipt_path.parent / "install-entered").touch()
                        if mode == "lost_owner":
                            os._exit(14)
                        time.sleep(20)
                    if mode == "partial_rollback" and "value + 9" in command.payload["source"]:
                        state.fail_next_reset = True
                removing_helper = (
                    command is not None and command.operation == "uninstall"
                    and "scoring.extra" in endpoint.log.modules
                )
                if removing_helper:
                    helper = endpoint.log.modules["scoring.extra"]
                result = admission.handle(frame[:-1])
                if removing_helper:
                    if mode == "residual_helper":
                        endpoint.log.modules["scoring.extra"] = helper
                    package = sys.modules["scoring"]
                    atomic_write_json(receipt_path.parent / "helper-cleanup.json", {
                        "registered": "scoring.extra" in endpoint.log.modules,
                        "imported": "scoring.extra" in sys.modules,
                        "package_attribute": "extra" in vars(package),
                    })
                if (
                    command is not None and command.operation == "source"
                    and command.payload["module"] == "scoring.ops"
                    and (receipt_path.parent / "drift-second-module").is_file()
                ):
                    drifted = decode(result)
                    drifted["result"]["details"]["source_hash"] = "0" * 64
                    result = encode(drifted)
                # Admit an ordinary stream between the completed quality window and undo.
                post_quality = receipt_path.parent / "open-post-quality-stream"
                if document["action"] == "finish" and post_quality.is_file():
                    post_quality.unlink()
                    url = load(receipt_path)["endpoint"]
                    with urlopen(url + "/held-stream", timeout=1) as response:
                        assert response.readline() == b"started\n"
                if (
                    mode == "unknown_rollback" and command is not None
                    and command.operation == "uninstall"
                ):
                    invalid = decode(result)
                    invalid["result"]["identity"] = document["command"]["expected"]
                    result = encode(invalid)
                if (
                    mode == "ambiguous_second_install" and command is not None
                    and command.operation == "install" and ", 75" in command.payload["source"]
                ):
                    invalid = decode(result)
                    invalid["result"]["identity"] = document["command"]["expected"]
                    result = encode(invalid)
                try:
                    self.wfile.write(result + b"\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        class ControlServer(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True

        private_server = ControlServer(bootstrap["socket"], Control)

    class Handler(BaseHTTPRequestHandler):
        if matrix:
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

        def log_message(self, *args):
            pass

        def write_document(self, value, status=200):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/ready":
                self.write_document({
                    "ready": True, "ownership": "local_process_domain",
                    "owner_pid": os.getpid(), "loaded_root": str(loaded_root),
                    "loaded_revision": binding["revision"],
                })
                return
            if path == "/stop":
                self.write_document({"cleanup_complete": mode != "unknown_cleanup"})
                return
            if path not in ("/infer", "/stream", "/held-stream", "/disconnected-stream"):
                self.send_error(404)
                return
            stage_id = self.headers.get("X-Box-Stage")
            try:
                with (admission.request(stage_id) if admission else nullcontext()) as request:
                    value, latency = execute(1)
                    sample = {
                        "value": value, "latency": latency,
                        "box_request": request.lineage if request else None,
                    }
                    if path == "/infer":
                        self.write_document(sample)
                    else:
                        # Scope stays active until the final chunk is written or the request fails.
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(b"started\n")
                        self.wfile.flush()
                        if path == "/disconnected-stream":
                            raise BrokenPipeError("fixture disconnected before the final chunk")
                        if path == "/held-stream":
                            (receipt_path.parent / "stream-started").touch()
                            time.sleep(20)
                        self.wfile.write(json.dumps(sample).encode() + b"\n")
                        self.wfile.flush()
                    if request:
                        request.complete()
            except BoxError:
                self.send_error(409)
            except (BrokenPipeError, ConnectionResetError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        atomic_write_json(receipt_path, {"endpoint": f"http://127.0.0.1:{server.server_port}"})
        # Finish frontend initialization before the first install snapshots the import state.
        if private_server:
            threading.Thread(target=private_server.serve_forever, daemon=True).start()
        server.serve_forever()
    if private_server:
        private_server.shutdown()
        private_server.server_close()


def client(phase, receipt_path, result_path, binding, mode):
    if (
        phase == "stop" and mode == "lost_owner"
        and (receipt_path.parent / "install-entered").is_file()
    ):
        atomic_write_json(result_path, {
            "status": "completed", "binding": binding, "cleanup_complete": True,
        })
        return
    if phase == "precheck":
        check = Path.cwd() / "tests/check.py"
        result = {"status": "completed", "passed": True}
        if check.is_file():
            result["companion"] = runpy.run_path(str(check))["case"]
        atomic_write_json(result_path, result)
        return
    until = time.monotonic() + 5
    while not receipt_path.is_file() and time.monotonic() < until:
        time.sleep(0.01)
    root = receipt_path.parent
    url = load(receipt_path)["endpoint"]

    def send(path, *, sampled=False):
        stage = os.environ.get("INFERRSI_BOX_STAGE")
        headers = {"X-Box-Stage": stage} if stage and sampled else {}
        return urlopen(Request(url + path, headers=headers), timeout=5)

    if phase == "s4":
        from inferrsi.harness.executor.serving.s4 import measure

        pair = threading.Barrier(2, timeout=3)
        clients = threading.local()
        stage = os.environ.get("INFERRSI_BOX_STAGE")
        headers = {"X-Box-Stage": stage} if stage else {}

        def infer(request, top_k, emit):
            started = time.monotonic()
            if not hasattr(clients, "http"):
                clients.http = HTTPConnection(urlsplit(url).netloc, timeout=5)
            clients.http.request("GET", "/infer", headers=headers)
            with clients.http.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"Box inference failed with HTTP {response.status}")
                item = json.load(response)
            token = item["value"]
            if item["latency"] == 100:
                time.sleep(max(0, 0.02 - (time.monotonic() - started)))
            elif item["latency"] == 500:
                time.sleep(0.12)
            elif item["latency"] == 71 and "measure-004" in os.environ["INFERRSI_S4_CONTEXT"]:
                time.sleep(0.095)
            top = [[token + i, math.log(p)] for i, p in enumerate((0.6, 0.2, 0.1, 0.06, 0.04))]
            for step in range(request.output_tokens):
                if request.kind == "D" and step < 4:
                    pair.wait()
                emit(token, top)
            lineage = item["box_request"]
            return {
                "binding": binding, "top_k": top_k,
                "request_id": lineage["request_id"] if lineage else uuid4().hex,
                **({"box_request": lineage} if lineage else {}),
                "input_tokens": request.input_tokens, "kv_tokens": request.input_tokens,
                "cached_tokens": request.prefix_tokens if request.kind == "P" else 0,
                "chunks": 2, "overlap_steps": 4,
            }

        return measure(result_path, infer)

    body = {"status": "completed", "binding": binding}
    if phase in ("ready", "stop"):
        try:
            with send("/" + phase) as response:
                body.update(json.load(response))
            if phase == "ready" and binding["revision"] != body["loaded_revision"]:
                if mode == "undrained_stream":
                    with send("/held-stream") as response:
                        assert response.readline() == b"started\n"
                elif mode == "admission_windows":
                    with send("/infer") as response:
                        assert json.load(response)["box_request"]["stage_id"] is None
                    (root / "unscoped-accepted").touch()
        except URLError:
            if phase != "stop":
                raise
            # This profile owns no external resources beyond its process domain.
            body["cleanup_complete"] = mode != "unknown_cleanup"
    else:
        if (mode == "admission_windows" and phase == "measure"
                and os.environ.get("INFERRSI_BOX_STAGE")):
            try:
                with send("/infer"):
                    raise AssertionError("untagged request entered a measured stage")
            except HTTPError as error:
                assert error.code == 409
                (root / "unscoped-rejected").touch()
        if (
            mode == "retry_disconnected_sample" and phase == "warmup"
            and os.environ.get("INFERRSI_BOX_STAGE")
            and result_path.parents[2].name == "candidate-001"
        ):
            with send("/disconnected-stream", sampled=True) as response:
                assert response.read() == b"started\n"
        requests = []
        count = 1 if phase == "warmup" else 2
        for index in range(count):
            path = "/infer" if index % 2 == 0 else "/stream"
            with send(path, sampled=True) as response:
                if path == "/stream":
                    assert response.readline() == b"started\n"
                requests.append(json.load(response))
        if phase == "quality":
            body.update(
                dataset="synthetic", scorer="exact-v1", unit="points", samples=count,
                quality=int(all(item["value"] == 2 for item in requests)),
            )
            if mode == "undrained_restore" and result_path.parents[2].name == "candidate-001":
                (root / "open-post-quality-stream").touch()
        elif phase in ("measure", "screening"):
            body["scenarios"] = {"a": {
                "workload": "synthetic", "requests": count, "successes": count,
                "latency": sum(item["latency"] for item in requests) / count,
                "units": {"latency": "ms"},
            }}
        elif phase == "profile":
            trace = result_path.parents[2] / "profile.trace"
            trace.write_text("synthetic profile\n", encoding="utf-8")
            body.update(
                validated=True, artifacts=[trace.name],
                capture_started_at=time.time(), capture_ended_at=time.time(),
            )
        if requests[0]["box_request"] is not None:
            body["box_requests"] = [item["box_request"] for item in requests]
            if mode == "stale_sample" and phase == "measure":
                if result_path.parents[2].name == "candidate-001":
                    atomic_write_json(
                        root / "old-requests.json", {"requests": body["box_requests"]}
                    )
                if result_path.parents[2].name == "candidate-002":
                    body["box_requests"] = load(root / "old-requests.json")["requests"]
    atomic_write_json(result_path, body)


if __name__ == "__main__":
    phase, workspace, receipt, result = sys.argv[1:]
    binding = load(Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]))
    mode = binding["effective_config"].get("fault")
    if phase == "service":
        service(Path(workspace), Path(receipt), binding,
                mode if os.environ.get("INFERRSI_BOX_SERVICE") else None)
    elif phase == "short-check":
        atomic_write_json(Path(result), {
            "status": "completed", "binding": binding, "seconds": 100, "unit": "ms",
        })
    else:
        client(phase, Path(receipt), Path(result), binding, mode)
