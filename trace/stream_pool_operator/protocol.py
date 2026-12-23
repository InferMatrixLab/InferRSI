"""Frozen service adapter for one cold-start OpenCL activation operator."""

import json
import os
import sys
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

if __package__:
    from . import kernel
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kernel


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def serve(workspace, attempt, request, receipt):
    """Keep one loaded kernel for the entire lifetime, including readiness and measurement."""
    try:
        operator = kernel.prepare("service", workspace, attempt, request)
    except Exception:
        # Remain available for the supervised stop even if cold-load verification failed.
        operator = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            phase = self.path.lstrip("/")
            body = {"status": "completed", "binding": request}
            if phase == "stop":
                body.update(cleanup_complete=True)
                threading.Thread(target=self.server.shutdown).start()
            elif phase == "ready":
                body.update(ready=operator is not None, owner_pid=os.getpid(),
                            ownership="local_process_domain", loaded_root=str(workspace.resolve()),
                            loaded_revision=request["revision"])
            elif operator is None:
                self.send_error(503)
                return
            elif phase in ("warmup", "measure"):
                elapsed = kernel.probe(operator)
                body["scenarios"] = {"relu": {
                    "workload": "relu-fp32", "requests": 1, "successes": 1,
                    "seconds": elapsed, "units": {"compute": "s"},
                }}
            elif phase == "quality":
                kernel.probe(operator, count=513)
                body.update(dataset="relu-513", scorer="exact", samples=1,
                            unit="points", quality=1)
            else:
                self.send_error(404)
                return
            encoded = json.dumps(body, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        write(receipt, {"port": server.server_port})
        server.serve_forever(poll_interval=0.05)


def main():
    phase, *arguments = sys.argv[1:]
    workspace, attempt, receipt, result = map(Path, arguments)
    request = json.loads((attempt / "request.json").read_bytes())
    if phase == "precheck":
        try:
            kernel.prepare(phase, workspace, attempt, request)
        except kernel.IncorrectResult:
            write(result, {"status": "completed", "passed": False})
        else:
            write(result, {"status": "completed", "passed": True})
    elif phase == "service":
        serve(workspace, attempt, request, receipt)
    else:
        # The Harness stage deadline bounds startup, each request and cleanup separately.
        while not receipt.is_file():
            time.sleep(0.02)
        port = json.loads(receipt.read_bytes())["port"]
        connection = HTTPConnection("127.0.0.1", port)
        try:
            connection.request("GET", "/" + phase)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ValueError("Operator service unavailable")
                write(result, json.load(response))
        finally:
            connection.close()


if __name__ == "__main__":
    main()
