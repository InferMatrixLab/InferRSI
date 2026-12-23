"""Frozen service adapter for a single cold-start operator."""

import json
import os
import sys
import threading
import time
from contextlib import ExitStack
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


def serve(workspace, attempt, request, receipt, resources):
    """Keep one loaded kernel for the entire lifetime, including readiness and measurement."""
    name = request["effective_config"].get("operator")
    match = None
    clean = True
    try:
        args = (resources,) if name else ()
        operator = kernel.prepare("service", workspace, attempt, request, *args)
        match = True
    except kernel.IncorrectResult:
        match, operator = False, None
    except Exception as exc:
        # Remain available for the supervised stop even if cold-load verification failed.
        operator = None
        clean = not name or not isinstance(exc, kernel.cann.CleanupError)

    def probe(**kwargs):
        nonlocal clean
        try:
            return kernel.probe(operator, **kwargs)
        except Exception as exc:
            if name and isinstance(exc, kernel.cann.CleanupError):
                clean = False
            raise

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            phase = self.path.lstrip("/")
            body = {"status": "completed", "binding": request}
            if phase == "stop":
                try:
                    resources.close()
                    body.update(cleanup_complete=clean)
                except Exception:
                    body.update(cleanup_complete=False)
                threading.Thread(target=self.server.shutdown).start()
            elif phase == "ready":
                body.update(ready=operator is not None, owner_pid=os.getpid(),
                            ownership="local_process_domain", loaded_root=str(workspace.resolve()),
                            loaded_revision=request["revision"])
                if name:
                    body["operator_match"] = match
            elif operator is None:
                self.send_error(503)
                return
            elif phase in ("warmup", "measure", "quality"):
                try:
                    elapsed = probe(count=513) if phase == "quality" else probe()
                except kernel.IncorrectResult as exc:
                    body.update(status="candidate_failure", message=str(exc))
                except ValueError as exc:
                    if not name:
                        raise
                    body.update(status="inconclusive", message=str(exc))
                else:
                    if phase == "quality":
                        body.update(dataset=name or "relu-513",
                                    scorer="frozen_tolerance" if name else "exact", samples=1,
                                    unit="points", quality=1)
                    else:
                        body["scenarios"] = {name or "relu": {
                            "workload": request["conditions"]["workload"],
                            "requests": 1, "successes": 1,
                            "seconds": elapsed, "units": {"compute": "s"},
                        }}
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
    coverage = phase == "precheck" and arguments[-1] == "--continue-on-coverage"
    if coverage:
        arguments.pop()
    workspace, attempt, receipt, result = map(Path, arguments)
    request = json.loads((attempt / "request.json").read_bytes())
    if phase == "precheck":
        if coverage != bool(request["effective_config"].get("operator")):
            raise ValueError("Inconsistent operator plan")
        try:
            check = kernel.prepare(phase, workspace, attempt, request)
        except kernel.IncorrectResult:
            write(result, {"status": "completed", "passed": False})
        else:
            write(result, check if coverage else {"status": "completed", "passed": True})
    elif phase == "service":
        with ExitStack() as resources:
            serve(workspace, attempt, request, receipt, resources)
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
