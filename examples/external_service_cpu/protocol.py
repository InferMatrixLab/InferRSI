"""Relocatable stdlib service protocol; CPU integration demonstration only."""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.request import urlopen


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def main():
    phase, candidate, repository, request_file, receipt, result = sys.argv[1:]
    candidate, repository, request_file, receipt, result = map(
        Path, (candidate, repository, request_file, receipt, result)
    )
    request = json.loads(request_file.read_text(encoding="utf-8"))
    config = json.loads((candidate / "config.json").read_text(encoding="utf-8"))
    # Check actual loaded configuration against the retained Git revision, not a path echo.
    committed = subprocess.check_output(
        ["git", "-C", str(repository), "show", request["revision"] + ":config.json"], text=True
    )
    if json.loads(committed) != config:
        raise ValueError("Loaded configuration differs from the bound Git revision")
    if config["units"] != request["effective_config"]["units"]:
        raise ValueError("Loaded workload differs from the approved effective configuration")
    if phase == "precheck":
        write(result, {"status": "completed", "passed": config["allow"]})
        return
    if phase != "service":
        until = time.monotonic() + 5
        while not receipt.is_file() and time.monotonic() < until:
            time.sleep(0.01)
        endpoint = json.loads(receipt.read_text(encoding="utf-8"))["endpoint"]
        started = time.perf_counter()
        with urlopen(endpoint + "/" + phase, timeout=5) as response:
            body = json.load(response)
        body["client_roundtrip_seconds"] = time.perf_counter() - started
        write(result, body)
        return

    def compute():
        n = config["units"]
        if config["algorithm"] == "loop":
            return sum(i * i for i in range(n))
        if config["algorithm"] == "formula":
            return (n - 1) * n * (2 * n - 1) // 6
        raise ValueError("Unknown example algorithm")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            stage = self.path.lstrip("/")
            body = {"status": "completed", "binding": request, "observed_config": config}
            if stage == "ready":
                body.update(
                    ready=True,
                    ownership="local_process_domain",
                    owner_pid=os.getpid(),
                    loaded_root=str(candidate.resolve()),
                    loaded_revision=request["revision"],
                )
            elif stage in ("warmup", "measure"):
                started = time.perf_counter()
                compute()
                elapsed = max(time.perf_counter() - started, 1e-12)
                body["scenarios"] = {
                    "sum": {
                        "workload": "integer-sum-squares",
                        "requests": 1,
                        "successes": 1,
                        "seconds": elapsed,
                        "units": {"compute": "s"},
                    }
                }
                body["timing_boundary"] = "server compute only; excludes HTTP, startup and quality"
            elif stage == "quality":
                n = config["units"]
                body.update(
                    dataset="integer-sum-squares-v1",
                    scorer="exact-integer-v1",
                    samples=1,
                    unit="points",
                    quality=int(compute() == (n - 1) * n * (2 * n - 1) // 6),
                )
            elif stage == "stop":
                body["cleanup_complete"] = True
                threading.Thread(target=self.server.shutdown).start()
            else:
                self.send_error(404)
                return
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        write(receipt, {"endpoint": f"http://127.0.0.1:{server.server_port}"})
        server.serve_forever()


if __name__ == "__main__":
    main()
