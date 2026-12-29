"""Synthetic HTTP service exercising real process ownership, never model performance."""

import errno
import json
import os
import runpy
import sys
import time
from pathlib import Path

HOST = "127.0.0.1"

phase, candidate, receipt_path, result_path = sys.argv[1:]
candidate, receipt_path, result_path = map(Path, (candidate, receipt_path, result_path))
attempt = Path(os.environ["INFERRSI_ATTEMPT_REQUEST"]).parent
request = json.loads((attempt / "request.json").read_text())
config = runpy.run_path(str(candidate / "engine.py"))["CONFIG"]

if pair := os.environ.get("INFERRSI_TEST_PAIR"):
    cold_control = "INFERRSI_COLD_DEVICE" in os.environ and "calibration" in attempt.parts
    if cold_control and phase == "precheck":
        launch = "a2" if attempt.name == "a2" else "a1"
        directory = attempt.parent if launch == "a2" else attempt
        control = json.loads((directory.parent / "pending.json").read_text())
        assert control["launches"][launch] == {
            key: request[key] for key in ("attempt_id", "service_id", "run_id")
        }
    if phase == "service" and "INFERRSI_SERVICE_DEVICES" in os.environ:
        group = os.environ["INFERRSI_SERVICE_DEVICES"]
        (attempt / "group.txt").write_text(group)
        for device in group.split(","):
            assert (Path(pair) / "leases" / f"{device}.quarantined").is_file()
    if phase == "measure":
        slot = attempt.relative_to(pair).parts[0]
        calibration = Path(pair) / slot / "campaign/calibration"
        if cold_control or (calibration in attempt.parents
                            and len(list(calibration.glob("attempt-*"))) == 2):
            stage = "control"
        elif config.get("meet") and attempt.parent.name != "final":
            stage = "candidate"
        else:
            stage = None
        if stage:
            peer = "B" if slot == "A" else "A"
            (Path(pair) / slot / stage).touch()
            until = time.monotonic() + 5
            while not (Path(pair) / peer / stage).exists():
                if time.monotonic() >= until:
                    raise AssertionError(f"Timed out waiting for slot {peer} at {stage}")
                time.sleep(.01)


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def read_ready_receipt(path):
    until = time.monotonic() + 5
    while True:
        try:
            return path.read_text()
        except (FileNotFoundError, PermissionError) as exc:
            retryable = isinstance(exc, FileNotFoundError) or (
                os.name == "nt" and exc.errno == errno.EACCES
            )
            remaining = until - time.monotonic()
            if not retryable or remaining <= 0:
                raise
            time.sleep(min(0.01, remaining))
            if time.monotonic() >= until:
                raise


# Each phase starts a fresh interpreter. Only the service hosts an HTTP server.
if phase == "service":
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            stage = self.path.lstrip("/")
            with (attempt / "events.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "stage": stage,
                            "version": config["version"],
                            "service_id": request["service_id"],
                        }
                    )
                    + "\n"
                )
            body = {"status": "completed", "binding": request}
            if stage == "ready":
                body.update(
                    ready=True,
                    ownership="local_process_domain",
                    owner_pid=os.getpid(),
                    loaded_root=str(candidate.resolve()),
                    loaded_revision=request["revision"],
                )
            elif stage in ("measure", "warmup", "screening"):
                final = attempt.parent.name == "final"
                body["scenarios"] = {
                    name: {
                        "workload": "synthetic-" + name,
                        "requests": 2,
                        "successes": 2,
                        "latency": config.get("final_" + name, config[name])
                        if final else config[name],
                        "units": {name: "ms"},
                    }
                    for name in ("a", "b")
                }
                if stage == "screening" and config.get("screen_reject"):
                    body["scenarios"]["a"]["latency"] = 130
                if config.get("missing_metric"):
                    del body["scenarios"]["b"]["latency"]
            elif stage == "quality":
                body.update(
                    dataset="synthetic",
                    scorer="exact-v1",
                    unit=config.get("score_unit", "points"),
                    samples=2,
                    quality=config.get("quality", 1),
                )
                if config.get("quality_rejected"):
                    body = {"status": "candidate_failure", "binding": request}
                if config.get("quality_missing") or (
                    config.get("final_quality_missing") and attempt.parent.name == "final"
                ):
                    del body["quality"]
            elif stage == "profile":
                if config.get("profile_mode") == "failed":
                    body.update(status="error", error="synthetic collector failed")
                elif config.get("profile_mode") == "missing":
                    body.update(validated=True, artifacts=["absent.trace"])
                else:
                    (attempt / "profile.trace").write_text(
                        "" if config.get("profile_mode") == "empty" else "synthetic trace"
                    )
                    body.update(
                        validated=True,
                        artifacts=["profile.trace"],
                        capture_started_at=time.time(),
                        capture_ended_at=time.time(),
                    )
            elif stage == "stop":
                body["cleanup_complete"] = True
                threading.Thread(target=self.server.shutdown).start()
            if config.get("foreign_stage") == stage:
                body["binding"] = {**request, "service_id": "another-service"}
            encoded = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = HTTPServer((HOST, 0), Handler)
    temporary_receipt = receipt_path.with_suffix(".tmp")
    write(temporary_receipt, {"endpoint": f"http://{HOST}:{server.server_port}"})
    os.replace(temporary_receipt, receipt_path)
    server.serve_forever()
    server.server_close()
elif phase == "precheck":
    functional_failure = config.get("functional_failure") or (
        config.get("final_functional_failure") and attempt.parent.name == "final"
    )
    write(
        result_path, {"status": "completed", "passed": not functional_failure}
    )
else:
    from contextlib import closing
    from http.client import HTTPConnection

    if phase == "screening" and config.get("screen_error"):
        sys.exit("synthetic screening error")
    if phase == "measure" and config.get("measure_timeout"):
        time.sleep(30)
    if phase == "profile" and config.get("profile_mode") == "timeout":
        time.sleep(30)
    if phase == "ready":
        receipt = read_ready_receipt(receipt_path)
    else:
        receipt = receipt_path.read_text()
    endpoint = json.loads(receipt)["endpoint"]
    # Each short-lived client talks only to this fixture's loopback server.
    prefix = f"http://{HOST}:"
    if not endpoint.startswith(prefix):
        raise ValueError("unexpected service endpoint")
    port = int(endpoint.removeprefix(prefix))
    with closing(HTTPConnection(HOST, port, timeout=5)) as client:
        client.request("GET", "/" + phase)
        with client.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"unexpected service status {response.status}")
            write(result_path, json.load(response))
