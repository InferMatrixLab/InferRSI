"""Standalone CPU adapter and acceptance driver for a locally installed wheel."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

REQUEST_ENV = "INFERRSI_COMPARISON_REQUEST"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def serve():
    request = Path(os.environ[REQUEST_ENV])
    binding = read(request)["binding"]
    variant = Path("variant.txt").read_text(encoding="utf-8").strip()
    if variant != binding["effective_config"]["variant"]:
        raise ValueError("Retained revision has the wrong variant")
    cached = False

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal cached
            name = self.path.removeprefix("/")
            result = {"pid": os.getpid(), "service_id": binding["service_id"]}
            if name == "ready":
                result["loaded_revision"] = binding["revision"]
            elif name == "reset":
                result["cache_before"] = cached
                cached = False
                result["cache_after"] = cached
            elif name == "request":
                result.update(cache_hit=cached, checksum=sum(i * i for i in range(101)))
                cached = True
            elif name == "stop":
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        endpoint = request.with_name("endpoint.json")
        temporary = endpoint.with_suffix(".tmp")
        write(temporary, {"port": server.server_port, "pid": os.getpid()})
        temporary.replace(endpoint)
        server.serve_forever()


def pid_absent(pid):
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if handle:
            try:
                return kernel.WaitForSingleObject(handle, 0) == 0  # WAIT_OBJECT_0
            finally:
                kernel.CloseHandle(handle)
        return ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def call_service(request_path, binding, name):
    service_id = binding["service_id"]
    service = next(parent for parent in request_path.parents if parent.name == service_id)
    endpoint = service / "endpoint.json"
    until = time.monotonic() + 5
    while not endpoint.exists() and time.monotonic() < until:
        time.sleep(0.02)
    port = read(endpoint)["port"]
    with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/{name}", timeout=3) as reply:
        result = json.load(reply)
    assert result["service_id"] == binding["service_id"]
    assert result["pid"] == binding["pid"]
    return result


def adapter():
    path = Path(os.environ[REQUEST_ENV])
    request = read(path)
    binding = request["binding"]
    stage = request["stage"]
    result = {"binding": binding, "started_at": utc_now()}
    if stage == "preflight":
        # The CPU fixture has no external GPU scheduler.
        result.update(exclusive=True, device_empty=True)
    elif stage == "ready":
        ready = call_service(path, binding, "ready")
        result.update(
            ready=True, ownership="local_process_domain", owner_pid=ready["pid"],
            loaded_revision=ready["loaded_revision"],
        )
    elif stage == "reset":
        reset = call_service(path, binding, "reset")
        cache_reset = reset["cache_before"] and not reset["cache_after"]
        result.update(queued=0, in_flight=0, checks={"cache": cache_reset}, observation=reset)
        if binding["effective_config"].get("fail_reset"):
            result["checks"]["cache"] = False
    elif stage == "warmup":
        calls = [call_service(path, binding, "request") for _ in range(request["warmup_requests"])]
        result.update(completed_requests=len(calls), observations=calls)
    elif stage == "measure":
        scenario = request["evaluation_settings"]["scenarios"][0]
        started = time.perf_counter()
        measured = [call_service(path, binding, "request") for _ in range(scenario["requests"])]
        result["observations"] = measured
        result["scenarios"] = {"test": {
            "workload": scenario["workload"],
            "requests": scenario["requests"],
            "successes": len(measured),
            "ms": (time.perf_counter() - started) * 1000 / len(measured),
            "units": {"latency": "ms"},
        }}
        result["quality"] = {
            "dataset": "cpu-fixed", "scorer": "checksum", "samples": 1,
            "score": float(all(item["checksum"] == 338350 for item in measured)),
        }
        assert all(item["cache_hit"] for item in measured)
        if binding["effective_config"].get("wrong_binding"):
            result["binding"] = {**binding, "workload_sha256": "wrong"}
    elif stage == "stop":
        try:
            result.update(acknowledged=bool(call_service(path, binding, "stop")))
        except (OSError, URLError):
            result.update(acknowledged=False)
    elif stage == "cleanup":
        result.update(
            device_empty=pid_absent(binding["pid"])
            and not binding["effective_config"].get("unclean"),
        )
    else:
        raise ValueError(stage)
    result["ended_at"] = utc_now()
    write(Path(os.environ["INFERRSI_RESULT_PATH"]), result)


def create_plan(directory, *, mode="hot", fault=None):
    directory = directory.resolve()
    directory.mkdir()
    repo = directory / "variants"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    variants = {}
    script = str(Path(__file__).resolve())
    # On Windows use the actual interpreter so the supervised PID is the service.
    python = sys._base_executable
    for variant in ("A", "B"):
        (repo / "variant.txt").write_text(variant + "\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "variant.txt"], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=CPU fixture",
             "-c", "user.email=fixture@example.com", "-c", "commit.gpgsign=false",
             "-c", "core.hooksPath=" + str(repo / "empty-hooks"), "commit", "-qm", variant],
            check=True,
        )
        revision = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True,
        ).strip()
        config = {"variant": variant}
        if fault and variant == "B":
            config[fault] = True
        variants[variant] = {
            "repo": str(repo), "include": ["variant.txt"], "revision": revision,
            "config": config, "launch": [python, script, "serve"],
        }
    plan = {
        "mode": mode,
        # Leases live in the shared temp directory, so concurrent fixtures need distinct devices.
        "device_id": "cpu-" + hashlib.sha256(str(directory).encode()).hexdigest()[:16],
        "cwd": str(directory),
        "adapter": [python, script, "adapter"],
        "variants": variants,
        "stage_seconds": 10,
        "run_seconds": 120,
        "warmup_requests": 2,
        "reset_checks": ["cache"],
        "workload": {"input": "sum-of-squares-0-to-100", "seed": 11, "concurrency": 1,
                     "timing_scope": "request latency after warmup"},
        "evaluation_settings": {
            "scenarios": [{"id": "test", "workload": "cpu-fixed", "requests": 2,
                           "required_successes": 2}],
            "objectives": [{"id": "latency", "scenario": "test", "key": "ms", "unit": "ms",
                            "aggregate": "median", "domain": {"min": 0, "max": 100000}}],
            "quality": {"dataset": "cpu-fixed", "scorer": "checksum", "samples": 1,
                        "direction": "maximize", "mode": "absolute", "threshold": 1,
                        "key": "score"},
        },
    }
    write(directory / "plan.json", plan)
    return plan


class InterruptAfterB2:
    def __init__(self, root):
        self.path = root / "execution" / "progress.json"

    def is_set(self):
        return self.path.is_file() and any(
            item["slot"] == "B2" for item in read(self.path)["samples"]
        )


def observe_process_cleanup(pid, process_group_id, started_at):
    from inferrsi.harness.executor import process_group_empty

    absent = pid_absent(pid)
    if os.name == "posix":
        empty = process_group_empty(process_group_id)
        method = "OS process group and PID inspection"
    else:
        # This CPU fixture owns one process and spawns no descendants.
        empty = absent
        method = "OpenProcess on single-process CPU fixture"
    return {
        "pid": pid, "process_group_id": process_group_id, "started_at": started_at,
        "pid_absent": absent, "domain_empty": empty,
        "evidence": {"method": method, "observer_pid": os.getpid()},
    }


def observe_cleanup(root):
    state = read(root / "state.json")
    attempt = state["pending"] or state["attempts"][-1]
    if attempt.get("dispatch_permitted") is False:
        method = "CPU fixture checked durable Manager dispatch prohibition"
        progress = {
            "device_id": state["plan"]["device_id"], "services": [], "unconfirmed_adapters": [],
        }
    else:
        method = "CPU fixture process inspection"
        progress = read(root / "execution" / "progress.json")
    services = {}
    for service in progress["services"]:
        owner = read(root / service["owner"])
        services[service["service_id"]] = observe_process_cleanup(
            owner["pid"], owner["process_group_id"], owner["started_at"],
        )
    adapters = {}
    for path in progress["unconfirmed_adapters"]:
        record = read(root / path)
        if record["cleanup_verified"] is not True:
            adapters[path] = observe_process_cleanup(
                record["pid"], record["process_group_id"], record["process_started_at"],
            )
    empty = all(
        item["domain_empty"] and item["pid_absent"]
        for item in (*services.values(), *adapters.values())
    )
    return {
        "attempt_id": attempt["attempt_id"],
        "plan_sha256": state["plan_sha256"],
        "device_id": progress["device_id"],
        "host": socket.gethostname(),
        "observed_at": utc_now(),
        "reason": "Independent CPU comparison cleanup observation",
        "cleanup_complete": empty,
        "device_empty": empty,
        "device_evidence": {"method": method},
        "services": services,
        **({"adapters": adapters} if adapters else {}),
    }


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("serve", "adapter"):
        {"serve": serve, "adapter": adapter}[sys.argv[1]]()
        return 0

    from inferrsi.harness.executor.serving.comparison import ComparisonError
    from inferrsi.harness.manager._service_comparison import (
        comparison_status,
        recover_service_comparison,
        run_service_comparison,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("fixture", type=Path)
    run = commands.add_parser("run")
    run.add_argument("fixture", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--mode", choices=("hot", "cold"), required=True)
    run.add_argument("--interrupt-after-b2", action="store_true")
    status = commands.add_parser("status")
    status.add_argument("output", type=Path)
    prove = commands.add_parser("prove")
    prove.add_argument("output", type=Path)
    prove.add_argument("proof", type=Path)
    recover = commands.add_parser("recover")
    recover.add_argument("output", type=Path)
    recover.add_argument("--proof", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "init":
            create_plan(args.fixture)
            value = {"fixture": str(args.fixture.resolve())}
        elif args.command == "run":
            plan = read(args.fixture / "plan.json")
            plan["mode"] = args.mode
            cancellation = InterruptAfterB2(args.output) if args.interrupt_after_b2 else None
            value = run_service_comparison(args.output, plan, cancellation=cancellation)
        elif args.command == "status":
            value = comparison_status(args.output)
        elif args.command == "prove":
            value = observe_cleanup(args.output)
            write(args.proof, value)
        else:
            value = recover_service_comparison(args.output, args.proof)
    except InterruptedError as error:
        print(error, file=sys.stderr)
        return 130
    except ComparisonError as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(value, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
