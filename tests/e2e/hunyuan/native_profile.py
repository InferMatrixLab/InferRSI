"""Standalone Hunyuan HTTP reproduction. No campaign, pytest or InferRSI imports."""

import argparse
import base64
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from http.client import HTTPConnection
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SOURCE = Path("/workspace/vllm-omni")
MODEL = "tencent/HunyuanImage-3.0-Instruct-Distil"
CASE = "test_hunyuan_image3_distil_int8_dit_sp4_a3"
HOST = "127.0.0.1"
ARTIFACTS = Path("buildkite-artifacts")
MODES = ("off", "native", "sync")

# Only appended to the disposable C copy. Confirm both transitions on each rank.
SYNC = """
from functools import wraps as _wraps
_original_profile = DiffusionWorker.profile

@_wraps(_original_profile)
def _synchronized(self, is_start=True, *args, **kwargs):
    import torch
    torch.npu.synchronize()
    result = _original_profile(self, is_start, *args, **kwargs)
    torch.npu.synchronize()
    print(f"native-sync {self.rank} {'start' if is_start else 'stop'} complete", flush=True)
    return result

DiffusionWorker.profile = _synchronized
"""


def plan(smoke):
    # Alternate the order of profiled trials to limit drift over a long reservation.
    return MODES if smoke else ("off", "native", "sync", "sync", "native") * 5


def configuration(source):
    path = source / "tests/dfx/perf/tests/test_hunyuan_image3_dit_sp4.json"
    case, = [c for c in json.loads(path.read_bytes()) if c["test_name"] == CASE]
    server = case["server_params"]
    stage = server["stage_overrides"]["0"]
    parallel = stage["parallel_config"]
    if (server["model"] != MODEL or stage["devices"] != "0,1,2,3"
            or parallel["sequence_parallel_size"] != 4
            or parallel["ulysses_a2a_backend"] != "copy_engine"
            or stage["quantization_config"]["method"] != "int8"):
        raise ValueError("Check upstream Hunyuan INT8 SP4 configuration")
    params, = [p for p in case["benchmark_params"] if 1 in p["max_concurrency"]]
    body = dict(params["extra_body"])
    if (body.pop("width"), body.pop("height"), body["num_inference_steps"]) != (1024, 1024, 8):
        raise ValueError("Check upstream Hunyuan workload")
    body.update(prompt="A red bicycle beside a blue lake at sunrise.", size="1024x1024",
                seed=42, response_format="b64_json", n=1)
    return server, body


def server_command(server, weights, port, mode, traces):
    # Use the upstream vllm serve CLI entry point directly from the selected checkout.
    command = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", str(weights),
               "--host", HOST, "--port", str(port), "--omni"]
    for key, value in server["serve_args"].items():
        if value is not False:
            command.append("--" + key)
            if value is not True:
                command.append(str(value))
    if mode != "off":
        command.extend(["--profiler-config", json.dumps({
            "profiler": "torch", "torch_profiler_dir": str(traces),
            "torch_profiler_record_shapes": True,
        })])
    return command + ["--stage-overrides", json.dumps(server["stage_overrides"])]


def request(port, path, body, timeout):
    conn = HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request("GET" if body is None else "POST", path,
                     None if body is None else json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        if body is None:
            return
        data = json.loads(response.read())
        if path == "/v1/images/generations":
            image, = data["data"]
            if not base64.b64decode(image["b64_json"], validate=True):
                raise ValueError("Empty generated image")
        elif data.get("status") != "SUCCESS":
            raise ValueError("Profiler control failed")
    finally:
        conn.close()


def exercise(proc, port, mode, body, result):
    deadline = time.monotonic() + 900
    while proc.poll() is None:
        if time.monotonic() >= deadline:
            raise TimeoutError("startup")
        try:
            request(port, "/health", None, 5)
            break
        except (OSError, RuntimeError):
            time.sleep(3)
    else:
        raise RuntimeError("Server exited before readiness")

    result["phase"] = "warmup"
    request(port, "/v1/images/generations", body, 120)
    if mode != "off":
        result["phase"] = "start"
        request(port, "/start_profile", {"profiler_kwargs": {"on_trace_ready": None}}, 60)
    for index in (1, 2):
        result["phase"] = f"request{index}"
        request(port, "/v1/images/generations", body, 120)
        result["completed"] += 1
    if mode != "off":
        result["phase"] = "stop"
        request(port, "/stop_profile", {}, 120)
    result["phase"] = "verify"


def terminate(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=10)


def evidence(log, traces, result):
    # Retain diagnostic signatures, never raw server logs, images or device traces.
    signatures = ("Segfault encountered", "aclshmemi_call_barrier_on_stream_kernel",
                  "EngineDeadError", "OutOfMemoryError", "SIGSEGV", "ModuleNotFoundError")
    seen = set()
    receipts = {f"native-sync {rank} {op} complete"
                for rank in range(4) for op in ("start", "stop")}
    with log.open(errors="replace") as stream:
        for line in stream:
            seen.update(key for key in signatures if key in line)
            receipts = {key for key in receipts if key not in line}
    result["signals"] = sorted(seen)
    result["segfault"] = bool(seen & {"Segfault encountered", "SIGSEGV"})
    result["shmem_crash"] = (result["segfault"]
                             and "aclshmemi_call_barrier_on_stream_kernel" in seen)
    workers = {p.name.rsplit("_", 3)[0] for p in traces.rglob("*_ascend_pt")
               if p.is_dir() and any(f.is_file() and f.stat().st_size for f in p.rglob("*"))}
    result["raw_workers"] = len(workers)
    if result["mode"] == "sync":
        result["missing_sync"] = sorted(receipts)
    result["ok"] = (result["phase"] == "verify" and result["completed"] == 2
                    and not seen and not result.get("missing_sync")
                    and (result["mode"] == "off" or len(workers) == 4))


def trial(source, server, weights, body, mode, work):
    result = {"mode": mode, "phase": "startup", "completed": 0}
    traces = work / "traces"
    traces.mkdir()
    log = work / "service.log"
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", ASCEND_WORK_PATH=str(traces))
    command = server_command(server, weights, port, mode, traces)
    with log.open("wb") as out:
        proc = subprocess.Popen(command, env=env, cwd=source, start_new_session=True,
                                stdout=out, stderr=subprocess.STDOUT)
        try:
            exercise(proc, port, mode, {**body, "model": str(weights)}, result)
        except Exception as exc:
            result["error"] = type(exc).__name__
            if isinstance(exc, RuntimeError) and str(exc).startswith("HTTP "):
                result["error"] = str(exc)
        finally:
            terminate(proc)
    evidence(log, traces, result)
    return result


def totals(results):
    summary = {}
    for mode in MODES:
        rows = [r for r in results if r["mode"] == mode]
        failed = sum(not r["ok"] for r in rows)
        summary[mode] = dict(attempts=len(rows), failures=failed,
                             startup_failures=sum(r["phase"] == "startup" for r in rows),
                             failure_rate=failed / len(rows) if rows else None,
                             shmem_crashes=sum(r["shmem_crash"] for r in rows))
    return summary


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=SOURCE):
        raise RuntimeError("Expected a clean upstream checkout")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    server, body = configuration(SOURCE)
    weights = Path(snapshot_download(MODEL, local_files_only=True)).resolve(strict=True)
    versions = {}
    for name in ("torch", "torch-npu", "vllm", "vllm-ascend", "cann-shmem", "mindiesd"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "unknown"
    results = []
    summary = {"revision": revision, "versions": versions, "trials": results,
               "case": CASE, "request": body, "planned": list(plan(args.smoke))}
    print(f"Native Omni {revision} {versions}", flush=True)
    schedule = plan(args.smoke)
    with tempfile.TemporaryDirectory() as tmp:
        patched = Path(tmp)
        shutil.copytree(SOURCE / "vllm_omni", patched / "vllm_omni")
        worker = patched / "vllm_omni/diffusion/worker/diffusion_worker.py"
        with worker.open("a", encoding="utf-8") as handle:
            handle.write(SYNC)
        for index, mode in enumerate(schedule, 1):
            print(f"[native] {index}/{len(schedule)} {mode} starting", flush=True)
            with tempfile.TemporaryDirectory() as work:
                source = patched if mode == "sync" else SOURCE
                row = trial(source, server, weights, body, mode, Path(work))
            results.append(row)
            summary["totals"] = totals(results)
            print(f"[native] {index} {row}", flush=True)
            (ARTIFACTS / "hunyuan-native-summary.json").write_text(json.dumps(summary, indent=2))
            if index == 1 and not row["ok"]:
                break
    print(f"[native] totals {summary['totals']}", flush=True)
    return int(any(not r["ok"] for r in results))


if __name__ == "__main__":
    sys.exit(main())
