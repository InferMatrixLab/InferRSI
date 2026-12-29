"""Standalone Hunyuan HTTP reproduction. No campaign, pytest or InferRSI imports."""

import argparse
import base64
import copy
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
MODES = ("off", "native", "collective", "level0")
ULYSSES = "vllm_omni/diffusion/attention/parallel/ulysses.py"
PROFILER = "vllm_omni/platforms/npu/profiler.py"


def plan(smoke):
    # Six balanced repetitions within the previous 25-launch budget.
    return MODES if smoke else (MODES + MODES[::-1]) * 3


def prepare(source, target, mode):
    """Instrument only disposable C and D copies. Fail closed on upstream drift."""
    shutil.copytree(source / "vllm_omni", target / "vllm_omni")
    if mode == "collective":
        path = target / ULYSSES
        anchor = "        self._ulysses_a2a_permute = ulysses_a2a_permute"
        # Report actual strategy selection once per process, outside the hot path.
        edits = [(anchor, anchor + """
        if not ulysses_a2a_permute and sp_group.ulysses_world_size == 4:
            if not globals().get("_reported_collective"):
                print(f"native-collective rank={dist.get_rank()}", flush=True)
                globals()["_reported_collective"] = True""")]
    elif mode == "level0":
        path = target / PROFILER
        anchor = "        return torch_npu.profiler.profile(**kwargs)"
        edits = [
            ("profiler_level=torch_npu.profiler.ProfilerLevel.Level1,",
             "profiler_level=torch_npu.profiler.ProfilerLevel.Level0,"),
            ("aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,",
             "aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,"),
            (anchor, """        import torch.distributed as dist
        profiler = torch_npu.profiler.profile(**kwargs)
        print(f"native-level0 rank={dist.get_rank()}", flush=True)
        return profiler"""),
        ]
    else:
        raise ValueError(mode)
    code = path.read_text(encoding="utf-8")
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError(f"Check upstream {mode} implementation")
        code = code.replace(old, new)
    compile(code, path.name, "exec")
    path.write_text(code, encoding="utf-8")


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
    stages = copy.deepcopy(server["stage_overrides"])
    if mode == "collective":
        # Upstream names the default distributed path "nccl" on all platforms.
        stages["0"]["parallel_config"]["ulysses_a2a_backend"] = "nccl"
    return command + ["--stage-overrides", json.dumps(stages)]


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
    receipts = {f"native-{result['mode']} rank={rank}" for rank in range(4)}
    symmetric_memory = False
    with log.open(errors="replace") as stream:
        for line in stream:
            symmetric_memory |= "NPU symmetric memory Ulysses initialized" in line
            seen.update(key for key in signatures if key in line)
            receipts = {key for key in receipts if key not in line}
    result["signals"] = sorted(seen)
    result["segfault"] = bool(seen & {"Segfault encountered", "SIGSEGV"})
    result["shmem_crash"] = (result["segfault"]
                             and "aclshmemi_call_barrier_on_stream_kernel" in seen)
    workers = {p.name.rsplit("_", 3)[0] for p in traces.rglob("*_ascend_pt")
               if p.is_dir() and any(f.is_file() and f.stat().st_size for f in p.rglob("*"))}
    result["raw_workers"] = len(workers)
    result["symmetric_memory_logged"] = symmetric_memory
    if result["mode"] in ("collective", "level0"):
        result["missing_markers"] = sorted(receipts)
    result["transport_conflict"] = result["mode"] == "collective" and symmetric_memory
    result["ok"] = (result["phase"] == "verify" and result["completed"] == 2
                    and not seen and not result.get("missing_markers")
                    and not result["transport_conflict"]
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
        sources = {"off": SOURCE, "native": SOURCE}
        for mode in ("collective", "level0"):
            sources[mode] = Path(tmp) / mode
            prepare(SOURCE, sources[mode], mode)
        for index, mode in enumerate(schedule, 1):
            print(f"[native] {index}/{len(schedule)} {mode} starting", flush=True)
            with tempfile.TemporaryDirectory() as work:
                source = sources[mode]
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
