"""Bracket diagnostic upstream benchmark requests with the Omni profiler API."""

import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

import pytest


def pytest_addoption(parser):
    parser.addoption("--inferrsi-offline-profile", action="store_true")
    parser.addoption("--inferrsi-npu-level0", action="store_true")
    parser.addoption("--inferrsi-warmup-before-profile", action="store_true")
    parser.addoption("--inferrsi-profile-stage", action="append", type=int, default=[])


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    module = getattr(item, "module", None)
    if module is None or not hasattr(module, "run_benchmark"):
        return
    original = module.run_benchmark
    stages = item.config.getoption("--inferrsi-profile-stage")
    offline = bool(stages) or item.config.getoption("--inferrsi-offline-profile")

    def replay(stage, args, kwargs):
        try:
            host = args[args.index("--host") + 1]
            port = int(args[args.index("--port") + 1])
        except (IndexError, ValueError) as error:
            raise ValueError("The profiler requires --host and a valid --port") from error
        if host not in {"127.0.0.1", "localhost"} or not 0 < port < 65536:
            raise ValueError("The profiler requires a local benchmark service")

        def control(action, timeout):
            options = {"stages": [stage]} if stage is not None else {}
            if action == "start" and offline:
                # Inline analysis blocks the first worker's stop RPC while
                # the other replicas are still recording on the same stage.
                options["profiler_kwargs"] = {"on_trace_ready": None}
                if stage is None and item.config.getoption("--inferrsi-npu-level0"):
                    # Avoid Level1 kernel metadata collection on the 910 SHMEM barrier.
                    options["profiler_kwargs"]["experimental_config"] = None
                    print("[omni-profile] Requesting NPU Level0 for SHMEM", flush=True)
            body = json.dumps(options).encode()
            request = Request(f"http://{host}:{port}/{action}_profile", data=body, method="POST",
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"Omni profiler {action} returned {response.status}")

        if stage is None and item.config.getoption("--inferrsi-warmup-before-profile"):
            # Initialize symmetric memory on the same workers before tracing SHMEM barriers.
            warmup_args = list(args)
            warmup_args[warmup_args.index("--num-prompts") + 1] = "1"
            reports = Path(os.environ["BENCHMARK_DIR"]).with_name("profile-warmup")
            reports.mkdir(exist_ok=True)
            print("[omni-profile] Warming up one request before capture", flush=True)
            with pytest.MonkeyPatch.context() as env:
                env.setenv("BENCHMARK_DIR", str(reports))
                result = original(args=warmup_args, **{**kwargs, "num_prompt": 1, "num_warmups": 0})
            if result["completed"] != 1:
                raise RuntimeError("Omni profile warmup request failed")

        control("start", 60)
        try:
            result = original(args=args, **kwargs)
        except BaseException as benchmark_error:
            try:
                control("stop", 900)
            except Exception as stop_error:
                raise benchmark_error from stop_error
            raise
        control("stop", 900)
        return result

    def capture(*, args, **kwargs):
        if not stages:
            return replay(None, args, kwargs)
        # Stages can share a device. Separate trace directories alone do not
        # prevent concurrent device collectors from losing NPU task events.
        reports = Path(os.environ["BENCHMARK_DIR"])
        traces = Path(os.environ["ASCEND_WORK_PATH"])
        raw = traces / "profiling_data"
        for stage in stages:
            label = f"stage-{stage}"
            if raw.is_symlink() or (raw.exists() and any(raw.iterdir())):
                raise RuntimeError(f"Unexpected pending trace data before {label}")
            directory = reports / label
            directory.mkdir(exist_ok=True)
            print(f"[omni-profile] Starting {label}", flush=True)
            with pytest.MonkeyPatch.context() as env:
                env.setenv("BENCHMARK_DIR", str(directory))
                result = replay(stage, list(args), kwargs)
            if raw.is_symlink() or not raw.is_dir():
                raise RuntimeError(f"No raw profiler output for {label}")
            target = traces / label
            if target.is_symlink():
                raise RuntimeError(f"Invalid trace destination for {label}")
            target.mkdir(exist_ok=True)
            raw.rename(target / "raw")
            workers = len(list((target / "raw").glob("*_ascend_pt")))
            print(f"[omni-profile] Stopped {label}, raw workers={workers}", flush=True)
        # Upstream expects one result. The parent validates every replay's report.
        return result

    module.run_benchmark = capture
    item.addfinalizer(lambda: setattr(module, "run_benchmark", original))


class KernelTimingError(ValueError):
    """The profiler did not produce usable kernel timing evidence."""


def _parser_errors(worker, label, log):
    # analyse() can report parser failures without returning a nonzero status.
    # Relay bounded excerpts via the existing redacted profile log collector.
    remaining = 8192
    failed = False
    for path in [worker / "parser.log", *sorted((worker / "logs").glob("*.log"))]:
        if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
                or not path.resolve().is_relative_to(worker.resolve())):
            continue
        with path.open(encoding="utf-8", errors="replace") as stream:
            context = 0
            for line in stream:
                if "Task [" in line and "Parser] run failed" in line:
                    failed = True
                if any(word in line.lower() for word in ("error", "failed", "traceback")):
                    context = 6
                if context and remaining > 0:
                    detail = line.strip()[:min(remaining, 1024)]
                    print(f"[omni-profile] {label} {detail}", file=log)
                    remaining -= len(detail) + 1
                    context -= 1
    return failed


def _analyse_worker(worker, label, log, deadline):
    timeout = None if deadline is None else deadline - time.monotonic()
    if timeout is not None and timeout <= 0:
        raise TimeoutError("Profiling deadline expired before offline analysis")
    print(f"[omni-profile] Parsing {label}", file=log, flush=True)
    output = worker / "ASCEND_PROFILER_OUTPUT"
    if output.exists() or output.is_symlink() or (worker / ".aclprof_incomplete").exists():
        raise KernelTimingError(f"Expected a fresh, complete raw trace for {label}")
    try:
        with (worker / "parser.log").open("xb") as stream:
            subprocess.run(
                [sys.executable, "-I", "-c",
                 "import sys; from torch_npu.profiler.profiler import analyse; "
                 "analyse(sys.argv[1], max_process_number=1)", str(worker)],
                cwd=worker, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=timeout,
            )
    finally:
        failed = _parser_errors(worker, label, log)
    csv_path = output / "kernel_details.csv"
    if failed or output.is_symlink() or csv_path.is_symlink() or not csv_path.is_file():
        raise KernelTimingError(f"Offline kernel analysis failed for {label}")
    return output


def _stage_workers(traces, stages, replicas):
    for stage in stages:
        label = f"stage-{stage}"
        raw = traces / label / "raw"
        yield from _raw_workers(traces, raw.glob("*_ascend_pt"), label, replicas.get(str(stage), 1))


def _raw_workers(traces, paths, label, expected):
    workers = sorted(paths)
    if len(workers) != expected:
        raise KernelTimingError(f"{label} expected {expected} workers, found {len(workers)}")
    processes = set()
    for index, worker in enumerate(workers):
        if (not worker.is_dir() or worker.is_symlink()
                or not worker.resolve().is_relative_to(traces.resolve())):
            raise KernelTimingError(f"Invalid raw trace for {label}")
        # torch_npu names captures <host>_<pid>_<timestamp>_ascend_pt.
        process = worker.name.rsplit("_", 3)[0]
        if process in processes:
            raise KernelTimingError(f"Duplicate worker capture for {label}")
        processes.add(process)
        yield f"{label} worker-{index}", worker


def read_kernels(directory, profile, deadline):
    for log in (directory / "pytest.log", directory / "server.log"):
        if not log.is_file() or log.is_symlink():
            continue
        with log.open(encoding="utf-8", errors="replace") as stream:
            if any("profiler.py:" in line and "Task [KernelViewParser] run failed" in line
                   for line in stream):
                raise KernelTimingError("KernelViewParser failed")
    traces = directory / "traces"
    stages = profile.get("stages")
    if stages:
        workers = _stage_workers(traces, stages, profile.get("replicas", {}))
    elif "offline_workers" in profile:
        workers = _raw_workers(traces, traces.rglob("*_ascend_pt"), "engine",
                               profile["offline_workers"])
    else:
        return _read_trace(traces, traces.name)
    # The upstream pytest process and model workers have exited. Parse one
    # process at a time, then require kernel evidence from every replica.
    durations = Counter()
    counts = Counter()
    log_path = directory / "pytest.log"
    if log_path.is_symlink() or not log_path.is_file() or log_path.stat().st_nlink != 1:
        raise KernelTimingError("Invalid profile log")
    with log_path.open("a", encoding="utf-8") as log:
        for label, worker in workers:
            output = _analyse_worker(worker, label, log, deadline)
            times, calls = _read_trace(output, label)
            print(f"[omni-profile] Parsed {label}, kernels={sum(calls.values())}", file=log)
            durations.update(times)
            counts.update(calls)
    return durations, counts


def _read_trace(root, label):
    durations = Counter()
    counts = Counter()
    for trace in sorted(root.rglob("kernel_details.csv")):
        with trace.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = (row.get("Name") or "").strip()
                try:
                    duration = float(row.get("Duration(us)") or "nan")
                except ValueError as exc:
                    raise KernelTimingError("Invalid kernel timing") from exc
                if not name or not math.isfinite(duration) or duration < 0:
                    raise KernelTimingError("Invalid kernel timing")
                durations[name] += duration
                counts[name] += 1
    if not any(durations.values()):
        raise KernelTimingError(f"No positive Ascend kernel timings in {label}")
    return durations, counts


def kernel_summary(cases):
    def top(durations, counts):
        return [
            {"name": name, "count": counts[name], "total_us": value}
            for name, value in durations.most_common(30)
        ]

    durations = Counter()
    counts = Counter()
    for times, calls in cases.values():
        durations.update(times)
        counts.update(calls)
    return {
        "scope": "diagnostic only; summed kernel durations can overlap",
        "kernels": top(durations, counts),
        "scenarios": {name: top(*data) for name, data in cases.items()},
    }
