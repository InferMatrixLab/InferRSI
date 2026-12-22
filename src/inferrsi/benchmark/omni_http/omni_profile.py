"""Bracket diagnostic upstream benchmark requests with the Omni profiler API."""

import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

import pytest


def pytest_addoption(parser):
    parser.addoption("--inferrsi-profile-stage", action="append", type=int, default=[])


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    module = getattr(item, "module", None)
    if module is None or not hasattr(module, "run_benchmark"):
        return
    original = module.run_benchmark
    stages = item.config.getoption("--inferrsi-profile-stage")

    def replay(stage, args, kwargs):
        try:
            host = args[args.index("--host") + 1]
            port = int(args[args.index("--port") + 1])
        except (IndexError, ValueError) as error:
            raise ValueError("The profiler requires --host and a valid --port") from error
        if host not in {"127.0.0.1", "localhost"} or not 0 < port < 65536:
            raise ValueError("The profiler requires a local benchmark service")

        body = json.dumps({"stages": [stage]} if stage is not None else {}).encode()

        def control(action, timeout):
            request = Request(f"http://{host}:{port}/{action}_profile", data=body, method="POST",
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"Omni profiler {action} returned {response.status}")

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
        traces = Path(os.environ["INFERRSI_OMNI_RECEIPTS"]) / "traces"
        for stage in stages:
            label = f"stage-{stage}"
            directory = reports / label
            directory.mkdir(exist_ok=True)
            print(f"[omni-profile] Starting {label}", flush=True)
            with pytest.MonkeyPatch.context() as env:
                env.setenv("BENCHMARK_DIR", str(directory))
                result = replay(stage, list(args), kwargs)
            files = sum(1 for _ in (traces / label).rglob("kernel_details.csv"))
            print(f"[omni-profile] Stopped {label}, kernel_details.csv files={files}", flush=True)
        # Upstream expects one result. The parent validates every replay's report.
        return result

    module.run_benchmark = capture
    item.addfinalizer(lambda: setattr(module, "run_benchmark", original))


class KernelTimingError(ValueError):
    """The profiler did not produce usable kernel timing evidence."""


def read_kernels(directory, stages=()):
    for log in (directory / "pytest.log", directory / "server.log"):
        if not log.is_file() or log.is_symlink():
            continue
        with log.open(encoding="utf-8", errors="replace") as stream:
            if any("profiler.py:" in line and "Task [KernelViewParser] run failed" in line
                   for line in stream):
                raise KernelTimingError("KernelViewParser failed")
    traces = directory / "traces"
    roots = [traces / f"stage-{stage}" for stage in stages] or [traces]
    durations = Counter()
    counts = Counter()
    for root in roots:
        times, calls = _read_trace(root)
        if not any(times.values()):
            raise KernelTimingError(f"No positive Ascend kernel timings in {root.name}")
        durations.update(times)
        counts.update(calls)
    return durations, counts


def _read_trace(root):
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
