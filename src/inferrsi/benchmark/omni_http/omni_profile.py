"""Bracket diagnostic upstream benchmark requests with the Omni profiler API."""

import csv
import math
from collections import Counter
from urllib.request import Request, urlopen

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    module = getattr(item, "module", None)
    if module is None or not hasattr(module, "run_benchmark"):
        return
    original = module.run_benchmark

    def capture(*, args, **kwargs):
        try:
            host = args[args.index("--host") + 1]
            port = int(args[args.index("--port") + 1])
        except (IndexError, ValueError) as error:
            raise ValueError("The profiler requires --host and a valid --port") from error
        if host not in {"127.0.0.1", "localhost"} or not 0 < port < 65536:
            raise ValueError("The profiler requires a local benchmark service")

        def control(action, timeout):
            request = Request(f"http://{host}:{port}/{action}_profile", data=b"{}", method="POST",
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

    module.run_benchmark = capture
    item.addfinalizer(lambda: setattr(module, "run_benchmark", original))


class KernelTimingError(ValueError):
    """The profiler did not produce usable kernel timing evidence."""


def read_kernels(directory, stages=()):
    log = directory / "pytest.log"
    if log.is_file():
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
