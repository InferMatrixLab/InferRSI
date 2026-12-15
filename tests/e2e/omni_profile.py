"""Bracket diagnostic upstream benchmark requests with the Omni profiler API."""

import csv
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


def kernel_summary(directory):
    durations = Counter()
    counts = Counter()
    for trace in sorted(directory.glob("*/traces/**/kernel_details.csv")):
        with trace.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["Name"]
                durations[name] += float(row["Duration(us)"])
                counts[name] += 1
    if not durations:
        raise ValueError("Diagnostic profiling produced no Ascend kernel timings")
    return {
        "scope": "diagnostic only; summed kernel durations can overlap",
        "kernels": [
            {"name": name, "count": counts[name], "total_us": value}
            for name, value in durations.most_common(30)
        ],
    }
