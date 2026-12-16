"""Assemble optional Harness capabilities only inside the task's GPU subprocess."""

import runpy
import sys
from pathlib import Path


def _worker_tools():
    from inferrsi.harness.executor.variant_box import activate
    from inferrsi.harness.profiler.inproc import capture_summary

    return activate, capture_summary


if __name__ == "__main__":
    entry = str(Path(sys.argv[1]).resolve())
    sys.argv = [entry, *sys.argv[2:]]
    sys.path.insert(0, str(Path(entry).parent))
    runpy.run_path(entry, run_name="__main__", init_globals={"worker_tools": _worker_tools})
