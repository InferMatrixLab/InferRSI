"""Assemble optional Harness capabilities only inside the task's GPU subprocess."""

import runpy
import sys
from pathlib import Path


def _worker_tools():
    from types import SimpleNamespace

    from inferrsi.harness.analyzer.roofline import calibrate_cuda, estimate_roofline
    from inferrsi.harness.evaluator.block import block_bench, fast_gate
    from inferrsi.harness.executor.gpu_queue import serve_jobs
    from inferrsi.harness.executor.variant_box import activate
    from inferrsi.harness.manager.resident import ResidentStudy, paired_sweep
    from inferrsi.harness.profiler.inproc import capture_summary

    return SimpleNamespace(
        activate=activate,
        capture=capture_summary,
        serve_jobs=serve_jobs,
        study=ResidentStudy,
        calibrate=calibrate_cuda,
        roofline=estimate_roofline,
        paired_sweep=paired_sweep,
        block_bench=block_bench,
        fast_gate=fast_gate,
    )


if __name__ == "__main__":
    entry = str(Path(sys.argv[1]).resolve())
    sys.argv = [entry, *sys.argv[2:]]
    sys.path.insert(0, str(Path(entry).parent))
    runpy.run_path(entry, run_name="__main__", init_globals={"worker_tools": _worker_tools})
