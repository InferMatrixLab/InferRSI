"""Instrumentation installed only in the diagnostic's temporary Omni source copy."""

import json
import os
import time
from functools import wraps
from pathlib import Path

_phase = "init"


def settings():
    return json.loads(Path(__file__).with_name("probe.json").read_bytes())


def pytest_runtest_call(item):
    # A/D have no HTTP profile control. Replay the same one-request warmup as B/C.
    import pytest

    if settings().get("mode") == "worker":
        Path(os.environ["ASCEND_WORK_PATH"]).mkdir(exist_ok=True)
    original = item.module.run_benchmark

    def replay(*, args, **kwargs):
        warmup = list(args)
        warmup[warmup.index("--num-prompts") + 1] = "1"
        reports = Path(os.environ["BENCHMARK_DIR"]).with_name("profile-warmup")
        reports.mkdir()
        with pytest.MonkeyPatch.context() as env:
            env.setenv("BENCHMARK_DIR", str(reports))
            result = original(args=warmup, **{**kwargs, "num_prompt": 1, "num_warmups": 0})
        if result["completed"] != 1:
            raise RuntimeError("Warmup failed")
        Path(settings()["marker"]).touch()
        return original(args=args, **kwargs)

    item.module.run_benchmark = replay
    item.addfinalizer(lambda: setattr(item.module, "run_benchmark", original))


def install(worker):
    import torch

    config = settings()
    mode = config["mode"]
    marker = Path(config["marker"])
    profile = worker.profile

    def log(self, event):
        path = Path(config["output"]) / f"{mode}-rank{self.rank}.jsonl"
        info = dict(event=event, ts=time.time(), pid=os.getpid(), rank=self.rank,
                    device=torch.npu.current_device(), stream=torch.npu.current_stream().stream_id)
        with path.open("a", encoding="utf-8") as handle:
            print(json.dumps(info), file=handle)

    @wraps(profile)
    def control(self, is_start=True, *args, **kwargs):
        action = "start" if is_start else "stop"
        log(self, action + ".enter")
        if mode == "sync":
            torch.npu.synchronize()
            log(self, action + ".pre_sync")
        result = profile(self, is_start, *args, **kwargs)
        if mode == "sync":
            log(self, action + ".post_sync_enter")
            torch.npu.synchronize()
        self._diag_active = is_start
        log(self, action + ".done")
        return result

    def wrap(execute):
        @wraps(execute)
        def run(self, *args, **kwargs):
            global _phase
            if getattr(self, "_diag_inside", False):
                return execute(self, *args, **kwargs)
            self._diag_inside = True
            try:
                measured = (marker.exists() if mode in ("off", "worker")
                            else getattr(self, "_diag_active", False))
                index = getattr(self, "_diag_requests", 0)
                label = f"request{index}" if measured else "warmup"
                if measured and mode == "worker" and index == 0:
                    self.profile(True, profiler_kwargs={"on_trace_ready": None})
                _phase = label
                log(self, label + ".enter")
                result = execute(self, *args, **kwargs)
                log(self, label + ".done")
                if measured:
                    self._diag_requests = index + 1
                    if mode == "worker" and index + 1 == config["requests"]:
                        self.profile(False)
                return result
            finally:
                self._diag_inside = False

        return run

    worker.profile = control
    for name in ("execute_model", "execute_model_batch"):
        setattr(worker, name, wrap(getattr(worker, name)))


def instrument_fence(workspace):
    config = settings()
    original = workspace._fence

    @wraps(original)
    def fence(self):
        count = getattr(self, "_diag_count", 0)
        self._diag_count = count + 1
        # Bound logging on the hot path. Never read npu_stream (it drains the task queue).
        if getattr(self, "_diag_phase", None) != _phase or count % 256 == 0:
            self._diag_phase = _phase
            path = Path(config["output"]) / f"{config['mode']}-rank{self.rank}.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                print(json.dumps(dict(event="fence", phase=_phase, ts=time.time(),
                                      count=count,
                                      stream=self.stream.stream_id, capacity=self.capacity_bytes,
                                      pid=os.getpid(), rank=self.rank)), file=handle)
        return original(self)

    workspace._fence = fence
