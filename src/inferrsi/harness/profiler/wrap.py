"""Compose the optional installed host capture driver for an owned restart."""

from importlib.metadata import entry_points

from ..records.optimization_log import read_regular
from .capture import collect_traces, remaining


class WrapCapture:
    def __init__(self, plan, directory, binding, deadline):
        factories = entry_points(group="inferrsi.host_profilers", name="wrap")
        if len(factories) != 1:
            raise ValueError("install InferRSI with its host profiler entry point")
        self.host = next(iter(factories)).load()(
            plan.backend, plan.decoder.value, directory / "vendor-profile", binding["run_id"]
        )
        self.plan = plan
        self.deadline = deadline

    def start(self):
        self.host.signal("start", remaining(self.deadline))

    def stop(self, workload, finish):
        self.host.signal("stop", remaining(self.deadline))
        if workload is not None:
            return finish(None)  # The vendor export becomes available after service exit.

    def export(self):
        path, pattern = self.host.export(remaining(self.deadline))
        if pattern:
            return collect_traces(path, self.plan.limit, archive=True, pattern=pattern)
        raw = read_regular(path, self.plan.limit)
        if not 0 < len(raw) <= self.plan.limit:
            raise ValueError("wrapped export exceeds frozen raw limit")
        return raw
