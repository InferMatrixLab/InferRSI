"""Read-only signals from the Qwen Image NPU HTTP protocol. Never used for scoring."""

import re
from statistics import median

TASK = "vllm-omni-qwen-image-npu"
_TIMING = re.compile(rb"\[OmniTiming\] req=\S+ total=[0-9.]+s engine=([0-9]+(?:\.[0-9]+)?)s ")


def engine_median(log: bytes | None, measurement: dict) -> float | None:
    """Optional, rounded log estimates. Ambiguous counts cannot identify warmups."""
    if not log:
        return None
    samples = _TIMING.findall(log)
    warmups = measurement["warmups"]
    if (len(samples) != log.count(b"[OmniTiming]")
            or len(samples) != warmups + measurement["requests"]):
        return None
    values = [float(x) for x in samples[warmups:]]
    return median(values) if all(0 < x < float("inf") for x in values) else None


def _workload(load, spec, summary):
    protocol = load("protocol.json")
    protocol.pop("visible_devices", None)
    server = load("server.json")
    cmd = server["command"]
    if (server["commit"] != spec["revision"]
            or server["import"] != server["checkout"] + "/vllm_omni/__init__.py"
            or not cmd[9].isdigit()):
        raise ValueError("Unexpected performance server")
    manifest = load("manifest.json")
    if not isinstance(manifest, list) or len(manifest) != spec["measurement"]["requests"]:
        raise ValueError("Incomplete performance image set")
    images = [(row["size"], row["mode"], row["seed"]) for row in manifest]
    return protocol, cmd[1:9], cmd[10:], images, summary["png_level"], summary["output_compression"]


def provisional_http(load, spec: dict, baseline) -> tuple[float, float]:
    """Match the timed workload to the frozen reference validated by inspect_ci."""
    reference = baseline("summary.json")
    summary = load("summary.json")
    if _workload(load, spec, summary) != _workload(baseline, spec, reference):
        raise ValueError("Performance workload differs from the reference")
    raw = load("prompts.json")
    warm = load("warmup.json")
    measurement = spec["measurement"]
    count = measurement["requests"]
    if (summary["latency_median_s"] != raw["latency_median"]
            or summary["model"] != spec["model"]):
        raise ValueError("Performance data does not match the assignment")
    for row, size in ((summary, count), (raw, count), (warm, measurement["warmups"])):
        if row["completed_requests"] != size or row["failed_requests"] != 0:
            raise ValueError("Incomplete performance data")
    for row in (raw, warm):
        if (row["endpoint"] != "/v1/images/generations" or row["task"] != "t2i"
                or row["model"] != spec["model"]):
            raise ValueError("Different HTTP workload")
    return reference["latency_median_s"], summary["latency_median_s"]
