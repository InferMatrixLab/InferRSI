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


def provisional_http(load, spec: dict, reference: dict) -> float:
    """Require the completed timed workload, consistent with the frozen reference."""
    summary = load("summary.json")
    raw = load("prompts.json")
    warm = load("warmup.json")
    protocol = load("protocol.json")
    manifest = load("manifest.json")
    for doc in (protocol, reference):
        doc.pop("visible_devices", None)
    measurement = spec["measurement"]
    count = measurement["requests"]
    if (protocol != reference or not isinstance(manifest, list) or len(manifest) != count
            or summary["latency_median_s"] != raw["latency_median"]
            or summary["model"] != spec["model"]):
        raise ValueError("Performance data does not match the assignment")
    for row, size in ((summary, count), (raw, count), (warm, measurement["warmups"])):
        if row["completed_requests"] != size or row["failed_requests"] != 0:
            raise ValueError("Incomplete performance data")
    for row in (raw, warm):
        if (row["endpoint"] != "/v1/images/generations" or row["task"] != "t2i"
                or row["model"] != spec["model"]):
            raise ValueError("Different HTTP workload")
    return summary["latency_median_s"]
