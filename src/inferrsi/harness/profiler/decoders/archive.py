"""Versioned directory captures keep each worker's timeline on its own clock."""

import io
import tarfile
from pathlib import PurePosixPath

from ...records.profile_evidence import MAX_PLANNED_RAW_BYTES, DecoderVersion
from ...records.profile_timeline import iter_profile_events
from .kineto import _read_events, trace_summary

MAX_TRACES = 32


def torch_npu(raw):
    """Read CANN Chrome timelines, including lanes identified by process metadata."""

    def events():
        return iter_profile_events(raw, raw.startswith(b"\x1f\x8b"), metadata={})

    hardware = set()
    for event in events():
        if not isinstance(event, dict):
            raise ValueError("invalid Ascend timeline event")
        if event.get("ph") == "M" and event.get("name") == "process_name":
            label = event.get("args", {}).get("name", "")
            if str(label).lower().startswith(("ascend hardware", "device hardware")):
                hardware.add(event.get("pid"))

    def normalized():
        for event in events():
            category = str(event.get("cat", "")).lower()
            if category in ("kernel", "ai_core", "aicore", "aicpu", "ai_cpu") or (
                event.get("pid") in hardware and event.get("ph") == "X"
            ):
                name = str(event.get("name", "")).lower()
                category = (
                    "communication"
                    if "hccl" in name
                    else "gpu_memcpy"
                    if "memcpy" in name
                    else "kernel"
                )
            elif category in ("operator", "cpu_op"):
                category = "cpu_op"
            yield {**event, "cat": category}

    summary = _read_events(normalized())
    summary["decoder_version"] = DecoderVersion.TORCH_NPU.value
    summary["coverage"].update(rank=None, clock="ascend_trace_us")
    return summary


def _directory(raw, version, decoder):
    if len(raw) > MAX_PLANNED_RAW_BYTES:
        raise ValueError("oversized profile archive")
    traces = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or path.is_absolute()
                    or ".." in path.parts
                    or path.as_posix() != member.name
                    or "\\" in member.name
                    or not member.name.endswith((".json", ".json.gz"))
                    or member.name in traces
                    or len(traces) >= MAX_TRACES
                    or len(member.name) > 256
                    or not 0 < member.size <= len(raw)
                ):
                    raise ValueError("invalid profile archive member")
                with archive.extractfile(member) as stream:
                    traces[member.name] = decoder(stream.read(member.size))
    except (tarfile.TarError, EOFError) as error:
        raise ValueError("malformed profile archive") from error
    if not traces:
        raise ValueError("empty profile archive")
    return {
        "decoder_version": version.value,
        "traces": [{"member": name, "summary": traces[name]} for name in sorted(traces)],
        "coverage": {"clock": "independent_trace_clocks", "trace_count": len(traces)},
    }


def kineto_directory(raw):
    return _directory(raw, DecoderVersion.KINETO_DIRECTORY, trace_summary)


def msprof(raw):
    return _directory(raw, DecoderVersion.MSPROF, torch_npu)
