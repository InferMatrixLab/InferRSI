"""Versioned directory captures keep each worker's timeline on its own clock."""

import io
import re
import tarfile
from decimal import Decimal
from pathlib import PurePosixPath

from ...records.profile_evidence import MAX_PLANNED_RAW_BYTES, DecoderVersion
from .kineto import (
    COMPRESSED_PROFILE_ERRORS,
    _read_events,
    iter_compressed_profile_events,
    trace_summary,
)

MAX_TRACES = 32
_MSPROF_TIMESTAMP = re.compile(r"-?[0-9]{1,18}(?:\.[0-9]{1,9})?")


def _is_pid(value):
    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _extract_distributed_rank(metadata: dict) -> int | None:
    info = metadata.get("distributedInfo")
    rank = info.get("rank") if isinstance(info, dict) else None
    if rank is not None and (type(rank) is not int or rank < 0):
        raise ValueError("invalid distributed trace rank")
    return rank


def _decode_torch_npu(raw, *, version: DecoderVersion, extract_rank: bool):
    """Read CANN Chrome timelines, including lanes identified by process metadata."""
    first_metadata = {"distributedInfo": None} if extract_rank else {}

    def events(metadata=None):
        return iter_compressed_profile_events(raw, metadata={} if metadata is None else metadata)

    hardware = set()
    origin = None
    for event in events(first_metadata):
        if not isinstance(event, dict):
            raise ValueError("invalid Ascend timeline event")
        ts = event.get("ts")
        if (origin is None and event.get("ph") == "X"
                and isinstance(ts, str) and _MSPROF_TIMESTAMP.fullmatch(ts)):
            origin = int(Decimal(ts))
        if event.get("ph") == "M" and event.get("name") == "process_name":
            args = event.get("args")
            label = args.get("name", "") if isinstance(args, dict) else ""
            pid = event.get("pid")
            if (
                str(label).lower().startswith(("ascend hardware", "device hardware"))
                and _is_pid(pid)
            ):
                hardware.add(pid)

    rank = _extract_distributed_rank(first_metadata) if extract_rank else None

    def normalized():
        for event in events():
            if origin is not None and event.get("ph") == "X":
                ts = event.get("ts")
                if isinstance(ts, str) and _MSPROF_TIMESTAMP.fullmatch(ts):
                    event = {**event, "ts": float(Decimal(ts) - origin)}
                elif type(ts) in (int, float) and -1e18 < ts < 1e18:
                    event = {**event, "ts": ts - origin}
            category = str(event.get("cat", "")).lower()
            pid = event.get("pid")
            if category in ("kernel", "ai_core", "aicore", "aicpu", "ai_cpu") or (
                _is_pid(pid) and pid in hardware and event.get("ph") == "X"
            ):
                name = str(event.get("name", "")).lower()
                if name in {"profiling_enable", "profiling_disable", "place_holder_sqe"}:
                    continue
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
    summary["decoder_version"] = version.value
    summary["coverage"].update(rank=rank, clock="ascend_trace_us")
    if origin is not None:
        summary["coverage"]["timestamp_origin_us"] = origin
    return summary


def torch_npu(raw):
    """Frozen torch-npu-trace-v1 decoder (metadata ignored, rank=None)."""
    return _decode_torch_npu(raw, version=DecoderVersion.TORCH_NPU, extract_rank=False)


def torch_npu_v2(raw):
    """torch-npu-trace-v2 decoder attributing explicit in-trace distributedInfo.rank."""
    return _decode_torch_npu(raw, version=DecoderVersion.TORCH_NPU_V2, extract_rank=True)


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
    except (tarfile.TarError, *COMPRESSED_PROFILE_ERRORS) as error:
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


def torch_npu_directory(raw):
    return _directory(raw, DecoderVersion.TORCH_NPU_DIRECTORY, torch_npu)


def torch_npu_directory_v2(raw):
    return _directory(raw, DecoderVersion.TORCH_NPU_DIRECTORY_V2, torch_npu_v2)
