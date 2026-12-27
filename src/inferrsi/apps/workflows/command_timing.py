"""Private, bounded CLI timing receipts. Rendering never commits observations."""

import json
import math
import os
import re
import time
import uuid
from pathlib import Path

from ...harness.records.evidence import bounded_record_bytes
from ...harness.records.service_io import JSON_SIZE_LIMIT
from ..storage._staging import staged
from ..storage.artifacts import file_lock
from ..views import task_profile

FILENAME = "command-timing.json"
LOCK = ".command-timing.lock"
TRACE_PRODUCER = "inferrsi.session-trace.v1"
_KIND = "inferrsi.command-timing"
_PROCESS = uuid.uuid4().hex


def _clock_domain():
    """Limit cross-process comparisons to one Linux boot and time namespace."""
    try:
        if time.get_clock_info("perf_counter").implementation == "clock_gettime(CLOCK_MONOTONIC)":
            boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
            namespace = Path("/proc/self/ns/time").stat().st_ino
            return f"linux:{uuid.UUID(boot).hex}:{namespace}"
    except (OSError, ValueError):
        pass
    # A process can compare its own perf_counter readings. A new CLI cannot.
    return f"process:{_PROCESS}:{os.getpid()}"


def _read(root, name, limit):
    raw, status = bounded_record_bytes(root, name, limit)
    if status == "file_absent":
        return None
    doc = json.loads(raw) if raw is not None else None
    if not isinstance(doc, dict):
        raise ValueError("Invalid command timing input")
    return doc


def _session(root):
    manifest = _read(root, "campaign.json", JSON_SIZE_LIMIT)
    state = _read(root, "state.json", JSON_SIZE_LIMIT)
    if not manifest or not state or manifest.get("managed_optimization") is not True:
        raise ValueError("Expected a managed session")
    campaign, started = manifest["campaign_id"], state["started_at"]
    if (not isinstance(campaign, str) or not campaign or type(started) not in (float, int)
            or not math.isfinite(started)
            or manifest.get("plan_digest") != state.get("plan_digest")):
        raise ValueError("Invalid command timing session")
    # Service-reuse records have no file fingerprints. Compare their fields by value.
    binding = {"campaign_id": campaign, "started_at": started}
    if "plan_digest" in state:
        binding["plan_digest"] = state["plan_digest"]
    return binding


def _legacy(root, campaign):
    """Legacy display names cannot prove session ownership or clock continuity."""
    previous = _read(root, "trace/trace.json", 32 * 1024 * 1024)
    if previous is None:
        return None
    version = previous.get("schema_version")
    if (previous.get("generator") != TRACE_PRODUCER or previous.get("campaign_id") != campaign
            or type(version) is not int or version not in (1, 2) or "timing_source" in previous):
        raise ValueError("Unrecognized legacy timing source")
    history = previous.get("history")
    if history is None:
        return None
    task_profile.validate_history(history)
    return {"source": f"trace_v{version}", "history": history}


def _load(root, binding):
    receipt = _read(root, FILENAME, 256 * 1024)
    if receipt is None:
        return None
    fields = {"schema_version", "kind", "session", "segments", "unverified_legacy"}
    if (receipt.keys() != fields or receipt["kind"] != _KIND
            or type(receipt["schema_version"]) is not int
            or receipt["schema_version"] != 1 or receipt["session"] != binding
            or not isinstance(receipt["segments"], list)
            or not receipt["segments"]):
        raise ValueError("Invalid or foreign command timing receipt")
    count = 0
    legacy = receipt["unverified_legacy"]
    if legacy is not None:
        if (not isinstance(legacy, dict) or legacy.keys() != {"source", "history"}
                or legacy["source"] not in ("trace_v1", "trace_v2")):
            raise ValueError("Invalid legacy interval")
        task_profile.validate_history(legacy["history"])
        count = len(legacy["history"]["operations"])
    for segment in receipt["segments"]:
        if (not isinstance(segment, dict) or segment.keys() != {"clock", "history"}
                or not isinstance(segment["clock"], str)
                or not re.fullmatch(r"(linux|process):[0-9a-f]{32}:[0-9]+", segment["clock"])):
            raise ValueError("Invalid command clock")
        task_profile.validate_history(segment["history"])
        count += len(segment["history"]["operations"])
    if count > task_profile.MAX_OPERATIONS:
        raise ValueError("Excess command history")
    return receipt["segments"], legacy


def read(root):
    """Read a single snapshot without migrating a view or repairing a damaged receipt."""
    binding = _session(root)
    saved = _load(root, binding)
    return ([], _legacy(root, binding["campaign_id"])) if saved is None else saved


def record(root, action, start_ns, end_ns):
    """Commit once before publishing. No session or view lock is held here."""
    binding = _session(root)
    clock = _clock_domain()
    lock = root / LOCK
    marker, status = bounded_record_bytes(root, LOCK, 1)
    if status != "file_absent" and marker != b"0":
        raise ValueError("Unsafe command timing lock")
    with file_lock(lock):
        saved = _load(root, binding)
        gap = None
        if saved is None:
            segments = []
            try:
                legacy = _legacy(root, binding["campaign_id"])
            except (OSError, ValueError, TypeError, RecursionError):
                # A broken view must not prevent the first independent measurement.
                legacy, gap = None, "invalid_history"
        else:
            segments, legacy = saved
        last = segments[-1] if segments else None
        history = last["history"] if last and last["clock"] == clock else None
        updated = task_profile.append_history(
            history, action=action, start_ns=start_ns, end_ns=end_ns,
        )
        # Clock resets, overlaps and unrepresentable offsets start a separate time base.
        if history and len(updated["operations"]) > 1:
            last["history"] = updated
        else:
            updated["gap"] = "clock_discontinuity" if segments else gap
            segments.append({"clock": clock, "history": updated})
        # Drop older unverified history first. At most one new interval was added.
        count = sum(len(s["history"]["operations"]) for s in segments)
        if legacy and count + len(legacy["history"]["operations"]) > task_profile.MAX_OPERATIONS:
            legacy["history"]["operations"].pop(0)
            legacy["history"]["gap"] = "history_limit"
            if not legacy["history"]["operations"]:
                legacy = None
        elif count > task_profile.MAX_OPERATIONS:
            first = segments[0]["history"]["operations"]
            first.pop(0)
            if not first:
                segments.pop(0)
            segments[0]["history"]["gap"] = "history_limit"
        receipt = {"schema_version": 1, "kind": _KIND, "session": binding,
                   "segments": segments, "unverified_legacy": legacy}
        with staged(root / FILENAME, ".timing-", "w", encoding="utf-8") as stream:
            json.dump(receipt, stream, allow_nan=False)
