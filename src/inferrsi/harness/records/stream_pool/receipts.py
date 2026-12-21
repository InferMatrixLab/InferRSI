"""Private identities and delivery history for one synthetic pool.

Synthetic contract data, not a hardware result.
"""

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from ..artifact_primitives import file_lock
from ..atomic_json import durable_write_json
from ..service_io import JSON_SIZE_LIMIT, no_fingerprints, read, safe_path

# Bound references that may recur in many projections of a single input operation.
_MAX_IDENTIFIER_BYTES = 256


def content(record: object) -> str:
    """Compare JSON payloads without equating a Boolean and its integer representation."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identifier(record: dict, field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {field}")
    if field != "root" and len(value.encode("utf-8")) > _MAX_IDENTIFIER_BYTES:
        raise ValueError(f"{field} exceeds {_MAX_IDENTIFIER_BYTES} UTF-8 bytes")
    return value


def sequence(record: dict, field: str) -> int:
    value = record.get(field)
    if type(value) is not int or value < 1:
        raise ValueError(f"Expected a positive integer {field}")
    return value


@dataclass(frozen=True)
class Operation:
    """A synthetic attempt belongs to exactly one slot generation within this pool."""

    slot_id: str
    slot_generation: int
    operation_id: str
    attempt_id: str
    source_revision: str

    @classmethod
    def from_event(cls, event: dict) -> "Operation":
        return cls(
            identifier(event, "slot_id"), sequence(event, "slot_generation"),
            identifier(event, "operation_id"), identifier(event, "attempt_id"),
            identifier(event, "source_revision"),
        )


@dataclass(frozen=True)
class Selection:
    source: Operation
    final_protocol: str

    def reference(self) -> dict:
        """The immutable reservation already retains the full source revision."""
        return {
            "source": {
                "operation_id": self.source.operation_id,
                "attempt_id": self.source.attempt_id,
            },
            "final_protocol": self.final_protocol,
        }


class Receipts:
    """Index deliveries independently of logical stages and attempt completion."""

    def __init__(self) -> None:
        self.deliveries: dict[str, str] = {}
        self.stages: dict[tuple, str] = {}
        self.rejected: dict[tuple, str] = {}

    def accept(self, event: dict, key: tuple, *, bound: bool) -> str | None:
        """Keep premature stages ineligible across delivery retries and later bindings."""
        event_id = identifier(event, "event_id")
        payload = content({k: v for k, v in event.items() if k != "event_id"})
        # A rejected Final attempt must not consume the selection for a fresh attempt.
        identity = (key, event["slot_id"], event["slot_generation"], event["attempt_id"])
        earlier = self.rejected.get(identity)
        if not bound:
            self.rejected.setdefault(identity, payload)
        if event_id in self.deliveries:
            return "duplicate" if self.deliveries[event_id] == payload else "conflict"
        self.deliveries[event_id] = payload
        if earlier is not None:
            return "duplicate" if earlier == payload else "conflict"
        if not bound:
            return "unbound"
        if key in self.stages:
            return "duplicate" if self.stages[key] == payload else "conflict"
        self.stages[key] = payload
        return None


def _check_size(record: dict) -> None:
    """Count the UTF-8 bytes written by durable_write_json, including text-mode newlines."""
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2, allow_nan=False)
    size = len(os.linesep)
    for piece in encoder.iterencode(record):
        size += len(piece.replace("\n", os.linesep).encode("utf-8"))
        if size > JSON_SIZE_LIMIT:
            raise ValueError("Stream pool replay exceeds the JSON size limit")


def _original_projection(script: dict, report: dict) -> dict:
    """Verify an earlier fixture with inline Final sources before extending its history."""
    operations = {
        event["operation_id"]: asdict(Operation.from_event(event))
        for event, outcome in zip(script["events"], report["outcomes"])
        if outcome == "reserved"
    }
    for slot in report["slots"].values():
        slot.pop("cleanup_seq")
    for selection in report["selections"].values():
        selection["source"] = operations[selection["source"]["operation_id"]]
    return report


def _check_history(saved: dict, script: dict, project: Callable[[dict], dict]) -> tuple[int, list]:
    """Verify the committed prefix before trusting its admitted root identities."""
    previous = saved.get("script")
    if not isinstance(previous, dict) or not isinstance(previous.get("events"), list):
        raise ValueError("Invalid stream pool replay")
    count = len(previous["events"])
    prefix = {**script, "events": script["events"][:count]}
    if content(previous) != content(prefix):
        raise ValueError("Cannot replace committed stream pool history")
    expected = project(previous)
    identities = saved.get("root_identities", [])
    if "root_identities" not in saved:
        expected = _original_projection(previous, expected)
    elif (
        not isinstance(identities, list)
        or len(identities) != 2 + expected["outcomes"].count("bound")
    ):
        raise ValueError("Invalid stream pool root identities")
    _check_size(expected)
    if content(saved.get("report")) != content(expected):
        raise ValueError("Inconsistent stream pool projection")
    return count, identities


def commit(
    control: Path, script: dict, project: Callable[[dict], dict],
    check_roots: Callable[[Path, list[str], list], list],
) -> dict:
    """Publish one recoverable prefix of the script and its derived projection."""
    report = project(script)
    roots = [slot["root"] for slot in script["slots"]]
    roots.extend(
        event["root"] for event, outcome in zip(script["events"], report["outcomes"])
        if outcome == "bound"
    )
    # Opening the lock can write a byte. Exclude physical aliases before any such write.
    path = safe_path(control, "replay.json")
    saved = read(path) if path.exists() else None
    count, identities = _check_history(saved, script, project) if saved is not None else (0, [])
    record = {
        "script": script, "report": report,
        "root_identities": check_roots(control, roots, identities),
    }
    no_fingerprints(record)
    _check_size(record)
    control.mkdir(parents=True, exist_ok=True)
    lock = safe_path(control, "replay.lock")
    if lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1):
        raise ValueError("Expected a private stream pool lock")
    with file_lock(lock):
        path = safe_path(control, "replay.json")
        # A competing writer may have advanced the journal during the read-only checks.
        current = read(path) if path.exists() else None
        if content(current) != content(saved):
            raise BlockingIOError("Stream pool history changed during admission")
        if saved is None or count < len(script["events"]):
            durable_write_json(path, record)
    return report
