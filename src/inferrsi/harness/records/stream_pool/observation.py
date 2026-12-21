"""Validate the local source of a single-stage settlement without acquiring session locks."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path

from .. import service_io
from .receipts import content, identifier, sequence

# Bound both retained payloads and metadata. A per-file ceiling alone permits an
# arbitrarily large snapshot of small records, even while the writer is stopped.
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_ENTRIES = 65536
_ACTIVITY_RECORDS = ("state.json", "zygote/campaign-owner.json", "zygote/cleanup-receipt.json")


class ObservationError(ValueError):
    """A local failure whose public description is independent of exception text and paths."""

    def __init__(self, kind: str, field: str, reason: str) -> None:
        super().__init__(reason)
        self.kind = kind
        self.field = field


def gap(field: str, kind: str, reason: str, source: str) -> dict:
    return {"field": field, "reason_kind": kind, "reason": reason, "source": source}


def root_id(root: Path) -> str:
    """Bind the pool's local session identity to the directory, not its spelling or label."""
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino:
        raise ObservationError("unsafe", "root", "unusable_session_directory")
    return f"{info.st_dev}:{info.st_ino}"


def _entries(directory: Path) -> Iterator[Path]:
    """Stream names so that even a flat directory remains subject to the entry limit."""
    with os.scandir(directory) as entries:
        for entry in entries:
            yield Path(entry.path)


def _check_activity_members(path: Path, data: bytes) -> None:
    """Detect ambiguous activity evidence before native decoding collapses duplicate keys."""
    def unique(pairs: list[tuple[str, object]]) -> dict:
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ObservationError("invalid", path.as_posix(), "duplicate_json_member")
        return record

    json.loads(data.decode("utf-8"), object_pairs_hook=unique)


def _verify_activity_paths(root: Path, entries: dict[str, os.stat_result]) -> None:
    """Match each native lookup to the exact directory entry whose bytes were checked."""
    for name in _ACTIVITY_RECORDS:
        try:
            actual = (root / name).lstat()
        except FileNotFoundError:
            if name in entries:
                raise ObservationError("pending", name, "changed_during_observation") from None
            continue
        if name not in entries:
            raise ObservationError("unsafe", name, "noncanonical_activity_path")
        if not os.path.samestat(actual, entries[name]):
            raise ObservationError("pending", name, "changed_during_observation")


def inventory(root: Path, previous: dict | None = None) -> dict:
    """Retain a transient comparison of names, identities and JSON bytes, never a pool digest.

    The caller supplies a stopped writer or an offline copy. Two passes detect observable
    drift, but cannot make a live directory transactional. Atime changes caused by reads
    are intentionally excluded. Reject special nodes before invoking any native reader.
    """
    files: dict = {}
    activity: dict[str, os.stat_result] = {}
    pending = [root]
    remaining = MAX_JSON_BYTES
    count = 0
    while pending:
        directory = pending.pop()
        for path in _entries(directory):
            count += 1
            if count > MAX_ENTRIES:
                raise ObservationError("invalid", "root", "too_many_entries")
            info = path.lstat()
            metadata = (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                        info.st_mtime_ns, info.st_ctime_ns)
            data = None
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif not stat.S_ISREG(info.st_mode):
                raise ObservationError("unsafe", "root", "symbolic_or_special_entry")
            elif path.suffix.casefold() == ".json":
                if info.st_size > service_io.JSON_SIZE_LIMIT:
                    raise ObservationError("invalid", "root", "oversized_json")
                remaining -= info.st_size
                if remaining < 0:
                    raise ObservationError("invalid", "root", "snapshot_byte_limit")
                with path.open("rb") as stream:
                    data = stream.read(info.st_size + 1)
                if len(data) != info.st_size:
                    raise ObservationError("pending", "root", "changed_during_observation")
            name = path.relative_to(root)
            # String comparison preserves spelling even where Path equality folds case.
            if data is not None and name.as_posix() in _ACTIVITY_RECORDS:
                activity[name.as_posix()] = info
                # The second pass requires byte identity with these validated documents.
                if previous is None:
                    _check_activity_members(name, data)
            if previous is None:
                files[name] = (metadata, data)
            elif previous.get(name) != (metadata, data):
                raise ObservationError("pending", "root", "changed_during_observation")
    if previous is not None and count != len(previous):
        raise ObservationError("pending", "root", "changed_during_observation")
    _verify_activity_paths(root, activity)
    return files


def epoch(record: dict) -> int:
    value = record.get("reference_epoch")
    if type(value) is not int or value < 0:
        raise ObservationError("invalid", "reference_epoch", "expected_nonnegative_integer")
    return value


def validate_binding(request: dict) -> tuple:
    """Validate the trusted operation and its sealed source-to-candidate mapping before keying."""
    for name in ("pool_id", "slot_id", "session_id", "operation_id", "attempt_id",
                 "source_revision", "protocol_id", "revision", "run_id"):
        if name == "run_id" and name not in request:
            continue
        if (name == "revision" and name in request and request[name] is None
                and "run_id" not in request):
            # Only the committed record can establish that execution never began.
            continue
        try:
            identifier(request, name)
        except ValueError as exc:
            raise ObservationError("invalid", name, "invalid_identifier") from exc
    try:
        sequence(request, "slot_generation")
    except ValueError as exc:
        raise ObservationError("invalid", "slot_generation", "expected_positive_integer") from exc
    epoch(request)
    return (request["pool_id"], request["slot_id"], request["slot_generation"],
            request["session_id"], request["attempt_id"])


def check_observations(root: Path, state: dict) -> None:
    """The native small-record comparator uses Python equality, which equates true and 1."""
    seen: set[str] = set()
    for attempt in [*state["attempts"], *state.get("unrun_attempts", [])]:
        try:
            path = service_io.safe_path(root, attempt["path"] + "/observation.json")
        except ValueError as exc:
            raise ObservationError("unsafe", "path", "escaping_observation_path") from exc
        if not path.is_file():
            raise ObservationError("missing", "observation", "missing_observation")
        retained = service_io.read(path)
        invalid_eligibility = False
        for row in (attempt, retained):
            identifier(row, "attempt_id")
            identifier(row, "kind")
            if row.get("revision") is not None:
                identifier(row, "revision")
            elif (row.get("assessment", {}).get("status") != "not_started"
                  and (row.get("execution") or {}).get("status") != "not_started"):
                raise ObservationError("missing", "revision", "missing_native_revision")
            if "reference_epoch" in row:
                epoch(row)
            for name in ("parent", "initial"):
                ref = row.get(name)
                if ref and "reference_epoch" in ref:
                    epoch(ref)
            if "slot_generation" in row:
                sequence(row, "slot_generation")
            if "stage_id" in row or "stage_protocol" in row:
                raise ObservationError("unsupported", "stage", "expected_single_stage")
            if row.get("protocol_id", state["protocol_id"]) != state["protocol_id"]:
                raise ObservationError("mismatch", "protocol_id", "protocol_changed")
            if "eligible" in row.get("assessment", {}):
                if type(row["assessment"]["eligible"]) is not bool:
                    invalid_eligibility = True
        if invalid_eligibility:
            if content(attempt["assessment"]) != content(retained["assessment"]):
                raise ObservationError("mismatch", "assessment.eligible", "eligibility_mismatch")
            raise ObservationError("invalid", "assessment.eligible", "expected_boolean")
        if content(retained) != content(attempt):
            raise ObservationError("mismatch", "observation", "control_observation_mismatch")
        attempt_id = attempt["attempt_id"]
        if attempt_id in seen:
            raise ObservationError("conflict", "attempt_id", "duplicate_native_attempt")
        seen.add(attempt_id)


def check_rounds(state: dict) -> dict[int, dict]:
    """Verify the native join before native legacy fallback can mask a corrupt member list."""
    attempts = {a["attempt_id"]: a for a in state["attempts"] if a["kind"] == "round"}
    slots: dict[int, dict] = {}
    members: set[str] = set()
    for slot in state["rounds"]:
        number = sequence(slot, "number")
        if number in slots or type(slot.get("terminal")) is not bool:
            raise ObservationError("invalid", "rounds", "invalid_round")
        slots[number] = slot
        if "reference_epoch" in slot:
            epoch(slot)
        ids = slot.get("attempt_ids", [])
        if not isinstance(ids, list):
            raise ObservationError("invalid", "attempt_ids", "invalid_round_members")
        for aid in ids:
            if not isinstance(aid, str) or aid not in attempts or aid in members:
                raise ObservationError("conflict", "attempt_ids", "invalid_round_member")
            row = attempts[aid]
            if (row.get("round_number", number) != number
                    or ("reference_epoch" in slot
                        and slot["reference_epoch"] != row.get("reference_epoch"))):
                raise ObservationError("mismatch", "rounds", "round_binding_mismatch")
            members.add(aid)
    for aid, row in attempts.items():
        if "round_number" in row:
            number = sequence(row, "round_number")
            if number not in slots or ("attempt_ids" in slots[number] and aid not in members):
                raise ObservationError("mismatch", "rounds", "unbound_round_attempt")
        if "selected" in row and type(row["selected"]) is not bool:
            raise ObservationError("invalid", "selected", "expected_boolean")
    return slots


def _search_batches(root: Path, entries: dict) -> list[Path]:
    """Accept a case variant only when the native batch path opens the same file."""
    batches: set[Path] = set()
    for path in entries:
        if len(path.parts) != 3 or path.name.lower() != "search.json":
            continue
        # Native batch names use lowercase UUID hex. Preserve this spelling for child bindings.
        native = Path(path.as_posix().lower())
        if not native.match("search/batch-*/search.json"):
            continue
        if path.as_posix() != native.as_posix():
            try:
                if not (root / native).samefile(root / path):
                    continue
            except FileNotFoundError:
                continue
        batches.add(native)
    return sorted(batches)


def search_attempts(root: Path, entries: dict, state: dict) -> Iterator[dict]:
    """Index diagnostic batches separately from the native acceptance ledger.

    The screening executor publishes search.json after retaining each child execution.
    Only those named children constitute observations. Arbitrary loose executions and
    progress notifications cannot establish an attempt or a reference epoch.
    """
    seen = {a["attempt_id"] for section in ("attempts", "unrun_attempts")
            for a in state.get(section, [])}
    for path in _search_batches(root, entries):
        batch = service_io.read(root / path)
        if batch.get("qualification") != "search_only":
            raise ObservationError("mismatch", "qualification", "invalid_search_batch")
        for index, child in enumerate(batch["attempts"]):
            name = f"candidate-{index:03d}" if index else "parent"
            directory = path.parent / name
            if child["path"] != directory.as_posix():
                raise ObservationError("mismatch", "path", "search_child_mismatch")
            execution = child["execution"]
            retained = service_io.read(root / directory / "execution/execution.json")
            request = service_io.read(root / directory / "request.json")
            binding = execution["binding"]
            aid = identifier(binding, "attempt_id")
            if (execution.get("qualification") != "search_only"
                    or content(execution) != content(retained)
                    or identifier(child, "revision") != binding["revision"]
                    or content(binding) != content(request)):
                raise ObservationError("mismatch", "execution", "search_execution_mismatch")
            if aid in seen:
                raise ObservationError("conflict", "attempt_id", "duplicate_native_attempt")
            seen.add(aid)
            yield {
                "kind": "search", "attempt_id": aid, "role": "candidate" if index else "baseline",
                "path": child["path"], "candidate_id": child["candidate_id"],
                "revision": child["revision"], "conditions": binding["conditions"],
                "assessment": execution["assessment"], "execution": execution,
            }
