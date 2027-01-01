"""Opt-in observations alongside a managed session, independent of its lock and state."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import socket
import stat
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .evidence import bounded_record_bytes, relative_location
from .timing_clock import recorded_time

FILENAME = "agent_trace.jsonl"
_LIMIT = 8 << 20
_WINDOWS_LOCK_OFFSET = 1 << 30
_WRITE_LOCK = threading.Lock()
BOX_STAGES = ("install_check", "precheck", "installing", "warming", "measuring", "measured",
              "quality", "failed_early", "settling", "settled")

MANUAL_FIELDS = {
    "decision": {
        "work_id": None, "task": ("candidate", "analysis", "knowledge", "other"),
        "action": ("local", "delegate", "wait", "skip"), "reason": None,
    },
    "span_start": {
        "work_id": None, "span_id": None, "actor": ("main", "subagent"),
        "kind": ("work", "wait", "control"),
    },
    "span_end": {
        "work_id": None, "span_id": None, "status": ("ok", "error", "cancelled"),
    },
    "artifact": {
        "work_id": None, "artifact_id": None, "outcome": ("accepted", "discarded"),
        "reason": None,
    },
}

_COMMON = ("diagnose", "round", "final", "recover")
CLI_COMMANDS = {
    "find", "read", "knowledge directory", "knowledge cite", "profile summarize", "profile compare",
    *(f"session {name}" for name in (
        *_COMMON, "baseline", "refresh-references", "resume", "profile",
        "screen-candidates", "assist knowledge",
        "indexer-ticket prepare", "indexer-ticket commit", "indexer-ticket cancel",
    )),
    *(f"benchmarks session {name}" for name in (*_COMMON, "knowledge-read")),
}
_ENVELOPE = {"schema_version", "time", "event_id", "type", "clock_id"}
_HEX_ID = re.compile(r"[0-9a-f]{32}")
_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,47}")


def valid_code(value: object) -> bool:
    return (isinstance(value, str) and bool(_CODE.fullmatch(value))
            and relative_location(value) == value
            and not value.lower().startswith(("ghp_", "github_pat_", "sk-", "akia")))


def _valid(event: object) -> bool:
    if not isinstance(event, dict) or not _ENVELOPE <= event.keys():
        return False
    if type(event["schema_version"]) is not int or event["schema_version"] != 1:
        return False
    if not all(isinstance(event[k], str) for k in _ENVELOPE - {"schema_version"}):
        return False
    if "attempt_id" in event and not isinstance(event["attempt_id"], str):
        return False
    if not _HEX_ID.fullmatch(event["event_id"]) or not event["time"].endswith("+00:00"):
        return False
    if not _HEX_ID.fullmatch(event["clock_id"]):
        return False
    try:
        recorded_time(event["time"])
    except ValueError:
        return False
    fields = event.keys() - _ENVELOPE
    kind = event["type"]
    if "attempt_id" in fields:
        if not _HEX_ID.fullmatch(event["attempt_id"]):
            return False
        fields.remove("attempt_id")
    if kind == "box_stage":
        if "previous_stage" in fields:
            if event["previous_stage"] not in BOX_STAGES:
                return False
            fields.remove("previous_stage")
        return ("attempt_id" in event and fields == {"stage"} and event["stage"] in BOX_STAGES)
    if kind == "draft_review":
        return fields == {"work_id"} and valid_code(event["work_id"])
    if kind == "evaluation_start":
        return "attempt_id" in event and not fields
    if kind == "guidance":
        limits = event.get("constraints")
        return (fields == {"action", "suggestions", "sources", "version", "constraints"}
                and type(event["version"]) is int and event["version"] == 1
                and isinstance(limits, dict)
                and limits.keys() <= {"managed_find_read", "new_indexer_ticket", "device_work",
                                      "submitted_files", "materials", "research_scope",
                                      "candidate_scope"}
                and all(valid_code(v) for v in limits.values())
                and valid_code(event["action"])
                and isinstance(event["suggestions"], list)
                and all(valid_code(v) for v in event["suggestions"])
                and isinstance(event["sources"], list)
                and all(v in ("plan", "receipt", "state.json", "agent_trace.jsonl",
                              "profile-evidence/comparison.json",
                              "profile-evidence/receipt", "profile-evidence/receipt+raw",
                              "env:INFERRSI_PROFILE_BINDINGS_SHA256", "receipt.retrieval_guidance")
                        for v in event["sources"]))
    if not all(isinstance(event[key], str) for key in fields if key != "exit_code"):
        return False
    if kind in MANUAL_FIELDS:
        schema = MANUAL_FIELDS[kind]
        return fields == schema.keys() and all(
            valid_code(event[key]) if choices is None else event[key] in choices
            for key, choices in schema.items()
        )
    if kind not in ("cli_start", "cli_end"):
        return False
    expected = {"command", "call_id"}
    if "work_id" in fields:
        if not valid_code(event["work_id"]):
            return False
        expected.add("work_id")
    if kind == "cli_end":
        expected.update(("status", "exit_code"))
        code = event.get("exit_code")
        if type(code) is not int or event.get("status") != ("ok" if code == 0 else "error"):
            return False
    return (fields == expected and event["command"] in CLI_COMMANDS
            and bool(_HEX_ID.fullmatch(event["call_id"])))


def _path(root: Path) -> Path:
    path = root / FILENAME
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("Unsafe agent trace path")
    return path


def enabled() -> bool:
    """A prior trace is data, never permission to observe a later invocation."""
    return (os.getenv("INFERRSI_AGENT_GUIDANCE") == "1"
            and os.getenv("INFERRSI_AGENT_TRACE") == "1")


def clock_id() -> str:
    return hashlib.sha256(socket.gethostname().encode()).hexdigest()[:32]


def _lock_writer(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, _WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except PermissionError as exc:
            if exc.errno != errno.EACCES:
                raise
            raise BlockingIOError from exc
        os.lseek(fd, 0, os.SEEK_END)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _append(path: Path, line: bytes, once: str | None = None, *,
            expires_at: float | None = None, unless: str | None = None,
            is_current: Callable[[], bool] | None = None) -> bool:
    access = os.O_RDWR if once else os.O_WRONLY
    flags = access | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with _WRITE_LOCK:
        fd = os.open(path, flags, 0o600)
        try:
            _lock_writer(fd)
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or not os.path.samestat(info, path.lstat())):
                raise ValueError("Unsafe agent trace file")
            if info.st_size + len(line) > _LIMIT:
                raise ValueError("Agent trace size limit reached")
            if once:
                # Decide under the same file lock as the append, including across CLI processes.
                os.lseek(fd, 0, os.SEEK_SET)
                data = os.read(fd, info.st_size + 1)
                if (len(data) != info.st_size or once.encode("ascii") in data
                        or (unless is not None and unless.encode("ascii") in data)):
                    return False
                # Canonical lines need no unescaping. Refuse ambiguous input.
                if ((data and not data.endswith(b"\n")) or b"\\" in data
                        or os.fstat(fd).st_size != info.st_size
                        or not os.path.samestat(info, path.lstat())):
                    return False
            # Both the process lock and the duplicate check can outlast an offer.
            # Check under the writer lock before committing the line or its key.
            if is_current is not None and not is_current():
                return False
            if expires_at is not None and time.time() >= expires_at:
                return False
            if os.write(fd, line) != len(line):
                raise OSError("Incomplete trace write")
            return True
        finally:
            os.close(fd)


def record_event(session_dir: Path, event_type: str, **fields) -> dict:
    """Append one bounded event. Manual callers get an error on failure."""
    return _record(session_dir, event_type, fields)


def _record(session_dir: Path, event_type: str, fields: dict, once: str | None = None, *,
            expires_at: float | None = None, unless: str | None = None,
            is_current: Callable[[], bool] | None = None) -> dict:
    event = {
        **fields, "schema_version": 1, "type": event_type, "event_id": once or uuid.uuid4().hex,
        "time": datetime.fromtimestamp(time.time(), timezone.utc).isoformat(),
        "clock_id": clock_id(),
    }
    if not _valid(event):
        raise ValueError("Invalid trace fields. Use short, non-sensitive codes for IDs and reasons")
    try:
        root = session_dir.resolve(strict=True)
        if not stat.S_ISREG((root / "state.json").lstat().st_mode):
            raise ValueError("Expected a managed session")
        line = json.dumps(event, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        if len(line) > 4096:
            raise ValueError("Trace event too large")
        path = _path(root)
        if once is None and expires_at is None and is_current is None:
            appended = _append(path, line)
        else:
            appended = _append(path, line, once, expires_at=expires_at, unless=unless,
                               is_current=is_current)
        if not appended:
            return {}
    except BlockingIOError as exc:
        raise ValueError("Agent trace is busy") from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError("Cannot record trace in this managed session") from exc
    return event


def observe_evaluation_start(root: Path, attempt_id: str) -> None:
    """Local execution marker for guidance only. A submission can sit in a queue."""
    try:
        if enabled():
            record_event(root, "evaluation_start", attempt_id=attempt_id)
    except Exception:
        pass


def observe_stage(root: Path, attempt_id: str, stage: str, *,
                  previous_stage: str | None = None) -> None:
    try:
        if enabled():
            prior = {"previous_stage": previous_stage} if previous_stage is not None else {}
            record_event(root, "box_stage", attempt_id=attempt_id, stage=stage, **prior)
    except Exception:
        pass


def _guidance_marker(once_key: tuple) -> str:
    raw = json.dumps(["guidance", 1, *once_key], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def guidance_already_offered(root: Path, once_key: tuple, *alternatives: tuple) -> bool:
    """A positive match can only suppress work. _append still arbitrates under lock."""
    data, _ = bounded_record_bytes(root, FILENAME, _LIMIT)
    return bool(data) and any(f'"event_id":"{_guidance_marker(key)}"'.encode("ascii") in data
                              for key in (once_key, *alternatives))


def observe_guidance(root: Path, action: str, hint: dict, *, once_key: tuple | None = None,
                     expires_at: float | None = None, unless_key: tuple | None = None,
                     is_current: Callable[[], bool] | None = None) -> bool:
    """Keep codes and fixed source names, never raw argv, documents or model text."""
    try:
        if not enabled():
            return False
        before = hint.get("before_wait", {})
        options = hint.get("suggestions", []) + before.get("suggestions", [])
        limits = dict(before.get("while_evaluating", {}))
        if draft := before.get("candidate_draft"):
            limits["candidate_scope"] = draft["scope"]
        if delegation := before.get("delegation"):
            limits["research_scope"] = ("analysis_and_knowledge"
                                        if "knowledge_research" in delegation["tasks"]
                                        else "analysis_only")
        fields = {"action": action, "version": hint["schema_version"], "suggestions": options,
                  "sources": hint["sources"], "constraints": limits}
        if "attempt_id" in hint:
            fields["attempt_id"] = hint["attempt_id"]
        if once_key is None and expires_at is None and is_current is None:
            return bool(record_event(root, "guidance", **fields))
        marker = _guidance_marker(once_key) if once_key is not None else None
        unless = _guidance_marker(unless_key) if unless_key is not None else None
        return bool(_record(root, "guidance", fields, marker, unless=unless,
                            expires_at=expires_at, is_current=is_current))
    except Exception:
        return False


def read_events(session_dir: Path) -> tuple[list[dict], int]:
    """Snapshot only validated lines. Never return untrusted or partial payloads."""
    raw, state = bounded_record_bytes(session_dir, FILENAME, _LIMIT)
    if raw is None:
        return [], int(state != "file_absent")
    events = []
    invalid = 0
    seen = set()
    for line in raw.splitlines(keepends=True):
        try:
            event = json.loads(line) if len(line) <= 4096 and line.endswith(b"\n") else None
            if not _valid(event) or event["event_id"] in seen:
                invalid += 1
                continue
        except (ValueError, RecursionError, TypeError, KeyError):
            invalid += 1
            continue
        seen.add(event["event_id"])
        events.append(event)
    events.sort(key=lambda event: recorded_time(event["time"]))
    return events, invalid
