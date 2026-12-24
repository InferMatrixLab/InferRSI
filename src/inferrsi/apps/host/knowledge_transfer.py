"""Reuse one acknowledged knowledge directory in private benchmark snapshots.

The host pairs two immutable snapshots of the same run. Only the delivered
directory can be omitted. Its registration, inventory and citations travel
with every snapshot. No cache paths come from the sender.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory

from ...harness.indexer.directory import verified_file
from ...harness.records.artifact_primitives import digest
from ...harness.records.evidence import bounded_record_bytes, relative_location
from ...harness.records.knowledge_capture import read_retained


def _inventory(root: Path, identifier: str) -> tuple[str, list]:
    if not isinstance(identifier, str) or not re.fullmatch("directory-[0-9a-f]{32}", identifier):
        raise ValueError("Invalid knowledge directory ID")

    def document(path):
        raw, _ = bounded_record_bytes(root, path, 8 << 20)
        data = json.loads(raw) if raw else None
        if not isinstance(data, dict):
            raise ValueError("Missing benchmark snapshot")
        return data

    plan, state = document("plan.json"), document("state.json")
    if (plan.get("task_source") != "benchmark" or plan.get("knowledge_allowed") is not True
            or plan.get("grading_job") or state.get("schema_version") != 1
            or state.get("plan_digest") != digest(plan) or state.get("integrity_error")
            or state.get("pending") or os.path.lexists(root / ".directory.pending")):
        raise ValueError("Expected a settled knowledge-enabled benchmark snapshot")
    refs = [r for r in state["contexts"] if r["path"] == f"knowledge/{identifier}.json"]
    if len(refs) != 1 or refs[0]["kind"] != "knowledge_directory":
        raise ValueError("Expected one registered directory receipt")
    ref = refs[0]
    capture = read_retained(root, ref)
    if (capture.get("context_id") != identifier
            or capture["request"].get("relevance_method") != "directory-v1"
            or (capture.get("diagnosis_binding") or {}).get("diagnosis_id")
            != ref.get("diagnosis_id")):
        raise ValueError("Directory receipt does not match the registration")
    items = capture["items"]
    if not isinstance(items, list) or not items:
        raise ValueError("Empty directory receipt")
    seen = set()
    size = 0
    for item in items:
        path = item["file"]
        if (not isinstance(path, str) or relative_location(path) != path or ":" in path
                or any(part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                       for part in PurePosixPath(path).parts)
                or path.casefold() in seen or type(item["bytes"]) is not int
                or item["bytes"] <= 0):
            raise ValueError("Invalid directory entry")
        seen.add(path.casefold())
        size += item["bytes"]
        if size > 64 << 20:
            raise ValueError("Directory exceeds snapshot limit")
    return digest([state["plan_digest"], ref]), items


def _files(root, identifier, items):
    folder = root / identifier
    expected = {item["file"] for item in items}
    directories = {p.as_posix() for name in expected for p in PurePosixPath(name).parents}
    remaining = [folder]
    while remaining:
        current = remaining.pop()
        if current.is_symlink() or current.resolve() != current or not current.is_dir():
            raise ValueError("Unsafe knowledge directory")
        for entry in current.iterdir():
            name = entry.relative_to(folder).as_posix()
            if name in directories:
                remaining.append(entry)
            elif name not in expected or entry.is_symlink() or entry.stat().st_nlink != 1:
                raise ValueError("Unexpected or linked knowledge file")
    for item in items:
        yield item["file"], verified_file(root, identifier, item)


def acknowledge(session: Path, identifier: str) -> str:
    """Return an identity only after verifying every byte of the initial delivery."""
    root = session.resolve()
    token, items = _inventory(root, identifier)
    for _ in _files(root, identifier, items):
        pass
    return token


def can_omit(session: Path, identifier: str, acknowledged: str | None) -> bool:
    """The sender checks the receiver's last acknowledgement on a frozen snapshot."""
    if not isinstance(acknowledged, str) or not re.fullmatch("[0-9a-f]{64}", acknowledged):
        return False
    try:
        return acknowledge(session, identifier) == acknowledged
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return False


def restore_directory(staged: Path, previous: Path, identifier: str, acknowledged: str) -> None:
    """Rebuild a private incoming snapshot. Never call this on a live session."""
    root, cached = staged.resolve(), previous.resolve()
    incoming, _ = _inventory(root, identifier)
    token, items = _inventory(cached, identifier)
    if incoming != token or token != acknowledged:
        raise ValueError("Unacknowledged knowledge snapshot")
    target = root / identifier
    if os.path.lexists(target):
        raise ValueError("Refusing to overwrite a delivered directory")
    with TemporaryDirectory(dir=root) as temp:
        staging = Path(temp) / identifier
        for name, raw in _files(cached, identifier, items):
            output = staging / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as stream:
                stream.write(raw)
            output.chmod(0o444)
        staging.rename(target)
