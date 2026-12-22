"""Owner-side staging for the single-file candidate of an ordinary benchmark.

The host exports only a copy of workspace/candidate.py to the isolated worker.
Nothing here executes a candidate, starts a model or admits a round.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from ..records import agent_trace, service_io
from ..records.artifact_primitives import file_lock
from ..records.atomic_json import atomic_write_json
from ..records.evidence import bounded_record_bytes

_TARGET = "work/candidate.py"
_LIMIT = 1 << 20


def draft_host_available() -> bool:
    return agent_trace.enabled() and all(os.getenv(key) == "1" for key in (
        "INFERRSI_AGENT_TASK_DELEGATION", "INFERRSI_AGENT_ISOLATED",
        "INFERRSI_AGENT_DRAFT_ISOLATED",
    ))


def require_draft_host() -> None:
    if not draft_host_available():
        raise ValueError("--candidate-subagents requires autonomous guidance, Trace, "
                         "explicit host permission and isolated candidate writes")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(root: Path, relative: str) -> bytes:
    data, _ = bounded_record_bytes(root, relative, _LIMIT)
    path = root / relative
    if (data is None or path.resolve() != path or path.lstat().st_nlink != 1
            or b"\0" in data):
        raise ValueError("Expected one bounded, unlinked draft or candidate file")
    data.decode("utf-8")
    return data


def _merge(base: bytes, current: bytes, proposed: bytes) -> bytes:
    if proposed == base:
        raise ValueError("Draft has no changes")
    if current == base:
        return proposed
    # Only fixed temporary names reach merge-file. A conflicting result is never staged.
    with tempfile.TemporaryDirectory() as folder:
        for name, data in (("current", current), ("base", base), ("proposed", proposed)):
            (Path(folder) / name).write_bytes(data)
        try:
            result = subprocess.run(
                ["git", "merge-file", "-p", "current", "base", "proposed"], cwd=folder,
                stdin=subprocess.DEVNULL, capture_output=True, timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError("Cannot check draft against owner edits with git merge-file") from exc
    if result.returncode or len(result.stdout) > _LIMIT:
        raise ValueError("Draft conflicts with owner edits or cannot be merged safely")
    if result.stdout == current:
        raise ValueError("Draft has no remaining changes")
    return result.stdout


def _observe(root, event, **fields):
    try:
        agent_trace.record_event(root, event, **fields)
    except Exception:
        # Trace availability cannot turn a completed owner action into a retry.
        return False
    return True


def _workspace(root, work_id, prepare):
    # The prefix also avoids Windows reserved device names.
    directory = root / "candidate-drafts" / ("job-" + work_id)
    for folder in (directory.parent, directory):
        if folder.is_symlink() or folder.resolve() != folder:
            raise ValueError("Unsafe draft path")
        if prepare:
            try:
                folder.mkdir(mode=0o700, exist_ok=folder == directory.parent)
            except FileExistsError as exc:
                raise ValueError("Use a new work ID for each draft") from exc
        if not folder.is_dir():
            raise ValueError("Missing draft workspace")
    return directory


def _preview(directory, base, current, proposed, merged):
    hashes = {"base_sha256": _sha(base), "current_sha256": _sha(current),
              "draft_sha256": _sha(proposed), "merged_sha256": _sha(merged)}
    review = _sha(json.dumps([directory.name, hashes], sort_keys=True).encode())
    return {**hashes, "review_sha256": review}


def _install(root, current, merged):
    target = root / _TARGET
    stream = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    stage = Path(stream.name)
    try:
        with stream:
            stream.write(merged)
        if _read(root, _TARGET) != current:
            raise ValueError("Working candidate changed during acceptance")
        os.replace(stage, target)
    finally:
        stage.unlink(missing_ok=True)


def candidate_draft(session: Path, operation: str, work_id: str, *,
                    reason: str | None = None, review_sha256: str | None = None) -> dict:
    """Prepare a copy, inspect a three-way merge, or apply an explicit owner decision."""
    from . import _state

    require_draft_host()
    if (operation not in {"prepare", "review", "accept", "discard"}
            or not agent_trace.valid_code(work_id)
            or (operation != "review" and not agent_trace.valid_code(reason))):
        raise ValueError("Expected draft operation and short non-sensitive codes")
    root = session.resolve(strict=True)
    plan, state = _state._control(root)
    if (plan.get("task_source") != "benchmark" or plan.get("candidate_subagents") is not True
            or plan.get("candidate_kind") != "file" or plan.get("working_candidate") != _TARGET
            or plan.get("grading_job") or service_io.is_service_record(plan)):
        raise ValueError("Session does not permit isolated candidate drafts")
    # Ordinary synchronous rounds hold .session.lock across the whole measurement.
    # Only acceptance writes the owner workspace. All other operations use snapshots.
    lock = root / ".candidate-drafts.lock"
    if lock.is_symlink() or lock.resolve() != lock or (lock.exists() and lock.stat().st_nlink != 1):
        raise ValueError("Unsafe draft lock")
    with file_lock(lock), ExitStack() as locks:
        if operation == "accept":
            if state["pending"]:
                raise ValueError("Wait for the original attempt to settle")
            locks.enter_context(_state._locked(root))
        frozen = state["plan_digest"]
        plan, state = _state._load(root, read_only=True)
        if state["plan_digest"] != frozen:
            raise ValueError("Draft session changed")
        pending = state["pending"]
        if operation != "discard":
            if (state["state"] != "active" or state.get("cleanup_unconfirmed")
                    or not _state._diagnosis(state)
                    or time.time() >= state["deadline"] - plan["final_reserve_seconds"]):
                raise ValueError("Expected active diagnosed search with remaining time")
            if pending:
                if operation == "accept" or pending["kind"] != "round":
                    raise ValueError("Wait for the original attempt to settle")
                if len(state["rounds"]) + 1 >= plan["round_limit"]:
                    raise ValueError("No further round available")
            elif _state._ordinary_status(root, plan, state)["next_action"] != (
                    "edit_candidate_and_submit_round"):
                raise ValueError("No further round available")
        directory = _workspace(root, work_id, operation == "prepare")
        closed = directory / "outcome.json"
        if closed.exists() or closed.is_symlink():
            raise ValueError("Draft has already been closed")
        result = {"work_id": work_id, "operation": operation}
        if operation == "prepare":
            base = _read(root, _TARGET)
            (directory / "workspace").mkdir(mode=0o700)
            (directory / "base.py").write_bytes(base)
            (directory / "workspace/candidate.py").write_bytes(base)
            atomic_write_json(directory / "assignment.json", {
                "work_id": work_id, "base_sha256": _sha(base), "plan": state["plan_digest"],
                "diagnosis": _state._diagnosis(state)["id"],
            })
            return {**result, "base_sha256": _sha(base),
                    "workspace": str(directory / "workspace"),
                    "traced": _observe(root, "decision", work_id=work_id, task="candidate",
                                       action="delegate", reason=reason)}
        assignment = json.loads(_read(directory, "assignment.json"))
        if assignment["work_id"] != work_id or assignment["plan"] != state["plan_digest"]:
            raise ValueError("Draft assignment mismatch")
        if operation != "discard":
            if assignment["diagnosis"] != _state._diagnosis(state)["id"]:
                raise ValueError("Diagnosis changed. Discard and prepare another draft")
            base = _read(directory, "base.py")
            if _sha(base) != assignment["base_sha256"]:
                raise ValueError("Draft base changed")
            current = _read(root, _TARGET)
            proposed = _read(directory, "workspace/candidate.py")
            merged = _merge(base, current, proposed)
            preview = _preview(directory, base, current, proposed, merged)
            if operation == "review":
                diff = "".join(difflib.unified_diff(
                    current.decode().splitlines(keepends=True),
                    merged.decode().splitlines(keepends=True), "owner", "merged",
                ))
                atomic_write_json(directory / "review.json", preview)
                return {**result, **preview, "diff": diff, "pending": bool(pending),
                        "traced": _observe(root, "draft_review", work_id=work_id)}
            if (preview["review_sha256"] != review_sha256
                    or json.loads(_read(directory, "review.json")) != preview):
                raise ValueError("Draft or owner changed. Review again before acceptance")
            _install(root, current, merged)
            result.update(preview)
        outcome = "accepted" if operation == "accept" else "discarded"
        result.update(outcome=outcome, reason=reason)
        atomic_write_json(closed, result)
        result["traced"] = _observe(root, "artifact", work_id=work_id,
                                    artifact_id="candidate", outcome=outcome, reason=reason)
        return result
