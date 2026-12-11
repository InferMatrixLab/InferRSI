"""Coordinate one active quality execution per frozen target/device across output directories."""

import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ...harness.executor.launch_records import inspect_launch_record
from ...harness.records.atomic_json import durable_write_json
from ..storage.artifacts import digest, file_lock, sha256


class QualityJobBusy(ValueError):
    def __init__(self, record):
        super().__init__("Quality execution is active or unresolved; "
                         "inspect/recover the original job")
        self.record = record


def state_directory():
    return Path(os.environ.get("INFERRSI_QUALITY_STATE_DIR",
                               Path.home() / ".cache/inferrsi/quality-jobs")).resolve()


def _paths(plan, *, create=True):
    # The protocol includes scorer device/context/visibility. Attempt, phase,
    # candidate output directory and cache path deliberately do not split a lease.
    key = digest(plan)
    base = Path(plan.get("execution_state_dir", state_directory()))
    selected = os.environ.get("INFERRSI_QUALITY_STATE_DIR")
    if selected and Path(selected).resolve() != base.resolve():
        raise ValueError("Quality execution state directory differs from the frozen protocol")
    if create:
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
    if base.is_symlink():
        raise ValueError("Quality execution state directory must not be a symbolic link")
    root = base / key
    if root.is_symlink():
        raise ValueError("Quality execution state directory must not be a symbolic link")
    if create:
        root.mkdir(exist_ok=True, mode=0o700)
        (root / "jobs").mkdir(exist_ok=True, mode=0o700)
    return root


def _read(root):
    path = root / "current.json"
    if not path.exists():
        return None
    if path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError("Invalid quality execution state")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema_version") != 1
            or record.get("state") not in {"running", "interrupted", "completed", "recovered"}
            or not isinstance(record.get("job_id"), str)
            or len(record["job_id"]) != 32
            or any(c not in "0123456789abcdef" for c in record["job_id"])
            or not isinstance(record.get("work_roots"), list)
            or not all(isinstance(p, str) and Path(p).is_absolute() for p in record["work_roots"])
            or not isinstance(record.get("result"), str)
            or not Path(record["result"]).is_absolute()):
        raise ValueError("Invalid quality execution state")
    return record


def _write(root, record):
    durable_write_json(root / "jobs" / (record["job_id"] + ".json"), record)
    durable_write_json(root / "current.json", record)


def _observations(record):
    observations = []
    for entry in dict.fromkeys(record["work_roots"]):
        root = Path(entry)
        if root.is_symlink():
            raise ValueError("Quality execution work root changed")
        if not root.exists():
            continue
        paths = set(root.rglob("launch-*.json")) | set(root.rglob("*.launch.json"))
        for path in sorted(paths):
            observations.append({"root": str(root), **inspect_launch_record(
                root, path.relative_to(root).as_posix())})
    return observations


def status(plan):
    root = _paths(plan, create=False)
    if not root.exists():
        return {"state": "idle", "can_start": True}
    try:
        with file_lock(root / ".lock"):
            record = _read(root)
            if record is None:
                return {"state": "idle", "can_start": True}
            evidence = _observations(record)
            terminal = record["state"] in {"completed", "recovered"}
            safe = all(row["observation"] in {"recorded_empty", "observed_empty", "not_spawned"}
                       for row in evidence)
            return {**record, "state": record["state"] if terminal else "interrupted",
                    "can_start": terminal, "can_recover": not terminal and safe,
                    "launch_observations": evidence}
    except BlockingIOError:
        return {**(_read(root) or {}), "state": "running", "can_start": False,
                "can_recover": False}


def recover(plan):
    root = _paths(plan)
    try:
        with file_lock(root / ".lock"):
            record = _read(root)
            if record is None or record["state"] in {"completed", "recovered"}:
                return {"state": "idle" if record is None else record["state"], "can_start": True}
            evidence = _observations(record)
            if any(row["observation"] not in {"recorded_empty", "observed_empty", "not_spawned"}
                   for row in evidence):
                raise QualityJobBusy({**record, "launch_observations": evidence})
            cleanup = root / "jobs" / (record["job_id"] + "-cleanup.json")
            durable_write_json(cleanup, evidence)
            record.update(state="recovered", recovered_at=time.time(), cleanup_evidence={
                "path": str(cleanup), "sha256": sha256(cleanup)})
            _write(root, record)
            return {**record, "can_start": True}
    except BlockingIOError:
        raise QualityJobBusy(_read(root)) from None


@contextmanager
def claim(plan, result, work_roots):
    root = _paths(plan)
    lock = file_lock(root / ".lock")
    try:
        lock.__enter__()
    except BlockingIOError:
        raise QualityJobBusy(_read(root)) from None
    try:
        previous = _read(root)
        if previous is not None and previous["state"] in {"running", "interrupted"}:
            raise QualityJobBusy(previous)
        record = {"schema_version": 1, "job_id": uuid.uuid4().hex, "state": "running",
                  "pid": os.getpid(), "started_at": time.time(), "result": str(result.resolve()),
                  "work_roots": [str(path.resolve()) for path in work_roots]}
        _write(root, record)
        try:
            yield record
        except BaseException:
            record.update(state="interrupted", ended_at=time.time())
            _write(root, record)
            raise
        else:
            record.update(state="completed", ended_at=time.time())
            _write(root, record)
    finally:
        lock.__exit__(None, None, None)
