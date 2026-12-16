"""Retain cleanup observations independently of execution and assessment receipts."""

import hashlib
import json
import time
import uuid

from inferrsi.box.protocol import is_sha256

from ..executor.launch_records import inspect_launch_record
from ..records.atomic_json import durable_write_json, sync_directory
from ..records.box_transactions import AttemptTransactions
from ..records.evidence import bounded_record_bytes

_CLEAR = {"not_spawned", "recorded_empty", "observed_empty"}


def _entries(root, directory, prefix):
    try:
        if any(parent.is_symlink() for parent in (directory, *directory.parents)
               if parent.is_relative_to(root) and parent != root):
            raise ValueError("Unsafe launch directory")
        return {
            path.relative_to(root).as_posix() for path in directory.iterdir()
            if path.name.startswith(prefix) and path.suffix == ".json"
        }
    except FileNotFoundError:
        return set()


def scan(root, attempt, *, receipt_present, earlier=()):
    """Observe every stage before the coordinator can start another child."""
    directory = root / attempt
    paths = {entry["path"] for entry in earlier if entry["path"]}
    entries = []
    for location, prefix in ((directory, "protocol-"), (directory / "execution", "launch-")):
        try:
            paths.update(_entries(root, location, prefix))
        except (OSError, ValueError):
            entries.append({"path": None, "stage": prefix.rstrip("-"), "sha256": None,
                            "observation": "unreadable_directory"})
    entries.extend(inspect_launch_record(root, path) for path in sorted(paths))
    # Legacy attempts with an execution receipt may have no launch files.
    if not entries and not receipt_present:
        entries.append({"path": None, "stage": "unknown", "sha256": None,
                        "observation": "no_launch_record"})
    return entries


def retained(root, reference, attempt):
    raw, _ = bounded_record_bytes(root, reference["path"], 1024 * 1024)
    if raw is None or hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("Retained recovery record changed")
    record = json.loads(raw)
    if (record.get("schema_version") != 1 or record.get("session") != root.name
            or record.get("attempt") != attempt):
        raise ValueError("Retained recovery record belongs to another attempt")
    if "box_transactions" in record:
        AttemptTransactions(root, attempt, record["attempt_id"]).verify(record["box_transactions"])
    return record


def _write(root, path, attempt, **detail):
    full = root / path
    full.parent.mkdir(parents=True, exist_ok=True)
    durable_write_json(full, {"schema_version": 1, "session": root.name, "attempt": attempt,
                              "observed_at": time.time(), **detail})
    return {"path": path, "sha256": hashlib.sha256(full.read_bytes()).hexdigest()}


def capture(root, attempt, launches, receipt_present):
    path = f"{attempt}/recovery.json"
    if (root / path).exists():
        path = f"{attempt}/recovery-{uuid.uuid4().hex}.json"
    return _write(root, path, attempt, launches=launches, execution_receipt_present=receipt_present)


def capture_box(root, attempt, references):
    directory = attempt["path"]
    staged = f"{directory}/.box-recovery-{uuid.uuid4().hex}.pending"
    ref = _write(root, staged, directory, attempt_id=attempt["attempt_id"],
                 box_transactions=references)
    path = f"{directory}/box-recovery-{ref['sha256']}.json"
    (root / staged).replace(root / path)
    sync_directory((root / path).parent)
    return path


def retained_box(root, path, attempt, attempt_id):
    prefix = f"{attempt}/box-recovery-"
    if not isinstance(path, str) or not path.startswith(prefix) or not path.endswith(".json"):
        raise ValueError("Invalid Box recovery record path")
    digest = path[len(prefix):-len(".json")]
    if not is_sha256(digest):
        raise ValueError("Invalid Box recovery record checksum")
    record = retained(root, {"path": path, "sha256": digest}, attempt)
    if record.get("attempt_id") != attempt_id or "box_transactions" not in record:
        raise ValueError("Retained Box recovery belongs to another attempt")
    return record


def _identity(entry):
    return entry["path"], entry["stage"], entry["sha256"], entry["observation"]


def unconfirmed(root, state, attempt, launches):
    acknowledged = set()
    for reference in state.get("recovery_confirmations", ()):
        if reference["attempt"] == attempt:
            proof = retained(root, reference, attempt)
            acknowledged.update(_identity(entry) for entry in proof["confirmed_stages"])
    return [entry for entry in launches if entry["observation"] not in _CLEAR and (
        entry["observation"] in ("live", "unreadable_directory")
        or _identity(entry) not in acknowledged
    )]


def confirm(root, state, gate, launches, blocked, *, manual):
    if any(entry["observation"] == "live" for entry in launches):
        raise ValueError("Cannot confirm cleanup while a recorded process group is live")
    attempt = gate["attempt"]
    ref = _write(root, f"recoveries/confirm-{uuid.uuid4().hex}.json", attempt,
                 recovery_sha256=gate["recovery_sha256"],
                 basis="manual" if manual else "observed_empty", launches=launches,
                 confirmed_stages=blocked if manual else [])
    state.setdefault("recovery_confirmations", []).append({**ref, "attempt": attempt})
