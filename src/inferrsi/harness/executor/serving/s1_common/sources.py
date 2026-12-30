import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from ....records import service_io as io
from ...artifact_sandbox import read_regular

MAX_BYTES = 2 << 20


def receipt_bytes(record):
    """Count the bytes durable_write_json publishes, including text-mode newlines."""
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return len(payload.replace("\n", os.linesep).encode())


def trim_symbols(record, files):
    """Retain file coverage and a bounded prefix of symbol evidence."""
    excess = receipt_bytes(record) - io.JSON_SIZE_LIMIT
    for row in reversed(files):
        if not row.get("symbols"):
            continue
        before = receipt_bytes(row)
        row.update(symbols=[], truncated=True)
        excess -= before - receipt_bytes(row)
        if excess <= 0:
            return
    if receipt_bytes(record) > io.JSON_SIZE_LIMIT:
        files.clear()


class Mismatch(ValueError):
    pass


@dataclass
class Comparison:
    parent_root: Path
    parent: Path
    candidate: Path
    files: dict | list
    binding: dict
    scan: bool = False


def _handoff(root, attempt, admission=None):
    from ....evaluator import _l1_timing

    record = _l1_timing.read_evidence(root, attempt["attempt_id"], "l0", optional=True)
    if record is None:
        return None
    handoff = record["handoff"]
    check = attempt.get("pre_check") or {}
    if (handoff.get("attempt_id") != attempt["attempt_id"] or not handoff.get("snapshot_id")
            or not handoff.get("baseline_id")):
        raise Mismatch("handoff_mismatch")
    if admission is None:
        admission = _l1_timing.read_evidence(
            root, attempt["attempt_id"], "admission", optional=True
        )
    if admission is not None and (
        admission.get("attempt_id") != attempt["attempt_id"]
        or admission.get("snapshot_id") != handoff["snapshot_id"]
    ):
        raise Mismatch("admission_mismatch")
    for key in ("snapshot_id", "baseline_id", "rules_version", "workload_id"):
        if (key in check and check[key] != handoff.get(key)) or (
            key in attempt and attempt[key] != handoff.get(key)
        ):
            raise Mismatch("handoff_mismatch")
    return handoff


def compare(root, plan, pending, admission, *, roots=None, paths=None):
    parent = pending["parent"]
    settings = plan.get("evaluation_settings", {})
    for key in ("stage_id", "reference_epoch", "protocol_id", "conditions"):
        current = pending.get(key, settings.get(key))
        if key in parent and not io.same_json(parent[key], current):
            raise Mismatch("parent_scope_changed")
        if key == "reference_epoch" and current and key not in parent:
            raise Mismatch("parent_scope_changed")
    left, right = roots or (root, root)
    before = io.safe_path(left, parent["path"])
    after = io.safe_path(io.safe_path(right, pending["path"]), plan["candidate_name"])
    binding = {"parent_id": parent["attempt_id"], "attempt_id": pending["attempt_id"]}
    if admission is None:
        return Comparison(left, before, after, paths or {}, binding)
    handoff = _handoff(root, pending, admission)
    if not handoff:
        raise Mismatch("missing_handoff")
    files = handoff["route"]["file_buckets"]
    if not isinstance(files, dict):
        raise Mismatch("missing_source_manifest")
    binding.update(snapshot_id=handoff["snapshot_id"], baseline_id=handoff["baseline_id"])
    if parent["kind"] == "baseline":
        binding["parent_snapshot_id"] = handoff["baseline_id"]
    else:
        old = _handoff(root, parent)
        if old is None:
            return Comparison(left, before, after, files, binding, scan=True)
        if old["baseline_id"] != handoff["baseline_id"]:
            raise Mismatch("parent_baseline_changed")
        if old.get("workload_id") != handoff.get("workload_id"):
            raise Mismatch("parent_scope_changed")
        binding["parent_snapshot_id"] = old["snapshot_id"]
        inherited = old.get("route", {}).get("file_buckets")
        if not isinstance(inherited, dict):
            return Comparison(left, before, after, files, binding, scan=True)
        files = {**{p: b for p, b in inherited.items()
                    if p.endswith((".py", ".ptxas")) or "R1_kernel" in b}, **files}
    return Comparison(left, before, after, files, binding)


def read(directory, rel, limit=MAX_BYTES):
    return read_regular(io.safe_path(directory, rel), limit)


def _optional(directory, rel):
    path = io.safe_path(directory, rel)
    try:
        path.stat()
    except FileNotFoundError:
        directory.stat()
        return None
    return read_regular(path, MAX_BYTES)


def pair(parent, candidate, rel, deadline, frozen=None):
    if monotonic() >= deadline:
        raise TimeoutError
    before = _optional(parent, rel) if frozen is None else frozen.encode()
    if before is not None and len(before) > MAX_BYTES:
        raise ValueError("Oversized parent source")
    after = _optional(candidate, rel)
    return before, after


def _raise(error):
    raise error


def scan(parent, candidate, deadline, suffixes=(".py",)):
    paths = set()
    for root in (parent, candidate):
        for path, dirs, names in os.walk(root, onerror=_raise):
            if monotonic() >= deadline:
                raise TimeoutError
            dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
            if any((Path(path) / name).is_symlink() for name in dirs):
                raise ValueError("Symbolic source directory")
            for name in names:
                if monotonic() >= deadline:
                    raise TimeoutError
                if name.endswith(suffixes):
                    paths.add((Path(path) / name).relative_to(root).as_posix())
    return sorted(paths)


def changes(parent, candidate, paths, deadline, *, frozen=None, exclude=(), explicit=False):
    for rel in sorted(paths):
        if rel in exclude or (not explicit and not rel.endswith(".py")):
            continue
        before, after = pair(parent, candidate, rel, deadline, frozen)
        if explicit and before is None and after is None:
            raise ValueError("Missing graph entry")
        if before != after:
            yield rel, before.decode() if before is not None else None, (
                after.decode() if after is not None else None
            )
