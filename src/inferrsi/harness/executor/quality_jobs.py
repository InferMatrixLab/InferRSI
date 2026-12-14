"""Coordinate quality execution and retain launch inventory before process creation."""

import json
import os
import time
import uuid
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

from ..records.artifact_primitives import digest, file_lock, sha256
from ..records.atomic_json import durable_write_json
from .launch_records import inspect_launch_record

INVENTORY_ENV = "INFERRSI_QUALITY_LAUNCH_INVENTORY"
EMPTY = {"recorded_empty", "observed_empty", "not_spawned"}


class QualityCacheBusy(BlockingIOError):
    """The shared cache lock was unavailable before job admission."""


class QualityJobBusy(ValueError):
    def __init__(self, record):
        super().__init__("Quality execution is active or unresolved; "
                         "inspect/recover the original job")
        self.record = record


def state_directory():
    return Path(os.environ.get("INFERRSI_QUALITY_STATE_DIR",
                               Path.home() / ".cache/inferrsi/quality-jobs")).resolve()


def _paths(plan, *, create=True):
    # Keep the existing registry key. Cache ownership uses the protocol digest
    # supplied by the caller, which can use a different JSON encoding.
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
    if root.is_symlink() or (root / "jobs").is_symlink():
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


def _inventory(path):
    if not path.is_absolute() or path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Invalid quality launch inventory")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("schema_version") != 1
            or not isinstance(value.get("paths"), list)
            or not all(isinstance(p, str) and Path(p).is_absolute() for p in value["paths"])):
        raise ValueError("Invalid quality launch inventory")
    return value


def launch(execute, job=None, *, cleanup_seconds=None):
    """Register every nested launch before spawn and bound its cleanup separately."""
    inventory = job.get("launch_inventory") if job is not None else os.environ.get(INVENTORY_ENV)

    def tracked(command, cwd, trial_dir, deadline, metric_key, **options):
        if inventory is not None:
            path = Path(inventory)
            target = options.get("launch_path")
            if target is None:
                raise ValueError("Managed quality workers require a launch receipt")
            before = options.get("before_spawn")

            def register():
                with file_lock(path.with_suffix(".lock")):
                    value = _inventory(path)
                    name = str(target.absolute())
                    if name not in value["paths"]:
                        value["paths"].append(name)
                        durable_write_json(path, value)
                if before is not None:
                    before()

            options["before_spawn"] = register
            environment = options.get("environment")
            options["environment"] = {**(os.environ if environment is None else environment),
                                      INVENTORY_ENV: str(path)}
        if cleanup_seconds is not None:
            options["cleanup_deadline"] = deadline + cleanup_seconds
        return execute(command, cwd, trial_dir, deadline, metric_key, **options)

    return tracked


def _observations(target, record):
    if reference := record.get("recovery_cleanup"):
        path = Path(reference["path"])
        if sha256(path) != reference["sha256"]:
            raise ValueError("Retained quality cleanup evidence changed")
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        inventory = _inventory(Path(record["launch_inventory"]))
    except (OSError, ValueError, KeyError):
        return [{"observation": "launch_inventory_unavailable"}]
    paths = {Path(p) for p in inventory["paths"]}
    cache = Path(record["cache"]) if record.get("cache") else None
    for entry in dict.fromkeys(record["work_roots"]):
        root = Path(entry)
        if root.is_symlink():
            raise ValueError("Quality execution work root changed")
        roots = [root]
        if str(root) == record.get("cache"):
            roots = [entry for entry in root.iterdir()
                     if entry.is_dir() and _owned_cache(entry, record, target)]
        # Discovery catches pre-registration interruption within this protocol's work.
        for work in roots:
            for pattern in ("launch-*.json", "*.launch.json"):
                paths.update(p for p in work.rglob(pattern)
                             if ".interrupted" not in p.relative_to(work).parts
                             and not (cache is not None and cache.is_relative_to(work)
                                      and p.is_relative_to(cache)))
    return [{"root": str(path.parent), **inspect_launch_record(path.parent, path.name)}
            for path in sorted(paths)]


def status(plan, *, target_sha256):
    root = _paths(plan, create=False)
    if not root.exists():
        return {"state": "idle", "can_start": True}
    try:
        with file_lock(root / ".lock"):
            record = _read(root)
            if record is None:
                return {"state": "idle", "can_start": True}
            evidence = _observations(target_sha256, record)
            terminal = record["state"] in {"completed", "recovered"}
            return {**record, "state": record["state"] if terminal else "interrupted",
                    "can_start": terminal, "can_recover": not terminal and all(
                        row["observation"] in EMPTY for row in evidence),
                    "launch_observations": evidence}
    except BlockingIOError:
        return {**(_read(root) or {}), "state": "running", "can_start": False,
                "can_recover": False}


def _cache_complete(entry, launches, *, shared):
    if not any((entry / name).is_file() for name in ("completed.json", "media-completed.json")):
        return False
    receipts = set()
    for row in launches:
        if row.get("record", {}).get("status") != "completed":
            return False
        stage = row["stage"].removeprefix("launch-")
        receipts.add(Path(row["root"]) / "steps" / stage / "execution.json")
    steps = entry / "steps"
    if not steps.is_dir():
        return False
    for step in steps.iterdir():
        if not step.is_dir():
            return False
        # Shared generators retain per-request results under one real batch receipt.
        if not (shared and step.name.startswith("generate-")):
            receipts.add(step / "execution.json")
    for receipt in receipts:
        try:
            execution = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if (not isinstance(execution, dict) or execution.get("status") != "completed"
                or execution.get("cleanup_verified") is not True):
            return False
    return bool(receipts)


def _owned_cache(entry, record, target):
    if str(entry) == record.get("baseline_cache"):
        return True
    try:
        binding = json.loads((entry / "identity.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(binding, dict) and binding.get("protocol_sha256") == target


def _archive_cache(plan, record, evidence, target):
    if record.get("cache") is None:
        return []
    cache = Path(record["cache"])
    archive = cache / ".interrupted" / record["job_id"]
    if cache.is_symlink() or archive.parent.is_symlink() or archive.is_symlink():
        raise ValueError("Quality cache recovery cannot traverse symbolic links")
    archived = []
    for entry in cache.iterdir():
        if len(entry.name) != 64 or any(c not in "0123456789abcdef" for c in entry.name):
            continue
        if entry.is_symlink() or not entry.is_dir():
            raise ValueError("Invalid baseline cache directory")
        if not _owned_cache(entry, record, target):
            continue
        launches = [row for row in evidence if "root" in row
                    and Path(row["root"]).is_relative_to(entry)]
        if _cache_complete(entry, launches, shared=plan.get("generation_mode") == "per_side"):
            continue
        archive.mkdir(parents=True, exist_ok=True)
        entry.rename(archive / entry.name)
    if archive.exists():
        archived = [str(p) for p in sorted(archive.iterdir())]
    return archived


def recover(plan, *, target_sha256):
    root = _paths(plan)
    try:
        with file_lock(root / ".lock"):
            record = _read(root)
            if record is None or record["state"] in {"completed", "recovered"}:
                return {"state": "idle" if record is None else record["state"], "can_start": True}
            cache_lock = (file_lock(Path(record["cache"]) / ".quality.lock")
                          if record.get("cache") else nullcontext())
            with cache_lock:
                evidence = _observations(target_sha256, record)
                if any(row["observation"] not in EMPTY for row in evidence):
                    raise QualityJobBusy({**record, "launch_observations": evidence})
                cleanup = root / "jobs" / (record["job_id"] + "-cleanup.json")
                durable_write_json(cleanup, evidence)
                record["recovery_cleanup"] = {"path": str(cleanup), "sha256": sha256(cleanup)}
                _write(root, record)
                # Preserve failed receipts and video artifacts before making the lease reusable.
                archived = _archive_cache(plan, record, evidence, target_sha256)
                record.update(state="recovered", recovered_at=time.time(), archived_caches=archived,
                              cleanup_evidence={"path": str(cleanup), "sha256": sha256(cleanup)})
                _write(root, record)
                return {**record, "can_start": True}
    except BlockingIOError:
        raise QualityJobBusy(_read(root)) from None


def cached_execution(plan, result, cache, baseline_cache):
    """Acquire the protocol lease before the shared cache lock, as in recovery."""
    if "validation_budget" not in plan:
        return file_lock(cache / ".quality.lock")
    return claim(plan, result, [result.parent, cache], cache=cache,
                 baseline_cache=baseline_cache)


@contextmanager
def claim(plan, result, work_roots, *, cache=None, baseline_cache=None):
    root = _paths(plan)
    with ExitStack() as locks:
        try:
            locks.enter_context(file_lock(root / ".lock"))
        except BlockingIOError:
            raise QualityJobBusy(_read(root)) from None
        previous = _read(root)
        if previous is not None and previous["state"] in {"running", "interrupted"}:
            raise QualityJobBusy(previous)
        # Cache contention must leave the previous job intact, with nothing to recover.
        if cache is not None:
            try:
                locks.enter_context(file_lock(cache / ".quality.lock"))
            except BlockingIOError as error:
                raise QualityCacheBusy("Shared cache busy. Retry after lock release.") from error
        ident = uuid.uuid4().hex
        inventory = root / "jobs" / (ident + "-launches.json")
        durable_write_json(inventory, {"schema_version": 1, "paths": []}, exclusive=True)
        record = {"schema_version": 1, "job_id": ident, "state": "running",
                  "pid": os.getpid(), "started_at": time.time(), "result": str(result.resolve()),
                  "work_roots": [str(path.resolve()) for path in work_roots],
                  "launch_inventory": str(inventory),
                  "generation_mode": plan.get("generation_mode", "per_request"),
                  "cache": str(cache.resolve()) if cache is not None else None,
                  "baseline_cache": str(baseline_cache.resolve())
                  if baseline_cache is not None else None}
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
