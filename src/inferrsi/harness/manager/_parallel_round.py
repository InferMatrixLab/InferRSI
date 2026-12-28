"""Prepare, submit, measure and jointly close one offline parallel round.

Directory diffs stand in for git clones. A synthetic metric value is not a
campaign verdict.

Each lane declares ``device_count`` (default 1). The counts of all lanes must fit
in ``device_ids``. When ``device_groups`` is declared, it must cleanly partition
``device_ids`` and every reservation is placed strictly inside one group. A ticket
runs only after it holds that many devices at once.

Command placeholders: ``build`` and ``validation`` get ``{device}`` only. ``trial``
gets ``{device}`` and ``{result}``; it must write
``{"metrics": {<metric.name>: <finite positive number>}}`` to ``{result}``. The
candidate is built once in confinement; measurement is ``run_experiment`` with a
confined ``execute``, so incumbent and candidate trials alternate AB/BA
``metric.repeats`` times each, and the optional ``validation`` runs once on the
candidate. The composing application supplies ``make_assess`` so Harness never
imports Benchmark; that assess gives the verdict against ``metric.min_improvement_pct``.
``{device}`` is the held device identities joined with commas. Other text,
including ``{result}`` inside ``build``, is passed through unchanged.

With ``device_model`` set, ``qualify_devices`` checks the held devices before an
attempt is reserved; a device that fails the check leaves the ticket queued.

``device_paths`` (per device id), ``shared_device_paths``, ``runtime_paths`` and
``env`` (values may use ``{device}``) extend the confined view for GPU trials.
Each command is capped by ``command_timeout_seconds`` and the lane deadline.
If a timed-out command cannot be confirmed dead, its devices are quarantined:
``leases/<device>.quarantined`` is written before the lease is released, and
the device is refused until an operator removes that file.

``close`` is a joint multi-replica close (not #249 stepwise composition): after
every outbox ticket has a terminal receipt, each lane keeps one PASS winner
(higher ``improvement_pct``, then lower ``ticket``). ``close`` copies that
verified incumbent to ``candidates/frozen-incumbent`` and overlays the winners
onto that snapshot. The joint build runs once in that tree. A free device is
one listed in this round's ``device_ids`` that acquires a lease. A device
already leased or quarantined for another task is skipped. An identity outside
that list is not a pool, even when the runner shows it idle. Every free group
of size ``max(lane device_count)`` boots its own copy of the same stacked
tree and runs AB against the incumbent at the same time, so idle groups in the
plan are not held waiting on a serial queue. A shortfall does not borrow a
device from outside the plan, and fewer complete pairs than the frozen
``minimum_pairs`` does not promote. Samples enter ``joint_verdict`` only as
complete same-replica pairs; an unpaired pool is not a verdict. Promote only
when the paired medians clear the frozen ``min_improvement_pct`` (same threshold
as each replica's assess) and at least ``minimum_pairs`` complete pairs remain.
A replica may feed the promote pool only after its own ``make_assess`` verdict
is PASS and at least one trial metric was readable.
An incomplete assess with readable trial rows may feed the pair gate only to
close as retain (missing arms); it never promotes or selects a successor
receipt. Zero readable trials stay refused so the round can retry. A FAIL
assess on any replica retains the whole close even if trial collection then
errors. Promotion copies only the files the snapshot verified,
and only when that snapshot still matches the candidate fingerprint stored for
one completed replica run. Metrics that clear the promote gate are not a
finalized close yet: ``gate.json`` stays ``refused`` / ``finalized=false``
until that snapshot binds. On promote success the full evidence bundle is
written first, then ``close.json`` is the commit marker and carries the
evidence digest over the full bundle including ``gate.json``;
``replay_joint_close_evidence`` requires that matching receipt and checks
the recomputed verdict against the committed accept/retain state both ways.
Repository metadata is omitted, and a symlink is
refused instead of followed. Any other completed verdict retains the incumbent
and writes ``knowledge/joint-failure.json``. A build that started and exited
non-zero closes the round as retained and keeps the exit code. A joint
confinement failure before any replica finishes returns ``refused`` and does
not write ``close.json``. File identity includes the executable bits, and an
overlay keeps them. Other PASS tickets on the same lane are listed in
``close.json`` as ``dropped`` and are not overlaid.
``prepare`` freezes ``incumbent_tree_digest``; ``submit``, ``serve`` and
``close`` refuse a different tree. ``submit`` also refuses while ``close``
holds the round lock or after ``close.json`` exists. This is not Claude/Codex
drivers, SwarmFlow, or campaign incumbent advancement.
"""

import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path

from inferrsi.contracts import RunSpec
from inferrsi.harness.evaluator.joint_close import (
    JOINT_COMPOSITION,
    JOINT_EVIDENCE_FILES,
    decide_joint_close_from_evidence,
    joint_evidence_digest,
)
from inferrsi.harness.evaluator.joint_close import (
    replay_joint_close_evidence as replay_joint_close_evidence,
)
from inferrsi.harness.evaluator.joint_pairs import joint_verdict as joint_verdict
from inferrsi.harness.evaluator.joint_pairs import validate_joint_gate
from inferrsi.harness.executor.confinement import (
    ConfinementUnavailable,
    UnreapedCommand,
    confined_execute,
)
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.records.artifact_primitives import digest

from ._round_budget import (
    Binding,
    BudgetError,
    Entry,
    Genesis,
    LaneKey,
    Ledger,
    admit_attempt,
    advance,
    empty_ledger,
    ensure_open,
    parse_deadline,
    seconds_remaining,
)
from ._runner import run_experiment as run_experiment_loop

_TERMINAL = frozenset({"measured", "rejected", "unsettled", "failed"})


def write_json(path, value) -> None:
    """Same bytes as ``infra.artifacts.write_json``. Harness does not import that module."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_metric(result: dict, key: str) -> float:
    """Same contract as ``model.protocols.metrics.read_metric``, without importing Model."""
    value = result
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"missing metric: {key}")
        value = value[part]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"metric {key} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"metric {key} must be finite and positive")
    return float(value)

PLANES = {"harness", "model", "infra"}
DIRECTIONS = {"lower", "higher"}


class RoundPlanError(ValueError):
    """The frozen round plan is internally inconsistent."""


class CommandFailed(Exception):
    """A confined command started and exited non-zero."""

    def __init__(self, stage: str, returncode: int | None):
        self.stage = stage
        self.returncode = returncode
        super().__init__(f"{stage} exited {returncode}")


def _segment(value: object) -> bool:
    return (
        isinstance(value, str)
        and value not in {"", ".", ".."}
        and not any(char in value for char in "/\\\0")
        and (os.name != "nt" or (":" not in value and not value.endswith((".", " "))))
    )


def _safe_relative_parts(relative: object) -> list[str] | None:
    if not isinstance(relative, str) or not relative:
        return None
    parts = relative.split("/")
    if not all(_segment(part) for part in parts):
        return None
    return parts


def _require_ticket(ticket: object) -> None:
    if not _segment(ticket):
        raise ValueError(f"ticket must be a single path segment: {ticket!r}")


def _valid_device_id(value: object) -> bool:
    return (
        type(value) is str
        and bool(value.strip())
        and _segment(value)
        and "," not in value
        and "\0" not in value
    )


def _validate_device_groups(device_groups: object, device_ids: object) -> list[list[str]]:
    """Validate that ``device_groups`` is a clean partition of ``device_ids``.

    Requires a non-empty list of non-empty lists of distinct non-empty string
    device identities whose pairwise-disjoint union equals ``set(device_ids)``.
    """
    if (
        not isinstance(device_ids, list)
        or not device_ids
        or not all(_valid_device_id(item) for item in device_ids)
        or len(set(device_ids)) != len(device_ids)
    ):
        raise RoundPlanError("device_ids must list distinct device identities")
    if not isinstance(device_groups, list) or not device_groups:
        raise RoundPlanError("device_groups must be a non-empty list of non-empty device id lists")
    allowed = set(device_ids)
    seen: set[str] = set()
    normalized: list[list[str]] = []
    for group in device_groups:
        if not isinstance(group, list) or not group:
            raise RoundPlanError(
                "each device_groups entry must be a non-empty list of device ids"
            )
        norm_group: list[str] = []
        for item in group:
            if not _valid_device_id(item):
                raise RoundPlanError(
                    "device_groups entries must contain non-empty string device ids"
                )
            if item not in allowed:
                raise RoundPlanError(f"device_groups references unknown device id: {item}")
            if item in seen:
                raise RoundPlanError(
                    f"device_groups contains duplicate or overlapping device id: {item}"
                )
            seen.add(item)
            norm_group.append(item)
        normalized.append(norm_group)
    missing = [device for device in device_ids if device not in seen]
    if missing:
        raise RoundPlanError(
            f"device_groups must partition device_ids exactly; missing: {', '.join(missing)}"
        )
    return normalized


def _load_round_plan(round_dir: Path) -> dict:
    """Load ``round-plan.json`` and validate ``device_groups`` fail-closed if present."""
    plan = json.loads((round_dir / "round-plan.json").read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise RoundPlanError("round plan must be an object")
    if "device_groups" in plan:
        groups = _validate_device_groups(plan["device_groups"], plan.get("device_ids"))
        max_group_size = max(len(group) for group in groups)
        lanes = plan.get("lanes")
        if not isinstance(lanes, list):
            raise RoundPlanError("round plan lanes must be a list")
        for lane in lanes:
            if not isinstance(lane, dict):
                raise RoundPlanError("round plan lane must be an object")
            count = lane.get("device_count", 1)
            if type(count) is not int or count < 1:
                raise RoundPlanError("lane device_count must be a positive integer")
            if count > max_group_size:
                lane_id = lane.get("id", "<unknown>")
                raise RoundPlanError(
                    f"{lane_id} device_count ({count}) exceeds largest device_groups size"
                    f" ({max_group_size})"
                )
        plan["device_groups"] = groups
    return plan


def _host_paths(value) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str)
        and Path(item).is_absolute()
        and item != "/"
        and ".." not in Path(item).parts
        for item in value
    )


def _match(path: str, patterns: list[str]) -> bool:
    return any(fnmatch(path, pattern) for pattern in patterns)


def _snapshot(root: Path) -> tuple[dict[str, str], list[str]]:
    """Hash regular files and their executable bits. Symlinks are reported, not read."""
    hashes: dict[str, str] = {}
    blocked: list[str] = []
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        _scan(root_fd, "", hashes, blocked)
    finally:
        os.close(root_fd)
    return hashes, blocked


def _open_regular(name: str, dirfd: int) -> int | None:
    """Open without following a link or blocking on a FIFO; refuse anything not regular."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dirfd)
    except OSError:
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        return None
    return fd


def _scan(dirfd: int, prefix: str, hashes: dict[str, str], blocked: list[str]) -> None:
    for name in os.listdir(dirfd):
        if name in {".", "..", ".git"}:
            continue
        relative = f"{prefix}/{name}" if prefix else name
        try:
            info = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
        except OSError:
            blocked.append(relative)
            continue
        if stat.S_ISLNK(info.st_mode):
            blocked.append(relative)
            continue
        if stat.S_ISDIR(info.st_mode):
            try:
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dirfd)
            except OSError:
                blocked.append(relative)
                continue
            try:
                _scan(child, relative, hashes, blocked)
            finally:
                os.close(child)
            continue
        if not stat.S_ISREG(info.st_mode):
            blocked.append(relative)
            continue
        file_fd = _open_regular(name, dirfd)
        if file_fd is None:
            blocked.append(relative)
            continue
        try:
            hashes[relative] = _digest_fd(file_fd)
        finally:
            os.close(file_fd)


_CHUNK = 1024 * 1024


def _digest_fd(file_fd: int) -> str:
    """Stream one open file. Only the digest is kept."""
    executable = stat.S_IMODE(os.fstat(file_fd).st_mode) & 0o111
    hasher = hashlib.sha256()
    hasher.update(bytes([executable]))
    while True:
        block = os.read(file_fd, _CHUNK)
        if not block:
            break
        hasher.update(block)
    return hasher.hexdigest()


def _open_regular_at(root: Path, relative: str) -> int | None:
    parts = _safe_relative_parts(relative)
    if parts is None:
        return None
    dirfd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            try:
                child = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dirfd
                )
            except OSError:
                return None
            os.close(dirfd)
            dirfd = child
        return _open_regular(parts[-1], dirfd)
    finally:
        os.close(dirfd)


def _stream_copy(root: Path, relative: str, target: Path) -> str | None:
    """Copy one regular file in chunks. The digest matches ``_snapshot``."""
    file_fd = _open_regular_at(root, relative)
    if file_fd is None:
        return None
    try:
        out = os.open(
            target,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
        try:
            executable = stat.S_IMODE(os.fstat(file_fd).st_mode) & 0o111
            hasher = hashlib.sha256()
            hasher.update(bytes([executable]))
            while True:
                block = os.read(file_fd, _CHUNK)
                if not block:
                    break
                hasher.update(block)
                view = memoryview(block)
                while view:
                    view = view[os.write(out, view) :]
            source_digest = hasher.hexdigest()
        finally:
            os.close(out)
    finally:
        os.close(file_fd)
    current = stat.S_IMODE(os.lstat(target).st_mode)
    os.chmod(target, (current & ~0o111) | executable)
    if stat.S_IMODE(os.lstat(target).st_mode) & 0o111 != executable:
        return None
    landed_fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        landed = _digest_fd(landed_fd)
    finally:
        os.close(landed_fd)
    if landed != source_digest:
        return None
    return source_digest


def _digest_at(root: Path, relative: str) -> str | None:
    """Digest one regular file without following links, or return None."""
    file_fd = _open_regular_at(root, relative)
    if file_fd is None:
        return None
    try:
        return _digest_fd(file_fd)
    finally:
        os.close(file_fd)


def _read_nofollow(root: Path, relative: str) -> bytes | None:
    """Read one regular file through no-follow parent components, or return None."""
    file_fd = _open_regular_at(root, relative)
    if file_fd is None:
        return None
    try:
        chunks = []
        while True:
            block = os.read(file_fd, 1024 * 1024)
            if not block:
                break
            chunks.append(block)
        return b"".join(chunks)
    finally:
        os.close(file_fd)


def _refusal(reason: str, **fields) -> dict:
    body = {"submitted": False, "outside": [], "deleted": [], "rejected": [], "ticket": None}
    body.update(fields)
    body["reason"] = reason
    return body


def _tree_digest(root: Path) -> str:
    """Digest regular-file bytes and executable bits. Symlinks and unreadable paths are refused."""
    hashes, blocked = _snapshot(root)
    if blocked:
        raise RoundPlanError(f"incumbent has unreadable paths: {sorted(blocked)}")
    return digest({"files": hashes})


def _incumbent_mismatch(plan: dict, incumbent: Path) -> str | None:
    try:
        actual = _tree_digest(incumbent)
    except RoundPlanError as exc:
        return str(exc)
    if actual != plan.get("incumbent_tree_digest"):
        return "incumbent tree does not match the frozen digest"
    return None


def _promote_snapshot(source: Path, destination: Path, expected_hash: str) -> None:
    """Copy the verified files only when they still match the measured fingerprint."""
    hashes, blocked = _snapshot(source)
    if blocked:
        raise ValueError(f"unreadable paths: {sorted(blocked)}")
    if digest({"files": hashes}) != expected_hash:
        if destination.exists():
            shutil.rmtree(destination)
        raise ValueError("promoted tree does not match the measured snapshot")
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    try:
        for relative, expected in hashes.items():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if _stream_copy(source, relative, target) != expected:
                raise ValueError(f"snapshot changed during promotion: {relative}")
    except (OSError, ValueError):
        shutil.rmtree(destination)
        raise


def _freeze_incumbent(round_dir: Path, incumbent: Path) -> Path:
    """Copy the incumbent that just matched the digest. Close reads this tree."""
    frozen = round_dir / "candidates" / "frozen-incumbent"
    if frozen.exists():
        shutil.rmtree(frozen)
    frozen.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(incumbent, frozen, ignore=shutil.ignore_patterns(".git"))
    return frozen


def _acquire_close(round_dir: Path):
    try:
        return DeviceLease(round_dir / "round-locks").acquire("close")
    except LeaseError:
        return None


def _lane(plan: dict, lane_id: str) -> dict:
    matches = [lane for lane in plan["lanes"] if lane["id"] == lane_id]
    if len(matches) != 1:
        raise RoundPlanError(f"unknown lane: {lane_id}")
    return matches[0]


def prepare_parallel_round(
    spec: dict,
    incumbent: Path,
    round_dir: Path,
    device_groups: list[list[str]] | None = None,
) -> dict:
    """Validate lane scopes and write ``round-plan.json``. The digest covers the validated body."""
    if not isinstance(spec, dict):
        raise RoundPlanError("round spec must be an object")
    lanes = spec.get("lanes")
    if not isinstance(lanes, list) or not lanes:
        raise RoundPlanError("round spec needs at least one lane")
    protected = spec.get("protected", [])
    if not isinstance(protected, list):
        raise RoundPlanError("protected paths must be a list of globs")
    devices = spec.get("device_ids")
    if (
        not isinstance(devices, list)
        or not devices
        or not all(_segment(item) and "," not in item for item in devices)
        or len(set(devices)) != len(devices)
    ):
        raise RoundPlanError("device_ids must list distinct device identities")
    normalized_groups: list[list[str]] | None = None
    if "device_groups" in spec:
        normalized_groups = _validate_device_groups(spec["device_groups"], devices)
    if device_groups is not None:
        arg_groups = _validate_device_groups(device_groups, devices)
        if normalized_groups is not None and normalized_groups != arg_groups:
            raise RoundPlanError("device_groups must not conflict between spec and argument")
        normalized_groups = arg_groups
    max_group_size = (
        max(len(group) for group in normalized_groups) if normalized_groups is not None else None
    )
    metric = spec.get("metric")
    if (
        not isinstance(metric, dict)
        or not {"name", "better"}
        <= set(metric)
        <= {"name", "better", "repeats", "min_improvement_pct"}
        or not isinstance(metric["name"], str)
        or not metric["name"]
        or not isinstance(metric["better"], str)
        or metric["better"] not in DIRECTIONS
    ):
        raise RoundPlanError("metric needs a name and better: lower or higher")
    repeats = metric.get("repeats", 1)
    if type(repeats) is not int or repeats < 1:
        raise RoundPlanError("metric repeats must be a positive integer")
    threshold = metric.get("min_improvement_pct", 0)
    try:
        validate_joint_gate(1, metric["better"], threshold)
    except ValueError as exc:
        raise RoundPlanError(f"metric {exc}") from exc
    minimum_pairs = spec.get("minimum_pairs", 1)
    if type(minimum_pairs) is not int or isinstance(minimum_pairs, bool) or minimum_pairs < 1:
        raise RoundPlanError("minimum_pairs must be a positive integer")
    validation = spec.get("validation")
    if validation is not None and (
        not isinstance(validation, list)
        or not validation
        or any(type(item) is not str for item in validation)
    ):
        raise RoundPlanError("validation must be a non-empty argv list")
    device_model = spec.get("device_model")
    if device_model is not None and (type(device_model) is not str or not device_model):
        raise RoundPlanError("device_model must be a non-empty string")
    backend = spec.get("backend")
    if backend is not None:
        if type(backend) is not str or not backend.strip():
            raise RoundPlanError("backend must be a non-empty string")
        backend = backend.strip()
    timeout = spec.get("command_timeout_seconds", 30)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise RoundPlanError("command_timeout_seconds must be a positive number")
    device_paths = spec.get("device_paths", {})
    if not isinstance(device_paths, dict) or not all(
        _host_paths(paths) for paths in device_paths.values()
    ):
        raise RoundPlanError("device_paths must map device ids to absolute host paths")
    if device_paths and set(device_paths) != set(devices):
        raise RoundPlanError("device_paths must list every device id and nothing else")
    shared_paths = spec.get("shared_device_paths", [])
    runtime_paths = spec.get("runtime_paths", [])
    if not _host_paths(shared_paths) or not _host_paths(runtime_paths):
        raise RoundPlanError("shared_device_paths and runtime_paths must be absolute host paths")
    env = spec.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(key, str) and key and isinstance(value, str) for key, value in env.items()
    ):
        raise RoundPlanError("env must map names to strings")
    seen_entries: set[str] = set()
    seen_ids: set[str] = set()
    hashes, blocked = _snapshot(incumbent)
    if blocked:
        raise RoundPlanError(f"incumbent has unreadable paths: {sorted(blocked)}")
    incumbent_tree_digest = digest({"files": hashes})
    files = sorted(hashes)
    normalized = []
    for lane in lanes:
        lane_id = lane.get("id")
        entry = lane.get("entry")
        plane = lane.get("plane")
        globs = lane.get("globs")
        if not _segment(lane_id) or lane_id in seen_ids:
            raise RoundPlanError("each lane needs its own id")
        if not isinstance(entry, str) or not entry:
            raise RoundPlanError("each lane needs one search-plan entry")
        if entry in seen_entries:
            raise RoundPlanError(f"two lanes pursue {entry}")
        if type(plane) is not str or plane not in PLANES:
            raise RoundPlanError("a lane must name exactly one plane")
        if not isinstance(globs, list) or not globs or any(type(item) is not str for item in globs):
            raise RoundPlanError("a lane needs path globs")
        if type(lane.get("cap")) is not int or type(lane.get("per_attempt_worst_case")) is not int:
            raise RoundPlanError("cap and per-attempt cost must come from the plan")
        try:
            parse_deadline(lane.get("deadline_utc"))
        except BudgetError as exc:
            raise RoundPlanError("each lane needs a timezone-aware deadline") from exc
        count = lane.get("device_count", 1)
        if type(count) is not int or count < 1:
            raise RoundPlanError(f"{lane_id} device_count must be a positive integer")
        if max_group_size is not None and count > max_group_size:
            raise RoundPlanError(
                f"{lane_id} device_count ({count}) exceeds largest device_groups size"
                f" ({max_group_size})"
            )
        if any(_match(path, globs) and _match(path, protected) for path in files):
            raise RoundPlanError(f"{lane_id} reaches a protected path")
        seen_ids.add(lane_id)
        seen_entries.add(entry)
        normalized.append({**lane, "device_count": count})
    demand = sum(lane["device_count"] for lane in normalized)
    if demand > len(devices):
        raise RoundPlanError(
            f"lanes ask for {demand} devices in total but device_ids lists {len(devices)}"
        )
    for index, lane in enumerate(normalized):
        for other in normalized[index + 1 :]:
            shared = set(lane["globs"]) & set(other["globs"])
            shared.update(
                path
                for path in files
                if _match(path, lane["globs"]) and _match(path, other["globs"])
            )
            if shared:
                raise RoundPlanError(f"{lane['id']} overlaps {other['id']}")
    body = {
        "round_id": spec["round_id"],
        "device_ids": list(devices),
        "metric": {
            "name": metric["name"],
            "better": metric["better"],
            "repeats": repeats,
            "min_improvement_pct": threshold,
        },
        "command_timeout_seconds": timeout,
        "device_paths": {device: list(device_paths[device]) for device in device_paths},
        "shared_device_paths": list(shared_paths),
        "runtime_paths": list(runtime_paths),
        "env": dict(env),
        "incumbent_id": spec["incumbent_id"],
        "incumbent_tree_digest": incumbent_tree_digest,
        "protected": protected,
        "build": list(spec.get("build", [])),
        "trial": list(spec.get("trial", [])),
        "validation": list(validation) if validation is not None else None,
        "device_model": device_model,
        "minimum_pairs": minimum_pairs,
        "lanes": normalized,
    }
    if backend is not None and backend != "cuda":
        body["backend"] = backend
    if normalized_groups is not None:
        body["device_groups"] = normalized_groups
    body["round_digest"] = digest(body)
    round_dir.mkdir(parents=True, exist_ok=True)
    write_json(round_dir / "round-plan.json", body)
    return body


def submit_parallel_ticket(
    round_dir: Path, lane_id: str, incumbent: Path, work: Path, *, now: datetime | None = None
) -> dict:
    """Copy in-glob changes to the outbox. The same manifest always returns the same ticket.

    The payload directory and the metadata file beside it are one publication.
    A directory without matching metadata is not a ticket: it is removed and
    written again. A metadata write that fails removes both and reports refusal.
    """
    if (round_dir / "close.json").exists():
        return _refusal("round closed")
    lock = _acquire_close(round_dir)
    if lock is None:
        return _refusal("round closing")
    try:
        if (round_dir / "close.json").exists():
            return _refusal("round closed")
        return _submit_holding_lock(round_dir, lane_id, incumbent, work, now=now)
    finally:
        lock.release()


def _submit_holding_lock(
    round_dir: Path, lane_id: str, incumbent: Path, work: Path, *, now: datetime | None = None
) -> dict:
    moment = now or datetime.now(timezone.utc)
    plan = _load_round_plan(round_dir)
    mismatch = _incumbent_mismatch(plan, incumbent)
    if mismatch:
        return _refusal(mismatch)
    lane = _lane(plan, lane_id)
    try:
        ensure_open(lane["deadline_utc"], moment)
    except BudgetError as exc:
        return _refusal(str(exc))
    before, _incumbent_blocked = _snapshot(incumbent)
    after, blocked = _snapshot(work)
    changed = sorted(
        path for path in set(before) | set(after) if before.get(path) != after.get(path)
    )
    known = set(before) | set(after) | set(changed)
    linked = [
        path
        for path in blocked
        if any(item == path or item.startswith(path + "/") for item in known)
    ]
    if linked:
        return _refusal("symlink", rejected=sorted(linked))
    deleted = [path for path in changed if path not in after and _match(path, lane["globs"])]
    if deleted:
        return _refusal("deletion", deleted=deleted)
    outside = [path for path in changed if not _match(path, lane["globs"])]
    if outside or not changed:
        return _refusal("unchanged" if not changed else "outside", outside=outside)
    # Concrete paths, including newly created files: prepare only saw the incumbent.
    protected_hits = [path for path in changed if _match(path, plan.get("protected") or [])]
    if protected_hits:
        return _refusal("protected", rejected=protected_hits)
    others = [other for other in plan["lanes"] if other["id"] != lane_id]
    shared = [
        path
        for path in changed
        if any(_match(path, other["globs"]) for other in others)
    ]
    if shared:
        return _refusal("overlap", rejected=shared)
    manifest = {path: after[path] for path in changed}
    ticket = digest(
        {"round_digest": plan["round_digest"], "lane_id": lane_id, "manifest": manifest}
    )[:16]
    staging = round_dir / "submit-staging" / ticket
    if staging.exists():
        shutil.rmtree(staging)
    try:
        for path in changed:
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            copied = _stream_copy(work, path, target)
            if copied != after[path]:
                return _refusal("changed during submit", rejected=[path])
        destination = round_dir / "outbox" / ticket
        metadata = _ticket_metadata_path(destination)
        record = {"ticket": ticket, "lane_id": lane_id, "files": manifest, "deleted": []}
        if not _ticket_is_published(destination, metadata, record):
            _discard_unpublished_ticket(destination, metadata)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staging, destination)
            try:
                write_json(metadata, record)
            except OSError:
                _discard_unpublished_ticket(destination, metadata)
                raise
    except OSError:
        return _refusal("symlink", rejected=list(changed))
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if staging.parent.exists() and not any(staging.parent.iterdir()):
            staging.parent.rmdir()
    return {"submitted": True, "outside": [], "deleted": [], "rejected": [], "ticket": ticket}


def _ticket_metadata_path(overlay: Path) -> Path:
    """Coordinator record beside the payload directory.

    The record must not live inside the overlay: a project file named
    ``manifest.json`` (root or nested) is a legitimate payload.
    """
    return overlay.parent / f"{overlay.name}.json"


def _ticket_is_published(destination: Path, metadata: Path, record: dict) -> bool:
    """True only when the metadata and every payload file match this manifest."""
    if not destination.is_dir() or destination.is_symlink() or not metadata.is_file():
        return False
    try:
        stored = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if stored != record:
        return False
    files = stored.get("files")
    if not isinstance(files, dict):
        return False
    return all(
        _digest_at(destination, relative) == expected for relative, expected in files.items()
    )


def _discard_unpublished_ticket(destination: Path, metadata: Path) -> None:
    """Remove a payload directory and metadata file that are not a finished ticket."""
    if destination.is_dir() and not destination.is_symlink():
        shutil.rmtree(destination)
    elif destination.exists() or destination.is_symlink():
        destination.unlink()
    if metadata.is_file() or metadata.is_symlink():
        metadata.unlink()


def _ledger_path(round_dir: Path, lane_id: str) -> Path:
    return round_dir / "ledgers" / f"{lane_id}.json"


def _load_ledger(round_dir: Path, plan: dict, lane: dict) -> Ledger:
    if not isinstance(plan, dict) or not isinstance(lane, dict):
        raise BudgetError("Invalid round plan or lane")
    expected_key = LaneKey(plan.get("round_digest"), lane.get("id"))
    expected_cap = lane.get("cap")
    if type(expected_cap) is not int or expected_cap < 1:
        raise BudgetError("Expected positive integer lane cap")
    path = _ledger_path(round_dir, expected_key.lane_id)
    if not path.exists():
        return empty_ledger(expected_key.round_digest, expected_key.lane_id, expected_cap)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
        raise BudgetError("Invalid ledger JSON") from exc
    if not isinstance(raw, dict):
        raise BudgetError("Invalid ledger document")
    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, list) or not all(
        isinstance(item, dict) for item in raw_entries
    ):
        raise BudgetError("Invalid ledger entries")
    try:
        entries = tuple(
            Entry(
                Binding(item["plan_digest"], item["run_id"], item["worst_case"]),
                item["phase"],
                item["actual_cost"],
            )
            for item in raw_entries
        )
        ledger = Ledger(
            LaneKey(raw["round_digest"], raw["lane_id"]),
            Genesis(raw["evidence"], raw["legacy_charge"]),
            raw["cap"],
            raw["revision"],
            entries,
        )
    except KeyError as exc:
        raise BudgetError(f"Missing ledger field: {exc.args[0]}") from exc
    if ledger.key != expected_key:
        raise BudgetError("ledger does not match the frozen round plan lane")
    if ledger.cap != expected_cap:
        raise BudgetError("ledger cap does not match the frozen round plan")
    return ledger


def _save_ledger(round_dir: Path, ledger) -> None:
    write_json(
        _ledger_path(round_dir, ledger.key.lane_id),
        {
            "round_digest": ledger.key.round_digest,
            "lane_id": ledger.key.lane_id,
            "evidence": ledger.genesis.evidence,
            "legacy_charge": ledger.genesis.legacy_charge,
            "cap": ledger.cap,
            "revision": ledger.revision,
            "entries": [
                {
                    "plan_digest": entry.binding.plan_digest,
                    "run_id": entry.binding.run_id,
                    "worst_case": entry.binding.worst_case,
                    "phase": entry.phase,
                    "actual_cost": entry.actual_cost,
                }
                for entry in ledger.entries
            ],
        },
    )


def materialize(incumbent: Path, overlays: list[Path], destination: Path) -> None:
    """Copy the incumbent, then apply each overlay whose bytes match its manifest.

    A missing or modified payload raises ``ValueError`` and leaves no destination.
    Links are not followed.
    """
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(incumbent, destination)
    try:
        dest_root = destination.resolve()
        for overlay in overlays:
            manifest = json.loads(_ticket_metadata_path(overlay).read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("ticket manifest must be an object")
            files = manifest.get("files")
            if not isinstance(files, dict):
                raise ValueError("ticket manifest files must be an object")
            for relative, expected in files.items():
                parts = _safe_relative_parts(relative)
                if parts is None:
                    raise ValueError(f"invalid overlay path in ticket manifest: {relative!r}")
                if not isinstance(expected, str):
                    raise ValueError(f"invalid digest in ticket manifest: {relative}")
                if _digest_at(overlay, relative) != expected:
                    raise ValueError(f"payload does not match the ticket manifest: {relative}")
                cursor = destination
                for part in parts[:-1]:
                    cursor = cursor / part
                    if cursor.is_symlink():
                        raise ValueError(f"overlay path crosses a symlink: {relative}")
                target = cursor / parts[-1]
                if target.is_symlink() or not target.resolve().is_relative_to(dest_root):
                    raise ValueError(f"overlay path escapes destination: {relative}")
                target.parent.mkdir(parents=True, exist_ok=True)
                if _stream_copy(overlay, relative, target) != expected:
                    raise ValueError(f"payload does not match the ticket manifest: {relative}")
    except (OSError, ValueError, KeyError, TypeError):
        shutil.rmtree(destination)
        raise


def _command(template: list[str], result: Path | None, device: str) -> tuple[str, ...]:
    parts = (part.replace("{device}", device) for part in template)
    if result is None:
        return tuple(parts)
    return tuple(part.replace("{result}", str(result)) for part in parts)


def _record(round_dir: Path, ticket: str, **fields) -> dict:
    body = {"ticket": ticket, "synthetic": True, **fields}
    write_json(round_dir / "results" / f"{ticket}.json", body)
    return body


def _ticket_entry(ledger, ticket: str):
    suffix = f"@{ticket}"
    for entry in ledger.entries:
        if entry.binding.run_id.endswith(suffix):
            return entry
    return None


def _device_view(plan: dict, devices: list[str]) -> dict:
    """Confined-view extras for the held devices: their nodes, the runtime and the env."""
    device = ",".join(devices)
    nodes = list(plan["shared_device_paths"])
    for held in devices:
        nodes.extend(plan["device_paths"].get(held, []))
    return {
        "device_paths": tuple(Path(path) for path in nodes),
        "runtime_paths": tuple(Path(path) for path in plan["runtime_paths"]),
        "env": {key: value.replace("{device}", device) for key, value in plan["env"].items()},
    }


def _tree_identity(root: Path, exclude: Path | None = None) -> dict:
    """Fingerprint a tree by hashing regular files. Never invokes host ``git``.

    Build runs as a writable candidate and may rewrite ``.git``; calling
    ``repository_identity`` afterward would execute planted ``diff.external`` /
    ``core.fsmonitor`` hooks outside confinement. This digest stays inert.
    """
    root = Path(root).resolve()
    identity: dict = {"path": str(root), "available": False, "tool": "directory"}
    try:
        hashes, blocked = _snapshot(root)
        if blocked:
            raise ValueError(f"unreadable paths: {sorted(blocked)}")
        if exclude is not None:
            excluded = Path(exclude).resolve()
            hashes = {
                path: digest_value
                for path, digest_value in hashes.items()
                if not (root / path).resolve().is_relative_to(excluded)
            }
        snapshot_hash = digest({"files": hashes})
        identity.update(
            available=True,
            snapshot_hash=snapshot_hash,
            dirty=False,
            files=len(hashes),
        )
    except (OSError, ValueError) as exc:
        identity["error"] = str(exc)
    return identity


def _run_confined(
    plan: dict,
    stage: str,
    argv: tuple[str, ...],
    cwd: Path,
    writable: tuple[Path, ...],
    readable: tuple[Path, ...],
    devices: list[str],
    deadline_utc: str | None,
    *,
    backend,
    current,
) -> None:
    remaining = plan["command_timeout_seconds"]
    if deadline_utc is not None:
        remaining = min(seconds_remaining(deadline_utc, current()), remaining)
    try:
        record = confined_execute(
            argv,
            cwd,
            writable,
            readable,
            time.monotonic() + remaining,
            backend=backend,
            **_device_view(plan, devices),
        )
    except subprocess.TimeoutExpired as exc:
        raise ConfinementUnavailable(f"{stage} timed out") from exc
    status = record.get("status")
    if status == "failed":
        raise CommandFailed(stage, record.get("returncode"))
    if status != "completed":
        raise ConfinementUnavailable(f"{stage} {status}")


def _confined_trial(
    plan: dict, devices: list[str], deadline_utc: str, *, backend, current, failures: list[str]
):
    """``execute`` for ``run_experiment``: one command in confinement, never past the lane deadline.

    The trial directory is the only writable path and the repository is read-only.
    An unreaped command propagates so the caller can quarantine its devices.
    """
    view = _device_view(plan, devices)

    def execute(command, cwd, trial_dir, deadline, metric_key):
        trial_dir.mkdir(parents=True)
        result = trial_dir / "result.json"
        argv = tuple(part.replace("{result}", str(result)) for part in command)
        record = {
            "status": "pending",
            "argv": list(argv),
            "cwd": str(cwd),
            "returncode": None,
            "result_path": str(result),
            "metric": None,
            "metric_error": None,
        }
        try:
            remaining = min(
                deadline - time.monotonic(),
                plan["command_timeout_seconds"],
                seconds_remaining(deadline_utc, current()),
            )
            if remaining <= 0:
                raise BudgetError("run deadline passed")
            outcome = confined_execute(
                argv,
                cwd,
                (trial_dir,),
                (cwd,),
                time.monotonic() + remaining,
                backend=backend,
                **view,
            )
            record.update(status=outcome.get("status"), returncode=outcome.get("returncode"))
            for stream in ("stdout", "stderr"):
                (trial_dir / f"{stream}.log").write_text(
                    outcome.get(stream) or "", encoding="utf-8"
                )
        except UnreapedCommand:
            raise
        except BudgetError as exc:
            record.update(status="timeout", error=str(exc))
        except subprocess.TimeoutExpired:
            record.update(status="timeout", error="command timed out")
        except ConfinementUnavailable as exc:
            # Infrastructure refusal is not a quality-gate failure: evaluate maps
            # status "failed" to FAIL, while "error" stays incomplete / INCONCLUSIVE.
            status = "timeout" if "timed out" in str(exc) else "error"
            record.update(status=status, error=str(exc))
        if record["status"] == "completed" and metric_key is not None:
            try:
                document = json.loads(result.read_text(encoding="utf-8"))
                record["metric"] = read_metric(document, metric_key)
            except (OSError, ValueError, TypeError) as exc:
                record["metric_error"] = str(exc)
        if record.get("error") or record["metric_error"]:
            failures.append(record.get("error") or record["metric_error"])
        write_json(trial_dir / "execution.json", record)
        return record

    return execute


def _run_spec(
    plan: dict,
    candidate: Path,
    incumbent: Path,
    devices: list[str],
    output_dir: Path,
    seconds_left: float,
) -> RunSpec:
    device = ",".join(devices)
    trial = _command(plan["trial"], None, device)
    validation = plan.get("validation")
    return RunSpec(
        repo=str(incumbent),
        candidate_repo=str(candidate),
        baseline_command=trial,
        candidate_command=trial,
        validation_command=_command(validation, None, device) if validation else None,
        metric_key=f"metrics.{plan['metric']['name']}",
        metric_unit="metric",
        direction="minimize" if plan["metric"]["better"] == "lower" else "maximize",
        repetitions=plan["metric"]["repeats"],
        min_improvement_pct=plan["metric"].get("min_improvement_pct", 0),
        max_minutes=min(seconds_left, 7 * 24 * 3600) / 60,
        device_ids=tuple(devices),
        output_dir=str(output_dir),
    )


def _run_experiment(
    spec: RunSpec,
    environment: dict,
    *,
    execute,
    snapshot,
    make_assess: Callable[[RunSpec], Callable],
) -> Path:
    """Run the harness loop with an application-supplied assess port; report is a no-op."""
    return run_experiment_loop(
        spec,
        environment,
        execute=execute,
        snapshot=snapshot,
        assess=make_assess(spec),
        report=lambda _run_dir: None,
    )


def _qualify(
    device_model: str,
    devices: list[str],
    qualify_devices,
    *,
    device_env_var: str = "CUDA_VISIBLE_DEVICES",
) -> None:
    """``qualify_devices`` reads the caller's reservation from ``device_env_var``."""
    previous = os.environ.get(device_env_var)
    os.environ[device_env_var] = ",".join(devices)
    try:
        qualify_devices(count=len(devices), device_model=device_model)
    finally:
        if previous is None:
            os.environ.pop(device_env_var, None)
        else:
            os.environ[device_env_var] = previous


def _hold_from_pool(
    leases: DeviceLease, devices: list[str], count: int, *, early_exit: bool = False
) -> list[tuple[str, object]] | None:
    """Hold ``count`` free devices from ``devices`` in order, or release any partial claim."""
    held: list[tuple[str, object]] = []
    total = len(devices)
    with ExitStack() as rollback:
        try:
            for index, device in enumerate(devices):
                if len(held) == count:
                    break
                if early_exit and len(held) + (total - index) < count:
                    break
                try:
                    lease = leases.acquire(device)
                except LeaseError:
                    continue
                rollback.callback(lease.release)
                held.append((device, lease))
        except BaseException:
            # A release error must not replace the acquisition error.
            with suppress(Exception):
                rollback.close()
            raise
        if len(held) < count:
            return None
        rollback.pop_all()
    return held


def hold_devices(round_dir: Path, plan: dict, count: int) -> list[tuple[str, object]] | None:
    """Hold ``count`` free devices at once, or none. The caller releases what it gets.

    When ``device_groups`` is absent from ``plan``, scans ``device_ids`` linearly.
    When ``device_groups`` is present, validates it fail-closed before acquiring any
    lease and places all ``count`` devices strictly inside one group using
    deterministic first-fit in declared ``device_groups`` order. If no single group
    has ``count`` free devices (including when ``count`` exceeds the largest declared
    group), returns ``None`` with zero leases held.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if "device_groups" in plan:
        groups = _validate_device_groups(plan["device_groups"], plan.get("device_ids"))
        if count > max(len(group) for group in groups):
            return None
        leases = DeviceLease(round_dir / "leases")
        for group in groups:
            if len(group) < count:
                continue
            held = _hold_from_pool(leases, group, count, early_exit=True)
            if held is not None:
                return held
        return None
    leases = DeviceLease(round_dir / "leases")
    return _hold_from_pool(leases, plan["device_ids"], count)


def hold_replica_groups(
    round_dir: Path, plan: dict, group_size: int
) -> list[list[tuple[str, object]]]:
    """Hold every free group of ``group_size`` devices. Tail leftovers stay free.

    Ownership of every complete group stays on a rollback stack until this
    returns. ``hold_devices`` only unwinds the group it is collecting, so an
    I/O error on a later lock must release the groups already stored here
    before the exception leaves. Otherwise the caller's handler keeps those
    handles alive and a retry sees them as busy.
    """
    groups: list[list[tuple[str, object]]] = []
    with ExitStack() as rollback:
        try:
            while True:
                held = hold_devices(round_dir, plan, group_size)
                if held is None:
                    break
                for _device, lease in held:
                    rollback.callback(lease.release)
                groups.append(held)
        except BaseException:
            with suppress(Exception):
                rollback.close()
            raise
        rollback.pop_all()
    return groups


def _hold_devices_for_ticket(
    round_dir: Path,
    plan: dict,
    count: int,
    *,
    qualify_devices,
    device_env_var: str = "CUDA_VISIBLE_DEVICES",
) -> tuple[list[tuple[str, object]] | None, str | None]:
    """Hold and qualify ``count`` devices for a ticket, failing over across declared groups."""

    def qualify_claim(
        held: list[tuple[str, object]],
    ) -> tuple[list[tuple[str, object]] | None, str | None]:
        with ExitStack() as rollback:
            for _device, lease in held:
                rollback.callback(lease.release)
            try:
                if plan.get("device_model"):
                    _qualify(
                        plan["device_model"],
                        [device for device, _lease in held],
                        qualify_devices,
                        device_env_var=device_env_var,
                    )
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                return None, str(exc)
            except BaseException:
                with suppress(Exception):
                    rollback.close()
                raise
            rollback.pop_all()
            return held, None

    if "device_groups" not in plan:
        held = hold_devices(round_dir, plan, count)
        if held is None:
            return None, None
        return qualify_claim(held)

    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    groups = _validate_device_groups(plan["device_groups"], plan.get("device_ids"))
    if count > max(len(group) for group in groups):
        return None, None
    leases = DeviceLease(round_dir / "leases")
    last_qualify_error: str | None = None
    for group in groups:
        if len(group) < count:
            continue
        held = _hold_from_pool(leases, group, count, early_exit=True)
        if held is None:
            continue
        qualified, reason = qualify_claim(held)
        if qualified is not None:
            return qualified, None
        last_qualify_error = reason
    return None, last_qualify_error


def _sample_receipt(replica: str, workload: str, repetition: int, side: str) -> str:
    return f"{replica}:{workload}:{repetition}:{side}"


def _samples_from_replica_run(
    run_dir: Path, *, replica: str, workload: str, repeats: int
) -> tuple[list[dict], dict]:
    """Turn one replica's AB trials into joint_pairs samples and a verified plan.

    Expected arms always appear as rows so a missing file stays a missing arm.
    Callers that decide refuse-vs-retain must count ``ok`` rows, not row count:
    placeholders alone are not readable evidence.
    """
    samples: list[dict] = []
    receipt_plan: dict = {}
    for side_dir, side in (("baseline", "incumbent"), ("candidate", "candidate")):
        for repetition in range(1, repeats + 1):
            receipt = _sample_receipt(replica, workload, repetition, side)
            path = run_dir / side_dir / f"trial-{repetition:03d}" / "execution.json"
            sample = {
                "replica": replica,
                "workload": workload,
                "repetition": repetition,
                "side": side,
                "receipt": receipt,
                "value": None,
                "ok": False,
            }
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                metric = record.get("metric")
                if record.get("status") == "completed" and metric is not None:
                    sample["value"] = metric
                    sample["ok"] = True
            samples.append(sample)
            receipt_plan[receipt] = {
                "replica": replica,
                "workload": workload,
                "repetition": repetition,
                "side": side,
            }
    return samples, receipt_plan


def _readable_trial_count(samples: list[dict]) -> int:
    """Count rows that actually carried a completed metric, not placeholders."""
    return sum(1 for sample in samples if sample.get("ok"))


def _write_joint_close_evidence(
    evidence_dir: Path,
    *,
    replicas: list,
    samples: list,
    receipt_plan: dict,
    minimum_pairs: int,
    better: str,
    min_improvement_pct,
    promotable: bool,
    status: str,
    reason: str | None = None,
) -> str:
    """Persist the joint evidence bundle. ``status`` is closed or refused."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    gate = {
        "minimum_pairs": minimum_pairs,
        "better": better,
        "min_improvement_pct": min_improvement_pct,
        "promotable": promotable,
        "status": status,
        "finalized": status == "closed",
    }
    if reason is not None:
        gate["reason"] = reason
    write_json(evidence_dir / "replicas.json", replicas)
    write_json(evidence_dir / "gate.json", gate)
    write_json(evidence_dir / "samples.json", samples)
    write_json(evidence_dir / "receipt-plan.json", receipt_plan)
    return joint_evidence_digest(
        {name: (evidence_dir / name).read_bytes() for name in JOINT_EVIDENCE_FILES}
    )


def serve_parallel_ticket(
    round_dir: Path,
    ticket: str,
    incumbent: Path,
    *,
    backend,
    make_assess: Callable[[RunSpec], Callable],
    qualify_devices,
    device_env_var: str = "CUDA_VISIBLE_DEVICES",
    now: datetime | None = None,
    clock=None,
) -> dict:
    """Measure one ticket on the lane's ``device_count`` free devices. A busy lane or too
    few free devices leaves it queued and does not reserve an attempt.

    ``make_assess`` binds Benchmark (or other) gates for one ``RunSpec``; Harness
    only calls the returned assess port. ``now`` is accepted for older callers and
    is not a frozen deadline. Every admission and command reads ``clock`` or the
    current time again.
    """
    del now
    _require_ticket(ticket)

    def current() -> datetime:
        if clock is not None:
            return clock()
        return datetime.now(timezone.utc)

    plan = _load_round_plan(round_dir)
    result_path = round_dir / "results" / f"{ticket}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    mismatch = _incumbent_mismatch(plan, incumbent)
    if mismatch:
        return {"ticket": ticket, "status": "rejected", "reason": mismatch}
    overlay = round_dir / "outbox" / ticket
    manifest = json.loads(_ticket_metadata_path(overlay).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("ticket manifest must be an object")
    if manifest.get("deleted"):
        return _record(round_dir, ticket, status="rejected", reason="deletion")
    lane = _lane(plan, manifest["lane_id"])
    try:
        lane_lock = DeviceLease(round_dir / "lane-locks").acquire(lane["id"])
    except LeaseError:
        return {"ticket": ticket, "status": "queued"}
    try:
        if result_path.exists():
            return json.loads(result_path.read_text(encoding="utf-8"))
        entry = _ticket_entry(_load_ledger(round_dir, plan, lane), ticket)
        if entry is not None and entry.phase == "cancelled":
            return _record(
                round_dir, ticket, status="rejected", reason="attempt was cancelled at the deadline"
            )
        if entry is not None and entry.phase != "reserved":
            return _record(
                round_dir,
                ticket,
                status="unsettled",
                reason=f"{entry.phase} execution was not settled",
            )
        try:
            ensure_open(lane["deadline_utc"], current())
        except BudgetError as exc:
            if entry is not None:
                _save_ledger(
                    round_dir,
                    advance(_load_ledger(round_dir, plan, lane), entry.binding, "cancelled"),
                )
            return _record(round_dir, ticket, status="rejected", reason=str(exc))
        held, reason = _hold_devices_for_ticket(
            round_dir,
            plan,
            lane["device_count"],
            qualify_devices=qualify_devices,
            device_env_var=device_env_var,
        )
        if held is None:
            if reason is not None:
                return {"ticket": ticket, "status": "queued", "reason": reason}
            return {"ticket": ticket, "status": "queued"}
        try:
            return _measure(
                round_dir,
                plan,
                lane,
                ticket,
                overlay,
                incumbent,
                [device for device, _lease in held],
                backend=backend,
                make_assess=make_assess,
                current=current,
                reserved=entry,
            )
        finally:
            for _device, lease in held:
                lease.release()
    finally:
        lane_lock.release()


def _measure(
    round_dir: Path,
    plan: dict,
    lane: dict,
    ticket: str,
    overlay: Path,
    incumbent: Path,
    devices: list[str],
    *,
    backend,
    make_assess: Callable[[RunSpec], Callable],
    current,
    reserved=None,
) -> dict:
    """``reserved`` is this ticket's surviving reservation from an interrupted serve."""
    candidate = round_dir / "candidates" / ticket
    try:
        materialize(incumbent, [overlay], candidate)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"ticket": ticket, "status": "rejected", "reason": str(exc)}
    ledger = _load_ledger(round_dir, plan, lane)
    if reserved is not None:
        binding = reserved.binding
    else:
        try:
            ledger, binding = admit_attempt(plan, ledger, lane["id"], current(), token=ticket)
        except BudgetError as exc:
            shutil.rmtree(candidate, ignore_errors=True)
            return _record(round_dir, ticket, status="rejected", reason=str(exc))
        _save_ledger(round_dir, ledger)
    try:
        seconds_remaining(lane["deadline_utc"], current())
    except BudgetError as exc:
        _save_ledger(round_dir, advance(ledger, binding, "cancelled"))
        return _record(round_dir, ticket, status="rejected", reason=str(exc))
    ledger = advance(ledger, binding, "claimed")
    _save_ledger(round_dir, ledger)
    failures: list[str] = []
    try:
        if plan["build"]:
            build_dir = candidate / "build-output"
            build_dir.mkdir(parents=True, exist_ok=True)
            _run_confined(
                plan,
                "build",
                _command(plan["build"], None, ",".join(devices)),
                candidate,
                (candidate, build_dir),
                (),
                devices,
                lane["deadline_utc"],
                backend=backend,
                current=current,
            )
        spec = _run_spec(
            plan,
            candidate,
            incumbent,
            devices,
            round_dir / "runs" / ticket,
            seconds_remaining(lane["deadline_utc"], current()),
        )
        run_dir = _run_experiment(
            spec,
            {"round_id": plan["round_id"], "ticket": ticket, "lane_id": lane["id"]},
            execute=_confined_trial(
                plan,
                devices,
                lane["deadline_utc"],
                backend=backend,
                current=current,
                failures=failures,
            ),
            snapshot=_tree_identity,
            make_assess=make_assess,
        )
    except CommandFailed as exc:
        finished = advance(ledger, binding, "finished", actual_cost=0)
        _save_ledger(round_dir, finished)
        return _record(
            round_dir,
            ticket,
            status="failed",
            reason=str(exc),
            stage=exc.stage,
            returncode=exc.returncode,
            devices=devices,
        )
    except UnreapedCommand as exc:
        leases = DeviceLease(round_dir / "leases")
        for device in devices:
            leases.quarantine(device, f"{ticket}: {exc}")
        return _record(round_dir, ticket, status="unsettled", reason=str(exc), devices=devices)
    except (ConfinementUnavailable, BudgetError, ValueError) as exc:
        return _record(round_dir, ticket, status="unsettled", reason=str(exc), devices=devices)
    evaluation = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    # failures include ConfinementUnavailable during validation: that must not
    # settle as measured FAIL after metrics already produced an improvement_pct.
    if evaluation["improvement_pct"] is None or failures:
        reason = failures[-1] if failures else "; ".join(evaluation["reasons"])
        return _record(
            round_dir,
            ticket,
            status="unsettled",
            reason=reason,
            devices=devices,
            run_dir=str(run_dir),
        )
    finished = advance(ledger, binding, "finished", actual_cost=0)
    _save_ledger(round_dir, finished)
    return _record(
        round_dir,
        ticket,
        status="measured",
        lane_id=lane["id"],
        metric=plan["metric"]["name"],
        better=plan["metric"]["better"],
        verdict=evaluation["verdict"],
        improvement_pct=evaluation["improvement_pct"],
        reasons=evaluation["reasons"],
        candidate=evaluation["candidate"]["median"],
        incumbent=evaluation["baseline"]["median"],
        candidate_samples=evaluation["candidate"]["values"],
        incumbent_samples=evaluation["baseline"]["values"],
        run_dir=str(run_dir),
        devices=devices,
        confinement=getattr(backend, "name", "unknown"),
    )


def parallel_ticket_status(round_dir: Path, ticket: str) -> dict:
    _require_ticket(ticket)
    path = round_dir / "results" / f"{ticket}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"ticket": ticket, "status": "queued"}


def _improvement_pct(body: dict) -> float:
    value = body.get("improvement_pct")
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return float("-inf")


def _one_winner_per_lane(passing: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep the best PASS ticket on each lane. Ties break toward the lower ticket id."""
    grouped: dict[str, list[dict]] = {}
    for body in passing:
        grouped.setdefault(body["lane_id"], []).append(body)
    selected: list[dict] = []
    dropped: list[dict] = []
    for lane_id in sorted(grouped):
        ranked = sorted(
            grouped[lane_id],
            key=lambda body: (-_improvement_pct(body), body["ticket"]),
        )
        selected.append(ranked[0])
        dropped.extend(ranked[1:])
    return selected, dropped


def _dropped_records(dropped: list[dict]) -> list[dict]:
    return [
        {
            "ticket": body["ticket"],
            "lane_id": body["lane_id"],
            "improvement_pct": body.get("improvement_pct"),
        }
        for body in dropped
    ]


def _write_joint_failure(
    round_dir: Path, plan: dict, selected: list[dict], evaluation: dict, run_dir: Path
) -> None:
    """Record a completed joint non-PASS. Harness does not import the knowledge package."""
    write_json(
        round_dir / "knowledge" / "joint-failure.json",
        {
            "kind": "inferrsi.parallel_round.joint_failure",
            "round_digest": plan["round_digest"],
            "incumbent_tree_digest": plan["incumbent_tree_digest"],
            "tickets": [
                {
                    "lane_id": item["lane_id"],
                    "ticket": item["ticket"],
                    "improvement_pct": item.get("improvement_pct"),
                }
                for item in selected
            ],
            "verdict": evaluation.get("verdict"),
            "reasons": evaluation.get("reasons"),
            "run_dir": str(run_dir),
            "outcome": "retained",
            "cause_stage": "validation",
        },
    )


def _receipts(round_dir: Path) -> dict[str, dict]:
    root = round_dir / "results"
    if not root.exists():
        return {}
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in root.glob("*.json")}


def close_parallel_round(
    round_dir: Path,
    incumbent: Path,
    *,
    backend,
    make_assess: Callable[[RunSpec], Callable],
    qualify_devices,
    device_env_var: str = "CUDA_VISIBLE_DEVICES",
    now: datetime | None = None,
    clock=None,
) -> dict:
    """Joint multi-replica close. See the module docstring for the composition contract."""
    lock = _acquire_close(round_dir)
    if lock is None:
        return {
            "status": "queued",
            "composition": JOINT_COMPOSITION,
            "reason": "round closing",
        }
    try:
        return _close_round_holding_lock(
            round_dir,
            incumbent,
            backend=backend,
            make_assess=make_assess,
            qualify_devices=qualify_devices,
            device_env_var=device_env_var,
            now=now,
            clock=clock,
        )
    finally:
        lock.release()


def _close_round_holding_lock(
    round_dir: Path,
    incumbent: Path,
    *,
    backend,
    make_assess: Callable[[RunSpec], Callable],
    qualify_devices,
    device_env_var: str = "CUDA_VISIBLE_DEVICES",
    now: datetime | None = None,
    clock=None,
) -> dict:
    """Compose PASS overlays once, measure on every free replica, then joint_verdict.

    ``make_assess`` stays the per-replica evidence port. The joint promote/retain
    decision comes only from complete same-replica pairs. Device shortage returns
    ``queued`` without writing ``close.json``.
    """
    del now

    def current() -> datetime:
        if clock is not None:
            return clock()
        return datetime.now(timezone.utc)

    close_path = round_dir / "close.json"
    if close_path.exists():
        return json.loads(close_path.read_text(encoding="utf-8"))

    plan = _load_round_plan(round_dir)
    mismatch = _incumbent_mismatch(plan, incumbent)
    if mismatch:
        return {
            "status": "refused",
            "composition": JOINT_COMPOSITION,
            "reason": mismatch,
        }
    frozen = _freeze_incumbent(round_dir, incumbent)
    frozen_mismatch = _incumbent_mismatch(plan, frozen)
    if frozen_mismatch:
        return {
            "status": "refused",
            "composition": JOINT_COMPOSITION,
            "reason": frozen_mismatch,
        }
    outbox = round_dir / "outbox"
    tickets = (
        sorted(path.name for path in outbox.iterdir() if path.is_dir()) if outbox.exists() else []
    )
    receipts = _receipts(round_dir)
    missing = [ticket for ticket in tickets if ticket not in receipts]
    if missing:
        return {
            "status": "refused",
            "composition": JOINT_COMPOSITION,
            "reason": f"tickets without receipts: {', '.join(missing)}",
        }
    unsettled = [ticket for ticket in tickets if receipts[ticket].get("status") == "unsettled"]
    if unsettled:
        return {
            "status": "refused",
            "composition": JOINT_COMPOSITION,
            "reason": f"unsettled tickets: {', '.join(unsettled)}",
        }
    bad = [ticket for ticket in tickets if receipts[ticket].get("status") not in _TERMINAL]
    if bad:
        return {
            "status": "refused",
            "composition": JOINT_COMPOSITION,
            "reason": f"non-terminal receipts: {', '.join(bad)}",
        }

    passing = [
        receipts[ticket]
        for ticket in tickets
        if receipts[ticket].get("status") == "measured"
        and receipts[ticket].get("verdict") == "PASS"
    ]
    selected, dropped_bodies = _one_winner_per_lane(passing)
    dropped = _dropped_records(dropped_bodies)

    def finish(**fields) -> dict:
        body = {
            "status": "closed",
            "composition": JOINT_COMPOSITION,
            "accepted": False,
            "retained": True,
            "composed": [],
            "dropped": dropped,
            "successor": None,
            **fields,
        }
        write_json(close_path, body)
        return body

    if not selected:
        return finish(reason="no PASS lanes")

    composed = [{"ticket": body["ticket"], "lane_id": body["lane_id"]} for body in selected]
    lanes = [_lane(plan, body["lane_id"]) for body in selected]
    try:
        deadline_utc = min((lane["deadline_utc"] for lane in lanes), key=parse_deadline)
        ensure_open(deadline_utc, current())
    except BudgetError as exc:
        return finish(reason=str(exc), composed=composed)

    group_size = max(lane["device_count"] for lane in lanes)
    groups = hold_replica_groups(round_dir, plan, group_size)
    if not groups:
        return {
            "status": "queued",
            "composition": JOINT_COMPOSITION,
            "reason": "devices unavailable",
            "composed": composed,
        }
    all_held = [item for group in groups for item in group]
    devices_all = [device for device, _lease in all_held]
    replicas_meta: list[dict] = []
    samples: list[dict] = []
    receipt_plan: dict = {}
    promote_run_dir: Path | None = None
    incomplete_any = False
    finished_any = False
    workload = plan["metric"]["name"]
    repeats = plan["metric"]["repeats"]
    minimum_pairs = plan.get("minimum_pairs", 1)
    joint = round_dir / "candidates" / "joint-close"
    try:
        ready_groups: list[list[tuple[str, object]]] = []
        for index, group in enumerate(groups):
            devices = [device for device, _lease in group]
            replica = f"g{index}"
            if plan.get("device_model"):
                try:
                    _qualify(
                        plan["device_model"],
                        devices,
                        qualify_devices,
                        device_env_var=device_env_var,
                    )
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    replicas_meta.append(
                        {
                            "id": replica,
                            "devices": devices,
                            "ready": False,
                            "reason": str(exc),
                        }
                    )
                    continue
            ready_groups.append(group)
            replicas_meta.append({"id": replica, "devices": devices, "ready": True})
        if not ready_groups:
            return {
                "status": "queued",
                "composition": JOINT_COMPOSITION,
                "reason": replicas_meta[-1]["reason"] if replicas_meta else "devices unavailable",
                "composed": composed,
                "replicas": replicas_meta,
            }

        overlays = [outbox / body["ticket"] for body in selected]
        try:
            materialize(frozen, overlays, joint)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if joint.exists():
                shutil.rmtree(joint)
            return {
                "status": "refused",
                "composition": JOINT_COMPOSITION,
                "reason": str(exc),
                "composed": composed,
                "dropped": dropped,
                "devices": devices_all,
                "replicas": replicas_meta,
            }

        build_devices = [device for device, _lease in ready_groups[0]]
        try:
            if plan["build"]:
                build_dir = joint / "build-output"
                build_dir.mkdir(parents=True, exist_ok=True)
                _run_confined(
                    plan,
                    "build",
                    _command(plan["build"], None, ",".join(build_devices)),
                    joint,
                    (joint, build_dir),
                    (),
                    build_devices,
                    deadline_utc,
                    backend=backend,
                    current=current,
                )
        except UnreapedCommand as exc:
            leases = DeviceLease(round_dir / "leases")
            for device in build_devices:
                leases.quarantine(device, f"joint-close: {exc}")
            return finish(
                reason=str(exc),
                composed=composed,
                devices=devices_all,
                replicas=replicas_meta,
            )
        except CommandFailed as exc:
            return finish(
                reason=str(exc),
                composed=composed,
                devices=devices_all,
                replicas=replicas_meta,
                stage=exc.stage,
                returncode=exc.returncode,
            )
        except ConfinementUnavailable as exc:
            return {
                "status": "refused",
                "composition": JOINT_COMPOSITION,
                "reason": str(exc),
                "composed": composed,
                "dropped": dropped,
                "devices": devices_all,
                "replicas": replicas_meta,
            }
        except (BudgetError, ValueError) as exc:
            return finish(
                reason=str(exc),
                composed=composed,
                devices=devices_all,
                replicas=replicas_meta,
            )

        def measure_replica(index: int, group: list[tuple[str, object]]) -> dict:
            """Run one replica AB. Ready groups are measured at the same time."""
            devices = [device for device, _lease in group]
            replica = f"g{index}"
            meta = next(item for item in replicas_meta if item["id"] == replica)
            if not meta.get("ready"):
                return {"replica": replica, "skipped": True}
            failures: list[str] = []
            run_dir = round_dir / "runs" / "joint-close" / replica
            try:
                left = seconds_remaining(deadline_utc, current())
                spec = _run_spec(plan, joint, frozen, devices, run_dir, left)
                run_dir = _run_experiment(
                    spec,
                    {
                        "round_id": plan["round_id"],
                        "ticket": "joint-close",
                        "lane_id": "close",
                        "replica": replica,
                    },
                    execute=_confined_trial(
                        plan,
                        devices,
                        deadline_utc,
                        backend=backend,
                        current=current,
                        failures=failures,
                    ),
                    snapshot=_tree_identity,
                    make_assess=make_assess,
                )
            except UnreapedCommand as exc:
                leases = DeviceLease(round_dir / "leases")
                for device in devices:
                    leases.quarantine(device, f"joint-close/{replica}: {exc}")
                return {
                    "replica": replica,
                    "ready": False,
                    "reason": str(exc),
                    "kind": "unreaped",
                }
            except CommandFailed as exc:
                return {
                    "replica": replica,
                    "ready": False,
                    "reason": str(exc),
                    "kind": "command",
                    "stage": exc.stage,
                    "returncode": exc.returncode,
                }
            except ConfinementUnavailable as exc:
                return {
                    "replica": replica,
                    "ready": False,
                    "reason": str(exc),
                    "kind": "confinement",
                }
            except (BudgetError, ValueError) as exc:
                return {
                    "replica": replica,
                    "ready": False,
                    "reason": str(exc),
                    "kind": "budget",
                }
            try:
                evaluation = json.loads(
                    (run_dir / "evaluation.json").read_text(encoding="utf-8")
                )
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                return {
                    "replica": replica,
                    "run_dir": run_dir,
                    "ready": False,
                    "kind": "incomplete",
                    "reason": f"replica evidence unreadable: {exc}",
                }
            assess = evaluation.get("verdict")
            result = {
                "replica": replica,
                "run_dir": run_dir,
                "assess": assess,
                "finished": True,
            }
            # Record FAIL before reading trials so a later metric I/O error
            # cannot demote this into plain incomplete and let another
            # replica promote the same stacked tree.
            if assess == "FAIL":
                result.update(
                    ready=False,
                    kind="assess",
                    reason="replica assess did not PASS",
                    reasons=evaluation.get("reasons"),
                )
                return result
            try:
                replica_samples, replica_plan = _samples_from_replica_run(
                    run_dir, replica=replica, workload=workload, repeats=repeats
                )
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                result.update(
                    ready=False,
                    kind="incomplete",
                    reason=f"replica evidence unreadable: {exc}",
                )
                return result
            if assess == "PASS":
                if _readable_trial_count(replica_samples) == 0:
                    result.update(
                        ready=False,
                        kind="incomplete",
                        reason="replica assess PASS without readable trials",
                    )
                    return result
                result.update(
                    ready=True,
                    samples=replica_samples,
                    receipt_plan=replica_plan,
                )
                return result
            # Incomplete assess: placeholders alone stay refused/retryable.
            # Readable rows may explain missing arms and close as retain, but
            # never enter the promote pool or pick a successor receipt.
            incomplete_reason = (
                failures[-1]
                if failures
                else "; ".join(evaluation.get("reasons") or ["incomplete"])
            )
            if _readable_trial_count(replica_samples) == 0:
                result.update(
                    ready=False,
                    kind="incomplete",
                    reason=incomplete_reason,
                )
                return result
            result.update(
                ready=False,
                kind="incomplete_trials",
                samples=replica_samples,
                receipt_plan=replica_plan,
                reason=incomplete_reason,
            )
            return result

        ready_indexes = [
            index
            for index, group in enumerate(groups)
            if next(item for item in replicas_meta if item["id"] == f"g{index}").get("ready")
        ]
        outcomes: list[dict] = []
        if ready_indexes:
            with ThreadPoolExecutor(max_workers=len(ready_indexes)) as pool:
                futures = {
                    pool.submit(measure_replica, index, groups[index]): index
                    for index in ready_indexes
                }
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        outcomes.append(future.result())
                    except Exception as exc:  # noqa: BLE001 - keep other replicas usable
                        outcomes.append(
                            {
                                "replica": f"g{index}",
                                "ready": False,
                                "kind": "incomplete",
                                "reason": f"replica worker failed: {exc}",
                            }
                        )

        confinement_only = []
        assess_fails = []
        retain_only_samples: list[dict] = []
        retain_only_plan: dict = {}
        for outcome in sorted(outcomes, key=lambda item: item["replica"]):
            replica = outcome["replica"]
            meta = next(item for item in replicas_meta if item["id"] == replica)
            if outcome.get("skipped"):
                continue
            if outcome.get("run_dir") is not None:
                meta["run_dir"] = str(outcome["run_dir"])
            if outcome.get("assess") is not None:
                meta["assess"] = outcome["assess"]
            if outcome.get("ready"):
                finished_any = True
                samples.extend(outcome["samples"])
                receipt_plan.update(outcome["receipt_plan"])
                if promote_run_dir is None:
                    promote_run_dir = outcome["run_dir"]
                continue
            meta["ready"] = False
            meta["reason"] = outcome.get("reason")
            if "stage" in outcome:
                meta["stage"] = outcome["stage"]
            if "returncode" in outcome:
                meta["returncode"] = outcome["returncode"]
            if "reasons" in outcome:
                meta["reasons"] = outcome["reasons"]
            kind = outcome.get("kind")
            # A FAIL assess blocks the whole stacked tree even if a later
            # metric read error relabeled the outcome as incomplete.
            if outcome.get("assess") == "FAIL" or kind == "assess":
                finished_any = True
                assess_fails.append(outcome)
                continue
            if kind == "confinement":
                confinement_only.append(outcome)
            elif kind == "incomplete_trials":
                finished_any = True
                retain_only_samples.extend(outcome.get("samples") or [])
                retain_only_plan.update(outcome.get("receipt_plan") or {})
            elif kind in {"incomplete", "budget", "unreaped", "command"}:
                incomplete_any = True
                finished_any = finished_any or kind != "confinement"

        if (
            not samples
            and not retain_only_samples
            and confinement_only
            and not finished_any
            and not incomplete_any
        ):
            return {
                "status": "refused",
                "composition": JOINT_COMPOSITION,
                "reason": confinement_only[0]["reason"],
                "composed": composed,
                "dropped": dropped,
                "devices": devices_all,
                "replicas": replicas_meta,
            }

        gate_samples = samples if samples else retain_only_samples
        gate_plan = receipt_plan if samples else retain_only_plan
        # PASS pool only. Incomplete readable rows are diagnostic, not promotable.
        promotable = bool(samples)
        min_improvement_pct = plan["metric"].get("min_improvement_pct", 0)
        evidence_dir = round_dir / "runs" / "joint-close"
        better = plan["metric"]["better"]

        if not gate_samples and not assess_fails:
            if incomplete_any or not finished_any:
                reason = next(
                    (
                        item.get("reason")
                        for item in replicas_meta
                        if item.get("reason")
                    ),
                    "replica measurement incomplete",
                )
                # Mark refused so offline replay cannot treat this as a closed retain.
                _write_joint_close_evidence(
                    evidence_dir,
                    replicas=replicas_meta,
                    samples=gate_samples,
                    receipt_plan=gate_plan,
                    minimum_pairs=minimum_pairs,
                    better=better,
                    min_improvement_pct=min_improvement_pct,
                    promotable=False,
                    status="refused",
                    reason=reason,
                )
                return {
                    "status": "refused",
                    "composition": JOINT_COMPOSITION,
                    "reason": reason,
                    "composed": composed,
                    "dropped": dropped,
                    "devices": devices_all,
                    "replicas": replicas_meta,
                    "run_dir": str(evidence_dir),
                }
            evidence_digest = _write_joint_close_evidence(
                evidence_dir,
                replicas=replicas_meta,
                samples=gate_samples,
                receipt_plan=gate_plan,
                minimum_pairs=minimum_pairs,
                better=better,
                min_improvement_pct=min_improvement_pct,
                promotable=promotable,
                status="closed",
                reason="no replica assess PASS",
            )
            _write_joint_failure(
                round_dir,
                plan,
                selected,
                {
                    "verdict": "FAIL",
                    "reasons": ["no replica assess PASS"],
                    "improvement_pct": None,
                },
                evidence_dir,
            )
            return finish(
                reason="no replica assess PASS",
                composed=composed,
                devices=devices_all,
                replicas=replicas_meta,
                pairs=0,
                dropped_pairs=[],
                verdict="retain",
                run_dir=str(evidence_dir),
                evidence_digest=evidence_digest,
            )

        verdict = decide_joint_close_from_evidence(
            replicas=replicas_meta,
            samples=gate_samples,
            receipt_plan=gate_plan,
            minimum_pairs=minimum_pairs,
            better=better,
            min_improvement_pct=min_improvement_pct,
            promotable=promotable,
        )
        # The gate compared exact medians. The receipt keeps that percent,
        # already rounded once, instead of recomputing it from display floats.
        improvement = verdict.get("improvement_pct")
        evidence_kwargs = dict(
            replicas=replicas_meta,
            samples=gate_samples,
            receipt_plan=gate_plan,
            minimum_pairs=minimum_pairs,
            better=better,
            min_improvement_pct=min_improvement_pct,
            promotable=promotable,
        )
        if verdict["verdict"] != "promote":
            # Assess hard-rejects stay FAIL in the joint-failure note; the close
            # body still records retained/retain for the round outcome.
            evidence_digest = _write_joint_close_evidence(
                evidence_dir, status="closed", **evidence_kwargs
            )
            failure_verdict = (
                "FAIL"
                if verdict["reason"]
                in {"replica assess FAIL", "no replica assess PASS"}
                else verdict["verdict"]
            )
            _write_joint_failure(
                round_dir,
                plan,
                selected,
                {
                    "verdict": failure_verdict,
                    "reasons": [verdict["reason"]],
                    "improvement_pct": improvement,
                },
                evidence_dir,
            )
            return finish(
                reason=verdict["reason"],
                composed=composed,
                devices=devices_all,
                replicas=replicas_meta,
                pairs=verdict["pairs"],
                dropped_pairs=verdict["dropped"],
                verdict=verdict["verdict"],
                improvement_pct=improvement,
                incumbent=verdict.get("incumbent"),
                candidate=verdict.get("candidate"),
                run_dir=str(evidence_dir),
                evidence_digest=evidence_digest,
            )

        # Metrics cleared promote, but gate stays refused until the measured
        # snapshot binds. A binding miss must not replay as promote.
        if promote_run_dir is None:
            reason = "no replica left a promotable snapshot"
            _write_joint_close_evidence(
                evidence_dir, status="refused", reason=reason, **evidence_kwargs
            )
            return {
                "status": "refused",
                "composition": JOINT_COMPOSITION,
                "reason": reason,
                "composed": composed,
                "dropped": dropped,
                "devices": devices_all,
                "replicas": replicas_meta,
                "pairs": verdict["pairs"],
                "dropped_pairs": verdict["dropped"],
                "run_dir": str(evidence_dir),
            }
        successor = round_dir / "successor"
        try:
            final = json.loads(
                (promote_run_dir / "repositories.final.json").read_text(encoding="utf-8")
            )
            expected = final["candidate"]["snapshot_hash"]
            if not isinstance(expected, str) or not expected:
                raise ValueError("measured candidate snapshot is missing")
            _promote_snapshot(joint, successor, expected)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if successor.exists():
                shutil.rmtree(successor)
            _write_joint_close_evidence(
                evidence_dir, status="refused", reason=str(exc), **evidence_kwargs
            )
            return {
                "status": "refused",
                "composition": JOINT_COMPOSITION,
                "reason": str(exc),
                "composed": composed,
                "dropped": dropped,
                "devices": devices_all,
                "replicas": replicas_meta,
                "pairs": verdict["pairs"],
                "dropped_pairs": verdict["dropped"],
                "run_dir": str(evidence_dir),
                "verdict": verdict["verdict"],
                "improvement_pct": improvement,
            }
        # Publish the full evidence bundle first, then commit close.json as
        # the round receipt. Replay still requires that receipt, so a crash
        # after the gate write cannot replay as promote.
        evidence_digest = _write_joint_close_evidence(
            evidence_dir, status="closed", **evidence_kwargs
        )
        return finish(
            accepted=True,
            retained=False,
            reason="joint measurement PASS",
            composed=composed,
            successor=str(successor),
            devices=devices_all,
            replicas=replicas_meta,
            pairs=verdict["pairs"],
            dropped_pairs=verdict["dropped"],
            run_dir=str(evidence_dir),
            verdict=verdict["verdict"],
            improvement_pct=improvement,
            candidate=verdict["candidate"],
            incumbent=verdict["incumbent"],
            evidence_digest=evidence_digest,
        )
    finally:
        for _device, lease in all_held:
            lease.release()
