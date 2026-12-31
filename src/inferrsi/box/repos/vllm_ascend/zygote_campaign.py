"""Campaign-scoped Ascend Zygote lifecycle, fail-closed launcher, and cleanup receipt.

Addresses the Ascend Zygote campaign ownership and crash-recovery contract:
- **Round/screening-scoped, all-rank HBM-monitored (`TP >= 1`):** permits
  ``purpose in {"screening", "round"}`` across any single-EngineCore
  ``tensor_parallel_size >= 1`` while requiring ``physical_devices`` to cover
  every TP rank and rejecting ``purpose == "final"``.
- **Windows-safe import:** defers POSIX-only ``fcntl`` usage to runtime so importing
  ``inferrsi.box.repos.vllm_ascend`` works on non-POSIX hosts.
- **Persist ownership before launch & never clobber uncleaned state:** writes
  ``campaign-owner.json`` with campaign ID, generation, device ID, physical devices,
  socket namespace, durable Linux process start-ticks, and finite pre-campaign HBM
  baseline before starting any resident process; refuses to overwrite an existing
  non-cleaned record.
- **Zero-disruption ``NativeHttpVllmLab`` / ``OwnedLab`` integration:**
  ``ZygoteProcessDomain`` defaults ``changed_files=None`` (fail closed to cold unless
  the caller passes explicit ``()`` or disjoint paths), reconciles lost spawn ACKs via
  per-spawn ``request_id`` (fencing/draining rather than double-launching), and
  guarantees ``pgid == pid`` on warm launches.
- **Evidentiary ``CampaignCleanupReceipt`` & PID-reuse-safe reconciliation:**
  ``reconcile_campaign`` requires finite post-cleanup HBM readings for every reserved
  device, short-circuits replay on already-cleaned receipts without re-signaling stale
  PGIDs, verifies durable process identity before signaling incomplete groups, and
  returns ``cleanup_complete = True`` only when every check passes.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import importlib.machinery
import json
import math
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

from .zygote_protocol import (
    RouteDecision,
    ZygotePreloadPolicy,
    decide_launch_route,
    zygote_rpc,
)

OWNER_RECORD_FILE = "campaign-owner.json"
CLEANUP_RECEIPT_FILE = "cleanup-receipt.json"
RECOVERY_LOCK_FILE = "recovery.lock"
_LEGACY_SOCKET_ENV = "INFERRSI_BOX_SOCKET"
_POLL_INTERVAL_S = 0.05
DEFAULT_HBM_TOLERANCE_MB = 2048.0

HbmProbe = Callable[[tuple[int, ...]], Mapping[str, float] | None]


def zygote_platform_capabilities() -> dict[str, bool]:
    """Detect runtime host capabilities required for Zygote fork/UDS/lock orchestration."""
    return {
        "fork": hasattr(os, "fork"),
        "setsid": hasattr(os, "setsid"),
        "af_unix": hasattr(socket, "AF_UNIX"),
        "flock": fcntl is not None,
    }

_NPU_SMI_ROW_RE = re.compile(r"^\|\s*(\d+)\s*(?:\|\s*)?([^|\n]+?)\s*\|")
_NPU_SMI_USAGE_PAIR_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_VISIBLE_DEVICE_ENV_VARS = (
    "ASCEND_RT_VISIBLE_DEVICES",
    "NPU_VISIBLE_DEVICES",
    "ASCEND_VISIBLE_DEVICES",
)
_TRAILING_DEVICE_INDEX_RE = re.compile(r"(\d+)$")
_DAVINCI_DEVICE_RE = re.compile(r"^davinci(\d+)$")


def discover_ascend_container_devices(
    dev_dir: Path | str = Path("/dev"),
) -> tuple[int, ...] | None:
    """Return sorted physical NPU IDs accessible as ``/dev/davinci<N>`` char devices.

    Returns ``None`` on non-Linux hosts (when inspecting default ``/dev``), when
    ``dev_dir`` cannot be scanned, or when no accessible ``davinci<N>`` character
    devices exist. Non-character entries (regular files, directories, symlinks),
    control nodes such as ``davinci_manager``, and character devices denied by
    cgroup device isolation (for example ``EPERM``/``EACCES``) are ignored.
    """
    dev_path = Path(dev_dir)
    if dev_path == Path("/dev") and sys.platform != "linux":
        return None
    found: set[int] = set()
    open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.scandir(dev_path) as entries:
            for entry in entries:
                match = _DAVINCI_DEVICE_RE.match(entry.name)
                if match is None:
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if not stat.S_ISCHR(st.st_mode):
                    continue
                try:
                    fd = os.open(dev_path / entry.name, open_flags)
                except OSError as exc:
                    if exc.errno != errno.EBUSY:
                        continue
                else:
                    os.close(fd)
                found.add(int(match.group(1)))
    except OSError:
        return None
    return tuple(sorted(found)) if found else None


def parse_npu_smi_hbm_mb(output: str) -> dict[int, float]:
    """Parse per-NPU HBM usage (MB) from ``npu-smi info`` output.

    Supports both classic Ascend 910B/910C table headers (``| NPU Name | ...``)
    and Ascend 950DT / ``npu-smi 25.6+`` headers (``| NPU ID | Name | ...``).
    Stops before the bottom process listing table so process rows are never
    misread as device summaries.
    """
    if not isinstance(output, str) or not output:
        return {}
    hbm: dict[int, float] = {}
    lines = output.splitlines()
    idx = 0
    total_lines = len(lines)
    while idx < total_lines:
        line = lines[idx]
        lower = line.lower()
        if "process id" in lower or "no running processes" in lower:
            break
        match = _NPU_SMI_ROW_RE.match(line)
        if match and idx + 1 < total_lines:
            next_line = lines[idx + 1]
            if next_line.lstrip().startswith("|"):
                pairs = _NPU_SMI_USAGE_PAIR_RE.findall(next_line)
                if pairs:
                    npu_id = int(match.group(1))
                    if len(pairs) >= 2:
                        hbm_used, hbm_total = int(pairs[-1][0]), int(pairs[-1][1])
                        mem_used, mem_total = int(pairs[-2][0]), int(pairs[-2][1])
                        used_mb = (
                            float(hbm_used)
                            if hbm_total > 0 or mem_total <= 0
                            else float(mem_used)
                        )
                    else:
                        used_mb = float(int(pairs[0][0]))
                    hbm[npu_id] = hbm.get(npu_id, 0.0) + used_mb
                    idx += 2
                    continue
        idx += 1
    return hbm


def query_ascend_hbm_snapshot(
    *, timeout_seconds: float = 15.0, idle_devices: tuple[int, ...] = (),
) -> dict[int, float] | None:
    """Run ``npu-smi info`` and return ``{npu_id: hbm_used_mb}``, or ``None`` if unavailable."""
    timeout = _validate_finite_float(timeout_seconds, "timeout_seconds", allow_zero=False)
    try:
        completed = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    if idle_devices:
        # Never infer idleness from a missing process table. Use the same invocation as HBM.
        idle = {
            int(device)
            for device in re.findall(
                r"(?im)^\s*\|?\s*no running processes (?:found )?(?:in|on) npu\s*(\d+)\b",
                completed.stdout,
            )
        }
        if not idle.issuperset(idle_devices):
            return None
    parsed = parse_npu_smi_hbm_mb(completed.stdout)
    return parsed if parsed else None


def probe_ascend_hbm_mb(
    physical_devices: tuple[int, ...],
    *,
    timeout_seconds: float = 15.0,
    require_idle: bool = False,
) -> dict[str, float] | None:
    """Return finite HBM usage (MB) for every requested physical NPU, or ``None``."""
    if not physical_devices or any(type(d) is not int or d < 0 for d in physical_devices):
        return None
    snapshot = query_ascend_hbm_snapshot(
        timeout_seconds=timeout_seconds, idle_devices=physical_devices if require_idle else (),
    )
    if not snapshot:
        return None
    result: dict[str, float] = {}
    for dev in physical_devices:
        if dev not in snapshot:
            return None
        result[str(dev)] = snapshot[dev]
    return result


def _normalize_container_devices(
    container_devices: Sequence[int] | None,
) -> tuple[int, ...] | None:
    if container_devices is None:
        return None
    if any(type(item) is not int or item < 0 for item in container_devices):
        raise ValueError(
            f"container_devices must contain non-negative ints, got {container_devices!r}"
        )
    deduped = tuple(sorted(set(container_devices)))
    return deduped if deduped else None


def parse_visible_device_env(
    env: Mapping[str, str] | None = None,
    *,
    container_devices: Sequence[int] | None = None,
) -> tuple[tuple[int, ...] | None, str | None]:
    """Parse and cross-check Ascend visible-device environment variables.

    Returns ``(devices, error_reason)``. Fails closed with an error reason if any
    set variable in ``_VISIBLE_DEVICE_ENV_VARS`` is malformed, contains duplicate
    device IDs, or disagrees with another set visible-device variable.

    When ``container_devices`` is a non-zero-based ``/dev/davinci<N>`` subset
    (for example ``(4, 5)``), ``ASCEND_RT_VISIBLE_DEVICES`` values in
    ``0..len(container_devices)-1`` are normalized from container-local logical
    indices to mapped physical IDs before cross-checking, while
    ``ASCEND_VISIBLE_DEVICES`` and ``NPU_VISIBLE_DEVICES`` remain strictly physical.
    """
    mapped = _normalize_container_devices(container_devices)
    non_zero_based = mapped is not None and mapped != tuple(range(len(mapped)))
    source_env: Mapping[str, str] = os.environ if env is None else env
    found: tuple[int, ...] | None = None
    for var in _VISIBLE_DEVICE_ENV_VARS:
        raw = source_env.get(var)
        if not isinstance(raw, str) or not raw.strip():
            continue
        tokens = [tok.strip() for tok in raw.split(",")]
        if not tokens or any(not tok.isdigit() for tok in tokens):
            return None, "malformed_visible_device_env"
        parsed = tuple(int(tok) for tok in tokens)
        if len(set(parsed)) != len(parsed):
            return None, "duplicate_visible_device_env"
        if (
            var == "ASCEND_RT_VISIBLE_DEVICES"
            and non_zero_based
            and mapped is not None
            and all(0 <= idx < len(mapped) for idx in parsed)
        ):
            parsed = tuple(mapped[idx] for idx in parsed)
        if found is not None and found != parsed:
            return None, "conflicting_visible_device_env"
        found = parsed
    return found, None


def resolve_ascend_physical_devices(
    device_id: str,
    env: Mapping[str, str] | None = None,
    *,
    explicit_devices: Sequence[int] | None = None,
    observed_devices: Mapping[int, float] | None = None,
    container_devices: Sequence[int] | None = None,
    tensor_parallel_size: int = 1,
    required_devices: int | None = None,
) -> tuple[int, ...]:
    """Resolve physical NPU device IDs for HBM monitoring and rank binding.

    Resolution order and fail-closed invariants:
    1. Cross-checks ``_VISIBLE_DEVICE_ENV_VARS`` (``ASCEND_RT_VISIBLE_DEVICES``,
       ``NPU_VISIBLE_DEVICES``, ``ASCEND_VISIBLE_DEVICES``); raises ``ValueError``
       on malformed, duplicate, or mutually conflicting visible-device variables.
       When ``container_devices`` is a non-zero-based ``/dev/davinci<N>`` subset,
       ``ASCEND_RT_VISIBLE_DEVICES`` is treated as container-local logical indices
       (normalized to mapped physical IDs), whereas ``ASCEND_VISIBLE_DEVICES`` and
       ``NPU_VISIBLE_DEVICES`` stay strictly physical (no silent logical fallback).
    2. If ``explicit_devices`` is supplied, validates non-empty non-negative ints
       and raises ``ValueError`` if a visible-device env var is also set with a
       different physical device sequence (including same-length disjoint or
       reordered sets).
    3. If ``container_devices`` (mapped ``/dev/davinci<N>`` physical IDs) is
       supplied, constrains auto-discovery to mapped cards so host-wide
       ``/usr/local/dcmi`` ``npu-smi`` snapshots never silently bind unmapped
       host card 0. Note: single-card non-zero ``/dev/davinci<N>`` containers are
       verified on live Ascend Docker runs; multi-card non-zero subset translation
       is CPU unit-tested against mocked DCMI snapshots and not yet live-verified.
    4. For single-device topologies (``target_count == 1``) without explicit or
       env devices: trailing integer in ``device_id`` (or ``(0,)``); inside a
       single-mapped container exposing only one card in ``container_devices``,
       or during auto-discovery with a single ``observed_devices`` entry when
       ``container_devices`` is absent, remaps an unresolved single index to
       that sole mapped/observed device. Explicitly named devices are never
       substituted by a partial single-card ``observed_devices`` snapshot.
    5. For multi-device topologies (``target_count > 1``) without explicit or env
       devices: uses up to ``target_count`` sorted IDs from ``container_devices``
       (when present) or ``observed_devices`` (returning a short tuple if fewer
       cards exist so callers fail closed, while leaving missing HBM readings to
       the downstream HBM-probe check), or ``tuple(range(target_count))`` when
       neither is supplied.
    """
    if type(tensor_parallel_size) is not int or tensor_parallel_size < 1:
        raise ValueError(
            f"tensor_parallel_size must be a positive int, got {tensor_parallel_size!r}"
        )
    target_count = tensor_parallel_size if required_devices is None else required_devices
    if type(target_count) is not int or target_count < 1:
        raise ValueError(f"required_devices must be a positive int, got {required_devices!r}")

    mapped = _normalize_container_devices(container_devices)
    env_devices, env_err = parse_visible_device_env(env, container_devices=mapped)
    if env_err is not None:
        raise ValueError(f"Invalid visible-device environment: {env_err}")

    if explicit_devices is not None:
        if any(type(item) is not int or item < 0 for item in explicit_devices):
            raise ValueError(
                f"explicit_devices must contain non-negative ints, got {explicit_devices!r}"
            )
        devs = tuple(dict.fromkeys(explicit_devices))
        if not devs:
            raise ValueError("explicit_devices must not be empty")
        if env_devices is not None and devs != env_devices:
            raise ValueError(
                f"explicit_devices {list(devs)} conflicts with visible-device "
                f"environment {list(env_devices)}"
            )
        return devs

    candidate = env_devices
    if candidate is None:
        if target_count > 1:
            if mapped is not None:
                return mapped[:target_count]
            if observed_devices is not None:
                return tuple(sorted(observed_devices)[:target_count])
            return tuple(range(target_count))
        match = _TRAILING_DEVICE_INDEX_RE.search(device_id) if isinstance(device_id, str) else None
        candidate = (int(match.group(1)),) if match else (0,)
        if mapped is not None:
            if candidate[0] in mapped:
                return candidate
            if len(mapped) == 1:
                return mapped
            if 0 <= candidate[0] < len(mapped):
                return (mapped[candidate[0]],)
            return candidate
        if (
            observed_devices is not None
            and len(observed_devices) == 1
            and candidate[0] not in observed_devices
        ):
            return (next(iter(observed_devices)),)
    return candidate


class _OwnerMismatchError(RuntimeError):
    """Raised when a stale campaign handle targets a directory owned by a newer campaign."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _validate_single_segment(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or value in {"", ".", ".."}
        or any(ch in value for ch in "/\\\0")
    ):
        raise ValueError(f"{label} must be a non-empty single path segment, got {value!r}")
    return value


def _read_proc_stat_linux(pid: int) -> tuple[str, int, int] | None:
    """Return ``(state, pgrp, start_ticks)`` from ``/proc/<pid>/stat`` on Linux."""
    if sys.platform != "linux" or pid <= 0:
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        fields = stat_text.rsplit(")", 1)[1].split()
        # After comm: fields[0]=state, fields[2]=pgrp, fields[19]=starttime (field 22).
        return fields[0], int(fields[2]), int(fields[19])
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, OSError):
        return None


def _read_start_ticks(pid: int) -> int | None:
    parsed = _read_proc_stat_linux(pid)
    return parsed[2] if parsed is not None else None


def _live_pgid_members_linux(
    pgid: int,
    *,
    min_start_ticks: int | None = None,
) -> list[tuple[int, int]] | None:
    """Return ``[(pid, start_ticks), ...]`` of non-zombie members in ``pgid`` on Linux."""
    if sys.platform != "linux":
        return None
    proc_root = Path("/proc")
    if not (proc_root / "self" / "stat").is_file():
        return None
    members: list[tuple[int, int]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        parsed = _read_proc_stat_linux(pid)
        if parsed is None:
            continue
        state, pgrp, start_ticks = parsed
        if pgrp != pgid or state == "Z":
            continue
        if min_start_ticks is not None and start_ticks < min_start_ticks:
            continue
        members.append((pid, start_ticks))
    return members


def _pgid_reused_by_other_linux(pgid: int, expected_start_ticks: int | None) -> bool:
    """Return True on Linux when ``pgid`` leader exists with a different start time."""
    if sys.platform != "linux" or expected_start_ticks is None or pgid <= 0:
        return False
    leader = _read_proc_stat_linux(pgid)
    if leader is not None and leader[2] != expected_start_ticks:
        return True
    return False


def _validate_finite_float(
    value: Any,
    label: str,
    *,
    allow_zero: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite, got {value!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{label} must be non-negative, got {value!r}")
    elif fval <= 0.0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return fval


def _pgid_is_empty(pgid: int, *, expected_start_ticks: int | None = None) -> bool | None:
    """Return True iff POSIX process group ``pgid`` has zero live matching members.

    Returns ``None`` (unknown) when the OS refuses permission to probe the group,
    because descendants can outlive the process-group leader.
    """
    if pgid <= 0:
        return True
    if _pgid_reused_by_other_linux(pgid, expected_start_ticks):
        return True
    members = _live_pgid_members_linux(pgid, min_start_ticks=expected_start_ticks)
    if members is not None:
        return len(members) == 0
    try:
        os.killpg(pgid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        # PermissionError on killpg does not prove descendants are gone even if
        # the leader PID has exited; return False if leader is alive, else None
        # (unknown) so callers fail closed and preserve quarantine.
        try:
            os.kill(pgid, 0)
            return False
        except (ProcessLookupError, PermissionError):
            return None


def _signal_pgid(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pgid, sig)


def _run_reap_hook(reap_hook: Callable[[], None] | None) -> None:
    if reap_hook is not None:
        with contextlib.suppress(Exception):
            reap_hook()


def _terminate_and_drain_pgid(
    pgid: int,
    *,
    expected_start_ticks: int | None = None,
    grace_seconds: float = 3.0,
    drain_seconds: float = 10.0,
    reap_hook: Callable[[], None] | None = None,
) -> bool:
    """Send SIGTERM then SIGKILL to ``pgid`` (after identity check) and verify empty.

    Identity is verified before reaping or signaling; reaping happens strictly through
    the caller's verified ``reap_hook`` (never raw ``waitpid`` on an unverified PID).
    """
    if pgid <= 0:
        return True
    if pgid == os.getpgrp():
        raise RuntimeError(f"Refusing to terminate caller's own process group {pgid}")
    if _pgid_reused_by_other_linux(pgid, expected_start_ticks):
        return True
    _run_reap_hook(reap_hook)
    if _pgid_is_empty(pgid, expected_start_ticks=expected_start_ticks) is True:
        return True

    _signal_pgid(pgid, signal.SIGTERM)

    grace_deadline = time.monotonic() + max(0.05, min(grace_seconds, drain_seconds))
    while time.monotonic() < grace_deadline:
        if _pgid_reused_by_other_linux(pgid, expected_start_ticks):
            return True
        _run_reap_hook(reap_hook)
        if _pgid_is_empty(pgid, expected_start_ticks=expected_start_ticks) is True:
            return True
        time.sleep(_POLL_INTERVAL_S)

    if _pgid_reused_by_other_linux(pgid, expected_start_ticks):
        return True
    _run_reap_hook(reap_hook)
    if _pgid_is_empty(pgid, expected_start_ticks=expected_start_ticks) is True:
        return True
    _signal_pgid(pgid, signal.SIGKILL)

    kill_deadline = time.monotonic() + max(0.2, drain_seconds)
    while time.monotonic() < kill_deadline:
        if _pgid_reused_by_other_linux(pgid, expected_start_ticks):
            return True
        _run_reap_hook(reap_hook)
        if _pgid_is_empty(pgid, expected_start_ticks=expected_start_ticks) is True:
            return True
        time.sleep(_POLL_INTERVAL_S)

    if _pgid_reused_by_other_linux(pgid, expected_start_ticks):
        return True
    _run_reap_hook(reap_hook)
    return _pgid_is_empty(pgid, expected_start_ticks=expected_start_ticks) is True


def _pid_is_alive(pid: int, pgid: int, expected_start_ticks: int | None = None) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "linux":
        parsed = _read_proc_stat_linux(pid)
        if parsed is None:
            return False
        state, pgrp, start_ticks = parsed
        if state == "Z" or pgrp != pgid:
            return False
        if expected_start_ticks is not None and start_ticks != expected_start_ticks:
            return False
        return True
    try:
        os.kill(pid, 0)
        return os.getpgid(pid) == pgid
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _make_short_socket_dir(campaign_dir: Path, campaign_id: str) -> Path:
    """Ensure AF_UNIX socket paths stay well below Linux's 108-byte sun_path limit."""
    preferred = campaign_dir / "sock"
    sample = str(preferred / "z-1234567890ab.sock").encode("utf-8")
    if len(sample) < 96:
        preferred.mkdir(parents=True, exist_ok=True)
        os.chmod(preferred, 0o700)
        return preferred
    temp_root = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    short_dir = Path(tempfile.mkdtemp(prefix=f"irz-{campaign_id[:8]}-", dir=temp_root))
    os.chmod(short_dir, 0o700)
    return short_dir


@contextmanager
def _exclusive_file_lock(lock_path: Path):
    if fcntl is None:
        raise OSError("Ascend Zygote campaign locking requires POSIX fcntl")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _validate_hbm_readings(
    raw: Any,
    physical_devices: tuple[int, ...],
    label: str,
) -> tuple[dict[str, float] | None, str | None]:
    if not isinstance(raw, Mapping) or not raw:
        return None, f"{label} HBM map is missing or empty"
    validated: dict[str, float] = {}
    for dev in physical_devices:
        key = str(dev)
        if key not in raw:
            return None, f"{label} HBM missing reading for reserved device {key}"
        val = raw[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None, f"{label} HBM reading for device {key} is not numeric: {val!r}"
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            return None, f"{label} HBM reading for device {key} is not finite/non-negative: {val!r}"
        validated[key] = fval
    return validated, None


def _check_hbm_baseline(
    hbm_probe: HbmProbe | None,
    physical_devices: tuple[int, ...],
    baseline_hbm_mb: Any,
    tolerance_mb: Any,
    timeout_seconds: Any,
) -> tuple[dict[str, float] | None, bool, str | None]:
    """Require positive finite baseline, tolerance, and post-cleanup HBM evidence."""
    try:
        tol = _validate_finite_float(tolerance_mb, "hbm_tolerance_mb", allow_zero=True)
        timeout = _validate_finite_float(timeout_seconds, "hbm_timeout_seconds", allow_zero=False)
    except ValueError as exc:
        return None, False, str(exc)

    baseline, base_err = _validate_hbm_readings(baseline_hbm_mb, physical_devices, "baseline")
    if base_err is not None or baseline is None:
        return None, False, base_err or "invalid baseline HBM record"
    if hbm_probe is None:
        return None, False, "post-cleanup HBM probe omitted; positive HBM evidence is required"

    deadline = time.monotonic() + max(0.1, timeout)
    last_post: dict[str, float] | None = None
    last_reason = "post-cleanup HBM probe failed"
    while True:
        try:
            raw = hbm_probe(physical_devices)
        except Exception as exc:
            last_reason = f"HBM probe raised {type(exc).__name__}: {exc}"
            raw = None
        if raw is not None:
            post, post_err = _validate_hbm_readings(raw, physical_devices, "post-cleanup")
            if post_err is not None or post is None:
                last_reason = post_err or "invalid post-cleanup HBM reading"
            else:
                last_post = post
                exceeded: list[str] = []
                for dev_key, base_val in baseline.items():
                    if post[dev_key] > base_val + tol:
                        exceeded.append(
                            f"device {dev_key} HBM {post[dev_key]:.1f} MB > "
                            f"baseline {base_val:.1f} + {tol:.1f} MB"
                        )
                if not exceeded:
                    return post, True, None
                last_reason = "; ".join(exceeded)
        if time.monotonic() >= deadline:
            return last_post, False, last_reason
        time.sleep(0.1)


@dataclass(frozen=True)
class ZygoteCampaignConfig:
    """Configuration for one Ascend Zygote campaign (``screening`` or ``round``, ``TP >= 1``)."""

    campaign_dir: Path
    device_id: str
    physical_devices: tuple[int, ...] = (0,)
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    purpose: str = "screening"
    policy: ZygotePreloadPolicy = ZygotePreloadPolicy()
    parent_root: Path | None = None
    python_executable: str | None = None
    env: Mapping[str, str] | None = None
    socket_dir: Path | None = None
    use_watchdog_pipe: bool = True
    bind_pdeathsig: bool = False
    hbm_tolerance_mb: float = DEFAULT_HBM_TOLERANCE_MB
    hbm_timeout_seconds: float = 10.0
    drain_seconds: float = 10.0
    startup_timeout_seconds: float = 120.0
    campaign_id: str | None = None
    probed_npu: Mapping[str, Any] | None = None
    max_spawn_history: int | None = None
    idle_timeout_seconds: float | None = None
    lease_dir: str | None = None
    container_devices: tuple[int, ...] | None = None
    _isolation_prefix: tuple[str, ...] = ()
    isolate_preload_cwd: bool = False

    def validate(self) -> None:
        _validate_single_segment(self.device_id, "device_id")
        if self.purpose not in {"screening", "round"}:
            raise ValueError(
                "Ascend Zygote is limited to 'screening' and 'round'; "
                f"final evaluations must use cold spawn (got purpose={self.purpose!r})"
            )
        for label, size in (
            ("tensor_parallel_size", self.tensor_parallel_size),
            ("pipeline_parallel_size", self.pipeline_parallel_size),
            ("data_parallel_size", self.data_parallel_size),
        ):
            if type(size) is not int or size < 1:
                raise ValueError(
                    f"Ascend Zygote requires {label} >= 1; got {label}={size!r}"
                )
        world_size = (
            self.tensor_parallel_size * self.pipeline_parallel_size * self.data_parallel_size
        )
        if not self.physical_devices or any(
            type(d) is not int or d < 0 for d in self.physical_devices
        ):
            raise ValueError(
                f"physical_devices must contain non-negative ints: {self.physical_devices!r}"
            )
        if len(set(self.physical_devices)) != len(self.physical_devices):
            raise ValueError(
                f"physical_devices must not contain duplicate device IDs: {self.physical_devices!r}"
            )
        if len(self.physical_devices) < world_size:
            raise ValueError(
                "physical_devices must cover every topology rank "
                f"(got {len(self.physical_devices)} devices for "
                f"TP={self.tensor_parallel_size}, PP={self.pipeline_parallel_size}, "
                f"DP={self.data_parallel_size}, world_size={world_size})"
            )
        mapped_container = _normalize_container_devices(self.container_devices)
        if self.env is not None:
            env_devs, env_err = parse_visible_device_env(
                self.env, container_devices=mapped_container
            )
            if env_err is not None:
                raise ValueError(f"Invalid visible-device env: {env_err}")
            if (
                env_devs is not None
                and env_devs[:world_size] != self.physical_devices[:world_size]
            ):
                raise ValueError(
                    f"physical_devices {list(self.physical_devices)} conflicts with "
                    f"visible-device env {list(env_devs)}"
                )
        _validate_finite_float(self.hbm_tolerance_mb, "hbm_tolerance_mb", allow_zero=True)
        _validate_finite_float(self.hbm_timeout_seconds, "hbm_timeout_seconds", allow_zero=False)
        _validate_finite_float(self.drain_seconds, "drain_seconds", allow_zero=False)
        _validate_finite_float(
            self.startup_timeout_seconds, "startup_timeout_seconds", allow_zero=False
        )
        if self.idle_timeout_seconds is not None:
            _validate_finite_float(
                self.idle_timeout_seconds, "idle_timeout_seconds", allow_zero=False
            )
        if self.max_spawn_history is not None and (
            type(self.max_spawn_history) is not int or self.max_spawn_history <= 0
        ):
            raise ValueError(
                f"max_spawn_history must be a positive int, got {self.max_spawn_history!r}"
            )
        self.policy.validate()


@dataclass(frozen=True)
class CampaignCleanupReceipt:
    """Evidentiary cleanup receipt gating DeviceLease quarantine release."""

    campaign_id: str
    generation: str
    device_id: str
    fenced: bool
    consumers_empty: bool
    remaining_consumer_pgids: tuple[int, ...]
    zygote_empty: bool
    remaining_zygote_pgids: tuple[int, ...]
    sockets_removed: bool
    remaining_sockets: tuple[str, ...]
    shm_removed: bool
    remaining_shm_paths: tuple[str, ...]
    baseline_hbm_mb: dict[str, float] | None
    post_hbm_mb: dict[str, float] | None
    hbm_verified: bool
    cleanup_complete: bool
    quarantine_reason: str | None
    reconciled_at: str
    hbm_baseline_kind: str = "pre_campaign"
    resident_baseline_hbm_mb: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "generation": self.generation,
            "device_id": self.device_id,
            "fenced": self.fenced,
            "consumers_empty": self.consumers_empty,
            "remaining_consumer_pgids": list(self.remaining_consumer_pgids),
            "zygote_empty": self.zygote_empty,
            "remaining_zygote_pgids": list(self.remaining_zygote_pgids),
            "sockets_removed": self.sockets_removed,
            "remaining_sockets": list(self.remaining_sockets),
            "shm_removed": self.shm_removed,
            "remaining_shm_paths": list(self.remaining_shm_paths),
            "baseline_hbm_mb": self.baseline_hbm_mb,
            "resident_baseline_hbm_mb": self.resident_baseline_hbm_mb,
            "hbm_baseline_kind": self.hbm_baseline_kind,
            "post_hbm_mb": self.post_hbm_mb,
            "hbm_verified": self.hbm_verified,
            "cleanup_complete": self.cleanup_complete,
            "quarantine_reason": self.quarantine_reason,
            "reconciled_at": self.reconciled_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CampaignCleanupReceipt:
        return cls(
            campaign_id=str(data["campaign_id"]),
            generation=str(data["generation"]),
            device_id=str(data["device_id"]),
            fenced=bool(data["fenced"]),
            consumers_empty=bool(data["consumers_empty"]),
            remaining_consumer_pgids=tuple(int(x) for x in data["remaining_consumer_pgids"]),
            zygote_empty=bool(data["zygote_empty"]),
            remaining_zygote_pgids=tuple(int(x) for x in data["remaining_zygote_pgids"]),
            sockets_removed=bool(data["sockets_removed"]),
            remaining_sockets=tuple(str(x) for x in data["remaining_sockets"]),
            shm_removed=bool(data["shm_removed"]),
            remaining_shm_paths=tuple(str(x) for x in data["remaining_shm_paths"]),
            baseline_hbm_mb=data.get("baseline_hbm_mb"),
            resident_baseline_hbm_mb=data.get("resident_baseline_hbm_mb"),
            hbm_baseline_kind=str(data.get("hbm_baseline_kind", "pre_campaign")),
            post_hbm_mb=data.get("post_hbm_mb"),
            hbm_verified=bool(data["hbm_verified"]),
            cleanup_complete=bool(data["cleanup_complete"]),
            quarantine_reason=data.get("quarantine_reason"),
            reconciled_at=str(data["reconciled_at"]),
        )


class _ZygoteChildProcess:
    """Popen-compatible process handle for a child forked by ``AscendZygoteServer``."""

    def __init__(
        self,
        pid: int,
        pgid: int,
        socket_path: Path,
        exit_status_path: Path,
        start_ticks: int | None = None,
    ) -> None:
        self.pid = pid
        self.pgid = pgid
        self._socket_path = socket_path
        self._exit_status_path = exit_status_path
        self._start_ticks = start_ticks
        self.returncode: int | None = None
        self.status_unavailable: bool = False

    def _read_exit_file(self) -> int | None:
        if not self._exit_status_path.is_file():
            return None
        try:
            data = json.loads(self._exit_status_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("returncode"), int):
                return data["returncode"]
        except (OSError, ValueError):
            return None
        return None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        file_rc = self._read_exit_file()
        if file_rc is not None:
            self.status_unavailable = False
            self.returncode = file_rc
            return self.returncode
        if _pid_is_alive(self.pid, self.pgid, self._start_ticks):
            self.status_unavailable = False
            return None
        try:
            resp = zygote_rpc(
                self._socket_path,
                {"cmd": "child_status", "pid": self.pid},
                timeout_s=1.0,
            )
        except Exception:
            file_rc = self._read_exit_file()
            if file_rc is not None:
                self.status_unavailable = False
                self.returncode = file_rc
                return self.returncode
            # Server unreachable before durable exit receipt arrived: keep status
            # separate from real exit codes so a later receipt can still be read.
            self.status_unavailable = True
            return None

        if resp.get("ok"):
            if resp.get("exited") and isinstance(resp.get("returncode"), int):
                self.status_unavailable = False
                self.returncode = resp["returncode"]
                return self.returncode
            file_rc = self._read_exit_file()
            if file_rc is not None:
                self.status_unavailable = False
                self.returncode = file_rc
                return self.returncode
            # Server is still alive and has not yet published the exit status;
            # keep pending rather than caching a synthetic fallback code.
            self.status_unavailable = False
            return None

        file_rc = self._read_exit_file()
        if file_rc is not None:
            self.status_unavailable = False
            self.returncode = file_rc
            return self.returncode
        self.status_unavailable = True
        return None

    def terminate(self) -> None:
        if self.pgid > 0 and self.pgid != os.getpgrp():
            if not _pgid_reused_by_other_linux(self.pgid, self._start_ticks):
                _signal_pgid(self.pgid, signal.SIGTERM)

    def kill(self) -> None:
        if self.pgid > 0 and self.pgid != os.getpgrp():
            if not _pgid_reused_by_other_linux(self.pgid, self._start_ticks):
                _signal_pgid(self.pgid, signal.SIGKILL)

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            rc = self.poll()
            if rc is not None:
                return rc
            if self.status_unavailable:
                raise RuntimeError(
                    f"Exit status unavailable for zygote child {self.pid}: "
                    "server unreachable and exit receipt absent"
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd=f"zygote-child:{self.pid}", timeout=timeout)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(
                        cmd=f"zygote-child:{self.pid}", timeout=timeout
                    )
                time.sleep(min(_POLL_INTERVAL_S, remaining))
            else:
                time.sleep(_POLL_INTERVAL_S)


def _unwrap_launch_argv(
    argv: Sequence[str],
    *,
    base_env: Mapping[str, str] | None = None,
    executable_module_map: Mapping[str, str] | None = None,
) -> tuple[str, str | None, list[str], dict[str, str]] | None:
    """Inspect ``argv`` and return ``(entrypoint, module, child_argv, env)`` or ``None``."""
    args = list(argv)
    env = dict(base_env) if base_env is not None else {}

    if (
        len(args) >= 5
        and args[1] == "-m"
        and args[2] == "inferrsi.box.repos.vllm_common.http_lab"
    ):
        env_path = Path(args[3])
        launch_doc = json.loads(env_path.read_text(encoding="utf-8"))
        env.update({str(k): str(v) for k, v in (launch_doc.get("env") or {}).items()})
        env.pop(_LEGACY_SOCKET_ENV, None)
        src_root = str(Path(__file__).resolve().parents[4])
        existing = env.get("PYTHONPATH", "")
        parts = [p for p in existing.split(os.pathsep) if p] if existing else []
        if src_root not in parts:
            parts.append(src_root)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env["VLLM_SERVER_DEV_MODE"] = "1"
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "0"
        args = args[4:]

    if not args:
        return None

    exe_name = Path(args[0]).name
    if exe_name == "vllm" and len(args) >= 2 and args[1] == "serve":
        return "vllm_serve", None, args, env

    if len(args) >= 3 and args[1] == "-m" and args[2]:
        return "python_module", args[2], args[3:], env

    if executable_module_map:
        mapped = executable_module_map.get(args[0]) or executable_module_map.get(exe_name)
        if mapped:
            return "python_module", mapped, args[1:], env

    return None


def _collect_generation_entries(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if record.get("zygote_pgid") or record.get("socket_path"):
        entries.append(
            {
                "role": "current",
                "generation": record.get("generation"),
                "zygote_pid": record.get("zygote_pid"),
                "zygote_pgid": record.get("zygote_pgid"),
                "zygote_start_ticks": record.get("zygote_start_ticks"),
                "socket_path": record.get("socket_path"),
            }
        )
    pending = record.get("pending_generation")
    if isinstance(pending, Mapping):
        entries.append({"role": "pending", **dict(pending)})
    for retired in record.get("retired_generations") or ():
        if isinstance(retired, Mapping):
            entries.append({"role": "retired", **dict(retired)})
    return entries


def reconcile_campaign(
    campaign_dir: Path,
    *,
    hbm_probe: HbmProbe | None = None,
    hbm_tolerance_mb: float | None = None,
    hbm_timeout_seconds: float | None = None,
    drain_seconds: float = 10.0,
    expected_owner_token: str | None = None,
    reap_hook: Callable[[], None] | None = None,
) -> CampaignCleanupReceipt:
    """Idempotently fence, drain, reap, and verify cleanup of a campaign directory.

    Safe across OS PID/PGID reuse:
    - Once a campaign is recorded ``state == "cleaned"`` with a verified completed
      receipt, replay returns that completed receipt immediately (after confirming
      no recorded sockets/SHM paths reappeared) without signaling any historical PGID.
    - During active or incomplete recovery, every PGID is checked against its recorded
      durable Linux ``start_ticks`` before signaling so reused PGIDs belonging to
      unrelated campaigns are never killed.
    - Positive finite HBM readings for every reserved physical device are mandatory
      to mark ``cleanup_complete = True``.
    """
    if hbm_tolerance_mb is not None:
        _validate_finite_float(hbm_tolerance_mb, "hbm_tolerance_mb", allow_zero=True)
    if hbm_timeout_seconds is not None:
        _validate_finite_float(hbm_timeout_seconds, "hbm_timeout_seconds", allow_zero=False)
    drain_seconds = _validate_finite_float(drain_seconds, "drain_seconds", allow_zero=False)

    campaign_dir = Path(campaign_dir).resolve()
    owner_path = campaign_dir / OWNER_RECORD_FILE
    receipt_path = campaign_dir / CLEANUP_RECEIPT_FILE
    lock_path = campaign_dir / RECOVERY_LOCK_FILE

    with _exclusive_file_lock(lock_path):
        if not owner_path.is_file():
            raise FileNotFoundError(f"Campaign owner record missing: {owner_path}")
        record = json.loads(owner_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("Campaign owner record must be a JSON object")

        if expected_owner_token is not None and record.get("owner_token") != expected_owner_token:
            raise _OwnerMismatchError(
                f"Campaign directory {campaign_dir} is owned by a different campaign instance "
                f"(found owner_token={record.get('owner_token')!r})"
            )

        # Short-circuit idempotent replay after verified completion: never re-signal
        # historical numeric PGIDs that the OS may have reused for another process,
        # while verifying and atomically restoring cleanup-receipt.json if missing or drifted.
        last_rec = record.get("last_cleanup_receipt")
        if (
            record.get("state") == "cleaned"
            and isinstance(last_rec, Mapping)
            and last_rec.get("cleanup_complete") is True
            and not record.get("consumer_pgids")
            and not record.get("zygote_pgid")
            and not record.get("pending_generation")
            and not record.get("retired_generations")
        ):
            sock_present = [
                s
                for s in (record.get("socket_path"),)
                if isinstance(s, str) and s and (Path(s).exists() or Path(s).is_symlink())
            ]
            shm_present = [
                s
                for s in (record.get("shm_paths") or ())
                if isinstance(s, str) and s and (Path(s).exists() or Path(s).is_symlink())
            ]
            if not sock_present and not shm_present:
                expected_receipt = CampaignCleanupReceipt.from_dict(last_rec)
                expected_dict = expected_receipt.to_dict()
                receipt_ok = False
                if receipt_path.is_file():
                    try:
                        receipt_ok = (
                            json.loads(receipt_path.read_text(encoding="utf-8")) == expected_dict
                        )
                    except (OSError, ValueError):
                        receipt_ok = False
                if not receipt_ok:
                    _atomic_write_json(receipt_path, expected_dict)
                return expected_receipt

        campaign_id = str(record["campaign_id"])
        generation = str(record.get("generation", ""))
        device_id = str(record["device_id"])
        phys_devs = tuple(int(d) for d in record.get("physical_devices", (0,)))
        tol: Any = (
            record.get("hbm_tolerance_mb", DEFAULT_HBM_TOLERANCE_MB)
            if hbm_tolerance_mb is None
            else hbm_tolerance_mb
        )
        hbm_timeout: Any = (
            record.get("hbm_timeout_seconds", 10.0)
            if hbm_timeout_seconds is None
            else hbm_timeout_seconds
        )
        baseline_hbm = record.get("baseline_hbm_mb")

        # 1. Persist fenced state BEFORE terminating anything so no new launch slips in.
        record["state"] = "fenced"
        record["fenced_at"] = _utc_now()
        _atomic_write_json(owner_path, record)

        gen_entries = _collect_generation_entries(record)
        consumer_identities: dict[str, int | None] = {
            str(k): (int(v) if isinstance(v, int) else None)
            for k, v in (record.get("consumer_identities") or {}).items()
        }
        all_consumer_pgids: set[int] = {
            int(p) for p in (record.get("consumer_pgids") or ()) if isinstance(p, int) and p > 0
        }

        # 2. Fence every reachable Zygote generation and discover any live child PIDs.
        for entry in gen_entries:
            sock = entry.get("socket_path")
            if isinstance(sock, str) and sock and Path(sock).exists():
                with contextlib.suppress(Exception):
                    resp = zygote_rpc(sock, {"cmd": "fence"}, timeout_s=2.0)
                    for child_pid in resp.get("live_children") or ():
                        if isinstance(child_pid, int) and child_pid > 0:
                            all_consumer_pgids.add(child_pid)

        # 3. Terminate and verify empty EVERY consumer process group first.
        remaining_consumers: list[int] = []
        for pgid in sorted(all_consumer_pgids):
            expected_ticks = consumer_identities.get(str(pgid))
            if not _terminate_and_drain_pgid(
                pgid,
                expected_start_ticks=expected_ticks,
                drain_seconds=drain_seconds,
                reap_hook=reap_hook,
            ):
                remaining_consumers.append(pgid)
            else:
                consumer_identities.pop(str(pgid), None)

        # 4. Shutdown / terminate and verify empty EVERY resident Zygote process group.
        remaining_zygotes: list[int] = []
        seen_zpgids: set[int] = set()
        emptied_zpgids: set[int] = set()
        for entry in gen_entries:
            sock = entry.get("socket_path")
            if isinstance(sock, str) and sock and Path(sock).exists():
                with contextlib.suppress(Exception):
                    zygote_rpc(
                        sock,
                        {"cmd": "shutdown", "terminate_children": True, "grace_s": 1.0},
                        timeout_s=2.0,
                    )
            zpgid = entry.get("zygote_pgid")
            zticks = entry.get("zygote_start_ticks")
            expected_zticks = int(zticks) if isinstance(zticks, int) else None
            if isinstance(zpgid, int) and zpgid > 0 and zpgid not in seen_zpgids:
                seen_zpgids.add(zpgid)
                if not _terminate_and_drain_pgid(
                    zpgid,
                    expected_start_ticks=expected_zticks,
                    drain_seconds=drain_seconds,
                    reap_hook=reap_hook,
                ):
                    remaining_zygotes.append(zpgid)
                else:
                    emptied_zpgids.add(zpgid)

        # 5. Remove campaign-private sockets and verify gone.
        remaining_sockets: list[str] = []
        for entry in gen_entries:
            sock = entry.get("socket_path")
            if isinstance(sock, str) and sock:
                sp = Path(sock)
                if sp.exists() or sp.is_symlink():
                    with contextlib.suppress(OSError):
                        sp.unlink()
                if sp.exists() or sp.is_symlink():
                    remaining_sockets.append(sock)
        sock_dir_raw = record.get("socket_dir")
        if isinstance(sock_dir_raw, str) and sock_dir_raw and not remaining_sockets:
            sd = Path(sock_dir_raw)
            if sd.is_dir():
                with contextlib.suppress(OSError):
                    sd.rmdir()

        # 6. Remove any campaign-private SHM paths.
        remaining_shm: list[str] = []
        for shm_raw in record.get("shm_paths") or ():
            if isinstance(shm_raw, str) and shm_raw:
                shm_p = Path(shm_raw)
                if shm_p.exists() or shm_p.is_symlink():
                    with contextlib.suppress(OSError):
                        shm_p.unlink()
                if shm_p.exists() or shm_p.is_symlink():
                    remaining_shm.append(shm_raw)

        # 7. Require positive finite HBM baseline + post-cleanup readings for every device.
        post_hbm, hbm_verified, hbm_reason = _check_hbm_baseline(
            hbm_probe, phys_devs, baseline_hbm, tol, hbm_timeout
        )

        reasons: list[str] = []
        if remaining_consumers:
            reasons.append(f"consumer PGIDs still live: {remaining_consumers}")
        if remaining_zygotes:
            reasons.append(f"zygote PGIDs still live: {remaining_zygotes}")
        if remaining_sockets:
            reasons.append(f"sockets still present: {remaining_sockets}")
        if remaining_shm:
            reasons.append(f"SHM paths still present: {remaining_shm}")
        if not hbm_verified:
            reasons.append(hbm_reason or "HBM baseline check failed")

        cleanup_complete = len(reasons) == 0
        quarantine_reason = None if cleanup_complete else "; ".join(reasons)

        receipt = CampaignCleanupReceipt(
            campaign_id=campaign_id,
            generation=generation,
            device_id=device_id,
            fenced=True,
            consumers_empty=len(remaining_consumers) == 0,
            remaining_consumer_pgids=tuple(remaining_consumers),
            zygote_empty=len(remaining_zygotes) == 0,
            remaining_zygote_pgids=tuple(remaining_zygotes),
            sockets_removed=len(remaining_sockets) == 0,
            remaining_sockets=tuple(remaining_sockets),
            shm_removed=len(remaining_shm) == 0,
            remaining_shm_paths=tuple(remaining_shm),
            baseline_hbm_mb=baseline_hbm if isinstance(baseline_hbm, dict) else None,
            resident_baseline_hbm_mb=(
                record.get("resident_baseline_hbm_mb")
                if isinstance(record.get("resident_baseline_hbm_mb"), dict)
                else None
            ),
            hbm_baseline_kind="pre_campaign",
            post_hbm_mb=post_hbm,
            hbm_verified=hbm_verified,
            cleanup_complete=cleanup_complete,
            quarantine_reason=quarantine_reason,
            reconciled_at=_utc_now(),
        )

        # Clear every verified-empty PGID so a later replay never signals a reused PGID.
        if record.get("zygote_pgid") in emptied_zpgids:
            record["zygote_pid"] = None
            record["zygote_pgid"] = None
            record["zygote_start_ticks"] = None
        pending = record.get("pending_generation")
        if isinstance(pending, Mapping):
            if pending.get("zygote_pgid") in emptied_zpgids or not pending.get("zygote_pgid"):
                if pending.get("socket_path") not in remaining_sockets:
                    record["pending_generation"] = None
        record["retired_generations"] = [
            item
            for item in (record.get("retired_generations") or [])
            if isinstance(item, Mapping)
            and (
                (item.get("zygote_pgid") in remaining_zygotes)
                or (item.get("socket_path") in remaining_sockets)
            )
        ]
        record["consumer_pgids"] = remaining_consumers
        record["consumer_identities"] = {
            str(p): consumer_identities.get(str(p)) for p in remaining_consumers
        }
        record["state"] = "cleaned" if cleanup_complete else "quarantined"
        record["last_cleanup_receipt"] = receipt.to_dict()
        _atomic_write_json(receipt_path, receipt.to_dict())
        _atomic_write_json(owner_path, record)
        return receipt


class ZygoteCampaign:
    """Manages one Ascend Zygote campaign (``TP >= 1``) and its cleanup receipts."""

    def __init__(
        self,
        config: ZygoteCampaignConfig,
        *,
        hbm_probe: HbmProbe | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.hbm_probe = hbm_probe
        self.campaign_id = config.campaign_id or f"zc-{uuid4().hex[:12]}"
        self._owner_token = uuid4().hex
        self.campaign_dir = Path(config.campaign_dir).resolve()
        self.owner_path = self.campaign_dir / OWNER_RECORD_FILE
        self.lock_path = self.campaign_dir / RECOVERY_LOCK_FILE

        self._socket_dir: Path | None = None
        self._generation: str | None = None
        self._socket_path: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._zygote_pid: int | None = None
        self._proc_start_ticks: int | None = None
        self._owned_procs: list[subprocess.Popen[bytes]] = []
        self._watchdog_w: int | None = None
        self._baseline_hbm_mb: dict[str, float] | None = None
        self._resident_baseline_hbm_mb: dict[str, float] | None = None
        self._preloaded_files: tuple[str, ...] = ()
        self._preloaded_modules: tuple[str, ...] = ()
        self._preload_summary: dict[str, Any] = {}
        self._parent_root: Path | None = (
            Path(config.parent_root).resolve() if config.parent_root is not None else None
        )
        self._prior_parent_roots: set[Path] = (
            {self._parent_root} if self._parent_root is not None else set()
        )
        self._next_spawn_seq = 0
        self._fenced = False
        self._closed = False
        self.cleanup_receipt: CampaignCleanupReceipt | None = None

    def _reap_owned_procs(self) -> None:
        still_running: list[subprocess.Popen[bytes]] = []
        for proc in self._owned_procs:
            with contextlib.suppress(OSError):
                if proc.poll() is None:
                    still_running.append(proc)
        self._owned_procs = still_running

    def next_spawn_seq(self) -> int:
        self._next_spawn_seq += 1
        return self._next_spawn_seq

    @property
    def generation(self) -> str | None:
        return self._generation

    @property
    def socket_path(self) -> Path | None:
        return self._socket_path

    @property
    def preloaded_files(self) -> tuple[str, ...]:
        return self._preloaded_files

    @property
    def preloaded_modules(self) -> tuple[str, ...]:
        return self._preloaded_modules

    @property
    def preload_summary(self) -> dict[str, Any]:
        return dict(self._preload_summary)

    def _build_zygote_env(
        self,
        parent_root: Path | None,
        *,
        previous_parent_roots: Collection[Path] = (),
        extra_pythonpath: Sequence[str | os.PathLike[str]] = (),
        env_override: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        base = self.config.env if env_override is None else env_override
        env = dict(os.environ if base is None else base)
        src_root = str(Path(__file__).resolve().parents[4])

        old_entries: set[str] = set()
        for prev_root in previous_parent_roots:
            prev = prev_root.resolve()
            old_entries.add(str(prev))
            if (prev / "src").is_dir():
                old_entries.add(str((prev / "src").resolve()))

        new_entries: list[str] = [str(Path(p).resolve()) for p in extra_pythonpath if p]
        if parent_root is not None:
            resolved_new = parent_root.resolve()
            new_src = resolved_new / "src"
            if new_src.is_dir():
                new_entries.append(str(new_src))
            new_entries.append(str(resolved_new))

        existing_pp = env.get("PYTHONPATH", "")
        kept_existing: list[str] = []
        for part in existing_pp.split(os.pathsep) if existing_pp else []:
            if not part:
                continue
            try:
                resolved_part = str(Path(part).resolve())
            except OSError:
                resolved_part = part
            if old_entries and resolved_part in old_entries and resolved_part not in new_entries:
                continue
            if part not in kept_existing:
                kept_existing.append(part)

        merged: list[str] = []
        for entry in [*new_entries, *kept_existing, src_root]:
            if entry and entry not in merged:
                merged.append(entry)
        env["PYTHONPATH"] = os.pathsep.join(merged)
        return env

    def _spawn_zygote_process(
        self,
        generation: str,
        socket_path: Path,
        parent_root: Path | None,
        *,
        previous_parent_roots: Collection[Path] = (),
        extra_pythonpath: Sequence[str | os.PathLike[str]] = (),
        env_override: Mapping[str, str] | None = None,
    ) -> tuple[subprocess.Popen[bytes], int | None, Path]:
        ready_file = self.campaign_dir / f"ready-{generation}.json"
        bootstrap_file = self.campaign_dir / f"bootstrap-{generation}.json"
        log_file = self.campaign_dir / f"zygote-{generation}.log"
        if ready_file.exists():
            ready_file.unlink()

        watchdog_r: int | None = None
        watchdog_w: int | None = None
        pass_fds: tuple[int, ...] = ()
        if self.config.use_watchdog_pipe:
            watchdog_r, watchdog_w = os.pipe()
            pass_fds = (watchdog_r,)

        bootstrap: dict[str, Any] = {
            "socket_path": str(socket_path),
            "generation": generation,
            "base_modules": list(self.config.policy.base_modules),
            "excluded_prefixes": list(self.config.policy.excluded_prefixes),
            "enable_forksafe_npu": self.config.policy.enable_forksafe_npu,
            "parent_root": str(parent_root) if parent_root is not None else None,
            "parent_fd": watchdog_r,
            "bind_pdeathsig": self.config.bind_pdeathsig,
            "ready_file": str(ready_file),
        }
        if self.config.probed_npu is not None:
            bootstrap["probed_npu"] = dict(self.config.probed_npu)
        if self.config.max_spawn_history is not None:
            bootstrap["max_spawn_history"] = self.config.max_spawn_history
        if self.config.idle_timeout_seconds is not None:
            bootstrap["idle_timeout_seconds"] = self.config.idle_timeout_seconds
        bootstrap["recovery_lock_path"] = str(self.lock_path)
        _atomic_write_json(bootstrap_file, bootstrap)

        env = self._build_zygote_env(
            parent_root,
            previous_parent_roots=previous_parent_roots,
            extra_pythonpath=extra_pythonpath,
            env_override=env_override,
        )
        python_exe = self.config.python_executable or sys.executable
        cwd = str(parent_root) if parent_root is not None else None
        if self.config.isolate_preload_cwd:
            # The source root is already first on PYTHONPATH. Imports may write runtime files.
            runtime = self.campaign_dir / "preload-runtime"
            runtime.mkdir(mode=0o700, exist_ok=True)
            if runtime.is_symlink():
                raise ValueError("Unsafe preload working directory")
            cwd = str(runtime)
        with log_file.open("wb") as log_fh:
            proc = subprocess.Popen(
                [
                    *self.config._isolation_prefix,
                    python_exe,
                    "-m",
                    "inferrsi.box.repos.vllm_ascend.zygote",
                    "serve",
                    "--config",
                    str(bootstrap_file),
                ],
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=log_fh,
                start_new_session=True,
                close_fds=True,
                pass_fds=pass_fds,
            )
        if watchdog_r is not None:
            os.close(watchdog_r)
        return proc, watchdog_w, ready_file

    def _wait_zygote_ready(
        self,
        proc: subprocess.Popen[bytes],
        socket_path: Path,
        ready_file: Path,
        generation: str,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.config.startup_timeout_seconds
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"AscendZygoteServer generation {generation} exited early "
                    f"(returncode={proc.returncode})"
                )
            if ready_file.is_file() and socket_path.exists():
                try:
                    ping = zygote_rpc(socket_path, {"cmd": "ping"}, timeout_s=5.0)
                    if (
                        ping.get("ok")
                        and ping.get("generation") == generation
                        and ping.get("pid") == proc.pid
                        and ping.get("npu_initialized") is False
                    ):
                        return ping
                except OSError:
                    pass
            time.sleep(_POLL_INTERVAL_S)
        raise TimeoutError(
            f"AscendZygoteServer generation {generation} did not become ready within "
            f"{self.config.startup_timeout_seconds:.1f}s"
        )

    def start(self) -> dict[str, Any]:
        """Validate existing state, persist ownership BEFORE launch, then start Zygote."""
        if fcntl is None or not hasattr(os, "fork"):
            raise OSError("ZygoteCampaign requires a POSIX host with fork and fcntl")
        if self._proc is not None or self._zygote_pid is not None:
            raise RuntimeError("ZygoteCampaign is already started")
        if self.hbm_probe is None:
            raise ValueError(
                "ZygoteCampaign requires hbm_probe to capture pre-campaign HBM baseline "
                "for every reserved physical device"
            )

        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.campaign_dir, 0o700)

        raw_hbm = self.hbm_probe(self.config.physical_devices)
        baseline_hbm, base_err = _validate_hbm_readings(
            raw_hbm, self.config.physical_devices, "baseline"
        )
        if base_err is not None or baseline_hbm is None:
            raise RuntimeError(f"Pre-campaign HBM baseline check failed: {base_err}")

        generation = f"gen-{uuid4().hex[:10]}"

        # Hold the exclusive recovery lock continuously across prior-state check,
        # writing "starting", spawning the resident Zygote, and recording its PID/PGID
        # so reconcile_campaign() can never observe a window with state="starting" and
        # zygote_pid=None for a live process.
        with _exclusive_file_lock(self.lock_path):
            prior_owner_bytes: bytes | None = None
            if self.owner_path.exists():
                try:
                    prior_owner_bytes = self.owner_path.read_bytes()
                    existing = json.loads(prior_owner_bytes.decode("utf-8"))
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"Existing campaign record {self.owner_path} is unreadable; "
                        "refusing to overwrite before reconciliation"
                    ) from exc
                if not isinstance(existing, dict):
                    raise RuntimeError(
                        f"Existing campaign record {self.owner_path} is malformed; "
                        "refusing to overwrite"
                    )
                last_rec = existing.get("last_cleanup_receipt")
                cleaned_ok = (
                    existing.get("state") == "cleaned"
                    and isinstance(last_rec, Mapping)
                    and last_rec.get("cleanup_complete") is True
                )
                if not cleaned_ok:
                    raise RuntimeError(
                        f"Existing campaign record in {self.owner_path} is not cleanly "
                        f"reconciled (state={existing.get('state')!r}); run "
                        "reconcile_campaign() and verify cleanup_complete=True first"
                    )

            self._socket_dir = (
                Path(self.config.socket_dir).resolve()
                if self.config.socket_dir is not None
                else _make_short_socket_dir(self.campaign_dir, self.campaign_id)
            )
            self._socket_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self._socket_dir, 0o700)
            socket_path = (self._socket_dir / f"z-{generation}.sock").resolve()

            owner_record: dict[str, Any] = {
                "schema_version": 2,
                "campaign_id": self.campaign_id,
                "owner_token": self._owner_token,
                "purpose": self.config.purpose,
                "tensor_parallel_size": self.config.tensor_parallel_size,
                "pipeline_parallel_size": self.config.pipeline_parallel_size,
                "data_parallel_size": self.config.data_parallel_size,
                "device_id": self.config.device_id,
                "physical_devices": list(self.config.physical_devices),
                "policy": self.config.policy.to_dict(),
                **({"_isolation_prefix": list(self.config._isolation_prefix)}
                   if self.config._isolation_prefix else {}),
                "parent_root": str(self._parent_root) if self._parent_root is not None else None,
                "lease_dir": self.config.lease_dir,
                "idle_timeout_seconds": self.config.idle_timeout_seconds,
                "generation": generation,
                "socket_dir": str(self._socket_dir),
                "socket_path": str(socket_path),
                "zygote_pid": None,
                "zygote_pgid": None,
                "zygote_start_ticks": None,
                "consumer_pgids": [],
                "consumer_identities": {},
                "shm_paths": [],
                "pending_generation": None,
                "retired_generations": [],
                "baseline_hbm_mb": baseline_hbm,
                "resident_baseline_hbm_mb": None,
                "hbm_tolerance_mb": self.config.hbm_tolerance_mb,
                "hbm_timeout_seconds": self.config.hbm_timeout_seconds,
                "state": "starting",
                "started_at": _utc_now(),
            }
            receipt_path = self.campaign_dir / CLEANUP_RECEIPT_FILE
            with contextlib.suppress(OSError):
                if receipt_path.exists():
                    receipt_path.unlink()
            _atomic_write_json(self.owner_path, owner_record)

            try:
                proc, watchdog_w, ready_file = self._spawn_zygote_process(
                    generation, socket_path, self._parent_root
                )
            except BaseException:
                # No process was created; restore prior cleaned record or remove new one.
                if prior_owner_bytes is not None:
                    self.owner_path.write_bytes(prior_owner_bytes)
                else:
                    with contextlib.suppress(OSError):
                        self.owner_path.unlink()
                raise

            start_ticks = _read_start_ticks(proc.pid)
            self._proc = proc
            self._zygote_pid = proc.pid
            self._proc_start_ticks = start_ticks
            self._baseline_hbm_mb = dict(baseline_hbm)
            self._owned_procs.append(proc)
            self._watchdog_w = watchdog_w
            self._generation = generation
            self._socket_path = socket_path
            self._next_spawn_seq = 0

            owner_record["zygote_pid"] = proc.pid
            owner_record["zygote_pgid"] = proc.pid
            owner_record["zygote_start_ticks"] = start_ticks
            _atomic_write_json(self.owner_path, owner_record)

        try:
            ping = self._wait_zygote_ready(proc, socket_path, ready_file, generation)
        except BaseException:
            with contextlib.suppress(_OwnerMismatchError):
                self.close()
            raise

        self._preloaded_files = tuple(ping.get("preloaded_files") or ())
        self._preloaded_modules = tuple(ping.get("preloaded_modules") or ())
        self._preload_summary = dict(ping.get("preload") or {})

        # Capture resident steady-state HBM baseline AFTER Zygote reports ready
        # (used to verify each consumer exit while the Zygote remains resident,
        # while pre-campaign baseline_hbm_mb remains reserved for full teardown).
        raw_res_hbm = self.hbm_probe(self.config.physical_devices)
        resident_hbm, res_err = _validate_hbm_readings(
            raw_res_hbm, self.config.physical_devices, "resident-ready"
        )
        if res_err is not None or resident_hbm is None:
            with contextlib.suppress(_OwnerMismatchError):
                self.close()
            raise RuntimeError(f"Post-ready resident HBM baseline check failed: {res_err}")
        self._resident_baseline_hbm_mb = dict(resident_hbm)

        # Re-verify expected owner, generation, PID, and starting state under lock
        # so a generation fenced or cleaned during startup never transitions back to active.
        with _exclusive_file_lock(self.lock_path):
            rec: Any = None
            if self.owner_path.is_file():
                with contextlib.suppress(OSError, ValueError):
                    rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            still_starting = (
                isinstance(rec, dict)
                and rec.get("campaign_id") == self.campaign_id
                and rec.get("owner_token") == self._owner_token
                and rec.get("generation") == generation
                and rec.get("zygote_pid") == proc.pid
                and rec.get("state") == "starting"
            )
            if not still_starting:
                self._fenced = True
                self._closed = True
                if self._watchdog_w is not None:
                    with contextlib.suppress(OSError):
                        os.close(self._watchdog_w)
                    self._watchdog_w = None
                drained = _terminate_and_drain_pgid(
                    proc.pid,
                    expected_start_ticks=start_ticks,
                    drain_seconds=self.config.drain_seconds,
                    reap_hook=self._reap_owned_procs,
                )
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.5)
                if drained:
                    with contextlib.suppress(OSError):
                        if socket_path.exists() or socket_path.is_symlink():
                            socket_path.unlink()
                raise RuntimeError(
                    f"ZygoteCampaign generation {generation} was fenced or reconciled during "
                    "startup; refusing to transition to active"
                )
            rec["state"] = "active"
            rec["resident_baseline_hbm_mb"] = dict(resident_hbm)
            rec["preloaded_files_count"] = len(self._preloaded_files)
            rec["modules_loaded"] = len(self._preloaded_modules)
            rec["preload_s"] = self._preload_summary.get("preload_s")
            _atomic_write_json(self.owner_path, rec)

        return ping

    @property
    def parent_root(self) -> Path | None:
        return self._parent_root

    @property
    def baseline_hbm_mb(self) -> dict[str, float] | None:
        return dict(self._baseline_hbm_mb) if self._baseline_hbm_mb is not None else None

    @property
    def resident_baseline_hbm_mb(self) -> dict[str, float] | None:
        return (
            dict(self._resident_baseline_hbm_mb)
            if self._resident_baseline_hbm_mb is not None
            else None
        )

    def has_preloaded_under(self, root: Path | None) -> bool:
        """Return True iff any live preloaded file resolves inside ``root``."""
        if root is None:
            return False
        raw_root = Path(root)
        try:
            resolved_root = raw_root.resolve()
        except (OSError, RuntimeError):
            return bool(self._preloaded_files)
        for raw_file in self._preloaded_files:
            raw_path = Path(raw_file)
            try:
                if raw_path.resolve().is_relative_to(resolved_root):
                    return True
            except (OSError, RuntimeError):
                if raw_path.is_relative_to(resolved_root) or raw_path.is_relative_to(raw_root):
                    return True
                continue
        return False

    def preloaded_under_matches(self, desired_parent_root: Path | None) -> bool:
        """Return True iff ``desired_parent_root`` matches every file preloaded under parent_root.

        Fails closed (returns ``False``, triggering ``promote()``) whenever the prior
        ``parent_root`` no longer exists, preload-time hashes are absent or incomplete,
        any preloaded parent file differs in bytes or escapes ``desired_parent_root``,
        or ``desired_parent_root`` introduces a file shadowing another preloaded module.
        """
        if desired_parent_root is None or self._parent_root is None:
            return False
        try:
            resolved_old = self._parent_root.resolve()
            resolved_new = Path(desired_parent_root).resolve()
        except (OSError, RuntimeError):
            return False
        if not resolved_old.is_dir() or not resolved_new.is_dir():
            return False

        recorded = self._preload_summary.get("preloaded_parent_hashes")
        if (
            not isinstance(recorded, dict)
            or not recorded
            or any(
                not isinstance(rel, str) or not rel or not isinstance(digest, str) or not digest
                for rel, digest in recorded.items()
            )
        ):
            return False

        live_under_old: set[str] = set()
        for raw_file in self._preloaded_files:
            try:
                resolved_file = Path(raw_file).resolve()
            except (OSError, RuntimeError):
                return False
            if resolved_file.is_relative_to(resolved_old):
                live_under_old.add(resolved_file.relative_to(resolved_old).as_posix())
        if not live_under_old or set(recorded.keys()) != live_under_old:
            return False

        for rel, expected_digest in recorded.items():
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                return False
            cand = resolved_new / rel_path
            try:
                resolved_cand = cand.resolve()
            except (OSError, RuntimeError):
                return False
            if not resolved_cand.is_relative_to(resolved_new) or not resolved_cand.is_file():
                return False
            try:
                actual_digest = hashlib.sha256(resolved_cand.read_bytes()).hexdigest()
            except OSError:
                return False
            if actual_digest != expected_digest:
                return False

        search_roots: list[Path] = [resolved_new]
        src_entry = resolved_new / "src"
        if src_entry.exists() or src_entry.is_symlink():
            try:
                resolved_src = src_entry.resolve()
            except (OSError, RuntimeError):
                return False
            if resolved_src.is_dir():
                if not resolved_src.is_relative_to(resolved_new):
                    return False
                search_roots.append(resolved_src)

        suffixes = tuple(importlib.machinery.all_suffixes())
        for import_root in search_roots:
            top_stems: set[str] = set()
            try:
                with os.scandir(import_root) as entries:
                    for entry in entries:
                        name = entry.name
                        top_stems.add(name)
                        for suf in suffixes:
                            if name.endswith(suf) and len(name) > len(suf):
                                top_stems.add(name[: -len(suf)])
            except OSError:
                return False

            for mod_name in self._preloaded_modules:
                parts = mod_name.split(".")
                if not parts or parts[0] not in top_stems:
                    continue
                pkg_dir = import_root.joinpath(*parts)
                parent_dir = (
                    import_root.joinpath(*parts[:-1]) if len(parts) > 1 else import_root
                )
                leaf = parts[-1]
                candidates = [pkg_dir / f"__init__{suf}" for suf in suffixes]
                candidates.extend(parent_dir / f"{leaf}{suf}" for suf in suffixes)
                for cand in candidates:
                    if not cand.exists() and not cand.is_symlink():
                        continue
                    logical_rel = cand.relative_to(resolved_new).as_posix()
                    if logical_rel not in recorded:
                        return False
                    try:
                        resolved_cand = cand.resolve()
                    except (OSError, RuntimeError):
                        return False
                    if (
                        not resolved_cand.is_relative_to(resolved_new)
                        or not resolved_cand.is_file()
                    ):
                        return False
        return True

    def needs_promote_for(self, desired_parent_root: Path | None) -> bool:
        """Return True iff switching to ``desired_parent_root`` requires ``promote()``."""
        if desired_parent_root is None or self._parent_root is None:
            return False
        try:
            resolved_old = self._parent_root.resolve()
            resolved_desired = Path(desired_parent_root).resolve()
        except (OSError, RuntimeError):
            return True
        return (
            resolved_desired != resolved_old
            and self.has_preloaded_under(resolved_old)
            and not self.preloaded_under_matches(resolved_desired)
        )

    def verify_post_consumer_hbm(self) -> tuple[dict[str, float] | None, bool, str | None]:
        """Verify reserved physical devices returned to resident-ready HBM baseline.

        Compares against ``resident_baseline_hbm_mb`` (captured after the Zygote
        parent reported ready) so the resident Zygote can remain warm across
        consumers, while full teardown (``reconcile_campaign``) compares against
        the pre-campaign ``baseline_hbm_mb``.
        """
        resident_base = self._resident_baseline_hbm_mb
        if resident_base is None and self.owner_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
                if isinstance(rec, dict):
                    raw_res = rec.get("resident_baseline_hbm_mb")
                    if isinstance(raw_res, dict):
                        resident_base = dict(raw_res)
        return _check_hbm_baseline(
            self.hbm_probe,
            self.config.physical_devices,
            resident_base,
            self.config.hbm_tolerance_mb,
            self.config.hbm_timeout_seconds,
        )

    @classmethod
    def attach_or_start(
        cls,
        config: ZygoteCampaignConfig,
        *,
        hbm_probe: HbmProbe,
    ) -> tuple[ZygoteCampaign, bool]:
        """Attach to an existing live session Zygote or start a fresh one.

        Returns ``(campaign, reused)``. Reconciles dead, fenced, or incompatible
        ``active`` records first and fails closed if ``cleanup_complete`` is not
        ``True``. Refuses to overwrite ``starting``, ``fenced``, or ``quarantined``
        records.
        """
        if fcntl is None or not hasattr(os, "fork"):
            raise OSError("ZygoteCampaign requires a POSIX host with fork and fcntl")
        config.validate()
        campaign_dir = Path(config.campaign_dir).resolve()
        owner_path = campaign_dir / OWNER_RECORD_FILE
        campaign_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(campaign_dir, 0o700)

        needs_reconcile = False
        attached: ZygoteCampaign | None = None
        desired_parent_root = (
            Path(config.parent_root).resolve() if config.parent_root is not None else None
        )

        with _exclusive_file_lock(campaign_dir / RECOVERY_LOCK_FILE):
            if owner_path.is_file():
                try:
                    rec = json.loads(owner_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f"Existing campaign record {owner_path} is unreadable; "
                        "reconcile before reuse"
                    ) from exc
                if not isinstance(rec, dict):
                    raise RuntimeError(
                        f"Existing campaign record {owner_path} is malformed; "
                        "reconcile before reuse"
                    )
                state = rec.get("state")
                if state == "active":
                    sock_raw = rec.get("socket_path")
                    zpid, gen = rec.get("zygote_pid"), rec.get("generation")
                    compatible = (
                        rec.get("device_id") == config.device_id
                        and rec.get("tensor_parallel_size") == config.tensor_parallel_size
                        and rec.get("pipeline_parallel_size", 1) == config.pipeline_parallel_size
                        and rec.get("data_parallel_size", 1) == config.data_parallel_size
                        and tuple(rec.get("physical_devices") or ()) == config.physical_devices
                        and rec.get("policy") == config.policy.to_dict()
                        and rec.get("_isolation_prefix", []) == list(config._isolation_prefix)
                        and isinstance(sock_raw, str) and bool(sock_raw)
                        and isinstance(zpid, int) and zpid > 0
                        and isinstance(gen, str) and bool(gen)
                    )
                    ping: dict[str, Any] | None = None
                    if compatible and Path(sock_raw).exists():
                        with contextlib.suppress(Exception):
                            cand = zygote_rpc(sock_raw, {"cmd": "ping"}, timeout_s=2.0)
                            if (
                                cand.get("ok") and not cand.get("fenced")
                                and cand.get("generation") == gen
                                and cand.get("pid") == zpid
                                and cand.get("npu_initialized") is False
                            ):
                                ping = cand
                    if ping is not None:
                        camp = cls(config, hbm_probe=hbm_probe)
                        camp.campaign_id = str(rec["campaign_id"])
                        camp._owner_token = str(rec["owner_token"])
                        camp._generation, camp._zygote_pid = gen, zpid
                        camp._socket_path = Path(sock_raw).resolve()
                        sock_dir_raw = rec.get("socket_dir")
                        camp._socket_dir = (
                            Path(sock_dir_raw).resolve()
                            if isinstance(sock_dir_raw, str) and sock_dir_raw
                            else camp._socket_path.parent
                        )
                        raw_ticks = rec.get("zygote_start_ticks")
                        camp._proc_start_ticks = (
                            int(raw_ticks) if isinstance(raw_ticks, int) else None
                        )
                        for attr, key in (
                            ("_baseline_hbm_mb", "baseline_hbm_mb"),
                            ("_resident_baseline_hbm_mb", "resident_baseline_hbm_mb"),
                        ):
                            if isinstance(rec.get(key), dict):
                                setattr(camp, attr, {str(k): float(v) for k, v in rec[key].items()})
                        recorded_root = rec.get("parent_root")
                        camp._parent_root = (
                            Path(recorded_root).resolve()
                            if isinstance(recorded_root, str) and recorded_root
                            else None
                        )
                        camp._prior_parent_roots = (
                            {camp._parent_root} if camp._parent_root else set()
                        )
                        camp._preloaded_files = tuple(ping.get("preloaded_files") or ())
                        camp._preloaded_modules = tuple(ping.get("preloaded_modules") or ())
                        camp._preload_summary = dict(ping.get("preload") or {})
                        attached = camp
                    else:
                        needs_reconcile = True
                elif state != "cleaned":
                    raise RuntimeError(
                        f"Existing campaign record in {owner_path} is not cleanly "
                        f"reconciled (state={state!r}); run reconcile_campaign() first"
                    )

        if attached is not None:
            if attached.needs_promote_for(desired_parent_root):
                attached.promote(desired_parent_root, env=config.env)
            return attached, True

        if needs_reconcile:
            receipt = reconcile_campaign(
                campaign_dir,
                hbm_probe=hbm_probe,
                hbm_tolerance_mb=config.hbm_tolerance_mb,
                hbm_timeout_seconds=config.hbm_timeout_seconds,
                drain_seconds=config.drain_seconds,
            )
            if not receipt.cleanup_complete:
                raise RuntimeError(
                    "Existing session Zygote reconciliation failed: "
                    f"{receipt.quarantine_reason or 'cleanup incomplete'}"
                )

        fresh = cls(config, hbm_probe=hbm_probe)
        fresh.start()
        return fresh, False

    def promote(
        self,
        new_parent_root: Path | None = None,
        *,
        extra_pythonpath: Sequence[str | os.PathLike[str]] = (),
        env: Mapping[str, str] | None = None,
        before_switch_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Atomically promote a new parent version to a fresh Zygote generation.

        Rebinds ``PYTHONPATH`` so ``new_parent_root`` takes precedence over the prior
        parent checkout before launching the fresh interpreter. Persists
        ``pending_generation`` before spawning and retains ``retired_generations`` until
        drained so ``reconcile_campaign`` can recover cleanly from a mid-handoff crash.
        """
        if (self._proc is None and self._zygote_pid is None) or self.is_fenced():
            raise RuntimeError("Cannot promote a fenced or stopped ZygoteCampaign")
        assert self._socket_dir is not None
        assert self._generation is not None
        assert self._socket_path is not None

        new_gen = f"gen-{uuid4().hex[:10]}"
        new_sock = (self._socket_dir / f"z-{new_gen}.sock").resolve()
        resolved_root = (
            Path(new_parent_root).resolve() if new_parent_root is not None else self._parent_root
        )
        retired_roots = {
            r for r in self._prior_parent_roots if resolved_root is None or r != resolved_root
        }

        old_gen = self._generation
        old_sock = self._socket_path
        old_proc = self._proc
        old_pid = old_proc.pid if old_proc is not None else self._zygote_pid
        assert old_pid is not None
        old_ticks_known = self._proc_start_ticks
        old_watchdog_w = self._watchdog_w

        # Hold the recovery lock across verifying active ownership, recording pending
        # generation, spawning the new Zygote, and persisting its PID/PGID/start_ticks.
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            if (
                not isinstance(rec, dict)
                or rec.get("campaign_id") != self.campaign_id
                or rec.get("owner_token") != self._owner_token
                or rec.get("generation") != old_gen
                or rec.get("state") != "active"
            ):
                self._fenced = True
                raise RuntimeError("Cannot promote a fenced, reconciled, or non-active campaign")
            if rec.get("pending_generation") is not None:
                pending_id = (
                    rec["pending_generation"].get("generation")
                    if isinstance(rec["pending_generation"], Mapping)
                    else rec["pending_generation"]
                )
                raise RuntimeError(
                    "Another promotion is already in progress for this campaign "
                    f"(pending_generation={pending_id!r})"
                )

            rec["pending_generation"] = {
                "generation": new_gen,
                "socket_path": str(new_sock),
                "zygote_pid": None,
                "zygote_pgid": None,
                "zygote_start_ticks": None,
            }
            _atomic_write_json(self.owner_path, rec)

            try:
                new_proc, new_watchdog_w, new_ready = self._spawn_zygote_process(
                    new_gen,
                    new_sock,
                    resolved_root,
                    previous_parent_roots=retired_roots,
                    extra_pythonpath=extra_pythonpath,
                    env_override=env,
                )
            except BaseException:
                rec["pending_generation"] = None
                _atomic_write_json(self.owner_path, rec)
                raise

            self._owned_procs.append(new_proc)
            new_ticks = _read_start_ticks(new_proc.pid)
            rec["pending_generation"]["zygote_pid"] = new_proc.pid
            rec["pending_generation"]["zygote_pgid"] = new_proc.pid
            rec["pending_generation"]["zygote_start_ticks"] = new_ticks
            _atomic_write_json(self.owner_path, rec)

        def _rollback_pending() -> None:
            if new_watchdog_w is not None:
                with contextlib.suppress(OSError):
                    os.close(new_watchdog_w)
            new_empty = _terminate_and_drain_pgid(
                new_proc.pid,
                expected_start_ticks=new_ticks,
                drain_seconds=self.config.drain_seconds,
                reap_hook=self._reap_owned_procs,
            )
            sock_gone = False
            if new_empty:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    new_proc.wait(timeout=0.5)
                with contextlib.suppress(OSError):
                    if new_sock.exists() or new_sock.is_symlink():
                        new_sock.unlink()
                sock_gone = not (new_sock.exists() or new_sock.is_symlink())
            with _exclusive_file_lock(self.lock_path):
                if not self.owner_path.is_file():
                    return
                rec_rb = json.loads(self.owner_path.read_text(encoding="utf-8"))
                if not isinstance(rec_rb, dict) or rec_rb.get("owner_token") != self._owner_token:
                    return
                if new_empty and sock_gone:
                    if (
                        isinstance(rec_rb.get("pending_generation"), Mapping)
                        and rec_rb["pending_generation"].get("generation") == new_gen
                    ):
                        rec_rb["pending_generation"] = None
                else:
                    # Preserve pending_generation identity and fence the campaign so
                    # reconcile_campaign() can still locate and drain the surviving group.
                    self._fenced = True
                    if rec_rb.get("state") not in {"cleaned", "quarantined"}:
                        rec_rb["state"] = "fenced"
                        rec_rb["fenced_at"] = _utc_now()
                    if old_sock.exists():
                        with contextlib.suppress(Exception):
                            zygote_rpc(old_sock, {"cmd": "fence"}, timeout_s=2.0)
                _atomic_write_json(self.owner_path, rec_rb)

        try:
            ping = self._wait_zygote_ready(new_proc, new_sock, new_ready, new_gen)
            if before_switch_hook is not None:
                before_switch_hook(
                    {
                        "old_generation": old_gen,
                        "old_zygote_pgid": old_pid,
                        "new_generation": new_gen,
                        "new_zygote_pgid": new_proc.pid,
                    }
                )
        except BaseException:
            _rollback_pending()
            raise

        old_ticks = old_ticks_known if old_ticks_known is not None else _read_start_ticks(old_pid)
        retired_entry = {
            "generation": old_gen,
            "socket_path": str(old_sock),
            "zygote_pid": old_pid,
            "zygote_pgid": old_pid,
            "zygote_start_ticks": old_ticks,
        }
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            still_promotable = (
                isinstance(rec, dict)
                and rec.get("campaign_id") == self.campaign_id
                and rec.get("owner_token") == self._owner_token
                and rec.get("generation") == old_gen
                and rec.get("state") == "active"
                and isinstance(rec.get("pending_generation"), Mapping)
                and rec["pending_generation"].get("generation") == new_gen
            )
            if not still_promotable:
                self._fenced = True
                if new_watchdog_w is not None:
                    with contextlib.suppress(OSError):
                        os.close(new_watchdog_w)
                drained = _terminate_and_drain_pgid(
                    new_proc.pid,
                    expected_start_ticks=new_ticks,
                    drain_seconds=self.config.drain_seconds,
                    reap_hook=self._reap_owned_procs,
                )
                with contextlib.suppress(subprocess.TimeoutExpired):
                    new_proc.wait(timeout=0.5)
                if drained:
                    with contextlib.suppress(OSError):
                        if new_sock.exists() or new_sock.is_symlink():
                            new_sock.unlink()
                raise RuntimeError(
                    f"ZygoteCampaign was fenced or reconciled during promote({new_gen}); "
                    "refusing to activate new generation"
                )
            with contextlib.suppress(Exception):
                zygote_rpc(old_sock, {"cmd": "fence"}, timeout_s=2.0)
            rec["generation"] = new_gen
            rec["socket_path"] = str(new_sock)
            rec["parent_root"] = str(resolved_root) if resolved_root is not None else None
            rec["zygote_pid"] = new_proc.pid
            rec["zygote_pgid"] = new_proc.pid
            rec["zygote_start_ticks"] = new_ticks
            rec["pending_generation"] = None
            retired = list(rec.get("retired_generations") or [])
            retired.append(retired_entry)
            rec["retired_generations"] = retired
            _atomic_write_json(self.owner_path, rec)

        self._generation = new_gen
        self._socket_path = new_sock
        self._proc = new_proc
        self._zygote_pid = new_proc.pid
        self._proc_start_ticks = new_ticks
        self._watchdog_w = new_watchdog_w
        self._parent_root = resolved_root
        self._next_spawn_seq = 0
        if resolved_root is not None:
            self._prior_parent_roots.add(resolved_root)
        self._preloaded_files = tuple(ping.get("preloaded_files") or ())
        self._preloaded_modules = tuple(ping.get("preloaded_modules") or ())
        self._preload_summary = dict(ping.get("preload") or {})

        with contextlib.suppress(Exception):
            zygote_rpc(old_sock, {"cmd": "shutdown", "terminate_children": False}, timeout_s=2.0)
        if old_watchdog_w is not None:
            with contextlib.suppress(OSError):
                os.close(old_watchdog_w)
        old_empty = _terminate_and_drain_pgid(
            old_pid,
            expected_start_ticks=old_ticks,
            drain_seconds=self.config.drain_seconds,
            reap_hook=self._reap_owned_procs,
        )
        if old_proc is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                old_proc.wait(timeout=0.5)
        with contextlib.suppress(OSError):
            old_sock.unlink()
        if old_empty and not old_sock.exists():
            refreshed_res_hbm: dict[str, float] | None = None
            if self.hbm_probe is not None:
                with contextlib.suppress(Exception):
                    raw_res = self.hbm_probe(self.config.physical_devices)
                    cand_res, cand_err = _validate_hbm_readings(
                        raw_res, self.config.physical_devices, "resident-ready"
                    )
                    if cand_err is None and cand_res is not None:
                        refreshed_res_hbm = cand_res
            with _exclusive_file_lock(self.lock_path):
                rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
                if isinstance(rec, dict) and rec.get("owner_token") == self._owner_token:
                    rec["retired_generations"] = [
                        item
                        for item in (rec.get("retired_generations") or [])
                        if item.get("generation") != old_gen
                    ]
                    if refreshed_res_hbm is not None:
                        rec["resident_baseline_hbm_mb"] = dict(refreshed_res_hbm)
                        self._resident_baseline_hbm_mb = dict(refreshed_res_hbm)
                    _atomic_write_json(self.owner_path, rec)

        return ping

    def record_consumer_pgid(self, pgid: int, start_ticks: int | None = None) -> None:
        ticks = _read_start_ticks(pgid) if start_ticks is None else start_ticks
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            if not isinstance(rec, dict) or rec.get("owner_token") != self._owner_token:
                self._fenced = True
                return
            pgids = list(rec.get("consumer_pgids") or [])
            if pgid not in pgids:
                pgids.append(pgid)
            rec["consumer_pgids"] = pgids
            identities = dict(rec.get("consumer_identities") or {})
            identities[str(pgid)] = ticks
            rec["consumer_identities"] = identities
            _atomic_write_json(self.owner_path, rec)

    def clear_consumer_pgid(self, pgid: int) -> None:
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            if not isinstance(rec, dict) or rec.get("owner_token") != self._owner_token:
                self._fenced = True
                return
            rec["consumer_pgids"] = [p for p in (rec.get("consumer_pgids") or []) if p != pgid]
            identities = dict(rec.get("consumer_identities") or {})
            identities.pop(str(pgid), None)
            rec["consumer_identities"] = identities
            _atomic_write_json(self.owner_path, rec)

    def is_fenced(self) -> bool:
        if self._fenced or self._closed:
            return True
        if self.owner_path.is_file():
            try:
                rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
                if not isinstance(rec, dict):
                    return True
                if rec.get("owner_token") != self._owner_token:
                    return True
                if rec.get("state") in {
                    "fenced",
                    "cleaned",
                    "quarantined",
                }:
                    return True
            except (OSError, ValueError):
                return True
        return False

    def is_healthy(self) -> bool:
        if (
            self.is_fenced()
            or self._socket_path is None
            or (self._proc is None and self._zygote_pid is None)
        ):
            return False
        if (
            (self._proc is not None and self._proc.poll() is not None)
            or not self._socket_path.exists()
        ):
            return False
        try:
            ping = zygote_rpc(self._socket_path, {"cmd": "ping"}, timeout_s=2.0)
            return bool(
                ping.get("ok")
                and not ping.get("fenced")
                and ping.get("generation") == self._generation
            )
        except Exception:
            return False

    def route(
        self,
        changed_files: Sequence[str | os.PathLike[str]] | None,
        *,
        changed_modules: Sequence[str] | None = None,
        candidate_root: Path | None = None,
        cold_only_files: Collection[str] = (),
    ) -> RouteDecision:
        return decide_launch_route(
            changed_files,
            self._preloaded_files,
            preloaded_modules=self._preloaded_modules,
            changed_modules=changed_modules,
            parent_root=self._parent_root,
            candidate_root=candidate_root,
            cold_only_files=cold_only_files,
            zygote_healthy=self.is_healthy(),
            fenced=self.is_fenced(),
        )

    def launcher(
        self,
        *,
        cold_launch: Callable[[list[str], int], Any],
        changed_files: Sequence[str | os.PathLike[str]] | None = None,
        changed_modules: Sequence[str] | None = None,
        candidate_root: Path | None = None,
        candidate_pythonpath: Sequence[str | os.PathLike[str]] = (),
        remove_sys_path: Sequence[str | os.PathLike[str]] = (),
        cold_only_files: Collection[str] = (),
        cwd: Path | None = None,
        base_env: Mapping[str, str] | None = None,
        extra_env: Mapping[str, str | None] | None = None,
        log_dir: Path | None = None,
        executable_module_map: Mapping[str, str] | None = None,
        spawn_timeout_seconds: float = 30.0,
    ) -> ZygoteProcessDomain:
        """Build a ``launch(argv, launch_number)`` adapter for ``NativeHttpVllmLab``.

        ``changed_files`` defaults to ``None`` (fail closed to cold spawn). Pass an
        explicit empty tuple ``()`` for a verified unmodified parent launch.
        """
        return ZygoteProcessDomain(
            self,
            cold_launch=cold_launch,
            changed_files=changed_files,
            changed_modules=changed_modules,
            candidate_root=candidate_root,
            candidate_pythonpath=candidate_pythonpath,
            remove_sys_path=remove_sys_path,
            cold_only_files=cold_only_files,
            cwd=cwd,
            base_env=base_env,
            extra_env=extra_env,
            log_dir=log_dir,
            executable_module_map=executable_module_map,
            spawn_timeout_seconds=spawn_timeout_seconds,
        )

    def close(self) -> CampaignCleanupReceipt:
        """Fence, drain, reap, verify HBM, and return a durable ``CampaignCleanupReceipt``.

        Bound to this handle's ``owner_token``: repeating ``close()`` after verified
        cleanup returns this handle's cached receipt without touching any replacement
        campaign that later reused ``campaign_dir``.
        """
        self._fenced = True
        self._closed = True
        if self._watchdog_w is not None:
            with contextlib.suppress(OSError):
                os.close(self._watchdog_w)
            self._watchdog_w = None

        if self.cleanup_receipt is not None and self.cleanup_receipt.cleanup_complete is True:
            self._reap_owned_procs()
            return self.cleanup_receipt

        try:
            receipt = reconcile_campaign(
                self.campaign_dir,
                hbm_probe=self.hbm_probe,
                hbm_tolerance_mb=self.config.hbm_tolerance_mb,
                hbm_timeout_seconds=self.config.hbm_timeout_seconds,
                drain_seconds=self.config.drain_seconds,
                expected_owner_token=self._owner_token,
                reap_hook=self._reap_owned_procs,
            )
        except _OwnerMismatchError:
            # Directory now belongs to a different campaign handle. Never mutate its
            # owner record or signal historical numeric PGIDs that the OS may have
            # reused; only clean up a direct child handle whose ownership is still
            # provable (an unreaped Popen with poll() is None).
            for proc in list(self._owned_procs):
                with contextlib.suppress(OSError):
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=min(1.0, self.config.drain_seconds))
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            with contextlib.suppress(subprocess.TimeoutExpired):
                                proc.wait(timeout=1.0)
            self._reap_owned_procs()
            raise

        self._reap_owned_procs()
        if self._proc is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=1.0)
        self.cleanup_receipt = receipt
        return receipt

    def __enter__(self) -> ZygoteCampaign:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class ZygoteProcessDomain:
    """``OwnedLab`` / ``NativeHttpVllmLab`` compatible ``launch(argv, launch_number)`` adapter."""

    def __init__(
        self,
        campaign: ZygoteCampaign,
        *,
        cold_launch: Callable[[list[str], int], Any],
        changed_files: Sequence[str | os.PathLike[str]] | None = None,
        changed_modules: Sequence[str] | None = None,
        candidate_root: Path | None = None,
        candidate_pythonpath: Sequence[str | os.PathLike[str]] = (),
        remove_sys_path: Sequence[str | os.PathLike[str]] = (),
        cold_only_files: Collection[str] = (),
        cwd: Path | None = None,
        base_env: Mapping[str, str] | None = None,
        extra_env: Mapping[str, str | None] | None = None,
        log_dir: Path | None = None,
        executable_module_map: Mapping[str, str] | None = None,
        spawn_timeout_seconds: float = 30.0,
    ) -> None:
        self.campaign = campaign
        self.cold_launch = cold_launch
        self.changed_files = changed_files
        self.changed_modules = changed_modules
        self.candidate_root = candidate_root
        self.candidate_pythonpath = tuple(str(p) for p in candidate_pythonpath if p)
        self.remove_sys_path = tuple(str(p) for p in remove_sys_path if p)
        self.cold_only_files = cold_only_files
        self.cwd = Path(cwd).resolve() if cwd is not None else None
        self.base_env = dict(base_env) if base_env is not None else None
        self.extra_env = dict(extra_env) if extra_env is not None else {}
        self.log_dir = (
            Path(log_dir).resolve() if log_dir is not None else campaign.campaign_dir / "launches"
        )
        self.executable_module_map = (
            dict(executable_module_map) if executable_module_map is not None else None
        )
        self.spawn_timeout_seconds = float(spawn_timeout_seconds)
        self.last_route: RouteDecision | None = None

    def _reconcile_lost_spawn_ack(
        self,
        sock_path: Path,
        request_id: str,
        spawn_seq: int,
    ) -> RouteDecision:
        """Resolve an interrupted spawn RPC without risking dual-engine device overlap.

        Queries ``spawn_status`` for ``(request_id, spawn_seq)``:
        - If the server explicitly confirms ``status == "not_found"`` with
          ``evicted is False``, no child was forked and falling back to cold spawn is safe.
        - If ``found is True``, drains and verifies the forked child's PGID empty before
          allowing a cold fallback; if drain fails, fences and reconciles the campaign
          before raising so no subsequent launch can overlap the surviving group.
        - If the outcome was evicted (``evicted is True``) or ``spawn_status`` cannot be
          confirmed, fences and drains the uncertain campaign and raises so two engines
          can never share one device.
        """
        try:
            status = zygote_rpc(
                sock_path,
                {"cmd": "spawn_status", "request_id": request_id, "spawn_seq": spawn_seq},
                timeout_s=3.0,
            )
        except Exception as exc:
            receipt = self.campaign.close()
            raise RuntimeError(
                "Lost spawn acknowledgement and server unreachable; "
                f"fenced generation (cleanup_complete={receipt.cleanup_complete})"
            ) from exc

        if (
            status.get("ok")
            and status.get("found") is False
            and status.get("evicted") is False
            and status.get("status") == "not_found"
        ):
            return RouteDecision(mode="cold", reason="zygote_spawn_not_forked")

        if status.get("ok") and status.get("found") is True:
            pgid = int(status["pgid"])
            raw_ticks = status.get("start_ticks")
            ticks = int(raw_ticks) if isinstance(raw_ticks, int) else _read_start_ticks(pgid)
            self.campaign.record_consumer_pgid(pgid, ticks)

            def _reap_hook() -> None:
                with contextlib.suppress(Exception):
                    zygote_rpc(sock_path, {"cmd": "child_status", "pid": pgid}, timeout_s=0.5)

            empty = _terminate_and_drain_pgid(
                pgid,
                expected_start_ticks=ticks,
                drain_seconds=self.campaign.config.drain_seconds,
                reap_hook=_reap_hook,
            )
            if not empty:
                receipt = self.campaign.close()
                raise RuntimeError(
                    f"Lost spawn acknowledgement for forked pgid={pgid} and drain failed; "
                    f"fenced campaign (cleanup_complete={receipt.cleanup_complete}) and "
                    "refusing cold launch to avoid dual-engine overlap"
                )
            self.campaign.clear_consumer_pgid(pgid)
            return RouteDecision(mode="cold", reason="zygote_lost_ack_drained")

        receipt = self.campaign.close()
        reason_detail = (
            "evicted spawn history"
            if status.get("evicted") is True or status.get("status") == "evicted_unknown"
            else "uncertain spawn outcome"
        )
        raise RuntimeError(
            f"Lost spawn acknowledgement ({reason_detail}); "
            f"fenced generation (cleanup_complete={receipt.cleanup_complete})"
        )

    @contextmanager
    def __call__(self, argv: list[str], launch_number: int):
        if self.campaign.is_fenced():
            raise RuntimeError("Zygote campaign is fenced or closed; refusing new launch")
        decision = self.campaign.route(
            self.changed_files,
            changed_modules=self.changed_modules,
            candidate_root=self.candidate_root,
            cold_only_files=self.cold_only_files,
        )
        unwrapped = (
            _unwrap_launch_argv(
                argv,
                base_env=self.base_env,
                executable_module_map=self.executable_module_map,
            )
            if decision.mode == "zygote"
            else None
        )
        if decision.mode == "zygote" and unwrapped is None:
            decision = RouteDecision(
                mode="cold",
                reason="unsupported_zygote_entrypoint",
            )
        self.last_route = decision

        if decision.mode != "zygote":
            with self.cold_launch(argv, launch_number) as (proc, owner):
                if isinstance(owner, dict):
                    owner["zygote_route"] = decision.to_dict()
                yield proc, owner
            return

        assert unwrapped is not None
        entrypoint, module_name, child_argv, child_env = unwrapped
        child_env.update(self.extra_env)

        prepend_paths: list[str] = list(self.candidate_pythonpath)
        if self.candidate_root is not None:
            cand_root_str = str(Path(self.candidate_root).resolve())
            if cand_root_str not in prepend_paths:
                prepend_paths.insert(0, cand_root_str)
        if child_env.get("PYTHONPATH"):
            for part in child_env["PYTHONPATH"].split(os.pathsep):
                if part and part not in prepend_paths:
                    prepend_paths.append(part)

        run_dir = self.log_dir / f"launch-{launch_number}-{uuid4().hex[:6]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"
        exit_status_path = run_dir / "exit.json"

        assert self.campaign.socket_path is not None
        assert self.campaign.generation is not None
        sock_path = self.campaign.socket_path
        generation = self.campaign.generation
        request_id = uuid4().hex
        spawn_seq = self.campaign.next_spawn_seq()

        spawn_req: dict[str, Any] = {
            "cmd": "spawn",
            "request_id": request_id,
            "spawn_seq": spawn_seq,
            "expected_generation": generation,
            "entrypoint": entrypoint,
            "module": module_name,
            "argv": child_argv,
            "cwd": str(self.cwd) if self.cwd is not None else os.getcwd(),
            "env": child_env,
            "prepend_sys_path": prepend_paths,
            **({"remove_sys_path": list(self.remove_sys_path)} if self.remove_sys_path else {}),
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "exit_status_path": str(exit_status_path),
        }
        try:
            resp = zygote_rpc(sock_path, spawn_req, timeout_s=self.spawn_timeout_seconds)
        except (OSError, EOFError, ValueError):
            if self.campaign.is_fenced():
                raise RuntimeError("Zygote campaign is fenced; refusing new spawn") from None
            fallback = self._reconcile_lost_spawn_ack(sock_path, request_id, spawn_seq)
            self.last_route = fallback
            with self.cold_launch(argv, launch_number) as (proc, owner):
                if isinstance(owner, dict):
                    owner["zygote_route"] = fallback.to_dict()
                yield proc, owner
            return

        if not resp.get("ok"):
            if resp.get("fenced") or self.campaign.is_fenced():
                raise RuntimeError(
                    f"Zygote campaign fenced; spawn rejected ({resp.get('error')})"
                )
            fallback = RouteDecision(
                mode="cold",
                reason=f"zygote_spawn_rejected:{resp.get('error')}",
            )
            self.last_route = fallback
            with self.cold_launch(argv, launch_number) as (proc, owner):
                if isinstance(owner, dict):
                    owner["zygote_route"] = fallback.to_dict()
                yield proc, owner
            return

        pid = int(resp["pid"])
        pgid = int(resp["pgid"])
        raw_ticks = resp.get("start_ticks")
        child_ticks = int(raw_ticks) if isinstance(raw_ticks, int) else _read_start_ticks(pid)
        self.campaign.record_consumer_pgid(pgid, child_ticks)

        handle = _ZygoteChildProcess(pid, pgid, sock_path, exit_status_path, child_ticks)
        receipt: dict[str, Any] = {
            "pid": pid,
            "process_group_id": pgid,
            "started_at": _utc_now(),
            "ended_at": None,
            "domain_empty": None,
            "returncode": None,
            "fork_ms": resp.get("fork_ms"),
            "campaign_id": self.campaign.campaign_id,
            "generation": generation,
            "request_id": request_id,
            "zygote_route": decision.to_dict(),
        }
        try:
            yield handle, receipt
        finally:
            def _reap_hook() -> None:
                with contextlib.suppress(Exception):
                    zygote_rpc(sock_path, {"cmd": "child_status", "pid": pid}, timeout_s=0.5)

            empty = _terminate_and_drain_pgid(
                pgid,
                expected_start_ticks=child_ticks,
                drain_seconds=self.campaign.config.drain_seconds,
                reap_hook=_reap_hook,
            )
            receipt["ended_at"] = _utc_now()
            receipt["returncode"] = handle.poll()
            receipt["exit_status_unavailable"] = handle.status_unavailable
            receipt["domain_empty"] = empty
            if empty:
                self.campaign.clear_consumer_pgid(pgid)
