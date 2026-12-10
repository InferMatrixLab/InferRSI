"""Campaign-scoped Ascend Zygote lifecycle, fail-closed launcher, and cleanup receipt.

Addresses the Slice 1 (#1311) campaign ownership and crash-recovery contract:
- **Opt-in, screening-only, TP=1 gated:** rejects formal rounds (``purpose != "screening"``)
  and multi-rank topologies (``tensor_parallel_size != 1``).
- **Persist ownership before launch:** writes ``campaign-owner.json`` with campaign ID,
  generation, device ID, physical devices, socket namespace, and pre-campaign HBM
  baseline before starting any resident process, and records every spawned consumer PGID
  and pending handoff generation durably.
- **Zero-disruption ``NativeHttpVllmLab`` / ``OwnedLab`` integration:** ``ZygoteProcessDomain``
  implements ``launch(argv, launch_number)`` with ``pgid == pid``, fail-closed routing to
  ``cold_launch`` whenever ``changed_files`` overlaps preloaded modules/files or is
  unidentifiable (never calling ``importlib.reload``).
- **Evidentiary ``CampaignCleanupReceipt`` & crash reconciliation:** ``reconcile_campaign``
  runs under an exclusive recovery lock, fences all recorded generations, terminates and
  verifies empty every consumer PGID and resident Zygote PGID, removes campaign-private
  sockets/SHM paths, checks HBM against baseline within tolerance/deadline, and reports
  ``cleanup_complete = True`` only when every check passes. Incomplete evidence leaves
  the device quarantined under ``DeviceLease.guard`` while isolating unrelated campaigns.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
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

HbmProbe = Callable[[tuple[int, ...]], Mapping[str, float] | None]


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


def _live_pgid_members_linux(pgid: int) -> list[int] | None:
    """Return non-zombie PIDs currently in ``pgid`` on Linux, or None if unavailable."""
    if sys.platform != "linux":
        return None
    proc_root = Path("/proc")
    if not (proc_root / "self" / "stat").is_file():
        return None
    members: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8")
            fields = stat_text.rsplit(")", 1)[1].split()
            state = fields[0]
            pgrp = int(fields[2])
            if pgrp == pgid and state != "Z":
                members.append(int(entry.name))
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, OSError):
            continue
    return members


def _pgid_is_empty(pgid: int) -> bool | None:
    """Return True iff POSIX process group ``pgid`` has zero live members."""
    if pgid <= 0:
        return True
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return None
    # Process group still exists (may contain live procs or unreaped zombies).
    members = _live_pgid_members_linux(pgid)
    if members is not None:
        return len(members) == 0
    return False


def _terminate_and_drain_pgid(
    pgid: int,
    *,
    grace_seconds: float = 3.0,
    drain_seconds: float = 10.0,
    reap_hook: Callable[[], None] | None = None,
) -> bool:
    """Send SIGTERM then SIGKILL to ``pgid`` and verify it becomes completely empty."""
    if pgid <= 0:
        return True
    if pgid == os.getpgrp():
        raise RuntimeError(f"Refusing to terminate caller's own process group {pgid}")

    if _pgid_is_empty(pgid) is True:
        return True

    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)

    grace_deadline = time.monotonic() + max(0.05, min(grace_seconds, drain_seconds))
    while time.monotonic() < grace_deadline:
        if reap_hook is not None:
            with contextlib.suppress(Exception):
                reap_hook()
        if _pgid_is_empty(pgid) is True:
            return True
        time.sleep(_POLL_INTERVAL_S)

    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)

    kill_deadline = time.monotonic() + max(0.2, drain_seconds)
    while time.monotonic() < kill_deadline:
        if reap_hook is not None:
            with contextlib.suppress(Exception):
                reap_hook()
        if _pgid_is_empty(pgid) is True:
            return True
        time.sleep(_POLL_INTERVAL_S)

    return _pgid_is_empty(pgid) is True


def _pid_is_alive(pid: int, pgid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "linux":
        stat_path = Path(f"/proc/{pid}/stat")
        try:
            fields = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
            if fields[0] == "Z":
                return False
            return int(fields[2]) == pgid
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, OSError):
            return False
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


@dataclass(frozen=True)
class ZygoteCampaignConfig:
    """Configuration for one opt-in, screening-only TP=1 Ascend Zygote campaign."""

    campaign_dir: Path
    device_id: str
    physical_devices: tuple[int, ...] = (0,)
    tensor_parallel_size: int = 1
    purpose: str = "screening"
    policy: ZygotePreloadPolicy = ZygotePreloadPolicy()
    parent_root: Path | None = None
    python_executable: str | None = None
    env: Mapping[str, str] | None = None
    socket_dir: Path | None = None
    use_watchdog_pipe: bool = True
    bind_pdeathsig: bool = False
    hbm_tolerance_mb: float = 128.0
    hbm_timeout_seconds: float = 10.0
    drain_seconds: float = 10.0
    startup_timeout_seconds: float = 120.0
    campaign_id: str | None = None

    def validate(self) -> None:
        _validate_single_segment(self.device_id, "device_id")
        if self.purpose != "screening":
            raise ValueError(
                "Slice 1 Ascend Zygote is strictly screening-only; "
                f"formal rounds must use cold spawn (got purpose={self.purpose!r})"
            )
        if type(self.tensor_parallel_size) is not int or self.tensor_parallel_size != 1:
            raise ValueError(
                "Slice 1 Ascend Zygote gates on TP=1; "
                f"got tensor_parallel_size={self.tensor_parallel_size!r}"
            )
        if not self.physical_devices or any(
            type(d) is not int or d < 0 for d in self.physical_devices
        ):
            raise ValueError(
                f"physical_devices must contain non-negative ints: {self.physical_devices!r}"
            )
        if self.hbm_tolerance_mb < 0:
            raise ValueError("hbm_tolerance_mb must be non-negative")
        if self.drain_seconds <= 0 or self.startup_timeout_seconds <= 0:
            raise ValueError("drain_seconds and startup_timeout_seconds must be positive")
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
    hbm_verified: bool | None
    cleanup_complete: bool
    quarantine_reason: str | None
    reconciled_at: str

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
            "post_hbm_mb": self.post_hbm_mb,
            "hbm_verified": self.hbm_verified,
            "cleanup_complete": self.cleanup_complete,
            "quarantine_reason": self.quarantine_reason,
            "reconciled_at": self.reconciled_at,
        }


class _ZygoteChildProcess:
    """Popen-compatible process handle for a child forked by ``AscendZygoteServer``."""

    def __init__(
        self,
        pid: int,
        pgid: int,
        socket_path: Path,
        exit_status_path: Path,
    ) -> None:
        self.pid = pid
        self.pgid = pgid
        self._socket_path = socket_path
        self._exit_status_path = exit_status_path
        self.returncode: int | None = None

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
            self.returncode = file_rc
            return self.returncode
        if _pid_is_alive(self.pid, self.pgid):
            return None
        # Ask Zygote for exact reaped status if reachable.
        with contextlib.suppress(Exception):
            resp = zygote_rpc(
                self._socket_path,
                {"cmd": "child_status", "pid": self.pid},
                timeout_s=1.0,
            )
            if resp.get("ok") and resp.get("exited") and isinstance(resp.get("returncode"), int):
                self.returncode = resp["returncode"]
                return self.returncode
        file_rc = self._read_exit_file()
        self.returncode = file_rc if file_rc is not None else -1
        return self.returncode

    def terminate(self) -> None:
        if self.pgid > 0 and self.pgid != os.getpgrp():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.pgid, signal.SIGTERM)

    def kill(self) -> None:
        if self.pgid > 0 and self.pgid != os.getpgrp():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.pgid, signal.SIGKILL)

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            rc = self.poll()
            if rc is not None:
                return rc
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(cmd=f"zygote-child:{self.pid}", timeout=timeout)
            time.sleep(_POLL_INTERVAL_S)


def _unwrap_launch_argv(
    argv: Sequence[str],
    *,
    base_env: Mapping[str, str] | None = None,
    executable_module_map: Mapping[str, str] | None = None,
) -> tuple[str, str | None, list[str], dict[str, str]] | None:
    """Inspect ``argv`` and return ``(entrypoint, module, child_argv, env)`` or ``None``.

    Supports:
    1. ``NativeHttpVllmLab._argv()``:
       ``[python, "-m", "inferrsi.box.repos.vllm_common.http_lab", env_path, executable, ...]``
    2. Direct ``["vllm", "serve", ...]``
    3. Direct ``[python, "-m", "<module>", ...]``
    Returns ``None`` (fail closed to cold spawn) for any unrecognized executable.
    """
    args = list(argv)
    env = dict(base_env) if base_env is not None else {}

    # Pattern 1: NativeHttpVllmLab wrapper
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


def _check_hbm_baseline(
    hbm_probe: HbmProbe | None,
    physical_devices: tuple[int, ...],
    baseline_hbm_mb: dict[str, float] | None,
    tolerance_mb: float,
    timeout_seconds: float,
) -> tuple[dict[str, float] | None, bool | None, str | None]:
    if hbm_probe is None:
        return None, None, None
    if baseline_hbm_mb is None:
        return None, False, "missing recorded pre-campaign HBM baseline"

    deadline = time.monotonic() + max(0.1, timeout_seconds)
    last_post: dict[str, float] | None = None
    last_reason = "HBM probe failed"
    while True:
        try:
            raw = hbm_probe(physical_devices)
        except Exception as exc:
            last_reason = f"HBM probe raised {type(exc).__name__}: {exc}"
            raw = None
        if raw is not None:
            post = {str(k): float(v) for k, v in raw.items()}
            last_post = post
            exceeded: list[str] = []
            for dev_key, base_val in baseline_hbm_mb.items():
                if dev_key not in post:
                    exceeded.append(f"device {dev_key} missing from post-cleanup HBM probe")
                elif post[dev_key] > float(base_val) + tolerance_mb:
                    exceeded.append(
                        f"device {dev_key} HBM {post[dev_key]:.1f} MB > "
                        f"baseline {float(base_val):.1f} + {tolerance_mb:.1f} MB"
                    )
            if not exceeded:
                return post, True, None
            last_reason = "; ".join(exceeded)
        if time.monotonic() >= deadline:
            return last_post, False, last_reason
        time.sleep(0.1)


def _collect_generation_entries(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if record.get("zygote_pgid") or record.get("socket_path"):
        entries.append(
            {
                "generation": record.get("generation"),
                "zygote_pid": record.get("zygote_pid"),
                "zygote_pgid": record.get("zygote_pgid"),
                "socket_path": record.get("socket_path"),
            }
        )
    pending = record.get("pending_generation")
    if isinstance(pending, Mapping):
        entries.append(dict(pending))
    for retired in record.get("retired_generations") or ():
        if isinstance(retired, Mapping):
            entries.append(dict(retired))
    return entries


def reconcile_campaign(
    campaign_dir: Path,
    *,
    hbm_probe: HbmProbe | None = None,
    hbm_tolerance_mb: float | None = None,
    hbm_timeout_seconds: float | None = None,
    drain_seconds: float = 10.0,
) -> CampaignCleanupReceipt:
    """Idempotently fence, drain, reap, and verify cleanup of a campaign directory.

    Safe to call after normal shutdown, after owner ``SIGKILL`` at any transition
    (resident allocation, active candidate, or generation handoff), and multiple
    times in a row. Touches ONLY resources persisted inside ``campaign_dir``.
    """
    campaign_dir = Path(campaign_dir)
    owner_path = campaign_dir / OWNER_RECORD_FILE
    receipt_path = campaign_dir / CLEANUP_RECEIPT_FILE
    lock_path = campaign_dir / RECOVERY_LOCK_FILE

    with _exclusive_file_lock(lock_path):
        if not owner_path.is_file():
            raise FileNotFoundError(f"Campaign owner record missing: {owner_path}")
        record = json.loads(owner_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("Campaign owner record must be a JSON object")

        campaign_id = str(record["campaign_id"])
        generation = str(record.get("generation", ""))
        device_id = str(record["device_id"])
        phys_devs = tuple(int(d) for d in record.get("physical_devices", (0,)))
        tol = float(
            record.get("hbm_tolerance_mb", 128.0)
            if hbm_tolerance_mb is None
            else hbm_tolerance_mb
        )
        hbm_timeout = float(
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
        all_consumer_pgids: set[int] = {
            int(p) for p in (record.get("consumer_pgids") or ()) if isinstance(p, int) and p > 0
        }

        # 2. Fence every reachable Zygote generation and collect any live child PIDs it knows.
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
            if not _terminate_and_drain_pgid(pgid, drain_seconds=drain_seconds):
                remaining_consumers.append(pgid)

        # 4. Shutdown / terminate and verify empty EVERY resident Zygote process group.
        remaining_zygotes: list[int] = []
        seen_zpgids: set[int] = set()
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
            if isinstance(zpgid, int) and zpgid > 0 and zpgid not in seen_zpgids:
                seen_zpgids.add(zpgid)
                if not _terminate_and_drain_pgid(zpgid, drain_seconds=drain_seconds):
                    remaining_zygotes.append(zpgid)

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

        # 6. Remove any campaign-private SHM paths (reserved for future/Slice 2 or explicit paths).
        remaining_shm: list[str] = []
        for shm_raw in record.get("shm_paths") or ():
            if isinstance(shm_raw, str) and shm_raw:
                shm_p = Path(shm_raw)
                if shm_p.exists() or shm_p.is_symlink():
                    with contextlib.suppress(OSError):
                        shm_p.unlink()
                if shm_p.exists() or shm_p.is_symlink():
                    remaining_shm.append(shm_raw)

        # 7. Verify HBM returned to recorded pre-campaign baseline when probe is supplied.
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
        if hbm_verified is False:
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
            baseline_hbm_mb=baseline_hbm,
            post_hbm_mb=post_hbm,
            hbm_verified=hbm_verified,
            cleanup_complete=cleanup_complete,
            quarantine_reason=quarantine_reason,
            reconciled_at=_utc_now(),
        )

        record["state"] = "cleaned" if cleanup_complete else "quarantined"
        record["consumer_pgids"] = remaining_consumers
        if cleanup_complete:
            record["pending_generation"] = None
            record["retired_generations"] = []
        record["last_cleanup_receipt"] = receipt.to_dict()
        _atomic_write_json(owner_path, record)
        _atomic_write_json(receipt_path, receipt.to_dict())
        return receipt


class ZygoteCampaign:
    """Manages one opt-in, screening-only TP=1 Ascend Zygote campaign and its receipts."""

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
        self.campaign_dir = Path(config.campaign_dir)
        self.owner_path = self.campaign_dir / OWNER_RECORD_FILE
        self.lock_path = self.campaign_dir / RECOVERY_LOCK_FILE

        self._socket_dir: Path | None = None
        self._generation: str | None = None
        self._socket_path: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._watchdog_w: int | None = None
        self._preloaded_files: tuple[str, ...] = ()
        self._preloaded_modules: tuple[str, ...] = ()
        self._preload_summary: dict[str, Any] = {}
        self._parent_root: Path | None = (
            Path(config.parent_root).resolve() if config.parent_root is not None else None
        )
        self._fenced = False
        self._closed = False
        self.cleanup_receipt: CampaignCleanupReceipt | None = None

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

    def _spawn_zygote_process(
        self,
        generation: str,
        socket_path: Path,
        parent_root: Path | None,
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

        bootstrap = {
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
        _atomic_write_json(bootstrap_file, bootstrap)

        env = dict(os.environ if self.config.env is None else self.config.env)
        src_root = str(Path(__file__).resolve().parents[4])
        existing_pp = env.get("PYTHONPATH", "")
        pp_parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
        if src_root not in pp_parts:
            pp_parts.insert(0, src_root)
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)

        python_exe = self.config.python_executable or sys.executable
        with log_file.open("wb") as log_fh:
            proc = subprocess.Popen(
                [
                    python_exe,
                    "-m",
                    "inferrsi.box.repos.vllm_ascend.zygote",
                    "serve",
                    "--config",
                    str(bootstrap_file),
                ],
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
        """Persist ownership record BEFORE launch, then start the resident Zygote."""
        if self._proc is not None:
            raise RuntimeError("ZygoteCampaign is already started")

        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.campaign_dir, 0o700)
        self._socket_dir = (
            Path(self.config.socket_dir)
            if self.config.socket_dir is not None
            else _make_short_socket_dir(self.campaign_dir, self.campaign_id)
        )
        self._socket_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self._socket_dir, 0o700)

        generation = f"gen-{uuid4().hex[:10]}"
        socket_path = self._socket_dir / f"z-{generation}.sock"

        baseline_hbm: dict[str, float] | None = None
        if self.hbm_probe is not None:
            raw_hbm = self.hbm_probe(self.config.physical_devices)
            if raw_hbm is None:
                raise RuntimeError("Pre-campaign HBM baseline probe returned None")
            baseline_hbm = {str(k): float(v) for k, v in raw_hbm.items()}

        # Persist ownership BEFORE launching any resident process.
        with _exclusive_file_lock(self.lock_path):
            owner_record: dict[str, Any] = {
                "schema_version": 1,
                "campaign_id": self.campaign_id,
                "purpose": self.config.purpose,
                "tensor_parallel_size": self.config.tensor_parallel_size,
                "device_id": self.config.device_id,
                "physical_devices": list(self.config.physical_devices),
                "generation": generation,
                "socket_dir": str(self._socket_dir),
                "socket_path": str(socket_path),
                "zygote_pid": None,
                "zygote_pgid": None,
                "consumer_pgids": [],
                "shm_paths": [],
                "pending_generation": None,
                "retired_generations": [],
                "baseline_hbm_mb": baseline_hbm,
                "hbm_tolerance_mb": self.config.hbm_tolerance_mb,
                "hbm_timeout_seconds": self.config.hbm_timeout_seconds,
                "state": "starting",
                "started_at": _utc_now(),
            }
            _atomic_write_json(self.owner_path, owner_record)

        proc, watchdog_w, ready_file = self._spawn_zygote_process(
            generation, socket_path, self._parent_root
        )
        self._proc = proc
        self._watchdog_w = watchdog_w
        self._generation = generation
        self._socket_path = socket_path

        # Immediately persist PID/PGID so crash recovery can reap even mid-preload.
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            rec["zygote_pid"] = proc.pid
            rec["zygote_pgid"] = proc.pid
            _atomic_write_json(self.owner_path, rec)

        try:
            ping = self._wait_zygote_ready(proc, socket_path, ready_file, generation)
        except BaseException:
            self.close()
            raise

        self._preloaded_files = tuple(ping.get("preloaded_files") or ())
        self._preloaded_modules = tuple(ping.get("preloaded_modules") or ())
        self._preload_summary = dict(ping.get("preload") or {})

        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            rec["state"] = "active"
            rec["preloaded_files_count"] = len(self._preloaded_files)
            rec["modules_loaded"] = len(self._preloaded_modules)
            rec["preload_s"] = self._preload_summary.get("preload_s")
            _atomic_write_json(self.owner_path, rec)

        return ping

    def promote(
        self,
        new_parent_root: Path | None = None,
        *,
        before_switch_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Atomically promote a new parent version to a fresh Zygote generation.

        Never mutates or reloads the old Zygote in place. Persists ``pending_generation``
        before spawning the new generation and moves the old generation into
        ``retired_generations`` until drained, so a ``SIGKILL`` at any point during
        handoff leaves every generation discoverable by ``reconcile_campaign``.
        """
        if self._proc is None or self._fenced or self._closed:
            raise RuntimeError("Cannot promote a fenced or stopped ZygoteCampaign")
        assert self._socket_dir is not None
        assert self._generation is not None
        assert self._socket_path is not None

        new_gen = f"gen-{uuid4().hex[:10]}"
        new_sock = self._socket_dir / f"z-{new_gen}.sock"
        resolved_root = (
            Path(new_parent_root).resolve() if new_parent_root is not None else self._parent_root
        )

        # Record pending generation BEFORE spawning.
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            rec["pending_generation"] = {
                "generation": new_gen,
                "socket_path": str(new_sock),
                "zygote_pid": None,
                "zygote_pgid": None,
            }
            _atomic_write_json(self.owner_path, rec)

        new_proc, new_watchdog_w, new_ready = self._spawn_zygote_process(
            new_gen, new_sock, resolved_root
        )

        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            rec["pending_generation"]["zygote_pid"] = new_proc.pid
            rec["pending_generation"]["zygote_pgid"] = new_proc.pid
            _atomic_write_json(self.owner_path, rec)

        try:
            ping = self._wait_zygote_ready(new_proc, new_sock, new_ready, new_gen)
            if before_switch_hook is not None:
                before_switch_hook(
                    {
                        "old_generation": self._generation,
                        "old_zygote_pgid": self._proc.pid,
                        "new_generation": new_gen,
                        "new_zygote_pgid": new_proc.pid,
                    }
                )
        except BaseException:
            if new_watchdog_w is not None:
                with contextlib.suppress(OSError):
                    os.close(new_watchdog_w)
            _terminate_and_drain_pgid(new_proc.pid, drain_seconds=self.config.drain_seconds)
            with contextlib.suppress(OSError):
                new_sock.unlink()
            with _exclusive_file_lock(self.lock_path):
                rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
                rec["pending_generation"] = None
                _atomic_write_json(self.owner_path, rec)
            raise

        old_gen = self._generation
        old_sock = self._socket_path
        old_proc = self._proc
        old_watchdog_w = self._watchdog_w

        # Fence old generation before switching active pointer.
        with contextlib.suppress(Exception):
            zygote_rpc(old_sock, {"cmd": "fence"}, timeout_s=2.0)

        retired_entry = {
            "generation": old_gen,
            "socket_path": str(old_sock),
            "zygote_pid": old_proc.pid,
            "zygote_pgid": old_proc.pid,
        }
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            rec["generation"] = new_gen
            rec["socket_path"] = str(new_sock)
            rec["zygote_pid"] = new_proc.pid
            rec["zygote_pgid"] = new_proc.pid
            rec["pending_generation"] = None
            retired = list(rec.get("retired_generations") or [])
            retired.append(retired_entry)
            rec["retired_generations"] = retired
            _atomic_write_json(self.owner_path, rec)

        self._generation = new_gen
        self._socket_path = new_sock
        self._proc = new_proc
        self._watchdog_w = new_watchdog_w
        self._parent_root = resolved_root
        self._preloaded_files = tuple(ping.get("preloaded_files") or ())
        self._preloaded_modules = tuple(ping.get("preloaded_modules") or ())
        self._preload_summary = dict(ping.get("preload") or {})

        # Drain & retire old generation cleanly.
        with contextlib.suppress(Exception):
            zygote_rpc(old_sock, {"cmd": "shutdown", "terminate_children": False}, timeout_s=2.0)
        if old_watchdog_w is not None:
            with contextlib.suppress(OSError):
                os.close(old_watchdog_w)
        old_empty = _terminate_and_drain_pgid(
            old_proc.pid, drain_seconds=self.config.drain_seconds
        )
        with contextlib.suppress(OSError):
            old_sock.unlink()
        if old_empty and not old_sock.exists():
            with _exclusive_file_lock(self.lock_path):
                rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
                rec["retired_generations"] = [
                    item
                    for item in (rec.get("retired_generations") or [])
                    if item.get("generation") != old_gen
                ]
                _atomic_write_json(self.owner_path, rec)

        return ping

    def record_consumer_pgid(self, pgid: int) -> None:
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            pgids = list(rec.get("consumer_pgids") or [])
            if pgid not in pgids:
                pgids.append(pgid)
            rec["consumer_pgids"] = pgids
            _atomic_write_json(self.owner_path, rec)

    def clear_consumer_pgid(self, pgid: int) -> None:
        with _exclusive_file_lock(self.lock_path):
            rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
            rec["consumer_pgids"] = [p for p in (rec.get("consumer_pgids") or []) if p != pgid]
            _atomic_write_json(self.owner_path, rec)

    def is_fenced(self) -> bool:
        if self._fenced or self._closed:
            return True
        if self.owner_path.is_file():
            try:
                rec = json.loads(self.owner_path.read_text(encoding="utf-8"))
                if isinstance(rec, dict) and rec.get("state") in {
                    "fenced",
                    "cleaned",
                    "quarantined",
                }:
                    return True
            except (OSError, ValueError):
                return True
        return False

    def is_healthy(self) -> bool:
        if self.is_fenced() or self._proc is None or self._socket_path is None:
            return False
        if self._proc.poll() is not None or not self._socket_path.exists():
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
            fenced=self._fenced or self._closed,
        )

    def launcher(
        self,
        *,
        cold_launch: Callable[[list[str], int], Any],
        changed_files: Sequence[str | os.PathLike[str]] | None = (),
        changed_modules: Sequence[str] | None = None,
        candidate_root: Path | None = None,
        candidate_pythonpath: Sequence[str | os.PathLike[str]] = (),
        cold_only_files: Collection[str] = (),
        cwd: Path | None = None,
        base_env: Mapping[str, str] | None = None,
        extra_env: Mapping[str, str] | None = None,
        log_dir: Path | None = None,
        executable_module_map: Mapping[str, str] | None = None,
    ) -> ZygoteProcessDomain:
        """Build a ``launch(argv, launch_number)`` adapter for ``NativeHttpVllmLab``."""
        return ZygoteProcessDomain(
            self,
            cold_launch=cold_launch,
            changed_files=changed_files,
            changed_modules=changed_modules,
            candidate_root=candidate_root,
            candidate_pythonpath=candidate_pythonpath,
            cold_only_files=cold_only_files,
            cwd=cwd,
            base_env=base_env,
            extra_env=extra_env,
            log_dir=log_dir,
            executable_module_map=executable_module_map,
        )

    def close(self) -> CampaignCleanupReceipt:
        """Fence, drain, reap, verify HBM, and return a durable ``CampaignCleanupReceipt``."""
        self._fenced = True
        self._closed = True
        if self._watchdog_w is not None:
            with contextlib.suppress(OSError):
                os.close(self._watchdog_w)
            self._watchdog_w = None
        receipt = reconcile_campaign(
            self.campaign_dir,
            hbm_probe=self.hbm_probe,
            hbm_tolerance_mb=self.config.hbm_tolerance_mb,
            hbm_timeout_seconds=self.config.hbm_timeout_seconds,
            drain_seconds=self.config.drain_seconds,
        )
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
        changed_files: Sequence[str | os.PathLike[str]] | None = (),
        changed_modules: Sequence[str] | None = None,
        candidate_root: Path | None = None,
        candidate_pythonpath: Sequence[str | os.PathLike[str]] = (),
        cold_only_files: Collection[str] = (),
        cwd: Path | None = None,
        base_env: Mapping[str, str] | None = None,
        extra_env: Mapping[str, str] | None = None,
        log_dir: Path | None = None,
        executable_module_map: Mapping[str, str] | None = None,
    ) -> None:
        self.campaign = campaign
        self.cold_launch = cold_launch
        self.changed_files = changed_files
        self.changed_modules = changed_modules
        self.candidate_root = candidate_root
        self.candidate_pythonpath = tuple(str(p) for p in candidate_pythonpath if p)
        self.cold_only_files = cold_only_files
        self.cwd = cwd
        self.base_env = dict(base_env) if base_env is not None else None
        self.extra_env = dict(extra_env) if extra_env is not None else {}
        self.log_dir = Path(log_dir) if log_dir is not None else campaign.campaign_dir / "launches"
        self.executable_module_map = (
            dict(executable_module_map) if executable_module_map is not None else None
        )
        self.last_route: RouteDecision | None = None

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

        spawn_req: dict[str, Any] = {
            "cmd": "spawn",
            "expected_generation": generation,
            "entrypoint": entrypoint,
            "module": module_name,
            "argv": child_argv,
            "cwd": str(self.cwd) if self.cwd is not None else os.getcwd(),
            "env": child_env,
            "prepend_sys_path": prepend_paths,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "exit_status_path": str(exit_status_path),
        }
        try:
            resp = zygote_rpc(sock_path, spawn_req, timeout_s=30.0)
        except OSError:
            if self.campaign._fenced or self.campaign._closed:
                raise RuntimeError("Zygote campaign is fenced; refusing new spawn") from None
            fallback = RouteDecision(mode="cold", reason="zygote_spawn_rpc_failed")
            self.last_route = fallback
            with self.cold_launch(argv, launch_number) as (proc, owner):
                if isinstance(owner, dict):
                    owner["zygote_route"] = fallback.to_dict()
                yield proc, owner
            return

        if not resp.get("ok"):
            if resp.get("fenced") or self.campaign._fenced or self.campaign._closed:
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
        self.campaign.record_consumer_pgid(pgid)

        handle = _ZygoteChildProcess(pid, pgid, sock_path, exit_status_path)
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
                drain_seconds=self.campaign.config.drain_seconds,
                reap_hook=_reap_hook,
            )
            receipt["ended_at"] = _utc_now()
            receipt["returncode"] = handle.poll()
            receipt["domain_empty"] = empty
            if empty:
                self.campaign.clear_consumer_pgid(pgid)
