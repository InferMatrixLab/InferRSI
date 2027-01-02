"""Independent Resident Supervisor and Manager-locked ownership state machine for Box."""

from __future__ import annotations

import hmac
import inspect
import json
import math
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

from inferrsi.box.protocol import BoxError, runtime_manifest_digest, source_hash

from ...records import service_io
from ...records.artifact_primitives import file_lock
from ...records.atomic_json import atomic_write_json, durable_write_json
from .._private import command_prefix
from ..device_lease import DeviceLease, LeaseError
from .box_search import (
    ENROLLMENT_QUALIFIED_RESULT,
    BoxSearchError,
    BoxSearchProfile,
    CompoundBoxSearchProfile,
    LocalBoxSearchSpec,
    ManagedBoxSearch,
    NativeVllmBoxSearch,
    PackagedGraphAdapter,
    PackagedPDGraphAdapter,
    RuntimeBoxRoundAdapter,
    compound_module_fields,
    decode_module_source,
    runtime_box_round_adapter,
)

OWNER_RECORD_NAME = "service-search-owner.json"
DEFAULT_CALLER_LOCK_PATH = ".session.lock"
RESIDENT_SCHEMA_VERSION = 2
RESIDENT_MODE = "resident"
DEFAULT_IDLE_TIMEOUT_SECONDS = 300.0
_MAX_RPC_BYTES = 8 * 1024 * 1024


def resolve_caller_lock_path(root: Path, raw: object = None) -> tuple[Path, str]:
    """Resolve and validate a campaign-relative caller liveness lock path."""
    if raw is None:
        return root / DEFAULT_CALLER_LOCK_PATH, DEFAULT_CALLER_LOCK_PATH
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("caller_lock_path must be a campaign-relative path")
    resolved = service_io.safe_path(root, raw)
    rel = resolved.resolve().relative_to(root.resolve()).as_posix()
    return resolved, rel


def _live_async_worker_exists(root: Path) -> bool:
    """Return True when state.json records a pending attempt with a live worker lock."""
    state_path = root / "state.json"
    if not state_path.is_file():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    pending = state.get("pending") if isinstance(state, dict) else None
    if not isinstance(pending, dict):
        return False
    relative = pending.get("path")
    if not isinstance(relative, str) or not relative:
        return False
    try:
        lock_path = service_io.safe_path(root, relative) / ".runtime-worker.lock"
    except ValueError:
        return False
    if not lock_path.exists():
        return False
    try:
        with file_lock(lock_path):
            return False
    except BlockingIOError:
        return True
    except OSError:
        return False


def read_owner_record(root: Path) -> dict | None:
    path = root / OWNER_RECORD_NAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return {"mode": "unreadable", "state": "unverified_terminal"}
    return data if isinstance(data, dict) else {"mode": "invalid", "state": "unverified_terminal"}


def is_resident_record(record: dict | None) -> bool:
    return isinstance(record, dict) and record.get("mode") == RESIDENT_MODE


def write_owner_record(root: Path, record: dict) -> None:
    durable_write_json(root / OWNER_RECORD_NAME, {**record, "updated_at": time.time()})


def _positive_int(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def _nonempty_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _merge_owner_identity(
    record: dict,
    *,
    service_pid: object = None,
    service_pgid: object = None,
    instance_id: object = None,
    lease_id: object = None,
) -> dict:
    updated = dict(record)
    pid = _positive_int(service_pid)
    pgid = _positive_int(service_pgid)
    inst = _nonempty_str(instance_id)
    lease = _nonempty_str(lease_id)
    if pid is not None:
        updated["service_pid"] = pid
    if pgid is not None:
        updated["service_pgid"] = pgid
    if inst is not None:
        updated["instance_id"] = inst
    if lease is not None:
        updated["lease_id"] = lease
    return updated


def _persist_live_owner_identity(
    root: Path,
    nonce: str,
    *,
    service_pid: object = None,
    service_pgid: object = None,
    instance_id: object = None,
    lease_id: object = None,
) -> dict | None:
    record = read_owner_record(root)
    if not is_resident_record(record) or record.get("supervisor_nonce") != nonce:
        return None
    updated = _merge_owner_identity(
        record,
        service_pid=service_pid,
        service_pgid=service_pgid,
        instance_id=instance_id,
        lease_id=lease_id,
    )
    if updated != record:
        write_owner_record(root, updated)
    return updated


def _read_bounded_json_object(path: Path, label: str) -> dict | None:
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ValueError(f"{label} is unreadable") from error
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} must be a regular JSON file")
    if st.st_size > service_io.JSON_SIZE_LIMIT:
        raise ValueError(f"{label} exceeds size limit")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError(f"{label} is unreadable") from error
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object")
    return data


def _spec_lease_devices(spec) -> tuple[str, ...]:
    if isinstance(spec, (PackagedGraphAdapter, PackagedPDGraphAdapter)):
        return spec.lease_devices
    native = getattr(spec, "native_serve", None)
    if isinstance(native, dict) and "pd" in native:
        from .pd_search import pd_lease_devices

        return pd_lease_devices(native["pd"])
    if spec.enrollment_mode == service_io.LOCAL_BOX_ROUND:
        from ._box_devices import native_device_assignment

        physical, indices = native_device_assignment(native)
        if spec.device != ",".join(physical):
            raise ValueError("Resident device assignment changed")
        return physical + indices
    return (spec.device,)


def _record_lease_devices(record: dict) -> tuple[str, ...] | None:
    raw = record.get("lease_devices")
    if raw is not None:
        if (
            not isinstance(raw, list)
            or not raw
            or any(not _nonempty_str(item) for item in raw)
            or len(raw) != len(set(raw))
        ):
            return None
        return tuple(raw)
    device = _nonempty_str(record.get("device"))
    return (device,) if device is not None else None


def _record_pd_devices(
    record: dict, lease_devices: tuple[str, ...]
) -> dict[str, list[int]] | None:
    raw = record.get("pd_devices")
    if not isinstance(raw, dict) or not raw:
        return None
    parsed: dict[str, list[int]] = {}
    seen: list[str] = []
    for name, devs in raw.items():
        if (
            not _nonempty_str(name)
            or not isinstance(devs, list)
            or not devs
            or any(type(d) is not int or d < 0 for d in devs)
        ):
            return None
        parsed[name] = list(devs)
        seen.extend(f"npu-{d}" for d in devs)
    if len(seen) != len(set(seen)) or tuple(seen) != lease_devices:
        return None
    return parsed


def _verify_pd_service_owners(
    root: Path,
    record: dict,
    proof: dict,
    pd_devices: dict[str, list[int]],
) -> list[dict]:
    try:
        resident_dir = service_io.safe_path(root, record.get("path"))
    except OSError as error:
        raise ValueError("Recorded resident service owner receipt is unreadable") from error
    raw_unstarted = proof.get("unstarted_pd_instances", [])
    if (
        not isinstance(raw_unstarted, list)
        or any(not _nonempty_str(item) for item in raw_unstarted)
        or len(raw_unstarted) != len(set(raw_unstarted))
        or not set(raw_unstarted) <= set(pd_devices)
    ):
        raise ValueError("Resident cleanup receipt has invalid unstarted_pd_instances")
    unstarted = set(raw_unstarted)
    if "pd_devices" in proof and proof.get("pd_devices") != pd_devices:
        raise ValueError("Resident cleanup receipt mismatch for pd_devices")
    expected_dirs = {
        name: ("service" if idx == 0 else f"service-{name}")
        for idx, name in enumerate(pd_devices)
    }
    receipts: list[dict] = []
    for name, rel_dir in expected_dirs.items():
        try:
            inst_dir = service_io.safe_path(resident_dir, rel_dir)
            owner_path = service_io.safe_path(resident_dir, f"{rel_dir}/owner.json")
            marker_path = service_io.safe_path(resident_dir, f"pd-launch-{name}.json")
        except OSError as error:
            raise ValueError(
                f"Recorded PD instance path is unreadable ({name})"
            ) from error
        if inst_dir.is_symlink():
            raise ValueError(
                f"Recorded resident service owner directory is symbolic ({rel_dir})"
            )
        launch_marker = _read_bounded_json_object(
            marker_path, f"Recorded PD launch marker ({name})"
        )
        owner_receipt = _read_bounded_json_object(
            owner_path, f"Recorded PD instance owner receipt ({name})"
        )
        if owner_receipt is not None:
            if "service_id" in owner_receipt:
                if owner_receipt.get("service_id") != record["service_id"]:
                    raise ValueError(
                        f"Recorded PD instance owner receipt service_id mismatch ({name})"
                    )
            else:
                marker_ok = (
                    isinstance(launch_marker, dict)
                    and launch_marker.get("instance") == name
                    and launch_marker.get("service_id") == record["service_id"]
                    and launch_marker.get("lease_id") == record["lease_id"]
                )
                primary_ok = rel_dir != "service" or (
                    (
                        record.get("service_pid") is None
                        or owner_receipt.get("pid") == record.get("service_pid")
                    )
                    and (
                        record.get("service_pgid") is None
                        or owner_receipt.get("process_group_id") == record.get("service_pgid")
                    )
                )
                if not (marker_ok and primary_ok):
                    raise ValueError(
                        f"Recorded PD instance owner receipt service_id mismatch ({name})"
                    )
            if (
                owner_receipt.get("launch_status") == "not_spawned"
                and owner_receipt.get("domain_empty") is True
                and owner_receipt.get("pid") is None
                and owner_receipt.get("process_group_id") is None
            ):
                continue
            if (
                _positive_int(owner_receipt.get("pid")) is None
                or _positive_int(owner_receipt.get("process_group_id")) is None
            ):
                raise ValueError(
                    f"Recorded PD instance owner receipt is incomplete ({name})"
                )
            receipts.append(owner_receipt)
            continue
        if (
            launch_marker is None
            and not inst_dir.exists()
            and record.get("service_pid") is None
            and name in unstarted
        ):
            continue
        raise ValueError(f"Recorded PD instance {name!r} is missing verified owner receipt")
    if resident_dir.is_dir():
        known_dirs = set(expected_dirs.values())
        for entry in sorted(resident_dir.iterdir()):
            if not entry.name.startswith("service-"):
                continue
            if entry.is_symlink():
                raise ValueError(
                    f"Recorded resident service owner directory is symbolic ({entry.name})"
                )
            if entry.name in known_dirs or not entry.is_dir():
                continue
            extra = _read_bounded_json_object(
                service_io.safe_path(entry, "owner.json"),
                f"Recorded resident service owner receipt ({entry.name})",
            )
            if extra is not None:
                receipts.append(extra)
    return receipts


def _read_service_owner_receipt(root: Path, record: dict) -> dict | None:
    try:
        resident_dir = service_io.safe_path(root, record.get("path"))
        owner_path = service_io.safe_path(resident_dir, "service/owner.json")
    except OSError as error:
        raise ValueError("Recorded resident service owner receipt is unreadable") from error
    return _read_bounded_json_object(owner_path, "Recorded resident service owner receipt")


def _read_all_service_owner_receipts(root: Path, record: dict) -> list[dict]:
    try:
        resident_dir = service_io.safe_path(root, record.get("path"))
    except OSError as error:
        raise ValueError("Recorded resident service owner receipt is unreadable") from error
    receipts: list[dict] = []
    primary = _read_bounded_json_object(
        service_io.safe_path(resident_dir, "service/owner.json"),
        "Recorded resident service owner receipt",
    )
    if primary is not None:
        receipts.append(primary)
    if resident_dir.is_dir():
        for entry in sorted(resident_dir.iterdir()):
            if not entry.name.startswith("service-"):
                continue
            if entry.is_symlink():
                raise ValueError(
                    f"Recorded resident service owner directory is symbolic ({entry.name})"
                )
            if not entry.is_dir():
                continue
            extra = _read_bounded_json_object(
                service_io.safe_path(entry, "owner.json"),
                f"Recorded resident service owner receipt ({entry.name})",
            )
            if extra is not None:
                receipts.append(extra)
    return receipts


def _zygote_receipt_ok(
    receipt: dict | None,
    campaign_id: str | None,
    owner_device: str | None = None,
    *,
    strict: bool = False,
) -> bool:
    if (
        receipt is None
        or not campaign_id
        or receipt.get("campaign_id") != campaign_id
        or receipt.get("cleanup_complete") is not True
        or receipt.get("hbm_verified") is not True
        or receipt.get("hbm_baseline_kind") != "pre_campaign"
    ):
        return False
    if not strict:
        return True
    return (
        owner_device is not None
        and receipt.get("device_id") == owner_device
        and all(
            receipt.get(k) is True
            for k in ("consumers_empty", "zygote_empty", "sockets_removed", "shm_removed")
        )
        and not any(
            receipt.get(k)
            for k in (
                "remaining_consumer_pgids",
                "remaining_zygote_pgids",
                "remaining_sockets",
                "remaining_shm_paths",
            )
        )
    )


def _verify_zygote_dir_cleanup(
    zygote_dir: Path,
    expected_device: str | None,
    *,
    process_group_empty,
) -> dict | None:
    """Verify any Ascend Zygote campaign under ``zygote_dir`` is cleaned with HBM proof."""
    try:
        owner_path = service_io.safe_path(zygote_dir, "campaign-owner.json")
        receipt_path = service_io.safe_path(zygote_dir, "cleanup-receipt.json")
    except OSError as error:
        raise ValueError("Recorded Zygote state path is invalid") from error

    owner = _read_bounded_json_object(owner_path, "Recorded Zygote owner record")
    if owner is None:
        return None

    entries: list[tuple[dict, str]] = [(owner, "current")]
    pending = owner.get("pending_generation")
    if pending is not None:
        if not isinstance(pending, dict):
            raise ValueError("Recorded Zygote pending_generation is invalid")
        entries.append((pending, "pending"))
    retired = owner.get("retired_generations")
    if retired is not None:
        if not isinstance(retired, list) or any(not isinstance(item, dict) for item in retired):
            raise ValueError("Recorded Zygote retired_generations is invalid")
        entries.extend((item, f"retired[{idx}]") for idx, item in enumerate(retired))

    pids: set[int] = set()
    pgids: set[int] = set()
    for entry, label in entries:
        for field, target in (("zygote_pid", pids), ("zygote_pgid", pgids)):
            raw = entry.get(field)
            if raw is not None:
                val = _positive_int(raw)
                if val is None:
                    raise ValueError(f"Recorded Zygote {field} is invalid ({label})")
                target.add(val)

    raw_consumers = owner.get("consumer_pgids")
    if raw_consumers is not None:
        if not isinstance(raw_consumers, list):
            raise ValueError("Recorded Zygote consumer_pgids must be a list")
        for raw_pgid in raw_consumers:
            pgid = _positive_int(raw_pgid)
            if pgid is None:
                raise ValueError("Recorded Zygote consumer PGID is invalid")
            pgids.add(pgid)

    if any(_pid_is_alive(pid) for pid in pids):
        raise ValueError("Recorded Zygote process is still live")
    if any(process_group_empty(pgid) is not True for pgid in pgids):
        raise ValueError("Recorded Zygote process domain is still live or unobservable")
    if (
        owner.get("state") != "cleaned"
        or owner.get("zygote_pgid") is not None
        or owner.get("consumer_pgids")
        or owner.get("pending_generation") is not None
        or owner.get("retired_generations")
    ):
        raise ValueError(
            "Recorded Zygote campaign is not cleaned; reconcile Zygote before recovery"
        )
    for sock_or_shm in (owner.get("socket_path"), *(owner.get("shm_paths") or ())):
        if isinstance(sock_or_shm, str) and sock_or_shm:
            target = Path(sock_or_shm)
            if target.exists() or target.is_symlink():
                raise ValueError("Recorded Zygote socket or SHM path still exists after cleanup")

    receipt = _read_bounded_json_object(receipt_path, "Recorded Zygote cleanup receipt")
    campaign_id = _nonempty_str(owner.get("campaign_id"))
    owner_device = _nonempty_str(owner.get("device_id"))
    if (
        owner_device is None
        or (expected_device is not None and owner_device != expected_device)
        or not _zygote_receipt_ok(receipt, campaign_id, owner_device, strict=True)
    ):
        raise ValueError(
            "Recorded Zygote cleanup receipt does not confirm verified HBM and cleanup"
        )
    return {
        "campaign_id": campaign_id,
        "device_id": owner_device,
        "lease_dir": _nonempty_str(owner.get("lease_dir")),
        "cleanup_complete": True,
        "hbm_verified": True,
    }


def _verify_resident_zygote_cleanup(
    root: Path,
    record: dict,
    *,
    process_group_empty,
) -> dict | None:
    """Verify both per-resident and session-scoped Ascend Zygote cleanup."""
    expected_device = _nonempty_str(record.get("device"))
    resident_proof = None
    if record.get("path"):
        try:
            resident_zygote = service_io.safe_path(
                service_io.safe_path(root, record.get("path")), "zygote",
            )
        except OSError as error:
            raise ValueError("Recorded resident Zygote state path is invalid") from error
        resident_proof = _verify_zygote_dir_cleanup(
            resident_zygote, expected_device, process_group_empty=process_group_empty,
        )
    session_proof = _verify_zygote_dir_cleanup(
        root / "zygote", expected_device, process_group_empty=process_group_empty,
    )
    return session_proof or resident_proof


def session_zygote_cleanup_pending(root: Path, *, allow_active: bool = False) -> bool:
    """Return True when ``<session>/zygote`` has uncleaned or unverified state."""
    zygote_dir = root / "zygote"
    owner_path = zygote_dir / "campaign-owner.json"
    if not owner_path.exists() and not owner_path.is_symlink():
        return False
    try:
        owner = _read_bounded_json_object(owner_path, "Session Zygote owner record")
    except ValueError:
        return True
    if owner is None:
        return False
    state = owner.get("state")
    if state == "cleaned":
        try:
            receipt = _read_bounded_json_object(
                zygote_dir / "cleanup-receipt.json", "Session Zygote cleanup receipt",
            )
        except ValueError:
            return True
        return not _zygote_receipt_ok(receipt, _nonempty_str(owner.get("campaign_id")))
    return (not allow_active) if state == "active" else True


def _finite_positive_timeout(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        timeout = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return timeout if math.isfinite(timeout) and timeout > 0.0 else None


def retire_session_zygote(
    root: Path,
    *,
    lease: DeviceLease | None = None,
    hbm_probe=None,
    tensor_parallel_group: bool = False,
) -> bool:
    """Synchronously retire an active session-scoped Ascend Zygote under DeviceLease.

    Returns True when no session Zygote exists or retirement verified ``cleanup_complete``
    and ``hbm_verified``. Returns False (and quarantines the device lease when held) if
    the Zygote is already non-active/unverified, the lease is unavailable or quarantined,
    or cleanup cannot be proven.
    """
    zygote_dir = root / "zygote"
    owner_path = zygote_dir / "campaign-owner.json"
    if not owner_path.exists() and not owner_path.is_symlink():
        return True
    try:
        owner = _read_bounded_json_object(owner_path, "Session Zygote owner record")
    except ValueError:
        return False
    if owner is None:
        return True
    state = owner.get("state")
    if state == "cleaned":
        return not session_zygote_cleanup_pending(root, allow_active=False)
    device_id = _nonempty_str(owner.get("device_id"))
    if state != "active" or device_id is None:
        return False

    effective_lease = lease
    if effective_lease is None:
        lease_dir_raw = _nonempty_str(owner.get("lease_dir"))
        if lease_dir_raw is not None:
            lease_path = Path(lease_dir_raw)
            try:
                if not lease_path.is_symlink() and lease_path.is_dir():
                    effective_lease = DeviceLease(lease_path)
            except OSError:
                return False

    from inferrsi.box.repos.vllm_ascend import probe_ascend_hbm_mb, reconcile_campaign

    owner_hbm_timeout = _finite_positive_timeout(owner.get("hbm_timeout_seconds"))
    if hbm_probe is not None:
        probe = hbm_probe
    elif owner_hbm_timeout is not None:
        try:
            params = inspect.signature(probe_ascend_hbm_mb).parameters
            accepts_timeout = (
                "timeout_seconds" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_timeout = False
        if accepts_timeout:
            def probe(devs: tuple[int, ...]) -> dict[str, float] | None:
                return probe_ascend_hbm_mb(devs, timeout_seconds=owner_hbm_timeout)
        else:
            probe = probe_ascend_hbm_mb
    else:
        probe = probe_ascend_hbm_mb
    devices = [device_id]
    if tensor_parallel_group:
        physical = owner.get("physical_devices")
        if (effective_lease is None or not isinstance(physical, list) or not physical
                or any(type(i) is not int or i < 0 for i in physical)
                or len(set(physical)) != len(physical)
                or owner.get("tensor_parallel_size") != len(physical)
                or device_id != f"npu-{physical[0]}"):
            return False
        devices = [f"npu-{i}" for i in physical]
    try:
        with ExitStack() as locks:
            if effective_lease is not None:
                for device in sorted(devices):
                    locks.enter_context(effective_lease.acquire(device))
            try:
                receipt = reconcile_campaign(zygote_dir, hbm_probe=probe)
            except Exception as exc:
                if effective_lease is not None:
                    for device in devices:
                        effective_lease.quarantine(
                            device, f"session Zygote retirement failed: {exc}",
                        )
                return False
            if (receipt.cleanup_complete is True
                    and (not tensor_parallel_group or receipt.hbm_verified is True)):
                return True
            if effective_lease is not None:
                for device in devices:
                    effective_lease.quarantine(
                        device,
                        receipt.quarantine_reason or "session Zygote cleanup unverified",
                    )
            return False
    except LeaseError:
        return False


def _mark_unverified_terminal(root: Path, record: dict, reason: str) -> None:
    write_owner_record(
        root,
        {
            **record,
            "state": "unverified_terminal",
            "terminal_reason": service_io.error_excerpt(reason),
        },
    )


def _rpc(socket_path: str | Path, payload: dict, timeout: float = 15.0) -> dict:
    raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    if len(raw) > _MAX_RPC_BYTES:
        raise BoxSearchError("resident supervisor RPC payload exceeds limit")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(max(0.1, timeout))
        channel.connect(str(socket_path))
        channel.sendall(raw)
        with channel.makefile("rb") as stream:
            line = stream.readline(_MAX_RPC_BYTES + 2)
    if not line.endswith(b"\n"):
        raise BoxSearchError("resident supervisor returned a truncated frame")
    response = json.loads(line[:-1].decode("utf-8"))
    if not isinstance(response, dict):
        raise BoxSearchError("resident supervisor returned an invalid response")
    return response


ROUND_PROFILE_PATH = service_io.ROUND_PROFILE_PATH


def read_round_profile(root, registration):
    data = service_io.read_verified_round_profile_data(root, registration)
    try:
        profile = _reconstruct_spec("compound_profile" if "modules" in data else "profile", data)
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid frozen Box round profile") from error
    if profile.registration != registration or not profile.round_qualification:
        raise ValueError("Frozen Box round profile differs from the approved registration")
    return profile


def _reconstruct_spec(kind: str, data: dict):
    if kind in ("runtime_adapter", "packaged_graph", "packaged_pd_graph"):
        return runtime_box_round_adapter(
            data,
            packaged=kind == "packaged_graph",
            packaged_pd=kind == "packaged_pd_graph",
        )
    fields = {**data, "reset_items": tuple(data["reset_items"])}
    if data.get("modules"):
        fields.update(compound_module_fields(data))
    if kind == "compound_profile":
        fields["rebuild"] = tuple(data.get("rebuild", ()))
        if data.get("sizes") is not None:
            fields["sizes"] = tuple(data["sizes"])
        return CompoundBoxSearchProfile(**fields)
    fields["targets"] = tuple(data["targets"])
    if kind == "profile":
        return BoxSearchProfile(**fields)
    if kind == "local":
        if not data.get("modules"):
            for field in ("modules", "create_module_roots", "companion_test_paths"):
                fields.pop(field, None)
        fields["rebuild"] = tuple(data.get("rebuild", ()))
        if data.get("sizes") is not None:
            fields["sizes"] = tuple(data["sizes"])
        return LocalBoxSearchSpec(**fields)
    raise ValueError(f"unknown resident spec kind: {kind!r}")


def _run_stop_command(stop_meta: dict | None, timeout: float) -> bool:
    if not stop_meta:
        return True
    argv = stop_meta["argv"]
    cwd = Path(stop_meta["cwd"])
    env = stop_meta["env"]
    result_path = Path(stop_meta["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            [*command_prefix(env), *argv], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=max(1.0, timeout), check=False,
        )
        if completed.returncode != 0 or not result_path.is_file():
            return False
        doc = service_io.read(result_path)
        return doc.get("status") == "completed" and doc.get("cleanup_complete") is True
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


class _ResidentSupervisor:
    """Dedicated host process owning one DeviceLease and resident Box service domain."""

    def __init__(self, bootstrap: dict) -> None:
        self.bootstrap = bootstrap
        self.root = Path(bootstrap["root"])
        self.resident_dir = Path(bootstrap["resident_dir"])
        self.socket_path = Path(bootstrap["socket_path"])
        self.socket_dir = self.socket_path.parent
        self.nonce = bootstrap["nonce"]
        self.lease = DeviceLease(Path(bootstrap["lease_dir"]))
        self.device = bootstrap["device"]
        self.lease_devices = tuple(bootstrap.get("lease_devices") or (self.device,))
        self.spec = _reconstruct_spec(bootstrap["spec_kind"], bootstrap["spec_dict"])
        self.settings = bootstrap["settings"]
        self.idle_timeout = float(bootstrap["idle_timeout_seconds"])
        self.binding = dict(bootstrap["binding"])
        if self.spec.native_serve is not None and "pd" in self.spec.native_serve:
            from .pd_search import ManagedPDSearch

            self.managed = ManagedPDSearch(
                self.resident_dir,
                self.spec,
                self.settings,
                None,
                session_root=self.root,
                lease_dir=self.lease.directory,
            )
        elif self.spec.native_serve is not None:
            self.managed = NativeVllmBoxSearch(
                self.resident_dir,
                self.spec,
                self.settings,
                None,
                session_root=self.root,
                lease_dir=self.lease.directory,
            )
        else:
            self.managed = ManagedBoxSearch(self.resident_dir, self.spec, self.settings, None)
        self.managed.service_id = bootstrap["service_id"]
        self.managed.formal = self.binding.get("purpose") == "round"
        if bootstrap.get("lease_id"):
            self.managed.start_identity = replace(
                self.managed.start_identity, lease_id=bootstrap["lease_id"],
            )
        self.state = "awaiting_open"
        self._busy_lock_path: Path | None = None
        self.last_activity = time.monotonic()
        self.parent_restored = False
        self.isolated = False
        self.stop_meta: dict | None = None
        self._should_exit = False
        self._exit_code = 0
        self._lease_scope = ExitStack()
        self._reservation = None
        self._teardown_result: tuple[bool, bool, str | None] | None = None

    def _service_live(self) -> bool:
        try:
            self.managed.require_owner()
            return True
        except BoxSearchError:
            return False

    def _live_identity_fields(
        self, *, process=None, owner=None,
    ) -> dict[str, int | str | None]:
        managed = getattr(self, "managed", None)
        lab = getattr(managed, "_lab", None) if managed is not None else None
        proc = (
            process
            or (getattr(managed, "process", None) if managed is not None else None)
            or getattr(lab, "_process", None)
        )
        raw_owner = (
            owner
            or (getattr(managed, "owner", None) if managed is not None else None)
            or getattr(lab, "_owner", None)
            or {}
        )
        if not isinstance(raw_owner, dict):
            raw_owner = {}
        box = getattr(managed, "box", None) if managed is not None else None
        identity = getattr(box, "identity", None) or (
            getattr(managed, "start_identity", None) if managed is not None else None
        )
        service_pid = _positive_int(getattr(proc, "pid", None)) or _positive_int(
            raw_owner.get("pid")
        )
        service_pgid = _positive_int(raw_owner.get("process_group_id"))
        instance_id = _nonempty_str(getattr(identity, "instance_id", None))
        lease_id = _nonempty_str(getattr(identity, "lease_id", None))
        return {
            "service_pid": service_pid,
            "service_pgid": service_pgid,
            "instance_id": instance_id,
            "lease_id": lease_id,
        }

    def _live_patch_stack(self) -> list[str] | None:
        if self.managed.box is None or self.managed.box.isolated:
            return None
        try:
            if self.state == "idle_ready":
                timeout = self.settings["sampling"]["stage_timeout_seconds"]
                self.managed.end = time.monotonic() + timeout
            self.managed._prove_parent({}, key="source_live")
        except Exception:
            self.isolated = True
            return None
        return self.managed.parent_stack

    def _teardown(self) -> tuple[bool, bool, str | None]:
        if self._teardown_result is not None:
            return self._teardown_result
        self.state = "retiring"
        verified = False
        try:
            verified = self.managed.close() is True
        except BaseException as error:
            self.managed.cleanup_error = service_io.error_excerpt(
                str(error) or "resident teardown failed"
            )
            verified = False
        owner = self.managed.owner or {}
        lab = getattr(self.managed, "_lab", None)
        if lab is not None:
            proof = getattr(lab, "cleanup_proof", None) or {}
            domain_empty = proof.get("domain_empty") is True
        else:
            domain_empty = owner.get("domain_empty") is True if self.managed.process else verified
        if verified and domain_empty and self._reservation is not None:
            self._reservation.confirm_cleanup()
            # A verified retirement lets the caller acquire the device immediately.
            try:
                self._lease_scope.close()
            except OSError as error:
                verified = False
                self.managed.cleanup_error = service_io.error_excerpt(str(error))
        self._teardown_result = (verified, domain_empty, self.managed.cleanup_error)
        return self._teardown_result

    def _idle_retire(self) -> None:
        """Spontaneous idle-timeout retirement: nonblocking session lock yields to active RPCs."""
        owner_path = self.root / OWNER_RECORD_NAME
        record: dict | None = None
        try:
            with file_lock(self.root / ".session.lock"):
                record = read_owner_record(self.root)
                if (
                    not is_resident_record(record)
                    or record.get("supervisor_nonce") != self.nonce
                ):
                    return
                if _live_async_worker_exists(self.root):
                    return
                if record.get("state") != "idle_ready":
                    # Manager crashed after end_batch before updating owner record to idle_ready:
                    # fail closed (unverified_terminal) AND still tear down the live service.
                    live = self._live_identity_fields()
                    verified, domain_empty, error = self._teardown()
                    reason = (
                        f"owner record stuck in {record.get('state')!r} at idle timeout"
                        if (verified and domain_empty)
                        else (error or "idle retirement cleanup unverified")
                    )
                    _mark_unverified_terminal(
                        self.root, _merge_owner_identity(record, **live), reason
                    )
                    self._exit_code = 1
                    self._should_exit = True
                    return
                live = self._live_identity_fields()
                write_owner_record(self.root, {**record, "state": "retiring"})
                verified, domain_empty, error = self._teardown()
                if verified and domain_empty:
                    owner_path.unlink(missing_ok=True)
                    self._exit_code = 0
                else:
                    _mark_unverified_terminal(
                        self.root,
                        _merge_owner_identity(record, **live),
                        error or "idle retirement cleanup unverified",
                    )
                    self._exit_code = 1
                self._should_exit = True
        except BlockingIOError:
            # Manager holds .session.lock; yield immediately so synchronous RPCs never deadlock.
            return
        except Exception as error:
            live = self._live_identity_fields()
            self._teardown()
            if is_resident_record(record):
                try:
                    _mark_unverified_terminal(
                        self.root,
                        _merge_owner_identity(record, **live),
                        f"idle retirement failed: {error}",
                    )
                except OSError:
                    pass
            self._exit_code = 1
            self._should_exit = True

    def _busy_probe_lock(self) -> Path:
        record = read_owner_record(self.root)
        if is_resident_record(record) and record.get("supervisor_nonce") == self.nonce:
            raw = record.get("caller_lock_path")
            if raw is not None:
                try:
                    return resolve_caller_lock_path(self.root, raw)[0]
                except ValueError:
                    pass
        return self._busy_lock_path or (self.root / DEFAULT_CALLER_LOCK_PATH)

    def _reclaim_abandoned_busy(self) -> None:
        """Reclaim a busy grant only after proving the caller lock is released.

        For synchronous callers the caller lock is ``.session.lock``; for async workers it is the
        worker's ``attempt/.runtime-worker.lock`` recorded on ``verify_and_acquire`` /
        ``begin_batch`` and persisted in ``service-search-owner.json``. While the caller lives,
        nonblocking ``file_lock`` raises ``BlockingIOError`` and the active batch is never
        interrupted. If the caller exits without sending ``end_batch``, the OS releases the lock;
        this method acquires ``.session.lock``, tears down the exact instance/lease, keeps
        quarantine whenever ``domain_empty`` cannot be proven, and records ``unverified_terminal``.
        """
        record: dict | None = None
        session_lock = self.root / DEFAULT_CALLER_LOCK_PATH
        probe_lock = self._busy_probe_lock()
        try:
            with ExitStack() as locks:
                if probe_lock != session_lock:
                    locks.enter_context(file_lock(probe_lock))
                locks.enter_context(file_lock(session_lock))
                record = read_owner_record(self.root)
                if (
                    probe_lock != session_lock
                    and is_resident_record(record)
                    and record.get("supervisor_nonce") == self.nonce
                    and record.get("state") != "busy"
                ):
                    return
                self.isolated = True
                self._busy_lock_path = None
                live = self._live_identity_fields()
                verified, domain_empty, error = self._teardown()
                reason = (
                    "caller lost while resident supervisor was busy; service domain torn down"
                    if (verified and domain_empty)
                    else (error or "abandoned busy resident cleanup unverified")
                )
                if is_resident_record(record) and record.get("supervisor_nonce") == self.nonce:
                    write_owner_record(
                        self.root,
                        {
                            **_merge_owner_identity(record, **live),
                            "state": "unverified_terminal",
                            "domain_empty": domain_empty,
                            "cleanup_verified": verified and domain_empty,
                            "terminal_reason": service_io.error_excerpt(reason),
                        },
                    )
                self._exit_code = 1
                self._should_exit = True
        except BlockingIOError:
            # Caller still holds its liveness lock (or Manager holds .session.lock); yield.
            return
        except Exception as error:
            self.isolated = True
            self._busy_lock_path = None
            live = self._live_identity_fields()
            self._teardown()
            if is_resident_record(record) and record.get("supervisor_nonce") == self.nonce:
                try:
                    _mark_unverified_terminal(
                        self.root,
                        _merge_owner_identity(record, **live),
                        f"abandoned busy reclamation failed: {error}",
                    )
                except OSError:
                    pass
            self._exit_code = 1
            self._should_exit = True

    def _handle(self, req: dict) -> dict:
        token = req.get("nonce")
        if not isinstance(token, str) or not hmac.compare_digest(token, self.nonce):
            return {"ok": False, "error": "unauthorized resident supervisor nonce"}
        action = req.get("action")
        if action == "ping":
            return {
                "ok": True,
                "state": self.state,
                "supervisor_pid": os.getpid(),
                "supervisor_pgid": os.getpgrp(),
                "service_id": self.managed.service_id,
                "instance_id": self.managed.start_identity.instance_id,
                "lease_id": self.managed.start_identity.lease_id,
            }
        if action == "verify":
            live = self._service_live()
            stack = self._live_patch_stack() if live and self.state == "idle_ready" else None
            if live and self.state == "idle_ready" and stack != self.managed.parent_stack:
                self.isolated = True
            return {
                "ok": True,
                "nonce": self.nonce,
                "state": self.state,
                "supervisor_pid": os.getpid(),
                "supervisor_pgid": os.getpgrp(),
                "service_live": live,
                "service_pid": self.managed.process.pid if self.managed.process else None,
                "service_pgid": (
                    self.managed.owner.get("process_group_id") if self.managed.owner else None
                ),
                "service_id": self.managed.service_id,
                "instance_id": self.managed.start_identity.instance_id,
                "lease_id": self.managed.start_identity.lease_id,
                "loaded_root": str(self.managed.loaded_root) if self.managed.loaded_root else None,
                "loaded_revision": self.managed.loaded_revision,
                "parent_hash": self.managed.parent_hash,
                "patch_stack": stack,
                "parent_restored": self.parent_restored,
                "isolated": (
                    self.isolated
                    or bool(self.managed.box and self.managed.box.isolated)
                    or bool(getattr(getattr(self.managed, "_lab", None), "isolated", False))
                ),
                "binding": self.binding,
                "service_receipt": str(self.managed.service_receipt),
            }
        if action == "verify_and_acquire":
            live = self._service_live()
            stack = self._live_patch_stack() if live and self.state == "idle_ready" else None
            if live and self.state == "idle_ready" and stack != self.managed.parent_stack:
                self.isolated = True
            expected_instance = req.get("instance_id")
            expected_lease = req.get("lease_id")
            expected_pid = req.get("service_pid")
            expected_pgid = req.get("service_pgid")
            actual_pid = self.managed.process.pid if self.managed.process else None
            actual_pgid = (
                self.managed.owner.get("process_group_id") if self.managed.owner else None
            )
            actual_instance = self.managed.start_identity.instance_id
            actual_lease = self.managed.start_identity.lease_id
            identity_ok = (
                self.state == "idle_ready"
                and live
                and actual_pid == expected_pid
                and actual_pgid == expected_pgid
                and actual_instance == expected_instance
                and actual_lease == expected_lease
                and self.parent_restored
                and stack == req.get("patch_stack", [])
                and not (
                    self.isolated
                    or bool(self.managed.box and self.managed.box.isolated)
                    or bool(getattr(getattr(self.managed, "_lab", None), "isolated", False))
                )
            )
            try:
                lock_path, rel_lock = resolve_caller_lock_path(
                    self.root, req.get("caller_lock_path")
                )
            except ValueError as error:
                return {"ok": False, "error": str(error)}
            acquired = False
            if identity_ok and req.get("expected_binding") == self.binding:
                self.state = "busy"
                self._busy_lock_path = lock_path
                self.last_activity = time.monotonic()
                acquired = True
            return {
                "ok": True,
                "nonce": self.nonce,
                "identity_ok": identity_ok,
                "acquired": acquired,
                "state": self.state,
                **({"caller_lock_path": rel_lock} if acquired else {}),
                "supervisor_pid": os.getpid(),
                "supervisor_pgid": os.getpgrp(),
                "service_live": live,
                "service_pid": actual_pid,
                "service_pgid": actual_pgid,
                "service_id": self.managed.service_id,
                "instance_id": actual_instance,
                "lease_id": actual_lease,
                "loaded_root": str(self.managed.loaded_root) if self.managed.loaded_root else None,
                "loaded_revision": self.managed.loaded_revision,
                "parent_hash": self.managed.parent_hash,
                "patch_stack": stack,
                "parent_restored": self.parent_restored,
                "isolated": (
                    self.isolated
                    or bool(self.managed.box and self.managed.box.isolated)
                    or bool(getattr(getattr(self.managed, "_lab", None), "isolated", False))
                ),
                "binding": self.binding,
                "service_receipt": str(self.managed.service_receipt),
            }
        if action == "begin_batch":
            if self.isolated or self.state not in ("awaiting_open", "idle_ready"):
                return {
                    "ok": False,
                    "error": f"resident supervisor cannot accept batch in {self.state}",
                }
            try:
                lock_path, rel_lock = resolve_caller_lock_path(
                    self.root, req.get("caller_lock_path")
                )
            except ValueError as error:
                return {"ok": False, "error": str(error)}
            self.state = "busy"
            self._busy_lock_path = lock_path
            self.last_activity = time.monotonic()
            return {"ok": True, "state": self.state, "caller_lock_path": rel_lock}
        if action == "open":
            if self.isolated or self.state != "busy":
                return {"ok": False, "error": f"resident open rejected in state {self.state}"}
            self.last_activity = time.monotonic()
            self.parent_restored = False
            launch = req.get("launch")
            stop_meta = launch["stop_meta"] if launch else req.get("stop_meta")
            if stop_meta and self.stop_meta is None:
                self.stop_meta = stop_meta
            launch_rejected = False

            def on_rejected():
                nonlocal launch_rejected
                launch_rejected = True

            def close_external():
                return _run_stop_command(
                    self.stop_meta, self.settings["sampling"]["stage_timeout_seconds"],
                )

            evidence = {}
            try:
                end = time.monotonic() + float(req["remaining_seconds"])
                attempt = req.get("attempt_path")
                if attempt is not None and (
                    req["expected"]["attempt_id"] != req["pending"]["attempt_id"]
                    or self.managed.formal and attempt != req["pending"]["path"]
                    or not service_io.safe_path(self.root, attempt).is_dir()
                ):
                    raise BoxSearchError("Box attempt does not match the opening request")
                if self.managed.formal:
                    cold = bool(launch and launch.get("cold"))
                    revision = req["pending"]["revision"] if cold else (
                        req["pending"]["parent"]["revision"]
                    )
                    if revision != self.binding["parent_revision"] or (
                        self.managed.process is None
                        and (not launch or launch["expected"]["revision"] != revision)
                    ) or (cold and self.managed.process is not None):
                        raise BoxSearchError(
                            "Formal Box launch does not match its bound revision"
                        )
                process, owner = self.managed.open(
                    Path(req["workspace"]),
                    req["argv"],
                    req["environment"],
                    req["expected"],
                    req["pending"],
                    end,
                    close_external,
                    evidence,
                    on_launch_rejected=on_rejected,
                    **({"attempt": (self.root, attempt)} if attempt is not None else {}),
                    **({"launch": launch} if launch else {}),
                )
                if (
                    self.spec.is_compound
                    and any(self.managed.parent_hashes.get(name) != digest
                            for name, digest in self.binding.get("parent_hashes", {}).items())
                ):
                    raise BoxSearchError("resident Box differs from the bound parent modules")
                live = self._live_identity_fields(process=process, owner=owner)
                _persist_live_owner_identity(self.root, self.nonce, **live)
            except Exception as error:
                if (
                    self.managed.process is None
                    and isinstance(error, BoxError) and error.code == "restart_required"
                ):
                    evidence["startup_unsupported"] = True
                self.parent_restored = evidence.get("candidate_rejected") is True
                self.isolated = not (self.parent_restored or evidence.get("restart_required"))
                live = self._live_identity_fields()
                try:
                    _persist_live_owner_identity(self.root, self.nonce, **live)
                except OSError:
                    self.isolated = True
                return {
                    "ok": False,
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "evidence": evidence,
                    "launch_rejected": launch_rejected,
                    **live,
                }
            return {
                "ok": True,
                "pid": process.pid,
                "owner": owner,
                "evidence": evidence,
                "loaded_root": str(self.managed.loaded_root),
                "loaded_revision": self.managed.loaded_revision,
                "service_receipt": str(self.managed.service_receipt),
                **live,
            }
        if action == "begin_stage":
            self.last_activity = time.monotonic()
            try:
                deadline = time.monotonic() + float(req["remaining_seconds"])
                if req.get("requests") is None:
                    scope = self.managed.begin_stage(req["name"], deadline)
                else:
                    scope = self.managed.begin_stage(
                        req["name"], deadline, requests=req["requests"],
                    )
            except Exception as error:
                self.isolated = True
                return {"ok": False, "error": str(error), "error_type": type(error).__name__}
            return {"ok": True, "scope": list(scope) if scope is not None else None}
        if action == "finish_stage":
            self.last_activity = time.monotonic()
            definition = dict(req["definition"])
            scope = tuple(req["scope"]) if req.get("scope") is not None else None
            try:
                deadline = time.monotonic() + float(req["remaining_seconds"])
                self.managed.finish_stage(scope, req["document"], deadline, definition)
            except Exception as error:
                self.isolated = True
                return {
                    "ok": False, "error": str(error), "error_type": type(error).__name__,
                    "definition": definition,
                }
            evidence = dict(self.managed._current_evidence or {})
            return {"ok": True, "definition": definition, "evidence": evidence}
        if action == "profile_start":
            if self.isolated or self.state != "busy":
                return {
                    "ok": False,
                    "error": f"resident profile_start rejected in state {self.state}",
                }
            if not getattr(self.managed, "supports_uds_profile", False):
                return {"ok": False, "error": "resident Box does not support UDS profiling"}
            self.last_activity = time.monotonic()
            remaining = _finite_positive_timeout(req.get("remaining_seconds"))
            if remaining is None:
                return {
                    "ok": False,
                    "error": "profile_start deadline expired",
                    "error_type": "TimeoutError",
                }
            try:
                receipt = self.managed.profile_start(
                    req.get("stage_id"),
                    time.monotonic() + remaining,
                    trace_directory=req.get("trace_directory"),
                )
            except Exception as error:
                if getattr(getattr(self.managed, "_lab", None), "isolated", False):
                    self.isolated = True
                return {
                    "ok": False,
                    "error": str(error),
                    "error_type": type(error).__name__,
                }
            return {"ok": True, **receipt}
        if action == "profile_stop":
            if self.isolated or self.state != "busy":
                return {
                    "ok": False,
                    "error": f"resident profile_stop rejected in state {self.state}",
                }
            if not getattr(self.managed, "supports_uds_profile", False):
                return {"ok": False, "error": "resident Box does not support UDS profiling"}
            self.last_activity = time.monotonic()
            remaining = _finite_positive_timeout(req.get("remaining_seconds"))
            if remaining is None:
                lab = getattr(self.managed, "_lab", None)
                if lab is not None and getattr(lab, "profiler_active", False):
                    lab.isolate()
                self.isolated = True
                return {
                    "ok": False,
                    "error": "profile_stop deadline expired",
                    "error_type": "TimeoutError",
                }
            try:
                receipt = self.managed.profile_stop(
                    req.get("stage_id"), time.monotonic() + remaining,
                )
            except Exception as error:
                if getattr(getattr(self.managed, "_lab", None), "isolated", False):
                    self.isolated = True
                return {
                    "ok": False,
                    "error": str(error),
                    "error_type": type(error).__name__,
                }
            return {"ok": True, **receipt}
        if action == "profile_drain":
            if self.isolated or self.state != "busy":
                return {
                    "ok": False,
                    "error": f"resident profile_drain rejected in state {self.state}",
                }
            if not getattr(self.managed, "supports_uds_profile", False):
                return {"ok": False, "error": "resident Box does not support UDS profiling"}
            stage_id = req.get("stage_id")
            active_stage = getattr(self.managed, "_active_profile_stage_id", None)
            if (
                not isinstance(stage_id, str)
                or not stage_id
                or not isinstance(active_stage, str)
                or not hmac.compare_digest(stage_id, active_stage)
            ):
                return {
                    "ok": False,
                    "error": (
                        "profiler control rejected outside authenticated profile-active stage"
                    ),
                    "error_type": "BoxSearchError",
                }
            self.last_activity = time.monotonic()
            remaining = _finite_positive_timeout(req.get("remaining_seconds"))
            if remaining is None:
                self.isolated = True
                return {
                    "ok": False,
                    "error": "profile_drain deadline expired",
                    "error_type": "TimeoutError",
                }
            try:
                receipt = self.managed.profile_drain(stage_id, time.monotonic() + remaining)
            except Exception as error:
                self.isolated = True
                return {
                    "ok": False,
                    "error": str(error),
                    "error_type": type(error).__name__,
                }
            return {"ok": True, **receipt}
        if action == "restored":
            self.last_activity = time.monotonic()
            evidence = dict(req.get("evidence") or {})
            try:
                self.managed.restored(evidence)
                self.parent_restored = True
            except Exception as error:
                self.isolated = True
                self.parent_restored = False
                return {
                    "ok": False, "error": str(error), "error_type": type(error).__name__,
                    "evidence": evidence,
                }
            return {"ok": True, "evidence": evidence}
        if action == "settle_round":
            if not self.managed.formal or self.isolated or self.state != "busy":
                return {"ok": False, "error": "Formal Box is not available for settlement"}
            self.last_activity = time.monotonic()
            evidence = dict(req["evidence"])
            try:
                self.managed.settle_round(evidence, keep=req["keep"] is True)
                self.parent_restored = True
                self.binding["parent_revision"] = self.managed.parent_revision
                if "parent_hashes" in self.binding:
                    hashes = {key: self.managed.parent_hashes[key]
                              for key in self.binding["parent_hashes"]}
                    self.binding.update(parent_hashes=hashes,
                                        parent_hash=runtime_manifest_digest(hashes))
            except Exception as error:
                self.isolated = True
                return {"ok": False, "error": str(error), "evidence": evidence}
            return {"ok": True, "evidence": evidence}
        if action == "end_batch":
            self.last_activity = time.monotonic()
            client_ok = req.get("client_cleanup_verified") is True
            self.managed.client_cleanup_verified = (
                self.managed.client_cleanup_verified and client_ok
            )
            transaction_isolated = bool(self.managed.box and self.managed.box.isolated)
            lab_isolated = bool(getattr(getattr(self.managed, "_lab", None), "isolated", False))
            profiler_active = bool(
                getattr(getattr(self.managed, "_lab", None), "profiler_active", False)
            )
            keep_alive = (
                req.get("keep_alive") is True
                and client_ok
                and not self.isolated
                and not transaction_isolated
                and not lab_isolated
                and not profiler_active
                and self.parent_restored
                and self._service_live()
                and (self.managed.formal or self._live_patch_stack() == [])
            )
            if keep_alive:
                self.state = "idle_ready"
                self._busy_lock_path = None
                self.last_activity = time.monotonic()
                return {
                    "ok": True,
                    "state": "idle_ready",
                    "cleanup_verified": True,
                    "service_pid": self.managed.process.pid,
                    "service_pgid": self.managed.owner["process_group_id"],
                    "instance_id": self.managed.start_identity.instance_id,
                    "lease_id": self.managed.start_identity.lease_id,
                    "binding": self.binding,
                    "patch_stack": self.managed.parent_stack,
                }
            self._busy_lock_path = None
            live = self._live_identity_fields()
            verified, domain_empty, error = self._teardown()
            self._should_exit = True
            self._exit_code = 0 if (verified and domain_empty) else 1
            return {
                "ok": True,
                "state": "absent" if (verified and domain_empty) else "unverified_terminal",
                "cleanup_verified": verified and domain_empty,
                "domain_empty": domain_empty,
                "cleanup_error": error,
                "transaction_isolated": transaction_isolated,
                **live,
            }
        if action == "retire":
            expected_instance = req.get("instance_id")
            expected_lease = req.get("lease_id")
            if (
                (expected_instance is not None
                 and expected_instance != self.managed.start_identity.instance_id)
                or (expected_lease is not None
                    and expected_lease != self.managed.start_identity.lease_id)
            ):
                return {
                    "ok": False,
                    "retired": False,
                    "cleanup_verified": False,
                    "domain_empty": False,
                    "error": "resident retire identity mismatch",
                }
            # Manager already holds .session.lock and recorded retiring; never re-lock here.
            verified, domain_empty, error = self._teardown()
            self._should_exit = True
            self._exit_code = 0 if (verified and domain_empty) else 1
            return {
                "ok": True,
                "retired": True,
                "cleanup_verified": verified and domain_empty,
                "domain_empty": domain_empty,
                "cleanup_error": error,
            }
        return {"ok": False, "error": f"unknown resident supervisor action: {action!r}"}

    def serve(self) -> int:
        startup_error_path = self.resident_dir / "supervisor-startup-error.json"
        try:
            with self._lease_scope:
                self._reservation = self._lease_scope.enter_context(
                    self.lease.guard(self.lease_devices[0])
                    if len(self.lease_devices) == 1
                    else self.lease.guard_many(self.lease_devices)
                )
                self.socket_path.unlink(missing_ok=True)
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                        server.bind(str(self.socket_path))
                        os.chmod(self.socket_path, 0o600)
                        server.listen(4)
                        server.settimeout(0.1)
                        while not self._should_exit:
                            try:
                                conn, _ = server.accept()
                            except TimeoutError:
                                if (
                                    self.state == "idle_ready"
                                    and time.monotonic() - self.last_activity >= self.idle_timeout
                                ):
                                    self._idle_retire()
                                elif self.state == "busy":
                                    self._reclaim_abandoned_busy()
                                continue
                            except OSError:
                                continue
                            try:
                                with conn:
                                    conn.settimeout(30.0)
                                    with conn.makefile("rb") as stream:
                                        line = stream.readline(_MAX_RPC_BYTES + 2)
                                    if not line.endswith(b"\n"):
                                        continue
                                    try:
                                        req = json.loads(line[:-1].decode("utf-8"))
                                        reply = self._handle(req)
                                    except Exception as error:
                                        reply = {"ok": False, "error": str(error)}
                                    conn.sendall(
                                        (json.dumps(reply, separators=(",", ":")) + "\n").encode(
                                            "utf-8"
                                        )
                                    )
                            except (OSError, TimeoutError):
                                continue
                finally:
                    live = self._live_identity_fields()
                    has_spawned = (
                        self.managed.process is not None
                        or getattr(getattr(self.managed, "_lab", None), "_process", None)
                        is not None
                        or bool(getattr(getattr(self.managed, "_lab", None), "attempted", None))
                        or getattr(self.managed, "_zygote_campaign", None) is not None
                    )
                    if has_spawned and self._teardown_result is None:
                        _, _, error = self._teardown()
                        try:
                            record = read_owner_record(self.root)
                            if (
                                is_resident_record(record)
                                and record.get("supervisor_nonce") == self.nonce
                            ):
                                _mark_unverified_terminal(
                                    self.root,
                                    _merge_owner_identity(record, **live),
                                    error or "resident supervisor exited unexpectedly",
                                )
                        except OSError:
                            pass
        except LeaseError as error:
            atomic_write_json(
                startup_error_path,
                {"error_type": "LeaseError", "error": str(error), "launch_started": False},
            )
            return 2
        except BaseException as error:
            if (
                self.managed.process is None
                and getattr(getattr(self.managed, "_lab", None), "_process", None) is None
                and not getattr(getattr(self.managed, "_lab", None), "attempted", None)
                and getattr(self.managed, "_zygote_campaign", None) is None
            ):
                atomic_write_json(
                    startup_error_path,
                    {
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "launch_started": False,
                    },
                )
            return 1
        finally:
            self.socket_path.unlink(missing_ok=True)
            shutil.rmtree(self.socket_dir, ignore_errors=True)
        return self._exit_code


class _RemoteProcess:
    """Minimal process handle returned to _attempt.py for a supervisor-owned service."""

    def __init__(self, pid: int, supervisor_socket: str, nonce: str) -> None:
        self.pid = pid
        self._socket = supervisor_socket
        self._nonce = nonce

    def poll(self) -> int | None:
        try:
            os.kill(self.pid, 0)
            return None
        except ProcessLookupError:
            return 1
        except PermissionError:
            return None


class ResidentBoxProxy:
    """ManagedBoxSearch-compatible proxy delegating to an authenticated Resident Supervisor."""

    def __init__(
        self,
        *,
        root: Path,
        resident_dir: Path,
        socket_path: str,
        nonce: str,
        service_id: str,
        instance_id: str,
        lease_id: str,
        service_receipt: Path,
        settings: dict,
        reused: bool,
        service_pid: int | None = None,
        service_pgid: int | None = None,
        plan_python: str = sys.executable,
        evaluation_prefix: list[str] | tuple[str, ...] = (),
        supports_uds_profile: bool = False,
    ) -> None:
        self.root = root
        self.directory = resident_dir
        self._socket = socket_path
        self._nonce = nonce
        self.service_id = service_id
        self.start_identity = type(
            "_Ident", (), {"instance_id": instance_id, "lease_id": lease_id}
        )()
        self.service_receipt = service_receipt
        self.settings = settings
        self.reused = reused
        self.supports_uds_profile = bool(supports_uds_profile)
        self.service_pid = _positive_int(service_pid)
        self.service_pgid = _positive_int(service_pgid)
        self._observed_instance_id = _nonempty_str(instance_id) if reused else None
        self._observed_lease_id = _nonempty_str(lease_id) if reused else None
        self._plan_python = plan_python
        self._evaluation_prefix = list(evaluation_prefix)
        self.loaded_root: Path | None = None
        self.loaded_revision: str | None = None
        self._current_evidence: dict | None = None
        self.client_cleanup_verified = True
        self.cleanup_verified: bool | None = None
        self.cleanup_error: str | None = None
        self._batch_ended = False
        self._final_state = "unverified_terminal"

    def _update_local_identity(self, payload: dict) -> None:
        owner = payload.get("owner") if isinstance(payload.get("owner"), dict) else {}
        pid = (
            _positive_int(payload.get("service_pid"))
            or _positive_int(payload.get("pid"))
            or _positive_int(owner.get("pid"))
        )
        pgid = (
            _positive_int(payload.get("service_pgid"))
            or _positive_int(owner.get("process_group_id"))
        )
        instance_id = _nonempty_str(payload.get("instance_id"))
        lease_id = _nonempty_str(payload.get("lease_id"))
        if pid is not None:
            self.service_pid = pid
        if pgid is not None:
            self.service_pgid = pgid
        if instance_id is not None:
            self._observed_instance_id = instance_id
        if lease_id is not None:
            self._observed_lease_id = lease_id
        if instance_id is not None or lease_id is not None:
            self.start_identity = type(
                "_Ident",
                (),
                {
                    "instance_id": instance_id or self.start_identity.instance_id,
                    "lease_id": lease_id or self.start_identity.lease_id,
                },
            )()

    def _call(self, action: str, timeout: float = 30.0, **fields) -> dict:
        reply = _rpc(self._socket, {"action": action, "nonce": self._nonce, **fields}, timeout)
        if not reply.get("ok"):
            raise BoxSearchError(reply.get("error") or f"resident supervisor {action} failed")
        return reply

    def open(
        self, workspace, argv, environment, expected, pending, end, close_external, evidence,
        *, on_launch_rejected, launch=None, attempt=None,
    ):
        remaining = max(0.5, end - time.monotonic())
        self._current_evidence = evidence
        stop_meta = None
        if pending["role"] == "baseline":
            stop_argv = [*self._evaluation_prefix, *self.settings["commands"]["stop"]]
            values = {
                "python": self._plan_python,
                "protocol": str(self.root / pending.get("protocol_path", "frozen/protocol")),
                "candidate": str(workspace),
                "service_receipt": str(self.service_receipt),
                "result": str(self.directory / "resident-stop-result.json"),
            }
            resolved_stop = [
                arg.replace("{python}", values["python"])
                .replace("{protocol}", values["protocol"])
                .replace("{candidate}", values["candidate"])
                .replace("{service_receipt}", values["service_receipt"])
                .replace("{result}", values["result"])
                for arg in stop_argv
            ]
            stop_meta = {
                "argv": resolved_stop,
                "cwd": str(workspace),
                "env": dict(environment),
                "result_path": values["result"],
            }
        reply = _rpc(
            self._socket,
            {
                "action": "open",
                "nonce": self._nonce,
                "workspace": str(workspace),
                "argv": list(argv),
                "environment": dict(environment),
                "expected": expected,
                "pending": pending,
                **({"attempt_path": attempt[1]} if attempt is not None else {}),
                "remaining_seconds": remaining,
                "stop_meta": stop_meta,
                "launch": launch,
            },
            timeout=remaining + 10.0,
        )
        if isinstance(reply.get("evidence"), dict):
            evidence.clear()
            evidence.update(reply["evidence"])
        if reply.get("launch_rejected"):
            on_launch_rejected()
        self._update_local_identity(reply)
        try:
            _persist_live_owner_identity(
                self.root,
                self._nonce,
                service_pid=self.service_pid,
                service_pgid=self.service_pgid,
                instance_id=self._observed_instance_id,
                lease_id=self._observed_lease_id,
            )
        except OSError:
            if reply.get("ok"):
                raise
        if not reply.get("ok"):
            raise BoxSearchError(reply.get("error") or "resident Box open failed")
        self.loaded_root = Path(reply["loaded_root"])
        self.loaded_revision = reply["loaded_revision"]
        return _RemoteProcess(reply["pid"], self._socket, self._nonce), reply["owner"]

    def begin_stage(self, name, deadline, *, requests=None):
        remaining = max(0.0, deadline - time.monotonic())
        reply = self._call(
            "begin_stage", timeout=remaining + 5.0, name=name,
            remaining_seconds=remaining, requests=requests,
        )
        scope = reply.get("scope")
        return tuple(scope) if scope is not None else None

    def finish_stage(self, scope, document, deadline, definition):
        remaining = max(0.0, deadline - time.monotonic())
        reply = _rpc(
            self._socket,
            {
                "action": "finish_stage",
                "nonce": self._nonce,
                "scope": list(scope) if scope is not None else None,
                "document": document,
                "remaining_seconds": remaining,
                "definition": definition,
            },
            timeout=remaining + 5.0,
        )
        if isinstance(reply.get("definition"), dict):
            definition.clear()
            definition.update(reply["definition"])
        if self._current_evidence is not None and isinstance(reply.get("evidence"), dict):
            self._current_evidence.clear()
            self._current_evidence.update(reply["evidence"])
        if not reply.get("ok"):
            raise BoxSearchError(reply.get("error") or "resident finish_stage failed")

    def _call_profile(
        self, action: str, *, deadline: float, notify_expired: bool = False, **fields
    ) -> dict:
        remaining = deadline - time.monotonic()
        if remaining <= 0 and not notify_expired:
            raise TimeoutError(f"resident {action} deadline expired")
        bounded = max(0.0, remaining)
        reply = _rpc(
            self._socket,
            {
                "action": action,
                "nonce": self._nonce,
                "remaining_seconds": bounded,
                **fields,
            },
            timeout=max(2.0, bounded + 5.0),
        )
        if not reply.get("ok"):
            message = reply.get("error") or f"resident supervisor {action} failed"
            if reply.get("error_type") == "TimeoutError":
                raise TimeoutError(message)
            raise BoxSearchError(message)
        return reply

    def profile_start(
        self, stage_id: str, deadline: float, *, trace_directory: str | None = None
    ) -> dict:
        return self._call_profile(
            "profile_start",
            deadline=deadline,
            stage_id=stage_id,
            trace_directory=trace_directory,
        )

    def profile_stop(self, stage_id: str, deadline: float) -> dict:
        return self._call_profile(
            "profile_stop",
            deadline=deadline,
            notify_expired=True,
            stage_id=stage_id,
        )

    def profile_drain(self, stage_id: str, deadline: float) -> dict:
        return self._call_profile(
            "profile_drain",
            deadline=deadline,
            notify_expired=True,
            stage_id=stage_id,
        )

    def restored(self, evidence):
        reply = _rpc(
            self._socket,
            {"action": "restored", "nonce": self._nonce, "evidence": evidence},
            timeout=max(5.0, self.settings["sampling"]["stage_timeout_seconds"] + 5.0),
        )
        if isinstance(reply.get("evidence"), dict):
            evidence.clear()
            evidence.update(reply["evidence"])
        if not reply.get("ok"):
            raise BoxSearchError(reply.get("error") or "resident restore failed")

    def settle_round(self, evidence, *, keep):
        reply = _rpc(
            self._socket,
            {"action": "settle_round", "nonce": self._nonce, "evidence": evidence, "keep": keep},
            timeout=self.settings["sampling"]["stage_timeout_seconds"] + 5.0,
        )
        if isinstance(reply.get("evidence"), dict):
            evidence.update(reply["evidence"])
        if not reply.get("ok"):
            raise BoxSearchError(reply.get("error") or "resident supervisor settle_round failed")

    def finish_batch(self, *, keep_alive: bool) -> dict:
        if self._batch_ended:
            return {
                "state": self._final_state,
                "cleanup_verified": self.cleanup_verified,
                "cleanup_error": self.cleanup_error,
            }
        self._batch_ended = True
        try:
            reply = self._call(
                "end_batch",
                timeout=max(10.0, self.settings["sampling"]["stage_timeout_seconds"] + 10.0),
                keep_alive=keep_alive,
                client_cleanup_verified=self.client_cleanup_verified,
            )
            self._update_local_identity(reply)
            self._final_state = reply["state"]
            self.cleanup_verified = reply["cleanup_verified"] is True
            self.cleanup_error = reply.get("cleanup_error")
            return reply
        except (OSError, BoxSearchError, ValueError) as error:
            self._final_state = "unverified_terminal"
            self.cleanup_verified = False
            self.cleanup_error = service_io.error_excerpt(str(error) or "resident batch lost")
            return {
                "state": "unverified_terminal",
                "cleanup_verified": False,
                "cleanup_error": self.cleanup_error,
            }


def finish_resident_batch(root, proxy, owner_record, *, keep_alive, require_recovery=False):
    summary = proxy.finish_batch(keep_alive=keep_alive and not require_recovery)
    formal = owner_record.get("binding", {}).get("purpose") == "round"
    if require_recovery or formal and summary.get("transaction_isolated"):
        summary.update(state="unverified_terminal", cleanup_verified=False,
                       cleanup_error="Box round transaction or client cleanup is unverified")
    current_owner = read_owner_record(root)
    base_owner = (
        current_owner
        if (
            is_resident_record(current_owner)
            and current_owner.get("supervisor_nonce")
            == owner_record.get("supervisor_nonce")
        )
        else owner_record
    )
    merged_owner = _merge_owner_identity(
        base_owner,
        service_pid=summary.get("service_pid") or proxy.service_pid,
        service_pgid=summary.get("service_pgid") or proxy.service_pgid,
        instance_id=summary.get("instance_id") or proxy._observed_instance_id,
        lease_id=summary.get("lease_id") or proxy._observed_lease_id,
    )
    if summary["state"] == "idle_ready" and summary["cleanup_verified"]:
        idle_owner = {k: v for k, v in merged_owner.items() if k != "caller_lock_path"}
        write_owner_record(
            root,
            {
                **idle_owner,
                "state": "idle_ready",
                "binding": summary.get("binding", merged_owner["binding"]),
                **({"patch_stack": summary["patch_stack"]}
                   if summary.get("binding", {}).get("purpose") == "round" else {}),
            },
        )
    elif summary["state"] == "absent" and summary["cleanup_verified"]:
        if _wait_supervisor_release(merged_owner, time.monotonic() + 10.0):
            (root / OWNER_RECORD_NAME).unlink(missing_ok=True)
        else:
            summary["state"] = "unverified_terminal"
            summary["cleanup_verified"] = False
            summary["cleanup_error"] = (
                "resident supervisor did not release device lease before timeout"
            )
            write_owner_record(
                root,
                {
                    **merged_owner,
                    "state": "unverified_terminal",
                    "terminal_reason": summary["cleanup_error"],
                },
            )
    else:
        if (
            merged_owner.get("service_pid") is None
            or merged_owner.get("service_pgid") is None
        ):
            try:
                service_owner = _read_service_owner_receipt(root, merged_owner)
            except ValueError:
                service_owner = None
            if isinstance(service_owner, dict):
                merged_owner = _merge_owner_identity(
                    merged_owner,
                    service_pid=service_owner.get("pid"),
                    service_pgid=service_owner.get("process_group_id"),
                )
        write_owner_record(
            root,
            {
                **merged_owner,
                "state": "unverified_terminal",
                "terminal_reason": (
                    summary.get("cleanup_error")
                    or "resident batch cleanup unverified"
                ),
            },
        )
    return summary


def resident_binding(
    root: Path,
    plan: dict,
    parent: dict,
    selected_spec: BoxSearchProfile | CompoundBoxSearchProfile | LocalBoxSearchSpec,
) -> dict:
    if isinstance(selected_spec, RuntimeBoxRoundAdapter):
        # Dynamic manifests are verified by the resident at each activation.
        modules = {}
    elif selected_spec.is_compound:
        timeout = plan["evaluation_settings"]["sampling"]["stage_timeout_seconds"]
        hashes = {}
        for module in selected_spec.runtime_modules:
            source = subprocess.check_output([
                "git", "--no-replace-objects", "-C", parent["source_repo"], "cat-file", "blob",
                f"{parent['revision']}:{module.module_path}",
            ], timeout=timeout)
            hashes.update(dict.fromkeys(module.keys, source_hash(decode_module_source(source))))
        modules = {
            "parent_hashes": dict(sorted(hashes.items())),
            "parent_hash": runtime_manifest_digest(hashes),
        }
    else:
        modules = {"module": selected_spec.module, "module_path": selected_spec.module_path}
    return {
        "session_root": str(root.resolve()),
        "protocol_digest": selected_spec.protocol_digest,
        "conditions_digest": selected_spec.conditions_digest,
        "reference_epoch": parent["reference_epoch"],
        "parent_revision": parent["revision"],
        "enrollment_mode": selected_spec.enrollment_mode,
        "profile_registration": selected_spec.registration,
        **({"tensor_parallel_devices": list(selected_spec.lease_devices)}
           if isinstance(selected_spec, PackagedGraphAdapter) else {}),
        **modules,
    }


def _reap_child_nonblocking(pid: int) -> None:
    waitpid = getattr(os, "waitpid", None)
    wnohang = getattr(os, "WNOHANG", None)
    if waitpid is None or wnohang is None or pid == os.getpid():
        return
    try:
        waitpid(pid, wnohang)
    except OSError:
        pass


def _wait_supervisor_release(record: dict, deadline: float) -> bool:
    sup_pid = _positive_int(record.get("supervisor_pid"))
    lease_dir_raw = _nonempty_str(record.get("lease_dir"))
    devices = _record_lease_devices(record)
    if lease_dir_raw is None or not devices:
        return False
    lease_dir = Path(lease_dir_raw)
    try:
        if lease_dir.is_symlink() or not lease_dir.is_dir():
            return False
    except OSError:
        return False
    lease = DeviceLease(lease_dir)
    while True:
        if sup_pid is not None:
            _reap_child_nonblocking(sup_pid)
        try:
            with ExitStack() as acquired:
                for dev in sorted(devices):
                    acquired.enter_context(lease.acquire(dev))
                if sup_pid is not None:
                    _reap_child_nonblocking(sup_pid)
                return True
        except LeaseError:
            pass
        except OSError:
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def retire_resident_box(root: Path, *, timeout: float = 20.0) -> bool:
    """Synchronously retire an idle_ready resident Box under the caller's session lock.

    Returns True if no owner record remains (absent or verified retirement).
    Returns False (and records ``unverified_terminal``) if retirement cannot be proven.
    """
    owner_path = root / OWNER_RECORD_NAME
    record = read_owner_record(root)
    if record is None:
        return True
    if not is_resident_record(record):
        return False
    state = record.get("state")
    if state != "idle_ready":
        if state != "unverified_terminal":
            _mark_unverified_terminal(
                root, record, f"resident owner found in non-idle state {state!r}"
            )
        return False
    deadline = time.monotonic() + max(0.1, timeout)
    write_owner_record(root, {**record, "state": "retiring"})
    try:
        reply = _rpc(
            record["supervisor_socket"],
            {
                "action": "retire",
                "nonce": record["supervisor_nonce"],
                "instance_id": record.get("instance_id"),
                "lease_id": record.get("lease_id"),
            },
            timeout=max(0.1, deadline - time.monotonic()),
        )
    except (OSError, BoxSearchError, ValueError, KeyError) as error:
        _mark_unverified_terminal(root, record, f"resident supervisor unreachable: {error}")
        return False
    if (
        reply.get("ok")
        and reply.get("cleanup_verified") is True
        and reply.get("domain_empty") is True
    ):
        if not _wait_supervisor_release(record, deadline):
            _mark_unverified_terminal(
                root,
                record,
                "resident supervisor did not release device lease before timeout",
            )
            return False
        owner_path.unlink(missing_ok=True)
        return True
    reason = reply.get("cleanup_error") or reply.get("error") or "resident domain_empty unverified"
    _mark_unverified_terminal(root, record, reason)
    return False


def _pid_is_alive(pid: object) -> bool:
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        state = stat_text.rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state not in ("Z", "X")


def reconcile_resident_cleanup(root: Path, cleanup_receipt: Path) -> dict | None:
    """Verify a resource-owner cleanup proof bound to instance_id/lease_id for session recover.

    Caller MUST hold ``_locked(root)``. Never relaxes non-recover actions. Returns None when no
    resident owner record needs reconciliation; raises ValueError on any missing, mismatched, or
    unverified proof while leaving ``service-search-owner.json`` and device quarantine intact.
    """
    from .. import process_group_empty

    record = read_owner_record(root)
    if record is None or not is_resident_record(record):
        session_zygote_owner = root / "zygote" / "campaign-owner.json"
        if not session_zygote_owner.exists() and not session_zygote_owner.is_symlink():
            return None
        if record is None and not session_zygote_cleanup_pending(root, allow_active=False):
            zproof = _verify_zygote_dir_cleanup(
                root / "zygote", None, process_group_empty=process_group_empty,
            )
            if zproof is None:
                return None
            owner_device = zproof.get("device_id")
            owner_lease_dir = zproof.get("lease_dir")
            if owner_device is not None and owner_lease_dir is not None:
                owner_lease_path = Path(owner_lease_dir)
                try:
                    valid_lease_dir = (
                        not owner_lease_path.is_symlink() and owner_lease_path.is_dir()
                    )
                except OSError:
                    valid_lease_dir = False
                if valid_lease_dir:
                    owner_lease = DeviceLease(owner_lease_path)
                    try:
                        with owner_lease.acquire(owner_device):
                            marker = owner_lease._marker(owner_device)
                            if not marker.exists() and not marker.is_symlink():
                                return None
                    except LeaseError as error:
                        if str(error).startswith("device busy:"):
                            raise ValueError(
                                "Recorded resident device lease is still held"
                            ) from error
        receipt_path = Path(cleanup_receipt)
        proof = _read_bounded_json_object(receipt_path, "Resident cleanup receipt")
        if proof is None:
            raise ValueError("Resident cleanup receipt must be a regular JSON file")
        if (
            proof.get("schema_version") != 1
            or proof.get("status") != "completed"
            or proof.get("domain_empty") is not True
        ):
            raise ValueError("Resident cleanup receipt does not confirm domain_empty cleanup")
        expected_device = _nonempty_str(proof.get("device"))
        if expected_device is None:
            raise ValueError("Resident cleanup receipt mismatch for device")
        zproof = _verify_zygote_dir_cleanup(
            root / "zygote", expected_device, process_group_empty=process_group_empty,
        )
        if zproof is None:
            return None
        lease_dir_raw = zproof.get("lease_dir") or _nonempty_str(proof.get("lease_dir"))
        if lease_dir_raw is None or proof.get("lease_dir") != lease_dir_raw:
            raise ValueError("Resident cleanup receipt mismatch for lease_dir")
        lease_dir = Path(lease_dir_raw)
        lease = DeviceLease(lease_dir)
        try:
            with file_lock(lease_dir / expected_device):
                lease._marker(expected_device).unlink(missing_ok=True)
        except BlockingIOError as error:
            raise ValueError("Recorded resident device lease is still held") from error
        return {
            "device": expected_device,
            "domain_empty": True,
            "quarantine_cleared": True,
            "zygote_cleanup_verified": True,
            "zygote_campaign_id": zproof["campaign_id"],
        }
    if record.get("state") == "idle_ready":
        return None
    receipt_path = Path(cleanup_receipt)
    try:
        receipt_stat = receipt_path.lstat()
    except OSError as error:
        raise ValueError("Resident cleanup receipt must be a regular JSON file") from error
    if not stat.S_ISREG(receipt_stat.st_mode):
        raise ValueError("Resident cleanup receipt must be a regular JSON file")
    if receipt_stat.st_size > service_io.JSON_SIZE_LIMIT:
        raise ValueError("Resident cleanup receipt exceeds size limit")
    try:
        proof = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError("Resident cleanup receipt is unreadable") from error
    if not isinstance(proof, dict):
        raise ValueError("Resident cleanup receipt must be a JSON object")
    if (
        proof.get("schema_version") != 1
        or proof.get("status") != "completed"
        or proof.get("domain_empty") is not True
    ):
        raise ValueError("Resident cleanup receipt does not confirm domain_empty cleanup")
    for field in ("lease_id", "service_id", "device", "lease_dir"):
        expected = record.get(field)
        actual = proof.get(field)
        if not isinstance(expected, str) or not expected or actual != expected:
            raise ValueError(f"Resident cleanup receipt mismatch for {field}")
    recorded_instance = record.get("instance_id")
    if isinstance(recorded_instance, str) and recorded_instance:
        if proof.get("instance_id") != recorded_instance:
            raise ValueError("Resident cleanup receipt mismatch for instance_id")
    else:
        recorded_startup = record.get("startup_id")
        if (
            not isinstance(recorded_startup, str)
            or not recorded_startup
            or proof.get("startup_id") != recorded_startup
            or proof.get("instance_id") is not None
            or proof.get("startup_incomplete") is not True
        ):
            raise ValueError("Resident cleanup receipt mismatch for startup_id")
    lease_devices = _record_lease_devices(record)
    if lease_devices is None:
        raise ValueError("Recorded resident lease_devices is invalid")
    if "lease_devices" in record and proof.get("lease_devices") != list(lease_devices):
        raise ValueError("Resident cleanup receipt mismatch for lease_devices")
    physical = tuple(record["device"].split(","))
    indices = lease_devices[len(physical):]
    local_group = (
        record.get("enrollment_mode") == service_io.LOCAL_BOX_ROUND
        and lease_devices[:len(physical)] == physical
        and (not indices or len(indices) == len(physical) and all(i.isdecimal() for i in indices))
    )
    packaged_group = (
        record.get("enrollment_mode") == ENROLLMENT_QUALIFIED_RESULT
        and record.get("binding", {}).get("tensor_parallel_devices") == list(lease_devices)
        and record.get("device") == lease_devices[0]
    )
    if "pd_devices" in record or (len(lease_devices) > 1 and not (local_group or packaged_group)):
        pd_devices = _record_pd_devices(record, lease_devices)
        if pd_devices is None:
            raise ValueError("Recorded resident pd_devices is invalid")
        service_owners = _verify_pd_service_owners(root, record, proof, pd_devices)
    else:
        service_owners = _read_all_service_owner_receipts(root, record)
    pids: list[int] = []
    pgids: list[int] = []
    for source, pid_keys, pgid_keys in (
        (record, ("service_pid", "supervisor_pid"), ("service_pgid", "supervisor_pgid")),
        *((owner, ("pid",), ("process_group_id",)) for owner in service_owners),
    ):
        if source is None:
            continue
        for key in pid_keys:
            raw = source.get(key)
            if raw is None:
                continue
            pid = _positive_int(raw)
            if pid is None:
                raise ValueError(f"Recorded resident process identity is invalid for {key}")
            if pid not in pids:
                pids.append(pid)
        for key in pgid_keys:
            raw = source.get(key)
            if raw is None:
                continue
            pgid = _positive_int(raw)
            if pgid is None:
                raise ValueError(f"Recorded resident process domain is invalid for {key}")
            if pgid not in pgids:
                pgids.append(pgid)
    for pid in pids:
        if _pid_is_alive(pid):
            raise ValueError("Recorded resident process is still live")
    for pgid in pgids:
        if process_group_empty(pgid) is not True:
            raise ValueError("Recorded resident process domain is still live or unobservable")

    zygote_proof = _verify_resident_zygote_cleanup(
        root, record, process_group_empty=process_group_empty,
    )

    lease_dir = Path(record["lease_dir"])
    device = record["device"]
    lease = DeviceLease(lease_dir)
    try:
        with ExitStack() as locks:
            for dev in sorted(lease_devices):
                locks.enter_context(file_lock(lease_dir / dev))
            for dev in sorted(lease_devices):
                lease._marker(dev).unlink(missing_ok=True)
            (root / OWNER_RECORD_NAME).unlink(missing_ok=True)
    except BlockingIOError as error:
        raise ValueError("Recorded resident device lease is still held") from error
    return {
        "instance_id": record.get("instance_id"),
        "startup_id": record.get("startup_id"),
        "lease_id": record["lease_id"],
        "service_id": record["service_id"],
        "device": device,
        **({"lease_devices": list(lease_devices)} if "lease_devices" in record else {}),
        "domain_empty": True,
        "quarantine_cleared": True,
        **(
            {
                "zygote_cleanup_verified": True,
                "zygote_campaign_id": zygote_proof["campaign_id"],
            }
            if zygote_proof is not None
            else {}
        ),
    }


def verify_and_acquire_resident(
    root: Path,
    plan: dict,
    parent: dict,
    selected_spec: BoxSearchProfile | CompoundBoxSearchProfile | LocalBoxSearchSpec,
    lease: DeviceLease,
    *,
    idle_timeout_seconds: float,
    formal: bool = False,
    replace_drifted: bool = True,
    caller_lock_path: str | None = None,
) -> tuple[ResidentBoxProxy | None, dict]:
    """Verify an existing idle_ready resident Box or spawn a new Resident Supervisor.

    Caller MUST hold ``_locked(root)``. Never falls back to cold start when an existing
    resident record is ``unverified_terminal`` or fails identity/retirement verification.
    A caller allowing only reuse of the existing domain receives its retired record on drift.
    """
    _, rel_caller_lock = resolve_caller_lock_path(root, caller_lock_path)
    expected_binding = resident_binding(root, plan, parent, selected_spec)
    if formal:
        expected_binding["purpose"] = "round"
    is_pd = (
        isinstance(getattr(selected_spec, "native_serve", None), dict)
        and "pd" in selected_spec.native_serve
    )
    expected_lease_devices = _spec_lease_devices(selected_spec)
    expected_pd_devices = None
    expected_pd_kv_ports = None
    if is_pd:
        from .pd_search import pd_devices_map

        pd_plan = selected_spec.native_serve["pd"]
        expected_pd_devices = pd_devices_map(pd_plan)
        expected_pd_kv_ports = {
            side: int(pd_plan[side]["kv_port"])
            for side in ("prefill", "decode")
            if isinstance(pd_plan.get(side), dict) and type(pd_plan[side].get("kv_port")) is int
        }
    record = read_owner_record(root)
    if record is not None:
        if not is_resident_record(record):
            raise BoxSearchError("unverified non-resident service-search-owner.json blocks search")
        if record.get("state") != "idle_ready":
            if record.get("state") != "unverified_terminal":
                _mark_unverified_terminal(
                    root, record, f"resident owner found in state {record.get('state')!r}"
                )
            raise BoxSearchError("resident Box cleanup is unverified_terminal")
        # Verify lease namespace and device match BEFORE acquiring on the supervisor.
        if (
            record.get("lease_dir") != str(lease.directory.resolve())
            or record.get("device") != selected_spec.device
            or _record_lease_devices(record) != expected_lease_devices
            or (is_pd and record.get("pd_devices") != expected_pd_devices)
        ):
            _mark_unverified_terminal(
                root, record, "resident supervisor lease namespace or device mismatch"
            )
            raise BoxSearchError("resident Box identity mismatch (unverified_terminal)")
        # Atomically verify live supervisor identity and acquire idle_ready -> busy in one RPC.
        try:
            verified = _rpc(
                record["supervisor_socket"],
                {
                    "action": "verify_and_acquire",
                    "nonce": record["supervisor_nonce"],
                    "instance_id": record.get("instance_id"),
                    "lease_id": record.get("lease_id"),
                    "service_pid": record.get("service_pid"),
                    "service_pgid": record.get("service_pgid"),
                    "patch_stack": record.get("patch_stack", []),
                    "expected_binding": expected_binding,
                    "caller_lock_path": rel_caller_lock,
                },
                timeout=10.0,
            )
        except (OSError, BoxSearchError, ValueError, KeyError) as error:
            _mark_unverified_terminal(
                root, record, f"resident supervisor verification failed: {error}"
            )
            raise BoxSearchError(
                "resident supervisor is unreachable (unverified_terminal)"
            ) from error

        identity_ok = (
            verified.get("ok") is True
            and verified.get("identity_ok") is True
            and verified.get("nonce") == record.get("supervisor_nonce")
            and verified.get("service_live") is True
            and verified.get("service_pid") == record.get("service_pid")
            and verified.get("service_pgid") == record.get("service_pgid")
            and verified.get("instance_id") == record.get("instance_id")
            and verified.get("lease_id") == record.get("lease_id")
            and verified.get("parent_restored") is True
            and verified.get("patch_stack") == record.get("patch_stack", [])
            and verified.get("binding") == record.get("binding")
            and verified.get("isolated") is False
            and record.get("lease_dir") == str(lease.directory.resolve())
            and record.get("device") == selected_spec.device
            and _record_lease_devices(record) == expected_lease_devices
        )
        if not identity_ok:
            _mark_unverified_terminal(
                root, record, "resident supervisor identity or parent restoration mismatch"
            )
            raise BoxSearchError("resident Box identity mismatch (unverified_terminal)")

        if verified.get("acquired") is True and verified.get("binding") == expected_binding:
            busy_record = {
                **record,
                "state": "busy",
                "caller_lock_path": rel_caller_lock,
            }
            write_owner_record(root, busy_record)
            proxy = ResidentBoxProxy(
                root=root,
                resident_dir=root / record["path"],
                socket_path=record["supervisor_socket"],
                nonce=record["supervisor_nonce"],
                service_id=record["service_id"],
                instance_id=record["instance_id"],
                lease_id=record["lease_id"],
                service_receipt=Path(verified["service_receipt"]),
                settings=plan["evaluation_settings"],
                reused=True,
                service_pid=record.get("service_pid"),
                service_pgid=record.get("service_pgid"),
                plan_python=plan["python"],
                evaluation_prefix=plan["evaluation_prefix"],
                supports_uds_profile=(
                    selected_spec.native_serve is not None
                    and (not is_pd or isinstance(selected_spec, PackagedPDGraphAdapter))
                ),
            )
            return proxy, busy_record

        # Identity is healthy but binding drifted (e.g. reference_epoch or parent changed):
        # MUST prove verified retirement (domain_empty) before starting a fresh resident service.
        if not retire_resident_box(root):
            raise BoxSearchError(
                "resident Box drifted and retirement could not be verified (unverified_terminal)"
            )
        if not replace_drifted:
            return None, record

    # Spawn a fresh Resident Supervisor owning DeviceLease + process domain.
    resident_rel = "search/resident-" + uuid4().hex
    resident_dir = service_io.safe_path(root, resident_rel)
    resident_dir.mkdir(parents=True)
    socket_dir = Path(tempfile.mkdtemp(prefix="bx-res-"))
    socket_path = socket_dir / "sup.sock"
    nonce = uuid4().hex
    service_id = uuid4().hex
    lease_id = uuid4().hex
    startup_id = uuid4().hex
    bootstrap_path = resident_dir / "supervisor-bootstrap.json"
    if isinstance(selected_spec, PackagedPDGraphAdapter):
        spec_kind = "packaged_pd_graph"
    elif isinstance(selected_spec, PackagedGraphAdapter):
        spec_kind = "packaged_graph"
    elif isinstance(selected_spec, RuntimeBoxRoundAdapter):
        spec_kind = "runtime_adapter"
    elif isinstance(selected_spec, LocalBoxSearchSpec):
        spec_kind = "local"
    else:
        spec_kind = "compound_profile" if selected_spec.is_compound else "profile"
    lease_meta = {}
    if is_pd or len(expected_lease_devices) > 1:
        lease_meta["lease_devices"] = list(expected_lease_devices)
    if is_pd:
        lease_meta["pd_devices"] = expected_pd_devices
        if expected_pd_kv_ports:
            lease_meta["pd_kv_ports"] = expected_pd_kv_ports
    atomic_write_json(
        bootstrap_path,
        {
            "root": str(root.resolve()),
            "resident_dir": str(resident_dir),
            "socket_path": str(socket_path),
            "nonce": nonce,
            "lease_dir": str(lease.directory.resolve()),
            "device": selected_spec.device,
            **lease_meta,
            "spec_kind": spec_kind,
            "spec_dict": asdict(selected_spec),
            "settings": plan["evaluation_settings"],
            "idle_timeout_seconds": idle_timeout_seconds,
            "binding": expected_binding,
            "service_id": service_id,
            "lease_id": lease_id,
            "startup_id": startup_id,
        },
    )
    owner_record = {
        "schema_version": RESIDENT_SCHEMA_VERSION,
        "mode": RESIDENT_MODE,
        "state": "starting",
        "path": resident_rel,
        "started_at": time.time(),
        "idle_timeout_seconds": idle_timeout_seconds,
        "supervisor_nonce": nonce,
        "supervisor_socket": str(socket_path),
        "service_id": service_id,
        "lease_id": lease_id,
        "startup_id": startup_id,
        "lease_dir": str(lease.directory.resolve()),
        "device": selected_spec.device,
        **lease_meta,
        "enrollment_mode": selected_spec.enrollment_mode,
        "profile_registration": selected_spec.registration,
        "binding": expected_binding,
    }
    write_owner_record(root, owner_record)

    from .. import runtime_environment

    stderr_log = (resident_dir / "supervisor-stderr.log").open("wb")
    try:
        proc = subprocess.Popen(
            [
                sys.executable, "-m",
                "inferrsi.harness.executor.serving.box_resident", str(bootstrap_path),
            ],
            cwd=str(root),
            env=runtime_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_log,
            start_new_session=True,
        )
    finally:
        stderr_log.close()

    if getattr(proc, "pid", None):
        owner_record = {
            **owner_record,
            "supervisor_pid": int(proc.pid),
            "supervisor_pgid": int(proc.pid),
        }
        write_owner_record(root, owner_record)

    startup_error_path = resident_dir / "supervisor-startup-error.json"
    deadline = time.monotonic() + 15.0
    ping = None
    while time.monotonic() < deadline:
        if socket_path.is_socket():
            try:
                ping = _rpc(socket_path, {"action": "ping", "nonce": nonce}, timeout=2.0)
                if ping.get("ok"):
                    break
            except (OSError, BoxSearchError, ValueError):
                pass
        if proc.poll() is not None:
            break
        time.sleep(0.02)

    if not ping or not ping.get("ok"):
        if startup_error_path.is_file():
            err = service_io.read(startup_error_path)
            if err.get("launch_started") is False:
                (root / OWNER_RECORD_NAME).unlink(missing_ok=True)
                shutil.rmtree(socket_dir, ignore_errors=True)
                if err.get("error_type") == "LeaseError":
                    raise LeaseError(err["error"])
                raise BoxSearchError(err["error"])
        _mark_unverified_terminal(root, owner_record, "resident supervisor failed to start")
        raise BoxSearchError("resident supervisor failed to start (unverified_terminal)")

    begin = _rpc(
        socket_path,
        {"action": "begin_batch", "nonce": nonce, "caller_lock_path": rel_caller_lock},
        timeout=5.0,
    )
    if not begin.get("ok"):
        _mark_unverified_terminal(root, owner_record, begin.get("error") or "begin_batch failed")
        raise BoxSearchError("resident supervisor failed to enter busy state")

    busy_record = {
        **owner_record,
        "state": "busy",
        "caller_lock_path": rel_caller_lock,
        "supervisor_pid": ping["supervisor_pid"],
        "supervisor_pgid": ping["supervisor_pgid"],
        "instance_id": ping["instance_id"],
        "lease_id": ping["lease_id"],
    }
    write_owner_record(root, busy_record)
    proxy = ResidentBoxProxy(
        root=root,
        resident_dir=resident_dir,
        socket_path=str(socket_path),
        nonce=nonce,
        service_id=service_id,
        instance_id=ping["instance_id"],
        lease_id=ping["lease_id"],
        service_receipt=resident_dir / "service-endpoint.json",
        settings=plan["evaluation_settings"],
        reused=False,
        plan_python=plan["python"],
        evaluation_prefix=plan["evaluation_prefix"],
        supports_uds_profile=(
            selected_spec.native_serve is not None
            and (not is_pd or isinstance(selected_spec, PackagedPDGraphAdapter))
        ),
    )
    return proxy, busy_record


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: box_resident <bootstrap.json>", file=sys.stderr)
        return 2
    bootstrap = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    return _ResidentSupervisor(bootstrap).serve()


if __name__ == "__main__":
    raise SystemExit(main())
