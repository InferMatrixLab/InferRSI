"""Host-local device leases. The key is the caller's device identity, not a CUDA probe."""

import errno
import json
import os
import stat
import tempfile
import time
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from pathlib import Path, PureWindowsPath

from ..records.artifact_primitives import file_lock
from ..records.atomic_json import (
    REPLACE_ATTEMPTS,
    REPLACE_DELAY_SECONDS,
    durable_write_json,
    sync_directory,
)

BOX_LEASE_DIR_ENV = "INFERRSI_BOX_LEASE_DIR"
_OWNER_RECORD_LIMIT = 4096  # Only a schema, attempt id and binding digest.
_QUARANTINE_SUFFIX = ".quarantined"


def _validate_lease_dir(path: Path, label: str) -> Path:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"{label} must name a non-symlink directory")
    return path.resolve()


def resolve_box_lease_dir(
    explicit: Path | None = None, *, require_env: bool = True,
) -> Path:
    """Resolve the shared host-local Box DeviceLease root.

    When ``INFERRSI_BOX_LEASE_DIR`` is set by the managed host environment, all CLI
    and typed-session callers share that namespace; any explicit directory must match
    it exactly rather than opening a parallel lock/quarantine root. When
    ``require_env`` is true (CLI entry), an unset ``INFERRSI_BOX_LEASE_DIR`` fails
    closed so the CLI cannot create an unshared lease namespace.
    """
    env_raw = os.environ.get(BOX_LEASE_DIR_ENV)
    if env_raw is not None:
        if not env_raw.strip():
            raise ValueError(f"{BOX_LEASE_DIR_ENV} must name an absolute non-symlink directory")
        env_path = Path(env_raw)
        if not env_path.is_absolute():
            raise ValueError(f"{BOX_LEASE_DIR_ENV} must be an absolute path")
        env_root = _validate_lease_dir(env_path, BOX_LEASE_DIR_ENV)
        if explicit is not None:
            explicit_root = _validate_lease_dir(explicit, "--box-lease-dir")
            if explicit_root != env_root:
                raise ValueError(f"Box lease directory does not match {BOX_LEASE_DIR_ENV}")
        return env_root
    if require_env:
        raise ValueError(
            f"CLI Box search requires {BOX_LEASE_DIR_ENV} to bind the shared host lease root"
        )
    if explicit is None:
        raise ValueError(f"Box search requires a DeviceLease or {BOX_LEASE_DIR_ENV}")
    return _validate_lease_dir(explicit, "--box-lease-dir")


class LeaseError(RuntimeError):
    """The device identity cannot be used for a lease."""


def _reserved_windows_name(device_id: str) -> bool:
    is_reserved = getattr(os.path, "isreserved", None)
    if is_reserved is not None:
        return is_reserved(device_id)
    return PureWindowsPath(device_id).is_reserved()


def _validate_device_id(device_id: str) -> None:
    if (
        not isinstance(device_id, str)
        or device_id in {"", ".", ".."}
        or any(char in device_id for char in "/\\\0")
        or any(ord(char) < 32 or ord(char) == 127 for char in device_id)
    ):
        raise LeaseError("device identity must be a single path segment")
    if device_id.lower().endswith(_QUARANTINE_SUFFIX):
        raise LeaseError("device identity must not use the reserved quarantine suffix")
    if os.name == "nt" and (
        device_id.endswith((".", " "))
        or any(char in '<>:"|?*' for char in device_id)
        or _reserved_windows_name(device_id)
    ):
        raise LeaseError("device identity must be a valid Windows path segment")


def _lstat_path(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _ensure_not_unsafe_path(path: Path, *, kind: str, device_id: str) -> os.stat_result | None:
    info = _lstat_path(path)
    if info is None:
        return None
    if stat.S_ISLNK(info.st_mode):
        raise LeaseError(f"device {kind} must not be a symlink: {device_id}")
    if not stat.S_ISREG(info.st_mode):
        raise LeaseError(f"device {kind} must be a regular file: {device_id}")
    return info


def _atomic_write_text(path: Path, payload: str) -> None:
    temporary: Path | None = None
    try:
        staged = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        )
        temporary = Path(staged.name)
        with staged as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                temporary.replace(path)
                temporary = None
                break
            except PermissionError:
                if attempt + 1 == REPLACE_ATTEMPTS:
                    raise
                time.sleep(REPLACE_DELAY_SECONDS)
        sync_directory(path.parent)
    except BaseException:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()
        raise


def _owned_by(marker: Path, owner: dict) -> bool:
    try:
        info = _lstat_path(marker)
        if info is None or stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return False
        if hasattr(os, "O_NOFOLLOW"):
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            try:
                fd = os.open(marker, flags)
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ELOOP, errno.EISDIR, errno.ENXIO):
                    return False
                raise
            try:
                fd_info = os.fstat(fd)
                if not stat.S_ISREG(fd_info.st_mode) or fd_info.st_size > _OWNER_RECORD_LIMIT:
                    return False
                with os.fdopen(fd, "r", encoding="utf-8") as stream:
                    fd = -1
                    return json.loads(stream.read()) == owner
            finally:
                if fd >= 0:
                    os.close(fd)
        if info.st_size > _OWNER_RECORD_LIMIT:
            return False
        return json.loads(marker.read_text(encoding="utf-8")) == owner
    except (FileNotFoundError, ValueError, RecursionError):
        # Includes ordinary, unowned quarantine reasons.
        return False


class _Held:
    def __init__(self, lock: AbstractContextManager[None], marker: Path, device_id: str) -> None:
        self._lock = lock
        self._marker = marker
        self._device_id = device_id
        self._owner = None
        self._guarded = False
        self.directory = marker.parent

    def protect(self, owner: dict) -> None:
        """Persist the attempt before launch. Exiting the lock does not remove it."""
        _ensure_not_unsafe_path(self._marker, kind="quarantine marker", device_id=self._device_id)
        durable_write_json(self._marker, owner, exclusive=True)
        self._owner = owner

    def bind_launch(self, launches: dict) -> None:
        """Bind the launch journal without changing the reservation identity."""
        if not self._guarded or not _owned_by(self._marker, self._owner):
            raise LeaseError("device quarantine owner changed")
        owner = {**self._owner, "launches": launches}
        durable_write_json(self._marker, owner)
        self._owner = owner

    @contextmanager
    def guard(self, device_id: str):
        """Require a separate native cleanup proof for each launch under this lock."""
        if (device_id != self._device_id or self._owner is None or self._guarded
                or not _owned_by(self._marker, self._owner)):
            raise LeaseError("device reservation does not match the launch")
        self._guarded = True
        proof = _CleanupProof()
        yield proof
        if not proof.verified:
            raise LeaseError("Control cleanup unconfirmed")
        self._guarded = False

    def confirm_cleanup(self, owner: dict) -> None:
        if self._guarded or not _owned_by(self._marker, owner):
            raise LeaseError("device quarantine owner changed")
        self._marker.unlink()
        sync_directory(self._marker.parent)

    def release(self) -> None:
        self._owner = None
        self._lock.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class _CleanupProof:
    verified = False

    def confirm_cleanup(self):
        self.verified = True


class DeviceLease:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        if self.directory.is_symlink() or (
            self.directory.exists() and not self.directory.is_dir()
        ):
            raise LeaseError("device lease directory must be a non-symlink directory")
        self.directory.mkdir(parents=True, exist_ok=True)

    def _ensure_safe_directory(self) -> None:
        info = _lstat_path(self.directory)
        if info is None or stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise LeaseError("device lease directory must be a non-symlink directory")

    def _lock(self, device_id: str) -> _Held:
        _validate_device_id(device_id)
        self._ensure_safe_directory()
        lock_path = self.directory / device_id
        _ensure_not_unsafe_path(lock_path, kind="lock", device_id=device_id)
        if hasattr(os, "O_NOFOLLOW"):
            flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            try:
                fd = os.open(lock_path, flags, 0o600)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENXIO):
                    raise LeaseError(
                        f"device lock must be a regular non-symlink file: {device_id}"
                    ) from exc
                raise
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise LeaseError(f"device lock must be a regular file: {device_id}")
            finally:
                os.close(fd)
        lock = file_lock(lock_path)
        try:
            lock.__enter__()
        except BlockingIOError:
            raise LeaseError(f"device busy: {device_id}") from None
        try:
            _ensure_not_unsafe_path(lock_path, kind="lock", device_id=device_id)
        except BaseException:
            lock.__exit__(None, None, None)
            raise
        return _Held(lock, self._marker(device_id), device_id)

    def acquire(self, device_id: str) -> _Held:
        held = self._lock(device_id)
        try:
            marker = self._marker(device_id)
            if (
                _ensure_not_unsafe_path(marker, kind="quarantine marker", device_id=device_id)
                is not None
            ):
                raise LeaseError(f"device quarantined: {device_id}")
        except BaseException:
            held.release()
            raise
        return held

    def protected_by(self, device_id: str, owner: dict) -> bool:
        """A read-only hint for retries. Recovery rechecks it under the device lock."""
        _validate_device_id(device_id)
        return _owned_by(self._marker(device_id), owner)

    @contextmanager
    def recover(self, device_id: str, owner: dict):
        """Only the original attempt may commit recovery under the device lock."""
        with self._lock(device_id) as held:
            if not self.protected_by(device_id, owner):
                raise LeaseError(f"device quarantine does not match the attempt: {device_id}")
            yield
            held.confirm_cleanup(owner)

    @contextmanager
    def reserve_many(self, device_ids, owner):
        """Keep the owner's protection until the entire group exits cleanly."""
        with ExitStack() as locks:
            fresh = []
            recovered = False
            for device in sorted(device_ids):
                if self.protected_by(device, owner):
                    locks.enter_context(self.recover(device, owner))
                    recovered = True
                else:
                    fresh.append(locks.enter_context(self.acquire(device)))
            for lock in fresh:
                lock.protect(owner)
            yield recovered
            for lock in fresh:
                lock.confirm_cleanup(owner)

    @contextmanager
    def guard(self, device_id: str):
        """Keep a recovery marker until the owner can prove its resource domain is empty."""
        with self.guard_many((device_id,)) as proof:
            yield proof

    @contextmanager
    def guard_many(self, device_ids):
        """Take the entire disjoint set before marking any member as in use."""
        devices = tuple(device_ids)
        if not devices or len(devices) != len(set(devices)):
            raise LeaseError("empty or overlapping device lease")
        for device_id in devices:
            _validate_device_id(device_id)
        with ExitStack() as locks:
            for device_id in sorted(devices):
                locks.enter_context(self.acquire(device_id))
            for device_id in devices:
                self.quarantine(device_id, "managed service cleanup remains unverified")
            proof = _CleanupProof()
            try:
                yield proof
            finally:
                if proof.verified:
                    markers = []
                    for device_id in devices:
                        marker = self._marker(device_id)
                        info = _ensure_not_unsafe_path(
                            marker, kind="quarantine marker", device_id=device_id
                        )
                        if info is None:
                            raise LeaseError(f"device quarantine marker missing: {device_id}")
                        markers.append(marker)
                    for marker in markers:
                        marker.unlink()
                    sync_directory(self.directory)

    def quarantine(self, device_id: str, reason: str) -> None:
        """Refuse every later acquire of ``device_id`` until the marker file is removed.

        Call it while holding the lease, so no acquire can slip in before the marker.
        """
        _validate_device_id(device_id)
        self._ensure_safe_directory()
        marker = self._marker(device_id)
        _ensure_not_unsafe_path(marker, kind="quarantine marker", device_id=device_id)
        _atomic_write_text(marker, reason + "\n")

    def _marker(self, device_id: str) -> Path:
        return self.directory / f"{device_id}.quarantined"
