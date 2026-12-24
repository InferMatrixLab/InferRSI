"""Host-local device leases. The key is the caller's device identity, not a CUDA probe."""

import os
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path, PureWindowsPath

from ..records.artifact_primitives import file_lock

BOX_LEASE_DIR_ENV = "INFERRSI_BOX_LEASE_DIR"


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
    ):
        raise LeaseError("device identity must be a single path segment")
    if os.name == "nt" and (
        device_id.endswith((".", " "))
        or any(char in '<>:"|?*' or ord(char) < 32 for char in device_id)
        or _reserved_windows_name(device_id)
    ):
        raise LeaseError("device identity must be a valid Windows path segment")


class _Held:
    def __init__(self, lock: AbstractContextManager[None]) -> None:
        self._lock = lock

    def release(self) -> None:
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
        self.directory.mkdir(parents=True, exist_ok=True)

    def acquire(self, device_id: str) -> _Held:
        _validate_device_id(device_id)
        lock = file_lock(self.directory / device_id)
        try:
            lock.__enter__()
        except BlockingIOError:
            raise LeaseError(f"device busy: {device_id}") from None
        held = _Held(lock)
        try:
            if self._marker(device_id).exists():
                raise LeaseError(f"device quarantined: {device_id}")
        except BaseException:
            held.release()
            raise
        return held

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
                    for device_id in devices:
                        self._marker(device_id).unlink()

    def quarantine(self, device_id: str, reason: str) -> None:
        """Refuse every later acquire of ``device_id`` until the marker file is removed.

        Call it while holding the lease, so no acquire can slip in before the marker.
        """
        _validate_device_id(device_id)
        self._marker(device_id).write_text(reason + "\n", encoding="utf-8")

    def _marker(self, device_id: str) -> Path:
        return self.directory / f"{device_id}.quarantined"
