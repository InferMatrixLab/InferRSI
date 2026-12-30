"""Durable ownership of one synchronous submission in a dedicated pool root."""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

from ..artifact_primitives import file_lock
from ..atomic_json import durable_write_json, sync_directory
from ..service_io import JSON_SIZE_LIMIT, no_fingerprints, read, safe_path
from .candidates import root_chains
from .observation import root_id
from .receipts import content


def _staging(path: Path) -> bool:
    """Recognize only the private temporary names emitted by durable_write_json."""
    if re.fullmatch(r"operation\.json\.[a-z0-9_]{8}\.tmp", path.name):
        return True
    if os.name == "nt" and re.fullmatch(r"[a-f0-9]{8}\.tmp", path.name):
        regular = str(path.with_name("operation.json.XXXXXXXX.tmp"))
        return (not regular.startswith("\\\\?\\")
                and len(regular.encode("utf-16-le", "surrogatepass")) // 2 >= 260)
    return False


def check_operation_files(directory: Path) -> None:
    """Allow only a single writer's lock, journal and unpublished atomic stages."""
    for path in directory.iterdir():
        # A killed writer can leave any prefix of the next record. Only the
        # atomically published name is authoritative, even if a stage parses.
        if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
                or (path.name not in {"operation.lock", "operation.json"} and not _staging(path))):
            raise ValueError("Unsafe submission control entry")


def read_operation(pool: Path, chains: list | None = None) -> dict | None:
    """Read the last atomic publication without acquiring a writer lock."""
    path = safe_path(pool, "control/operation.json")
    if not path.exists():
        return None
    record = read(path)
    if chains is None:
        chains = root_chains(pool, ())
    if content(record.get("roots")) != content(chains):
        raise ValueError("Changed submission identity")
    return record


@contextmanager
def operation(pool: Path, excluded: tuple[Path, ...]):
    """Serialize the complete native operation, including the quiescent readback.

    The control directory is disjoint from the replay and admission writers. A
    reservation surviving its writer can be reconciled, never submitted again.
    """
    chains = root_chains(pool, excluded)
    base = pool.resolve(strict=True)
    control = safe_path(base, "control")
    if any(p != control for p in base.iterdir()):
        raise ValueError("Expected a dedicated submission pool")
    control.mkdir(exist_ok=True)
    sync_directory(base)
    owner = root_id(control)
    lock = safe_path(control, "operation.lock")
    if lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1):
        raise ValueError("Unsafe submission lock")
    path = control / "operation.json"

    def check():
        if (root_chains(pool, excluded) != chains or root_id(control) != owner
                or any(p != control for p in base.iterdir())
                or not os.path.samestat(locked, lock.lstat())):
            raise ValueError("Submission roots changed")
        check_operation_files(control)

    def save(record):
        check()
        no_fingerprints(record)
        encoded = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False).encode()
        if len(encoded) + 1 > JSON_SIZE_LIMIT:
            raise ValueError("Oversized submission record")
        durable_write_json(path, record)

    with file_lock(lock):
        locked = lock.lstat()
        check()
        yield chains, read_operation(base, chains), check, save
