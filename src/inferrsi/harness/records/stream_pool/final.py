"""Exclusive ownership of a search's Final reservation and subsequent readbacks."""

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
from .operations import check_operation_files
from .receipts import content


def _only(parent, child, marker):
    if any(p not in (child, marker) for p in parent.iterdir()) or child.is_symlink():
        raise ValueError("Expected a dedicated Final pool")


@contextmanager
def final_operation(pool: Path, search_id: str, *, round_pool: Path, session: Path,
                    candidate: Path, host: Path, idle: Path, holdout: Path, other_roots):
    """Require reciprocal root bindings with the completed single-round operation.

    The round already excluded this Final pool before submission. Consequently a
    caller cannot create a second dispatch right by presenting a fresh pool.
    """
    if not isinstance(search_id, str) or not re.fullmatch("[0-9a-f]{32}", search_id):
        raise ValueError("Invalid search ID")
    excluded = (round_pool, session, candidate, host, idle, holdout, *other_roots)
    chains = root_chains(pool, excluded)
    source = safe_path(round_pool.resolve(), "control/operation.json")

    def read_round():
        if (source.parent.is_symlink() or not source.is_file()
                or source.is_symlink() or source.stat().st_nlink != 1):
            raise ValueError("Unsafe round journal")
        record = read(source)
        expected = [*chains[1:5], chains[0], *chains[5:]]
        if (record["job"]["pool_id"] != search_id
                or content(record["roots"]) != content(expected)):
            raise ValueError("Changed search or round roots")
        return record

    original = read_round()
    base = pool.resolve(strict=True)
    # Bind the consumed right to the pool inode already pinned by 2.2. Losing
    # the journal or replacing its entire control subtree cannot restore it.
    marker = safe_path(base, ".final-reserved")
    reserved = root_id(marker) if marker.exists() else None
    owners = {}

    def verify():
        if root_chains(pool, excluded) != chains:
            raise ValueError("Changed Final roots")
        for path, identity in owners.items():
            _only(path.parent, path, marker)
            if root_id(path) != identity:
                raise ValueError("Replaced Final control directory")
        if reserved is not None and (root_id(marker) != reserved or any(marker.iterdir())):
            raise ValueError("Changed Final reservation")

    folder = base
    for name in ("control", "final", search_id):
        verify()
        child = safe_path(folder, name)
        _only(folder, child, marker)
        if reserved is not None and not child.is_dir():
            raise ValueError("Missing reserved Final directory")
        child.mkdir(exist_ok=True)
        sync_directory(folder)
        owners[child] = root_id(child)
        folder = child
    verify()
    check_operation_files(folder)
    lock = folder / "operation.lock"
    path = folder / "operation.json"

    def check():
        verify()
        check_operation_files(folder)
        if (not os.path.samestat(locked, lock.lstat())
                or content(read_round()) != content(original)):
            raise ValueError("Changed Final lock or round operation")

    def save(record):
        nonlocal published, reserved
        check()
        no_fingerprints(record)
        payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if len(payload.replace("\n", os.linesep).encode()) > JSON_SIZE_LIMIT:
            raise ValueError("Oversized Final record")
        # A locked rename leaves exactly one authoritative name after a crash.
        # An exclusive hard link can strand both names with a link count of two.
        if path.exists() != published:
            raise ValueError("Changed Final journal")
        durable_write_json(path, record)
        check()
        if content(read(path)) != content(record):
            raise ValueError("Final journal readback mismatch")
        if not published:
            marker.mkdir()
            reserved = root_id(marker)
            sync_directory(base)
            check()
        published = True

    with file_lock(lock):
        locked = lock.lstat()
        check()
        previous = read(path) if path.exists() else None
        published = previous is not None
        if not published and (marker.exists() or reserved is not None):
            raise ValueError("Missing reserved Final journal")
        identity = {"search_id": search_id, "roots": chains, "directories": list(owners.values())}
        if previous is not None and content(previous["identity"]) != content(identity):
            raise ValueError("Changed Final search identity")
        yield identity, original, previous, check, save
