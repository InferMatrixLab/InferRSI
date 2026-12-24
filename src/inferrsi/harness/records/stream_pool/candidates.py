"""Single writer for source-only registrations, independent of fixture replay."""

import re
from pathlib import Path

from ..artifact_primitives import file_lock
from ..atomic_json import durable_write_json
from ..service_io import no_fingerprints, read, safe_path
from .receipts import content, identifier


def _identity(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def root_chains(pool: Path, excluded: tuple[Path, ...], *, planned=False) -> list:
    """Compare physical ancestry, including mount aliases, before any persistent write."""
    owners, ancestors = set(), set()
    chains = []
    for index, root in enumerate((pool, *excluded)):
        creating = planned and index == 0
        if creating:
            if ".." in root.parts or root.is_symlink() or root.exists():
                raise ValueError("Expected a new private directory")
            root = next(parent for parent in root.absolute().parents if parent.exists())
        elif root.is_symlink() or not root.is_dir():
            raise ValueError("Expected an existing private directory")
        path = root.resolve(strict=True)
        if index == 0 and any(
            (parent / "control" / name).exists()
            for parent in (path, *path.parents) for name in ("replay.json", "replay.lock")
        ):
            raise ValueError("Overlapping legacy fixture pool")
        current, *parents = [_identity(p) for p in (path, *path.parents)]
        if current in owners or current in ancestors or owners.intersection(parents):
            raise ValueError("Overlapping pool, work or session roots")
        # A future root may share an existing parent with a sibling exclusion.
        # Every existing ancestor, including the nearest, must remain unowned.
        if creating:
            ancestors.add(current)
        else:
            owners.add(current)
        ancestors.update(parents)
        chains.append([list(pair) for pair in (current, *parents)])
    return chains


def _private(directory: Path, allowed: set[str]) -> None:
    if any(p.name not in allowed or p.is_symlink() for p in directory.iterdir()):
        raise ValueError("Expected a dedicated candidate pool")


def register(pool: Path, excluded: tuple[Path, ...], candidate: dict) -> dict:
    """Bind one immutable source identity to a candidate in a dedicated pool.

    The caller supplies every work, session and pre-existing fixture root.
    A retry must reproduce both the typed receipt and its physical root chains.
    """
    if set(candidate) != {"candidate_id", "source_revision", "manifest_id"}:
        raise ValueError("Unexpected candidate fields")
    for key in candidate:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", identifier(candidate, key)):
            raise ValueError("Invalid candidate identity")
    chains = root_chains(pool, excluded)
    supplied_pool = pool
    pool = pool.resolve(strict=True)
    _private(pool, {"control"})
    control = safe_path(pool, "control")
    control.mkdir(exist_ok=True)
    _private(control, {"candidates", "candidates.lock"})
    lock = safe_path(control, "candidates.lock")
    if lock.exists() and (not lock.is_file() or lock.stat().st_nlink != 1):
        raise ValueError("Unsafe candidate lock")
    owner = _identity(control)
    with file_lock(lock):
        if chains != root_chains(supplied_pool, excluded) or owner != _identity(control):
            raise ValueError("Root identity changed during registration")
        _private(control, {"candidates", "candidates.lock"})
        folder = safe_path(control, "candidates/" + candidate["candidate_id"])
        folder.mkdir(parents=True, exist_ok=True)
        _private(folder, {"source.json"})
        target = safe_path(folder, "source.json")
        entry = {**candidate, "build": "source_only", "roots": chains}
        no_fingerprints(entry)
        if target.exists():
            if not target.is_file() or target.stat().st_nlink != 1:
                raise ValueError("Unsafe registration record")
            if content(read(target)) != content(entry):
                raise ValueError("Conflicting candidate registration")
        else:
            durable_write_json(target, entry)
    return {**candidate, "build": "source_only"}
