"""Compile an in-memory skill catalog from one verified source revision."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path

from . import _source_snapshot
from ._skill_owners import (
    GIT_READ,
    ROUTES,
    Owners,
    _git,
    check_head_owners,
    checkout_project,
    discover,
    preview_owners,
)
from .read_contract import MissingSkillsExtra
from .skill_catalog import is_bytecode_cache
from .source_catalog import COMPILED, INPUTS

LIBRARY = Path(_source_snapshot.LIBRARY)


def _source_hashes(
    project: Path, revision: str, paths: set[str], *, verify_checkout: bool = False,
) -> dict[str, str]:
    """Hash a revision, optionally verifying the inputs used for local discovery."""
    ordered = sorted(paths)
    requests = "".join(f"{revision}:{path}\n" for path in ordered).encode("utf-8")
    completed = subprocess.run(
        [*GIT_READ, "-C", str(project), "cat-file", "--batch"],
        input=requests, check=True, capture_output=True,
    )
    stream = io.BytesIO(completed.stdout)
    hashes = {}
    for path in ordered:
        oid, kind, size = stream.readline().split()
        if kind != b"blob":
            raise ValueError(f"Skill source is not a Git blob: {path}")
        content = stream.read(int(size))
        if stream.read(1) != b"\n":
            raise ValueError(f"Invalid Git batch boundary for skill source: {path}")
        if verify_checkout:
            local = (project / path).read_bytes()
            if local != content and (
                local.replace(b"\r\n", b"\n") != content
                or _git(project, "hash-object", "--", path).strip() != oid
            ):
                raise ValueError(f"Skill inputs differ from the source revision: {path}")
        hashes[path] = hashlib.sha256(content).hexdigest()
    return hashes


def _pinned(project: Path, source_revision: str) -> tuple[Owners, str, dict[str, str]]:
    revision = _git(project, "rev-parse", "--verify", "--end-of-options",
                    f"{source_revision}^{{commit}}").decode().strip()
    root = project / LIBRARY
    owners = discover(root)
    prefix = LIBRARY.as_posix() + "/"
    prefixes = tuple(prefix + item["path"] + "/" for item in owners.entries.values())
    inputs = _inputs(root, owners.entries)

    def discovery(path: str) -> bool:
        return path.endswith("/SKILL.md") or path == prefix + ROUTES.as_posix()

    inputs.update(prefix + relative.as_posix() for relative in owners.dependencies)
    tracked = _git(project, "ls-tree", "-rz", revision, "--", str(LIBRARY))
    pinned = set()
    for row in tracked.decode().split("\0"):
        if not row:
            continue
        info, path = row.split("\t", 1)
        if path in inputs or path.startswith(prefixes) or discovery(path):
            if not info.startswith("100") or "\n" in path or "\r" in path:
                raise ValueError(f"Unsupported skill source: {path!r}")
            pinned.add(path)
    if inputs != pinned:
        raise ValueError("Skill input paths differ from the source revision; commit sources first")
    dirty = set(_git(project, "diff", "--name-only", "-z", "--no-renames", revision,
                     "--", str(LIBRARY)).decode().split("\0"))
    if dirty & inputs:
        raise ValueError("Skill inputs differ from the source revision; commit sources first")
    return owners, revision, _source_hashes(project, revision, inputs, verify_checkout=True)


def _json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def build_catalog(
    project: Path, source_revision: str, *, for_package: bool = False,
) -> dict[str, str]:
    """Render a complete staging set. Only actual Git bytes get Git fingerprints."""
    owners, revision, hashes = _pinned(project, source_revision)
    if for_package:
        # Git may reverse checkout filters. Installed readers only see the copied bytes.
        for path, digest in hashes.items():
            if hashlib.sha256((project / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Packaged bytes must match their Git fingerprint: {path}")
    registry = _json({"schema_version": 1, "skills": owners.entries})
    snapshot = _source_snapshot.manifest(
        revision, hashes[_source_snapshot.REGISTRY], derived_registry=registry.encode("utf-8"),
    )
    return {
        "skill-index.json": registry,
        f"{COMPILED}/{INPUTS}": _json(_compiled(owners, hashes)),
        f"{COMPILED}/{_source_snapshot.MANIFEST}": _json(snapshot),
    }


def _inputs(root: Path, entries: dict) -> set[str]:
    return {_source_snapshot.REGISTRY} | {
        f"{LIBRARY.as_posix()}/{path.relative_to(root).as_posix()}"
        for item in entries.values()
        for path in (root / item["path"]).rglob("*")
        if path.is_file() and not is_bytecode_cache(path)
    }


def _compiled(owners: Owners, hashes: dict[str, str]) -> dict:
    compiled = {}
    files = sorted(hashes.items())
    for name, registration in owners.entries.items():
        prefix = f"{LIBRARY.as_posix()}/{registration['path']}/"
        compiled[name] = {
            "header": owners.headers[name],
            "files": {p[len(prefix):]: digest for p, digest in files if p.startswith(prefix)},
        }
    return compiled


def checkout_catalog(root: Path) -> dict[str, str] | None:
    """An editable install can gain owners without rewriting its historical snapshot."""
    project = checkout_project(root)
    if project is None or not (project / ".git").exists():
        return None
    paths, routes, added = preview_owners(root)
    try:
        if added:
            return build_catalog(project, "HEAD")
    except MissingSkillsExtra:
        # Package-only reads can still use the historical projection without PyYAML.
        pass
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Cannot verify checkout skill inputs with Git >= 2.45") from error
    # The full builder already checked HEAD. Cover both historical fallbacks here.
    check_head_owners(root, paths, routes)
    return None
