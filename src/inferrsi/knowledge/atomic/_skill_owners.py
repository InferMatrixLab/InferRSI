"""Project reviewed assignments and new local owners into one build registry."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ._skill_selection import declared_skill_references
from ._source_snapshot import LIBRARY
from .skill_catalog import (
    _directory,
    _entry,
    _frontmatter_parts,
    _indexed_skills,
    _reference_path,
    _sidecar,
    _skill_name,
    validated_skill_fields,
)
from .source_catalog import BACKENDS, _skill_search_source

GIT_READ = ("git", "--no-replace-objects", "--no-lazy-fetch")
RESEARCH = Path("workflows/research/inference-engine-research")
ROUTES = RESEARCH / "references/source-manifest.json"


@dataclass
class Owners:
    entries: dict[str, dict[str, str]]
    headers: dict[str, dict]
    metadata: dict[str, dict]
    dependencies: set[Path]


def _routers(root: Path) -> set[Path]:
    if not (root / RESEARCH).exists():
        return set()
    manifest = json.loads((root / ROUTES).read_bytes())
    routers = {RESEARCH}
    for row in manifest["sources"]:
        name = row["skill"]
        _skill_name(name)
        routers.add(Path("systems/engines") / name)
    return routers


def _candidate(relative: Path, fields: dict | None) -> str:
    if (not fields or fields.get("profile") != "local-skill-v1"
            or type(fields.get("schema_version")) is not int or fields["schema_version"] != 1
            or fields.get("kind") != "skill" or fields.get("status") != "candidate"):
        raise ValueError(f"Expected a local-skill-v1 candidate: {relative}")
    if "provenance_readsets" not in fields:
        raise ValueError(f"Missing provenance_readsets: {relative}")
    prefix = relative.parts[:3]
    inferred = None
    if prefix[:2] == ("systems", "platforms") and len(prefix) == 3:
        inferred = {"cuda": "cuda", "ascend": "ascend", "host": "common"}.get(prefix[2])
    elif prefix[0] == "playbooks":
        inferred = "common"
    declared = fields.get("backend", inferred)
    if declared not in (*BACKENDS, "common") or (inferred and inferred != declared):
        raise ValueError(f"Missing or inconsistent skill backend: {relative}")
    return declared


def _documents(root: Path) -> set[Path]:
    documents = set()
    pending = [(root, root.lstat())]
    while pending:
        path, info = pending.pop()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Unsupported skill source link: {path}")
        if stat.S_ISDIR(info.st_mode):
            with os.scandir(path) as children:
                pending.extend(
                    (Path(child.path), child.stat(follow_symlinks=False)) for child in children
                )
        elif path.name == "SKILL.md":
            documents.add(path.parent.relative_to(root))
    return documents


def checkout_project(root: Path) -> Path | None:
    """Only the canonical source tree has local owners beyond a reviewed index."""
    library = Path(LIBRARY)
    if isinstance(root, Path) and root.parts[-len(library.parts):] == library.parts:
        return root.parents[len(library.parts) - 1]
    return None


def _owner_paths(
    root: Path, reviewed: set[Path], documents: set[Path],
) -> tuple[dict[str, Path], set[Path]]:
    routers = _routers(root)
    dependencies = {ROUTES} if routers else set()
    paths = reviewed.copy()
    for relative in documents:
        dependencies.add(relative / "SKILL.md")
        if "sub-skills" in relative.parts:
            parent = Path(*relative.parts[:relative.parts.index("sub-skills")])
            if parent not in documents:
                raise ValueError(f"Orphaned sub-skill: {relative}")
        elif relative not in routers:
            paths.add(relative)

    owners = {}
    for relative in sorted(paths):
        name = relative.name
        if name in owners:
            raise ValueError(f"Duplicate skill owner: {name}")
        if any(parent in paths for parent in relative.parents):
            raise ValueError(f"Nested skill owner: {relative}")
        owners[name] = relative
    return owners, dependencies


def _git(project: Path, *args: str) -> bytes:
    return subprocess.run(
        [*GIT_READ, "-C", str(project), *args], check=True, capture_output=True
    ).stdout


def check_head_owners(root: Path, owners: set[Path]) -> None:
    """Deleting the last addition must not make the reviewed index look complete."""
    project = checkout_project(root)
    if project is None or not (project / ".git").exists():
        return
    try:
        tree = _git(project, "ls-tree", "-rz", "--name-only", "HEAD", "--", LIBRARY)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Cannot verify checkout skill inputs with Git >= 2.45") from error
    documents = {
        Path(path).parent.relative_to(LIBRARY)
        for path in tree.decode().split("\0") if path.endswith("/SKILL.md")
    }
    tracked, _ = _owner_paths(root, set(), documents)
    if not owners.issuperset(tracked.values()):
        raise ValueError("Skill input paths differ from the source revision; commit sources first")


def verified_documents(root: Path) -> set[Path]:
    """An inventory must account for committed owners missing from the live tree."""
    documents = _documents(root)
    check_head_owners(root, documents)
    return documents


def preview_owners(root: Path) -> tuple[set[Path], bool]:
    """Discover paths and whether new candidates need the full builder."""
    reviewed = json.loads((root / "skill-index.json").read_bytes())["skills"]
    paths, _ = _owner_paths(
        root, {Path(row["path"]) for row in reviewed.values()}, _documents(root),
    )
    return set(paths.values()), paths.keys() != reviewed.keys()


def checkout_registrations(root: Path, reviewed: dict, documents: set[Path]) -> dict:
    """Find can preview the embedded JSON scope without parsing the YAML header."""
    paths, _ = _owner_paths(
        root, {path.relative_to(root) for path, _ in reviewed.values()}, documents,
    )
    registrations = reviewed.copy()
    for name, relative in paths.items():
        if name not in reviewed:
            directory = _directory(root, name, relative.as_posix())
            _, embedded = _skill_search_source(_entry(directory, "SKILL.md").read_text("utf-8"))
            registrations[name] = directory, _candidate(relative, embedded)
    return dict(sorted(registrations.items()))


def discover(root: Path) -> Owners:
    """Keep historical exceptions. Only new candidates need the current profile."""
    documents = _documents(root)
    root = root.resolve()
    reviewed = _indexed_skills(root)
    if reviewed is None:
        raise ValueError("Missing reviewed skill-index.json")
    paths, dependencies = _owner_paths(
        root, {path.relative_to(root) for path, _ in reviewed.values()}, documents,
    )
    entries, headers, metadata = {}, {}, {}
    for name, relative in paths.items():
        directory = _directory(root, name, relative.as_posix())
        with _entry(directory, "SKILL.md").open("rb") as stream:
            header, embedded = _frontmatter_parts(stream)
        fields = validated_skill_fields(name, header, embedded, _sidecar(directory))
        readsets = fields.get("provenance_readsets", [])
        for key in declared_skill_references(fields):
            path = _reference_path(root, directory, key)
            if key in readsets and not path.is_relative_to(directory):
                raise ValueError(f"Readset must stay inside its owner: {relative}/{key}")
            dependencies.add(path.relative_to(root))
        backend = reviewed[name][1] if name in reviewed else _candidate(relative, embedded)
        entries[name] = {"path": relative.as_posix(), "backend": backend}
        headers[name] = header
        metadata[name] = fields
    return Owners(dict(sorted(entries.items())), headers, metadata, dependencies)
