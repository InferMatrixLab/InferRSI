"""Project reviewed assignments and new local owners into one build registry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from inferrsi.knowledge.atomic.skill_catalog import (
    _directory,
    _entry,
    _frontmatter_parts,
    _indexed_skills,
    _reference_path,
    _sidecar,
    _skill_name,
    validated_skill_fields,
)
from inferrsi.knowledge.atomic.source_catalog import BACKENDS

RESEARCH = Path("workflows/research/inference-engine-research")
ROUTES = RESEARCH / "references/source-manifest.json"


@dataclass
class Owners:
    entries: dict[str, dict[str, str]]
    headers: dict[str, dict]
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


def discover(root: Path) -> Owners:
    """Keep historical exceptions. Only new candidates need the current profile."""
    root = root.resolve()
    reviewed = _indexed_skills(root)
    if reviewed is None:
        raise ValueError("Missing reviewed skill-index.json")
    routers = _routers(root)
    dependencies = {ROUTES} if routers else set()
    paths = {directory.relative_to(root) for directory, _ in reviewed.values()}
    for entry in root.rglob("SKILL.md"):
        dependencies.add(entry.relative_to(root))
        relative = entry.parent.relative_to(root)
        if relative not in routers and "sub-skills" not in relative.parts:
            paths.add(relative)

    entries, headers = {}, {}
    for relative in sorted(paths):
        name = relative.name
        if name in entries:
            raise ValueError(f"Duplicate skill owner: {name}")
        if any(parent in paths for parent in relative.parents):
            raise ValueError(f"Nested skill owner: {relative}")
        directory = _directory(root, name, relative.as_posix())
        with _entry(directory, "SKILL.md").open("rb") as stream:
            header, embedded = _frontmatter_parts(stream)
        fields = validated_skill_fields(name, header, embedded, _sidecar(directory))
        readsets = fields.get("provenance_readsets", [])
        if not isinstance(readsets, list) or not all(isinstance(key, str) for key in readsets):
            raise ValueError(f"Invalid provenance_readsets: {relative}")
        for key in readsets:
            if not _reference_path(root, directory, key).is_relative_to(directory):
                raise ValueError(f"Readset must stay inside its owner: {relative}/{key}")
        for key in fields.get("references", []):
            dependencies.add(_reference_path(root, directory, key).relative_to(root))
        backend = reviewed[name][1] if name in reviewed else _candidate(relative, embedded)
        entries[name] = {"path": relative.as_posix(), "backend": backend}
        headers[name] = header
    return Owners(dict(sorted(entries.items())), headers, dependencies)
