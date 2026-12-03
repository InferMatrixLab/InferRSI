"""Registered installed Skills backed by their public, pinned compositions."""

from __future__ import annotations

import json
import posixpath
import sys
from io import BytesIO
from pathlib import Path

from ...knowledge.atomic_generation import InstalledGeneration, owned_path
from ...knowledge.atomic_reader import AtomicReader
from ...knowledge.knowledge_operations import safe_path
from ...knowledge.skill_catalog import (
    _frontmatter_parts,
    get_skill,
    skill_instructions,
    skill_metadata,
    skill_reference,
    skill_resource,
    validated_skill_fields,
)

_LIBRARY = "src/inferrsi/knowledge/data/skill_library/"


class InstalledSkills:
    def __init__(self, source: InstalledGeneration, reader: AtomicReader) -> None:
        self.source = source
        self.reader = reader
        self.catalog = source.compositions
        self.owners = {entry["skill_registration"]["name"]: ref
                       for ref, entry in self.catalog.items() if "skill_registration" in entry}

    def _original(self, ref: str, revision: str, path: str) -> tuple[bytes, dict] | None:
        result = self.reader.read_selection(
            ref, revision=revision, layer="L3", resource=path, max_bytes=sys.maxsize, context={},
        )
        if result.receipt["status"] != "delivered" or len(result.bodies) != 1:
            return None
        (body,) = result.bodies
        (atom,) = result.receipt["delivered"]
        if (atom["source_path"] == _LIBRARY + path and atom["source_byte_range"] == [0, len(body)]
                and atom["source_range_verification"] == "verified_at_build"
                and atom["sha256"] == atom["source"].get("sha256")):
            return body, atom
        return None

    def original(self, ref: str, revision: str, path: str) -> bytes | None:
        selected = self._original(ref, revision, path)
        return selected[0] if selected is not None else None

    def _guide(self, name: str):
        ref = self.owners.get(name)
        if ref is None:
            return None
        entry = self.catalog[ref]
        revision = entry["revision"]
        navigation = self.reader.read_selection(
            ref, revision=revision, layer="L0", max_bytes=sys.maxsize, context={},
        )
        if navigation.receipt["status"] != "delivered":
            return None
        directory = entry["skill_registration"]["path"]
        _, bundle = self.source.read_resolved(ref, revision=revision)
        aliases = bundle.metadata["composition"].get("resource_aliases", {})
        path = directory + "/SKILL.md"
        if path not in aliases and self.source.skills.get(name) == ref:
            # Existing host exports can assemble their procedure from several routes.
            return skill_metadata(self.source.skill_root, name), None, aliases
        original = self.original(ref, revision, path)
        if original is None:
            return None
        stream = BytesIO(original)
        header, embedded = _frontmatter_parts(stream)
        sidecar = None
        sidecar_path = directory + "/metadata.json"
        if sidecar_path in aliases:
            raw = self.original(ref, revision, sidecar_path)
            if raw is None:
                return None
            sidecar = json.loads(raw)
            if not isinstance(sidecar, dict):
                raise ValueError(f"Skill metadata must be a mapping: {name}")
        return validated_skill_fields(name, header, embedded, sidecar), stream, aliases

    @staticmethod
    def _summary(metadata: dict) -> dict:
        return {key: metadata[key] for key in ("name", "description", "status", "tags")
                if key in metadata}

    def records(self) -> list[dict]:
        records = []
        for name in sorted(self.owners):
            guide = self._guide(name)
            if guide is not None:
                records.append(self._summary(guide[0]))
        return records

    def show(self, name: str) -> dict:
        guide = self._guide(name)
        if guide is None:
            raise ValueError(f"Unknown or unavailable skill: {name}")
        metadata, stream, aliases = guide
        if stream is None:
            return {**get_skill(self.source.skill_root, name),
                    "instructions": skill_instructions(self.source.skill_root, name)}
        ref = self.owners[name]
        entry = self.catalog[ref]
        prefix = entry["skill_registration"]["path"] + "/"
        resources = [path.removeprefix(prefix) for path in sorted(aliases)
                     if path.startswith(prefix) and not path.endswith("/SKILL.md")
                     and self.original(ref, entry["revision"], path) is not None]
        return {**self._summary(metadata), "resources": resources,
                "instructions": stream.read().decode("utf-8").lstrip("\r\n")}

    def resource(self, name: str, relative: str, *, reference: bool) -> Path:
        guide = self._guide(name)
        if guide is None:
            raise ValueError(f"Unknown or unavailable skill: {name}")
        metadata, stream, _ = guide
        if stream is None:
            resolve = skill_reference if reference else skill_resource
            return resolve(self.source.skill_root, name, relative)
        if reference:
            if relative not in metadata.get("references", []):
                raise ValueError(f"Undeclared skill reference: {relative}")
        elif safe_path(relative) == "SKILL.md":
            raise ValueError("Use show for Skill instructions")
        ref = self.owners[name]
        entry = self.catalog[ref]
        directory = entry["skill_registration"]["path"]
        path = safe_path(posixpath.normpath(posixpath.join(directory, relative)))
        selected = self._original(ref, entry["revision"], path)
        if selected is None:
            raise ValueError(f"Unknown or unavailable skill resource: {relative}")
        _, atom = selected
        manifest = self.source.catalog[atom["ref"]]["manifest"]
        return owned_path(self.source.skill_root.parent,
                          manifest.removesuffix(".json") + "/" + atom["resource"])
