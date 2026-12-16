"""Derive immutable atom spans from one pinned source, at build and installation."""

from __future__ import annotations

import hashlib
import re
from pathlib import PurePosixPath

from .composition import LAYERS, AtomPin
from .json import matches_span
from .knowledge_operations import Bundle, _json, safe_path
from .record_contract import index_records
from .source_catalog import decode_record

_DIGEST = re.compile(r"[0-9a-f]{64}")
RECORD_LIBRARY = "src/inferrsi/knowledge/data/skill_library/"


def atom_source_span(view: dict) -> tuple[dict, str, int, int]:
    """Resolve the declared immutable file and its byte range."""
    span = view["atom"]["source_span"]
    index = span["source_index"]
    if type(index) is not int or not 0 <= index < len(view["sources"]):
        raise ValueError("Atom source_span must select a declared source")
    source = view["sources"][index]
    commit = source.get("commit")
    snapshot = source.get("sha256")
    if "commit" in source:
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("Invalid immutable source commit")
    elif not isinstance(snapshot, str) or not _DIGEST.fullmatch(snapshot):
        raise ValueError("An atom needs an immutable source snapshot")
    start, end = span["byte_range"]
    if type(start) is not int or type(end) is not int or not 0 <= start <= end:
        raise ValueError("Source range must cover the exact bytes of the atom")
    return source, safe_path(span["path"]), start, end


def atom_material(bundle: Bundle, view: dict) -> tuple[bytes, dict]:
    """Recover and verify the authored byte span, including a binary attachment."""
    atom = view["atom"]
    resource = safe_path(atom.get("resource", view["entrypoint"]))
    if resource not in bundle.content:
        raise ValueError("Atom resource is missing from the pinned Bundle")
    body = bundle.content[resource]
    source, path, start, end = atom_source_span(view)
    if end - start != len(body):
        raise ValueError("Source range must cover the exact bytes of the atom")
    span = atom["source_span"]
    digest = hashlib.sha256(body).hexdigest()
    if span["sha256"] != digest or view["resources"][resource] != digest:
        raise ValueError("Atom does not match the declared source digest")
    if atom["layer"] not in LAYERS:
        raise ValueError("Invalid atom disclosure layer")
    return body, {
        "resource": resource,
        "layer": atom["layer"], "source": dict(source), "source_path": path,
        "source_byte_range": [start, end], "source_sha256": span["sha256"],
        "sha256": digest, "bytes": len(body),
    }


def complete_original(body: bytes, origin: dict) -> bool:
    return (origin["layer"] == "L3" and origin["source_byte_range"] == [0, len(body)]
            and origin["sha256"] == origin["source"].get("sha256"))


def atom_part(bundle: Bundle, body: bytes, name: str, part: dict, members: dict,
              *, is_skill: bool = False) -> Bundle:
    """The same locator, inherited restrictions and exact bytes define the child revision."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ValueError(f"Invalid atom part name: {name}")
    if not isinstance(part, dict) or not isinstance(part.get("byte_range"), list) or len(
        part["byte_range"]
    ) != 2:
        raise ValueError(f"Invalid source range for atom part {name}")
    start, end = part["byte_range"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(body):
        raise ValueError(f"Invalid source range for atom part {name}")
    if is_skill:
        section = part.get("skill_section")
        if (not isinstance(section, str)
                or members.get(section) != (part["layer"], start, end)):
            raise ValueError(f"Mismatched Skill section source range or layer: {name}")
        locator = {"source_section": section}
        fields = section
    else:
        pointers = part.get("pointers")
        if (not isinstance(pointers, list) or not pointers or not all(
                isinstance(ptr, str) and ptr.startswith("/") for ptr in pointers)):
            raise ValueError(f"Expected source JSON pointers for atom part {name}")
        if not matches_span(members, pointers, start, end):
            raise ValueError(f"JSON pointers do not match the source range for part {name}")
        locator = {"source_pointers": pointers}
        fields = ", ".join(ptr.removeprefix("/") for ptr in pointers)
    atom = bundle.metadata["atom"]
    span = {**atom["source_span"], "byte_range": [start, end], "sha256": part["sha256"]}
    title = bundle.metadata.get("title", bundle.metadata["id"])
    return Bundle({
        **bundle.metadata, "id": bundle.metadata["id"] + "." + name,
        "title": part.get("title", f"{title} — {fields}"),
        "summary": part.get("summary", bundle.metadata.get("summary", "")),
        "entrypoint": "excerpt",
        "atom": {**atom, "resource": "excerpt", "layer": part["layer"],
                 "source_span": span, **locator},
    }, {"excerpt": body[start:end]}, {})


def record_path(path: str) -> bool:
    return path.startswith(RECORD_LIBRARY + "records/") and path.endswith(".json")


def record_target(metadata: dict) -> AtomPin | None:
    declaration = metadata["composition"]
    alias = declaration.get("resource_aliases", {}).get("record.json")
    node = declaration["nodes"].get(alias)
    return AtomPin(node["ref"], node["revision"]) if node else None


def validate_pinned_records(material: dict, compositions: dict) -> set[AtomPin]:
    """Use the pinned originals, never the author's checkout or an unbound L3 as a target."""
    originals = {}
    for pin, (body, origin) in material.items():
        path = origin["source_path"]
        if record_path(path) and complete_original(body, origin):
            originals[pin] = decode_record(PurePosixPath(path).name, body)

    records, bound = [], set()
    for pin, bundle in compositions.items():
        metadata = bundle.metadata
        if metadata["kind"] != "knowledge" or metadata.get("entrypoint") != "record.json":
            continue
        target = record_target(metadata)
        record = originals.get(target)
        if (record is None or pin.ref != "package:" + record["id"] or bundle.dependencies
                or (record["schema_version"] == 2 and target.ref != pin.ref + ".original")
                or metadata.get("index_type") == "packaged-skill"
                or bundle.content.get("record.json") != _json(record)):
            raise ValueError(f"Record requires its own pinned original: {pin.ref}")
        bound.add(target)
        records.append(record)
    index_records(records)
    reviewed = {pin for pin, record in originals.items() if record["schema_version"] == 2}
    if reviewed and (reviewed != bound or reviewed != originals.keys()):
        raise ValueError("Reviewed Records require a fully bound, single-version generation")
    return reviewed
