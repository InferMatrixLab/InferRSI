from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from .read_contract import MissingSkillsExtra
from .source_catalog import BACKENDS, _skill_search_source, _split_skill_metadata

_SKILLS_EXTRA = (
    "Reading checkout skills requires the 'skills' extra (PyYAML); install it "
    "from your InferRSI checkout, replacing the placeholder path: "
    "python -m pip install '<inferrsi-checkout>[skills]'"
)
# A bundled runtime has no checkout to install an extra from; what the caller
# can do there is put PyYAML into the interpreter running the launcher.
_SKILLS_EXTRA_BUNDLED = (
    "Reading checkout skill bodies requires PyYAML; install it into the Python "
    "interpreter that runs this plugin, or use packaged knowledge, cases and "
    "find, which do not need it."
)


def _install_hint() -> str:
    return _SKILLS_EXTRA_BUNDLED if os.environ.get("INFERRSI_LAUNCHER") else _SKILLS_EXTRA


def _yaml():
    """Import PyYAML only for the calls that parse skill frontmatter.

    Resolving which skills a root registers reads skill-index.json or lists
    directories; neither needs a YAML parser. Importing it at module load made
    every caller depend on an optional package, so a base install could not
    discover or open a case -- which parses no frontmatter -- merely because
    discovery lives in this module.
    """
    try:
        import yaml
    except ImportError as exc:  # The base install stays PyYAML-free by contract.
        raise MissingSkillsExtra(_install_hint()) from exc
    return yaml


def _frontmatter_parts(stream: BinaryIO) -> tuple[dict, dict | None]:
    if stream.readline().strip() != b"---":
        raise ValueError("SKILL.md must start with YAML frontmatter")
    lines = []
    for line in stream:
        if line.strip() == b"---":
            break
        lines.append(line)
    else:
        raise ValueError("Unclosed SKILL.md frontmatter")
    header = b"".join(lines).decode("utf-8")
    _, metadata = _split_skill_metadata(header)
    yaml = _yaml()
    try:
        record = yaml.safe_load(header)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid skill YAML: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError("Skill frontmatter must be a mapping")
    host = record.get("metadata")
    if isinstance(host, dict) and "inferrsi" in host:
        literal = host.pop("inferrsi")
        if not isinstance(literal, str) or metadata is None or json.loads(literal) != metadata:
            raise ValueError("Use a metadata.inferrsi literal block of JSON with 2/4-space indents")
        if not host:
            del record["metadata"]
    elif metadata is not None:
        raise ValueError("Embedded metadata disagrees with YAML metadata.inferrsi")
    return record, metadata


def _frontmatter(stream: BinaryIO) -> dict:
    record, metadata = _frontmatter_parts(stream)
    if metadata is not None:
        record.update(metadata)
    return record


def _skill_name(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError(f"Invalid skill name: {name}")


def _directory(root: Path, name: str, relative: str) -> Path:
    _skill_name(name)
    path = PurePosixPath(relative)
    if (
        not relative
        or "\\" in relative
        or ":" in relative
        or path.is_absolute()
        or any(part in ("", ".", "..") for part in relative.split("/"))
    ):
        raise ValueError(f"Skill path must be a relative POSIX path: {relative}")
    directory = (root / relative).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Skill must be inside the selected root")
    if path.name != name or directory.name != name:
        raise ValueError(f"Skill path basename disagrees with its name: {name}")
    if not _entry(directory, "SKILL.md").is_file():
        raise ValueError(f"Unknown skill: {name}")
    return directory


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"Duplicate skill index field: {key}")
        record[key] = value
    return record


def _indexed_skills(root: Path) -> dict[str, tuple[Path, str | None]] | None:
    index = _entry(root, "skill-index.json")
    if not index.exists():
        return None
    record = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if (
        not isinstance(record, dict)
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or not isinstance(record.get("skills"), dict)
    ):
        raise ValueError("Skill index requires schema_version 1 and a skills mapping")
    registrations = {}
    paths = set()
    for name, entry in sorted(record["skills"].items()):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("backend"), str)
            or entry["backend"] not in (*BACKENDS, "common")
        ):
            raise ValueError(f"Skill index requires a path and supported backend: {name}")
        directory = _directory(root, name, entry["path"])
        if directory in paths:
            raise ValueError(f"Duplicate skill index path: {entry['path']}")
        registrations[name] = (directory, entry["backend"])
        paths.add(directory)
    return registrations


def _indexed_directories(root: Path) -> dict[str, Path] | None:
    """Return the path-only view of the registered skills."""
    indexed = _indexed_skills(root)
    if indexed is None:
        return None
    return {name: directory for name, (directory, _) in indexed.items()}


def skill_registrations(root: Path) -> dict[str, tuple[Path, str | None]]:
    """Resolve reviewed registrations and any new owners in a source checkout."""
    from ._skill_owners import _documents

    return _registrations(root, _documents, inventory=True)


def _registrations(root: Path, discover, *, inventory: bool) -> dict[str, tuple[Path, str | None]]:
    from ._skill_owners import checkout_project, checkout_registrations

    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Skill root is not a directory: {root}")
    indexed = _indexed_skills(root)
    if indexed is not None:
        if checkout_project(root) is not None:
            return checkout_registrations(root, indexed, discover(root), inventory=inventory)
        return indexed
    return {
        path.parent.name: (_directory(root, path.parent.name, path.parent.name), None)
        for path in sorted(root.glob("*/SKILL.md"))
    }


def skill_directories(root: Path) -> dict[str, Path]:
    """Resolve registered skill locations."""
    return {name: directory for name, (directory, _) in skill_registrations(root).items()}


def skill_directory(root: Path, name: str) -> Path:
    """Resolve one named skill in an indexed library or a legacy flat root."""
    return _resolve_directory(root, name, skill_registrations)


def _resolve_directory(root: Path, name: str, registrations) -> Path:
    _skill_name(name)
    root = root.resolve()
    indexed = _indexed_directories(root)
    if indexed is None:
        return _directory(root, name, name)
    if name in indexed:
        return indexed[name]
    expanded = registrations(root)
    if name not in expanded:
        raise ValueError(f"Unknown skill: {name}")
    return expanded[name][0]


def _entry(directory: Path, filename: str) -> Path:
    # The resolved entry file must stay inside the selected skill directory;
    # reject symlinks that point outside it.
    path = (directory / filename).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"Skill {filename} must stay inside the selected skill: {directory.name}")
    return path


def _sidecar_source(directory: Path) -> tuple[dict | None, bytes | None]:
    # metadata.json shares the directory-boundary loading path with SKILL.md.
    path = _entry(directory, "metadata.json")
    if not path.is_file():
        return None, None
    raw = path.read_bytes()
    metadata = json.loads(raw.decode("utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Skill metadata must be a mapping: {directory.name}")
    return metadata, raw


def _sidecar(directory: Path) -> dict | None:
    return _sidecar_source(directory)[0]


def _references(metadata: dict, name: str) -> list[str]:
    # references must be a list of strings; a string value would degrade
    # membership testing to substring matching.
    references = metadata.get("references", [])
    if not isinstance(references, list) or any(not isinstance(item, str) for item in references):
        raise ValueError(f"Skill references must be a string list: {name}")
    return references


def _strings(record: dict, key: str, name: str) -> None:
    """A declared string list must be strings; [] is a deliberate empty value."""
    if key not in record:
        return
    listed = record[key]
    if not isinstance(listed, list) or any(
        not isinstance(item, str) or not item.strip() for item in listed
    ):
        raise ValueError(f"Skill {key} must be a list of non-empty strings: {name}")


def _applicability(record: dict, name: str) -> None:
    """Conditions a procedure assumes. Descriptive only; never a validation claim."""
    if "applicability" not in record:
        return
    declared = record["applicability"]
    if not isinstance(declared, dict):
        raise ValueError(f"Skill applicability must be a mapping: {name}")
    for key, value in declared.items():
        if isinstance(value, str):
            if not value.strip():
                raise ValueError(f"Skill applicability.{key} is empty: {name}")
        elif isinstance(value, list):
            if not value or any(not isinstance(item, str) or not item.strip() for item in value):
                raise ValueError(
                    f"Skill applicability.{key} must be a non-empty string list: {name}"
                )
        else:
            raise ValueError(f"Skill applicability.{key} must be a string or string list: {name}")


def validated_skill_fields(
    name: str, header: dict, embedded: dict | None, sidecar: dict | None,
) -> dict:
    """Combine the selected owner's frontmatter and structured metadata."""
    for key in ("name", "description"):
        if not isinstance(header.get(key), str) or not header[key].strip():
            raise ValueError(f"Skill requires {key}: {name}")
    if header["name"] != name:
        raise ValueError(f"Skill name disagrees with directory: {name}")
    if embedded is not None and sidecar is not None:
        raise ValueError(f"Skill declares metadata in two files: {name}")
    metadata = embedded if embedded is not None else sidecar
    record = dict(header)
    if metadata is not None:
        for key in record.keys() & metadata.keys():
            if record[key] != metadata[key]:
                raise ValueError(f"Conflicting skill metadata field {key}: {name}")
        if metadata.get("profile") == "local-skill-v1":
            if any(key in metadata for key in ("name", "description")):
                raise ValueError("Local skill name and description belong in SKILL.md")
            if set(record) != {"name", "description"}:
                raise ValueError("Local skill structured fields belong in metadata.inferrsi")
        # Structured JSON cannot express a container cycle.
        # Validating these fields leaves the bundle normalizer free to report
        # a cyclic legacy frontmatter value against the field that contains it.
        _strings(metadata, "recommendations", name)
        _applicability(metadata, name)
        if "searchspace_not_applicable" in metadata:
            reason = metadata["searchspace_not_applicable"]
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"Skill searchspace_not_applicable requires a reason: {name}"
                )
        record.update(metadata)
    _references(record, name)
    if "status" in record and not isinstance(record["status"], str):
        raise ValueError(f"Skill status must be a string: {name}")
    if "tags" in record and (
        not isinstance(record["tags"], list)
        or any(not isinstance(tag, str) for tag in record["tags"])
    ):
        raise ValueError(f"Skill tags must be a string list: {name}")
    return record


def _effective(directory: Path) -> dict:
    with _entry(directory, "SKILL.md").open("rb") as stream:
        header, embedded = _frontmatter_parts(stream)
    return validated_skill_fields(directory.name, header, embedded, _sidecar(directory))


def _metadata(directory: Path) -> dict:
    record = _effective(directory)
    return {key: record[key] for key in ("name", "description", "status", "tags") if key in record}


def skill_metadata(root: Path, name: str) -> dict:
    """Effective frontmatter, with sidecar support for historical checkouts."""
    return _effective(skill_directory(root, name))


def skill_records(root: Path) -> list[dict]:
    """Project metadata only; this projection is not an authoritative matrix."""
    return [_metadata(directory) for directory in skill_directories(root).values()]


def is_bytecode_cache(path: Path) -> bool:
    return path.parent.name == "__pycache__" and path.suffix == ".pyc"


def get_skill(root: Path, name: str) -> dict:
    """Read selected metadata and resource names, never resource contents."""
    directory = skill_directory(root, name)
    record = _metadata(directory)
    record["resources"] = [
        path.relative_to(directory).as_posix()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "SKILL.md" and not is_bytecode_cache(path)
    ]
    return record


def skill_instructions(root: Path, name: str) -> str:
    """Load selected instructions. Reading does not authorize their commands."""
    directory = skill_directory(root, name)
    _metadata(directory)
    with _entry(directory, "SKILL.md").open("rb") as stream:
        _frontmatter(stream)
        return stream.read().decode("utf-8").lstrip("\r\n")


def primary_task_instructions(root: Path, name: str) -> str:
    """Open the registered primary procedure before looking for supporting evidence."""
    directory = skill_directory(root, name)
    instructions = _entry(directory, "SKILL.md").read_text(encoding="utf-8")
    procedure, metadata = _skill_search_source(instructions)
    if metadata is None:
        metadata = _sidecar(directory) or {}
    tags = metadata.get("tags")
    if (metadata.get("discovery_role") != "task-entry"
            or not isinstance(tags, list) or "primary-task" not in tags):
        raise ValueError(f"Not a primary inference task skill: {name}")
    # Deliver the complete instructions without repeating the structured
    # discovery fields. Raw owner bytes stay available through pinned reads.
    sections = re.split(r"^---[ \t]*$", procedure, maxsplit=2, flags=re.MULTILINE)
    if len(sections) != 3 or sections[0] or not sections[2].strip():
        raise ValueError(f"Primary task skill requires frontmatter and instructions: {name}")
    return procedure


def skill_resource(root: Path, name: str, resource: str) -> Path:
    """Resolve one explicitly selected resource inside its skill directory."""
    directory = skill_directory(root, name)
    path = (directory / resource).resolve()
    if not path.is_relative_to(directory) or path == directory / "SKILL.md":
        raise ValueError("Resource must be inside the selected skill; use show for instructions")
    if not path.is_file():
        raise ValueError(f"Unknown skill resource: {resource}")
    return path


def skill_reference(root: Path, name: str, reference: str) -> Path:
    """Resolve a declared checkout reference without escaping the skills root."""
    directory = skill_directory(root, name)
    if reference not in _references(_effective(directory), directory.name):
        raise ValueError(f"Undeclared skill reference: {reference}")
    return _reference_path(root, directory, reference)


def _reference_path(root: Path, directory: Path, reference: str) -> Path:
    """Resolve a reference already declared by this owner."""
    if "\\" in reference or Path(reference).is_absolute():
        raise ValueError("Reference must use a relative POSIX path")
    resolved_root = root.resolve()
    path = (directory / reference).resolve()
    if os.name == "nt" and path.drive.startswith("\\\\?\\") and ".." in path.parts:
        # Python 3.10 can leave leading parent steps literal on extended Windows paths.
        base = directory.resolve()
        parts = Path(reference).parts
        while parts and parts[0] == "..":
            base, parts = base.parent, parts[1:]
            if not base.is_relative_to(resolved_root):
                raise ValueError("Reference must stay inside the skills root")
        path = base.joinpath(*parts).resolve()
    if not path.is_relative_to(resolved_root):
        raise ValueError("Reference must stay inside the skills root")
    if not path.is_file():
        raise ValueError(f"Missing skill reference: {reference}")
    return path
