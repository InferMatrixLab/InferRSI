"""Build offline source fixtures for released knowledge contracts."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/atomic-reader"
REPO = FIXTURES.parents[2]


def read_v034_library_original(path: str) -> bytes:
    archive_name = (
        "library-root-sources-v0.3.4.zip"
        if path in {"README.md", "skill-index.json"}
        else "task-sources-v0.3.4.zip"
    )
    with ZipFile(FIXTURES / archive_name) as archive:
        return archive.read(path)


def release_skill_index(atoms: Path) -> Path:
    (descriptor,) = (
        path for path in atoms.glob("skill-library.*.index.json")
        if json.loads(path.read_bytes()).get("register_skills") is True
    )
    return descriptor


def stage_v034_skill_registry(author: Path, pinned: Path) -> bytes:
    """Select the historical registry for a partial v0.3.4 fixture build."""
    knowledge = Path("src/inferrsi/knowledge")
    descriptor = REPO / knowledge / "atoms/skill-library.v0-3-4.index.json"
    original = read_v034_library_original("skill-index.json")
    target = pinned / knowledge / "data/skill_library/skill-index.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(original)

    registry = json.loads(descriptor.read_bytes())
    registry["register_skills"] = True
    (author / "atoms" / descriptor.name).write_bytes(json.dumps(registry).encode("utf-8"))
    return original


def stage_library_atom(descriptor: Path, author: Path, pinned: Path) -> bytes:
    """Stage a descriptor and its verified source for a partial generation build."""
    descriptor_bytes = descriptor.read_bytes()
    spec = json.loads(descriptor_bytes)
    metadata = spec["metadata"]
    span = metadata["atom"]["source_span"]
    source = metadata["sources"][span["source_index"]]
    (resource,) = spec["content"].values()
    stored_path = resource.get("path")
    stored = descriptor.parent / stored_path if stored_path is not None else None

    source_path = source["path"]
    source_digest = source["sha256"].removeprefix("sha256:")
    target = pinned / source_path
    for path in (target, REPO / source_path, stored):
        if path is not None and path.is_file():
            raw = path.read_bytes()
            if sha256(raw).hexdigest() == source_digest:
                break
    else:
        # Preserve historical test input when the current authored file has changed.
        with ZipFile(FIXTURES / "pinned-library-test-sources.zip") as archive:
            raw = archive.read(f"{source['commit']}/{source_path}")
        assert sha256(raw).hexdigest() == source_digest, source_path

    start, end = span["byte_range"]
    assert span["path"] == source_path and 0 <= start < end <= len(raw), descriptor
    body = raw[start:end]
    assert sha256(body).hexdigest() == span["sha256"].removeprefix("sha256:"), descriptor
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    (author / "atoms" / descriptor.name).write_bytes(descriptor_bytes)
    if stored_path is not None:
        assert stored.read_bytes() == body, descriptor
        local = author / "atoms" / stored_path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(body)
    return body
