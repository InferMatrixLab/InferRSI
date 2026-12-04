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


def stage_library_atom(descriptor: Path, author: Path, pinned: Path) -> bytes:
    """Stage a descriptor and its verified source for a partial generation build."""
    descriptor_bytes = descriptor.read_bytes()
    spec = json.loads(descriptor_bytes)
    metadata = spec["metadata"]
    span = metadata["atom"]["source_span"]
    source = metadata["sources"][span["source_index"]]
    (resource,) = spec["content"].values()
    stored_path = resource.get("path")
    atoms = descriptor.parent
    if atoms.name == "withheld":
        atoms = atoms.parent
    stored = atoms / stored_path if stored_path is not None else None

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
