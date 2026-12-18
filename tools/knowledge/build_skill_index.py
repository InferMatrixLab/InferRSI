"""Stage a verified catalog with --catalog-dir, or reproduce a legacy snapshot.

The staging directory is separate from the source library and contains only
skill-index.json and the two compiled files. Use --check to compare without writing.

Run from a development installation with the skills extra. The explicit source
revision must contain the indexed inputs; Git handles checkout newline filters.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from inferrsi.knowledge.atomic import _source_snapshot
from inferrsi.knowledge.atomic.skill_catalog import is_bytecode_cache
from inferrsi.knowledge.atomic.source_catalog import COMPILED, INPUTS

if __package__:
    from .git_read import GIT_READ, GitVersionError, check_git_version
    from .skill_owners import ROUTES, Owners, discover
else:  # Direct invocation: python tools/knowledge/build_skill_index.py
    from git_read import GIT_READ, GitVersionError, check_git_version
    from skill_owners import ROUTES, Owners, discover

PROJECT = Path(__file__).resolve().parents[2]
# The runtime reads these build products alongside the canonical owners.
LIBRARY = Path("src/inferrsi/knowledge/data/skill_library")
DESTINATION = LIBRARY / COMPILED
# How those inputs are named at the pinned source revision. After the explicit
# K02 re-pin this agrees with LIBRARY, the current checkout path.
PINNED_LIBRARY = Path(_source_snapshot.LIBRARY)
REPOSITORY = _source_snapshot.REPOSITORY


def _git(project: Path, *args: str) -> bytes:
    return subprocess.run(
        [*GIT_READ, "-C", str(project), *args], check=True, capture_output=True
    ).stdout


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
    check_git_version("Skill index generation")
    revision = _git(project, "rev-parse", "--verify", "--end-of-options",
                    f"{source_revision}^{{commit}}").decode().strip()
    root = project / LIBRARY
    owners = discover(root)
    prefix = PINNED_LIBRARY.as_posix() + "/"
    prefixes = tuple(prefix + item["path"] + "/" for item in owners.entries.values())
    inputs = _inputs(root, owners.entries)

    def discovery(path: str) -> bool:
        return path.endswith("/SKILL.md") or path == prefix + ROUTES.as_posix()

    inputs.update(prefix + relative.as_posix() for relative in owners.dependencies)
    tracked = _git(project, "ls-tree", "-rz", revision, "--", str(PINNED_LIBRARY))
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
                     "--", str(PINNED_LIBRARY)).decode().split("\0"))
    if dirty & inputs:
        raise ValueError("Skill inputs differ from the source revision; commit sources first")
    return owners, revision, _source_hashes(project, revision, inputs, verify_checkout=True)


def _json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def build_catalog(project: Path, source_revision: str) -> dict[str, str]:
    """Render a complete staging set. Only actual Git bytes get Git fingerprints."""
    owners, revision, hashes = _pinned(project, source_revision)
    registry = _json({"schema_version": 1, "skills": owners.entries})
    snapshot = _source_snapshot.manifest(revision, hashes[_source_snapshot.REGISTRY])
    snapshot.update(schema_version=2, derived_registry_sha256=hashlib.sha256(
        registry.encode("utf-8")
    ).hexdigest())
    return {
        "skill-index.json": registry,
        f"{COMPILED}/{INPUTS}": _json(_compiled(owners, hashes)),
        f"{COMPILED}/{_source_snapshot.MANIFEST}": _json(snapshot),
    }


def build_index(project: Path, source_revision: str) -> dict[str, str]:
    """Reproduce the legacy compiled pair only when the source registry is complete."""
    owners, revision, hashes = _pinned(project, source_revision)
    return _legacy(project / LIBRARY, owners, revision, hashes)


def source_inputs(root: Path) -> set[str]:
    """All registered bodies/resources plus the registry that assigns their scopes."""
    return _inputs(root, discover(root).entries)


def _inputs(root: Path, entries: dict) -> set[str]:
    return {_source_snapshot.REGISTRY} | {
        f"{PINNED_LIBRARY.as_posix()}/{path.relative_to(root).as_posix()}"
        for item in entries.values()
        for path in (root / item["path"]).rglob("*")
        if path.is_file() and not is_bytecode_cache(path)
    }


def render_index(root: Path, revision: str, source_files: dict[str, str]) -> dict[str, str]:
    """Compile only the YAML header and Git fingerprints required by the base install."""
    return _legacy(root, discover(root), revision, source_files)


def _legacy(root: Path, owners: Owners, revision: str, hashes: dict) -> dict[str, str]:
    if owners.entries != json.loads((root / "skill-index.json").read_bytes())["skills"]:
        raise ValueError("Deriving a new registry requires a separate --catalog-dir")
    snapshot = _source_snapshot.manifest(revision, hashes[_source_snapshot.REGISTRY])
    return {_source_snapshot.MANIFEST: _json(snapshot), INPUTS: _json(_compiled(owners, hashes))}


def _compiled(owners: Owners, hashes: dict[str, str]) -> dict:
    compiled = {}
    files = sorted(hashes.items())
    for name, registration in owners.entries.items():
        prefix = f"{PINNED_LIBRARY.as_posix()}/{registration['path']}/"
        compiled[name] = {
            "header": owners.headers[name],
            "files": {p[len(prefix):]: digest for p, digest in files if p.startswith(prefix)},
        }
    return compiled


def _write(root: Path, outputs: dict[str, str]) -> None:
    for name, text in outputs.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def _publish(destination: Path, outputs: dict[str, str]) -> None:
    if destination.exists():
        raise ValueError("Use a fresh --catalog-dir for a changed catalog")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "catalog"
        _write(stage, outputs)
        for name, text in outputs.items():
            if (stage / name).read_bytes() != text.encode("utf-8"):
                raise OSError(f"Incomplete staged catalog: {name}")
        stage.rename(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--catalog-dir", type=Path, help="Dedicated output for the full catalog")
    args = parser.parse_args(argv)
    try:
        if args.catalog_dir:
            destination = args.catalog_dir.resolve()
            library = (PROJECT / LIBRARY).resolve()
            if destination.is_relative_to(library) or library.is_relative_to(destination):
                raise ValueError("Stage the catalog outside the source library")
            outputs = build_catalog(PROJECT, args.source_revision)
        else:
            destination = PROJECT / DESTINATION
            outputs = build_index(PROJECT, args.source_revision)
    except GitVersionError as error:
        parser.error(str(error))
    for name in outputs:
        target = destination / name
        if target.resolve() != target or (target.exists() and target.stat().st_nlink > 1):
            raise ValueError("Catalog outputs cannot follow links")
    existing = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*") if path.is_file()
    }
    stale = existing - outputs.keys()
    changed = [
        path for path, content in outputs.items()
        if not (destination / path).is_file()
        or (destination / path).read_bytes() != content.encode("utf-8")
    ]
    if args.check:
        if stale or changed:
            print("Skill index drift: " + ", ".join(sorted(stale | set(changed))))
            return 1
        print("Compiled catalog inputs match the registered skills")
        return 0
    if stale:
        raise ValueError("Remove obsolete generated files explicitly: " + ", ".join(sorted(stale)))
    if args.catalog_dir:
        if changed:
            _publish(destination, outputs)
    else:
        _write(destination, {name: outputs[name] for name in changed})
    print("Wrote compiled catalog inputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
