"""Stage a verified catalog with --catalog-dir, or reproduce a legacy snapshot.

The staging directory is separate from the source library and contains only
skill-index.json and the two compiled files. Use --check to compare without writing.

Run from a development installation with the skills extra. The explicit source
revision must contain the indexed inputs; Git handles checkout newline filters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from inferrsi.knowledge.atomic import _skill_build, _source_snapshot
from inferrsi.knowledge.atomic._skill_build import (
    _compiled,
    _inputs,
    _json,
    _pinned,
)
from inferrsi.knowledge.atomic._skill_build import _git as _git
from inferrsi.knowledge.atomic._skill_build import _source_hashes as _source_hashes
from inferrsi.knowledge.atomic._skill_owners import Owners, discover
from inferrsi.knowledge.atomic.source_catalog import COMPILED, INPUTS

if __package__:
    from .git_read import GitVersionError, check_git_version
else:  # Direct invocation: python tools/knowledge/build_skill_index.py
    from git_read import GitVersionError, check_git_version

PROJECT = Path(__file__).resolve().parents[2]
# The runtime reads these build products alongside the canonical owners.
LIBRARY = Path("src/inferrsi/knowledge/data/skill_library")
DESTINATION = LIBRARY / COMPILED
# How those inputs are named at the pinned source revision. After the explicit
# K02 re-pin this agrees with LIBRARY, the current checkout path.
PINNED_LIBRARY = Path(_source_snapshot.LIBRARY)
REPOSITORY = _source_snapshot.REPOSITORY


def build_catalog(project: Path, source_revision: str) -> dict[str, str]:
    check_git_version("Skill index generation")
    return _skill_build.build_catalog(project, source_revision)


def build_index(project: Path, source_revision: str) -> dict[str, str]:
    """Reproduce the legacy compiled pair only when the source registry is complete."""
    check_git_version("Skill index generation")
    owners, revision, hashes = _pinned(project, source_revision)
    return _legacy(project / LIBRARY, owners, revision, hashes)


def source_inputs(root: Path) -> set[str]:
    """All registered bodies/resources plus the registry that assigns their scopes."""
    return _inputs(root, discover(root).entries)


def render_index(root: Path, revision: str, source_files: dict[str, str]) -> dict[str, str]:
    """Compile only the YAML header and Git fingerprints required by the base install."""
    return _legacy(root, discover(root), revision, source_files)


def _legacy(root: Path, owners: Owners, revision: str, hashes: dict) -> dict[str, str]:
    if owners.entries != json.loads((root / "skill-index.json").read_bytes())["skills"]:
        raise ValueError("Deriving a new registry requires a separate --catalog-dir")
    snapshot = _source_snapshot.manifest(revision, hashes[_source_snapshot.REGISTRY])
    return {_source_snapshot.MANIFEST: _json(snapshot), INPUTS: _json(_compiled(owners, hashes))}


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
