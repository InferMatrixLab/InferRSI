"""Prepare the release source with the explicitly permitted Knowledge generation."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from inferrsi.knowledge.atomic.build import build_generation
from inferrsi.knowledge.atomic.composition import AtomPin
from inferrsi.knowledge.atomic.generation import (
    RELEASE_INTAKE_PIN,
    InstalledGeneration,
    filesystem_root,
    owned_path,
)
from inferrsi.knowledge.atomic.knowledge_operations import safe_path
from inferrsi.knowledge.atomic.legacy_package import LegacyPackage

REPOSITORY = "https://github.com/InferMatrixLab/InferRSI"
OPERATIONS = frozenset({"read", "retain", "redistribute"})
LEGACY_ROOTS = ("knowledge/data/skill_library", "data/skill_library")
LEGACY_PACKAGE_INPUTS = ".github/release-knowledge/legacy-package"


def _git(checkout: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", "--no-replace-objects", *args], cwd=checkout,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    )


def _export(checkout: Path, commit: str, destination: Path) -> None:
    with TemporaryDirectory(prefix="release-archive-") as temporary:
        archive_path = Path(temporary) / "source.tar"
        _git(checkout, "archive", "--format=tar", f"--output={archive_path}", commit)
        destination.mkdir()
        with tarfile.open(archive_path) as archive:
            entries = archive.getmembers()
            if any(not (entry.isfile() or entry.isdir()) for entry in entries):
                raise ValueError(f"Linked or unsupported file in Git archive {commit}")
            # The data filter calls realpath before extracting. Extended Windows
            # paths require native separators during that safety check as well.
            for entry in entries:
                entry.name = str(Path(*PurePosixPath(entry.name).parts))
            archive.extractall(destination, entries, filter="data")


def descriptor_withheld(descriptor: dict, field: str) -> bool:
    return (descriptor.get("authority") == "checkout"
            and descriptor["metadata"][field]["permissions"]["redistribute"] is False)


def _exclude_withheld_descriptors(authored: Path) -> None:
    # The exported checkout is disposable. Withheld records remain in Git.
    for family, field in (("atoms", "atom"), ("compositions", "composition")):
        for path in (authored / family).glob("*.json"):
            descriptor = json.loads(path.read_bytes())
            if descriptor_withheld(descriptor, field):
                path.unlink()


def _source_directories(
    checkout: Path, commit: str, authored: Path, roots: Path,
) -> dict[str, Path]:
    commits = set()
    for atom in (authored / "atoms").glob("*.json"):
        metadata = json.loads(atom.read_bytes())["metadata"]
        span = metadata["atom"]["source_span"]
        source = metadata["sources"][span["source_index"]]
        revision = source.get("commit", "")
        if (source.get("type") != "git" or source.get("repo") != REPOSITORY
                or not re.fullmatch(r"[0-9a-f]{40}", revision)):
            raise ValueError(f"Release source must be an exact InferRSI Git pin: {atom.name}")
        commits.add(revision)

    sources = {}
    for revision in sorted(commits):
        _git(checkout, "merge-base", "--is-ancestor", revision, commit)
        destination = roots / revision
        # Directory Skills must verify the complete original directory and its references.
        _export(checkout, revision, destination)
        sources[revision] = destination
    return sources


def _publication_grant(document: dict) -> tuple[str, frozenset[AtomPin]]:
    identifier = document["generation"]
    operations = document["operations"]
    pins = frozenset(AtomPin(ref, revision) for ref, revision in document["pins"].items())
    if (not re.fullmatch(r"sha256:[0-9a-f]{64}", identifier) or not pins
            or not isinstance(operations, list) or sorted(operations) != sorted(OPERATIONS)):
        raise ValueError(
            "Release grant requires an exact generation, Bundle pins and publication rights"
        )
    return identifier, pins


def _legacy_publication(
    staged: Path, grant: dict,
) -> tuple[Path | None, frozenset[AtomPin]]:
    if "legacy_index_sha256" not in grant:
        return None, frozenset()

    expected = grant["legacy_index_sha256"]
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Release grant requires an exact legacy package index SHA-256")
    directory = owned_path(staged, LEGACY_PACKAGE_INPUTS)
    members = LegacyPackage.read_files(directory, index_sha256=expected)
    package = LegacyPackage.from_files(members)
    return directory, frozenset(caller.proof.pin for caller in package.callers)


def rebuild_generation(
    checkout: Path, commit: str, root: Path, grant: dict,
) -> tuple[Path, InstalledGeneration]:
    """Rebuild only in a fresh temporary export. Do not mark or publish a release here."""
    expected, pins = _publication_grant(grant)
    staged = root / "source"
    _export(checkout, commit, staged)
    package = staged / "src/inferrsi"
    authored = package / "knowledge"
    target = package / "_atomic"
    if target.exists() or target.is_symlink():
        raise ValueError("Atomic release must start without a staged generation")
    _exclude_withheld_descriptors(authored)
    legacy_package, legacy_pins = _legacy_publication(staged, grant)
    permitted_pins = pins | legacy_pins
    roots = _source_directories(checkout, commit, authored, root)
    build_generation(
        authored, target, source_roots=roots, legacy_package=legacy_package,
        permits=lambda pin, operation: pin in permitted_pins and operation in OPERATIONS,
    )
    installation = InstalledGeneration(target, expected=expected, allow_install_cache=False)
    if {AtomPin(ref, entry["revision"]) for ref, entry in installation.catalog.items()} != pins:
        raise ValueError("Release grant differs from the staged Bundle pins")
    if {record.pin for record in installation.legacy_packages.values()} != legacy_pins:
        raise ValueError("Release grant differs from the staged legacy package pins")
    return staged, installation


def stage_release(checkout: Path, commit: str, destination: Path) -> tuple[Path, str | None]:
    # Imported lazily so tool modules still import on the package's Python 3.10 floor.
    import tomllib

    checkout = checkout.resolve(strict=True)
    head = _git(checkout, "rev-parse", "HEAD").decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or head != commit:
        raise ValueError("Release checkout does not match the planned commit")
    if _git(checkout, "status", "--porcelain"):
        raise ValueError("Release checkout is dirty")
    installed = checkout / "src/inferrsi/_atomic"
    if installed.exists() or installed.is_symlink():
        raise ValueError("Release checkout must start without a staged generation")
    marker = checkout / "src/inferrsi" / RELEASE_INTAKE_PIN
    if marker.exists() or marker.is_symlink():
        raise ValueError("Release checkout must start without an Intake generation pin")
    config = tomllib.loads(_git(checkout, "show", f"{commit}:pyproject.toml").decode())
    settings = config["tool"]["inferrsi"]["release"]
    mode = settings.get("knowledge_mode", "legacy")
    if mode == "legacy" and "knowledge_grant" not in settings:
        return checkout, None
    if mode != "atomic" or "knowledge_grant" not in settings:
        raise ValueError("Atomic release mode requires a reviewed tracked Knowledge grant")

    grant_path = safe_path(settings["knowledge_grant"])
    grant = json.loads(_git(checkout, "show", f"{commit}:{grant_path}"))
    destination = filesystem_root(destination)
    physical_checkout = filesystem_root(checkout)
    if (destination.resolve() != destination or destination.is_relative_to(physical_checkout)
            or physical_checkout.is_relative_to(destination) or destination.exists()):
        raise ValueError("Release staging requires a fresh physical directory outside the checkout")

    with TemporaryDirectory(prefix="release-knowledge-", dir=destination.parent) as temporary:
        staged, installation = rebuild_generation(checkout, commit, Path(temporary), grant)
        package = staged / "src/inferrsi"
        for authoring_root in (*LEGACY_ROOTS, "knowledge/atoms", "knowledge/compositions"):
            path = owned_path(package, authoring_root)
            if path.exists():
                shutil.rmtree(path)
        with owned_path(package, RELEASE_INTAKE_PIN).open("xb") as marker:
            marker.write(f"{installation.generation}\n".encode("ascii"))
        staged.rename(destination)
    return destination, installation.generation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    try:
        source, generation = stage_release(Path.cwd(), args.commit, args.destination)
    except (ValueError, OSError, KeyError, tarfile.TarError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"Release staging failed: {error}\n")
    print(f"source={source}")
    print(f"generation={generation or ''}")


if __name__ == "__main__":
    main()
