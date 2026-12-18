"""Setuptools hooks for ordinary skill catalogs. No discovery in installed code."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

LIBRARY = Path("inferrsi/knowledge/data/skill_library")
SEAL = "_skill_catalog.sha256"


def _digest(library: Path, outputs: dict[str, bytes]) -> str:
    files = {}
    for path in library.rglob("*"):
        relative = path.relative_to(library)
        if path.is_symlink():
            raise ValueError(f"Unexpected link in skill library: {relative}")
        if (path.is_file() and "__pycache__" not in relative.parts
                and path.suffix not in {".pyc", ".pyo", ".pyd"}):
            files[relative.as_posix()] = path
    digest = hashlib.sha256()
    for name in sorted(files.keys() | outputs.keys()):
        raw = outputs[name] if name in outputs else files[name].read_bytes()
        digest.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
    return digest.hexdigest()


def _checkout_catalog(project: Path) -> dict[str, bytes]:
    # Isolated build environments have no editable installation.
    sys.path.insert(0, str(project / "src"))
    try:
        from inferrsi.knowledge.atomic._skill_build import build_catalog

        catalog = build_catalog(project, "HEAD", for_package=True)
        return {key: text.encode() for key, text in catalog.items()}
    finally:
        del sys.path[0]


def stage_catalog(project: Path, destination: Path, *, sdist: bool) -> None:
    source = project / "src"
    target = destination / LIBRARY
    if (source / "inferrsi/_release_intake_generation.txt").is_file():
        if (source / LIBRARY).exists() or target.exists() or (source / SEAL).exists():
            raise ValueError("The atomic release cannot contain stock skills")
        return
    if (not (source / LIBRARY).is_dir() or not target.is_dir()
            or target.resolve().is_relative_to(source.resolve())
            or target.resolve() != destination.resolve() / LIBRARY):
        raise ValueError("Expected separate source and build skill libraries")

    if (project / ".git").exists():
        outputs = _checkout_catalog(project)
        expected = _digest(source / LIBRARY, outputs)
        for name, data in outputs.items():
            path = target / name
            if path.resolve() != target.resolve() / name:
                raise ValueError(f"Unexpected link in catalog output: {name}")
            path.parent.mkdir(exist_ok=True)
            # sdist may hard-link source files. Never overwrite the source inode.
            path.unlink(missing_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    else:
        seal = source / SEAL
        if not seal.is_file():
            raise ValueError("Build ordinary skills from a Git checkout or verified sdist")
        expected = seal.read_text(encoding="ascii").strip()
        if _digest(source / LIBRARY, {}) != expected:
            raise ValueError("Skill library digest mismatch in sdist")
    if _digest(target, {}) != expected:
        raise ValueError("Skill library digest mismatch in build output")
    if sdist:
        with (destination / SEAL).open("x", encoding="ascii", newline="\n") as stream:
            stream.write(expected + "\n")


class CatalogSdist(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        stage_catalog(Path.cwd(), Path(base_dir) / "src", sdist=True)


class CatalogBuild(build_py):
    def run(self):
        super().run()
        if not self.editable_mode:
            stage_catalog(Path.cwd(), Path(self.build_lib), sdist=False)
