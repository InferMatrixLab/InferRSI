"""Retain declared candidate inputs; never copy an undeclared project environment."""

import hashlib
import os
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..records.artifact_primitives import digest


@contextmanager
def stage_frozen_inputs(root: Path):
    """Publish a project's reviewed inputs only after preparation succeeds."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temporary:
        frozen = Path(temporary) / "frozen"
        yield frozen
        root.mkdir()
        frozen.rename(root / "frozen")


def isolated_git_environment():
    """Drop inherited Git settings and ignore system and global configuration."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    return {**env, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ATTR_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"}


def private_git_environment():
    """Isolate Git commands that write or read a retained candidate repository."""
    env = isolated_git_environment()
    if os.name == "nt":
        # Both fast-import and later reads must reach packs under long snapshot paths.
        env.update(
            GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.longpaths", GIT_CONFIG_VALUE_0="true"
        )
    return env


def members(source: Path, includes: list[str] | None = None) -> dict[str, Path]:
    if source.is_symlink() or not source.exists():
        raise ValueError("Candidate input is missing or symbolic")
    if source.is_file():
        return {source.name: source}
    selected = {}
    for name in includes or ["."]:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Candidate includes must be relative paths inside the project")
        entry = source / relative
        if not entry.exists():
            raise ValueError(f"Declared candidate input is missing: {name}")
        if any(p.is_symlink() for p in (entry, *entry.parents) if p.is_relative_to(source)):
            raise ValueError("Candidate inputs cannot traverse symbolic links")
        paths = entry.rglob("*") if entry.is_dir() else [entry]
        for path in paths:
            if path.is_symlink():
                raise ValueError("Candidate inputs cannot contain symbolic links")
            rel = path.relative_to(source)
            if ".git" in rel.parts or "__pycache__" in rel.parts or path.suffix == ".pyc":
                continue
            if path.is_file():
                selected[rel.as_posix()] = path
    if not selected:
        raise ValueError("Candidate snapshot has no declared files")
    return dict(sorted(selected.items()))


def describe(source: Path, includes=None, *, capture=(), byte_limit=0, single_name=None):
    """Hash members once and retain requested source bytes from the same file handles."""
    files = members(source, includes)
    single = source.is_file()
    if single and single_name is not None:
        files = {single_name: source}
    descriptors, contents = {}, {}
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    for name, path in files.items():
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Candidate member must be a regular file")
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not os.path.samestat(before, info):
                raise ValueError("Candidate member changed before opening")
            checksum = hashlib.sha256()
            data = bytearray() if name in capture and info.st_size <= byte_limit else None
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
                if data is not None:
                    if len(data) + len(block) <= byte_limit:
                        data.extend(block)
                    else:
                        data = None
            if data is not None:
                contents[name] = bytes(data)
            descriptors[name] = {"sha256": checksum.hexdigest(), "mode": stat.S_IMODE(info.st_mode)}
    identity = next(iter(descriptors.values()))["sha256"] if single else digest(descriptors)
    return identity, descriptors, contents


def identity(source: Path, includes: list[str] | None = None) -> str:
    return describe(source, includes)[0]


def retain(source: Path, destination: Path, includes: list[str] | None = None, *,
           fingerprint: bool = True) -> str | None:
    """Copy bytes, then reject a changing input set or partial snapshot."""
    source = source.absolute()
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Snapshot output must be outside the candidate inputs")
    selected = members(source, includes)
    before = identity(source, includes) if fingerprint else None
    if source.is_file():
        shutil.copyfile(source, destination)
        shutil.copymode(source, destination)
    else:
        destination.mkdir()
        for name, path in selected.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            shutil.copymode(path, target)
    if not fingerprint:
        if set(members(source, includes)) != set(selected) or (
            set(members(destination)) != set(selected)
        ):
            raise ValueError("Candidate file set changed while taking its snapshot")
        return None
    if identity(source, includes) != before or identity(destination) != before:
        raise ValueError("Candidate changed while taking its snapshot")
    return before
