"""Expose retained files as Git objects without a working tree, filters or hooks."""

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import uuid
from contextlib import suppress
from pathlib import Path, PurePosixPath

from ..records.artifact_primitives import digest
from .candidates import private_git_environment

_CACHE_VERSION = 1
_CHUNK_SIZE = 1024 * 1024
_META_SIZE_LIMIT = 64 * 1024 * 1024
_OID_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)
_WRITE_EXCL_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)


def _git_environment() -> dict[str, str]:
    env = dict(private_git_environment())
    count = int(env.get("GIT_CONFIG_COUNT", "0"))
    env.update({
        "GIT_CONFIG_COUNT": str(count + 1),
        f"GIT_CONFIG_KEY_{count}": "pack.writeReverseIndex",
        f"GIT_CONFIG_VALUE_{count}": "false",
    })
    return env


def _validate_single_file_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or "\0" in name
        or name.startswith("/")
        or name.endswith("/")
    ):
        raise ValueError("Invalid single-file logical entry path")
    posix = PurePosixPath(name)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError("Invalid single-file logical entry path")
    return posix.as_posix()


def _valid_role_name(role: object) -> bool:
    if (
        not isinstance(role, str)
        or not role
        or role == "@"
        or role.startswith("/")
        or role.endswith(("/", "."))
        or ".." in role
        or "@{" in role
    ):
        return False
    if any(ord(ch) <= 32 or ord(ch) >= 127 or ch in "~^:?*[\\" for ch in role):
        return False
    return all(
        part and not part.startswith(".") and not part.endswith(".lock")
        for part in role.split("/")
    )


def _quoted(name):
    raw = os.fsencode(name)
    return b'"' + b"".join(
        bytes((v,)) if 32 <= v < 127 and v not in (34, 92) else b"\\%03o" % v
        for v in raw
    ) + b'"'


class SnapshotChanged(ValueError):
    """The streamed bytes or file modes differ from the retained input identity."""


def _scan_snapshot(source: Path, logical_name: str) -> tuple[bool, dict[str, str | Path]]:
    if source.is_symlink() or not source.exists():
        raise ValueError("Candidate input is missing or symbolic")
    if source.is_file():
        return True, {logical_name: source}
    if not source.is_dir():
        raise ValueError("Candidate snapshot has no declared files")
    selected: dict[str, str | Path] = {}
    stack = [(str(source), "", False)]
    while stack:
        dirpath, prefix, skipped = stack.pop()
        with os.scandir(dirpath) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError("Candidate inputs cannot contain symbolic links")
                name = entry.name
                child_skipped = skipped or name in (".git", "__pycache__")
                rel = f"{prefix}/{name}" if prefix else name
                if entry.is_dir(follow_symlinks=False):
                    stack.append((entry.path, rel, child_skipped))
                elif (
                    not child_skipped
                    and not (name.endswith(".pyc") and Path(name).suffix == ".pyc")
                    and entry.is_file(follow_symlinks=False)
                ):
                    selected[rel] = entry.path
    if not selected:
        raise ValueError("Candidate snapshot has no declared files")
    return False, dict(sorted(selected.items()))


def snapshot_file_names(source: Path, *, single_file_name: str = "candidate.py") -> set[str]:
    """Return the validated logical relative paths contained in a retained snapshot."""
    logical_name = _validate_single_file_name(single_file_name)
    _, paths = _scan_snapshot(source, logical_name)
    return set(paths)


def _open_regular(path: str | Path) -> tuple[int, os.stat_result]:
    before = None
    if not hasattr(os, "O_NOFOLLOW"):
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Snapshot inputs must be regular files")
    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError("Candidate inputs cannot contain symbolic links") from exc
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Snapshot inputs must be regular files")
        if before is not None and not os.path.samestat(before, info):
            raise SnapshotChanged("Snapshot member changed before opening")
    except BaseException:
        os.close(fd)
        raise
    return fd, info


def _read_exact(fd: int, size: int) -> bytes:
    if size == 0:
        if os.read(fd, 1):
            raise SnapshotChanged("Snapshot length changed during import")
        return b""
    chunk = os.read(fd, size)
    if len(chunk) == size:
        if os.read(fd, 1):
            raise SnapshotChanged("Snapshot length changed during import")
        return chunk
    if not chunk:
        raise SnapshotChanged("Snapshot length changed during import")
    parts = [chunk]
    remaining = size - len(chunk)
    while remaining:
        more = os.read(fd, remaining)
        if not more:
            raise SnapshotChanged("Snapshot length changed during import")
        parts.append(more)
        remaining -= len(more)
    if os.read(fd, 1):
        raise SnapshotChanged("Snapshot length changed during import")
    return b"".join(parts)


def _stream_fd_digest(fd: int, remaining: int, stream=None) -> str:
    hasher = hashlib.sha256()
    while remaining:
        chunk = os.read(fd, min(remaining, _CHUNK_SIZE))
        if not chunk:
            break
        if stream is not None:
            stream.write(chunk)
        hasher.update(chunk)
        remaining -= len(chunk)
    if remaining or os.read(fd, 1):
        raise SnapshotChanged("Snapshot length changed during import")
    return hasher.hexdigest()


def _verify_snapshot_entries(
    paths: dict[str, str | Path],
    single_file: bool,
    logical_name: str,
    expected_id: str,
) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for name, path in paths.items():
        fd, info = _open_regular(path)
        try:
            size = info.st_size
            if size <= _CHUNK_SIZE:
                checksum = hashlib.sha256(_read_exact(fd, size)).hexdigest()
            else:
                checksum = _stream_fd_digest(fd, size)
            entries[name] = {"mode": stat.S_IMODE(info.st_mode), "sha256": checksum}
        finally:
            os.close(fd)
    received = entries[logical_name]["sha256"] if single_file else digest(entries)
    if received != expected_id:
        raise SnapshotChanged("Streamed bytes differ from the retained snapshot")
    return entries


def _hash_pack_file(path: Path) -> tuple[int, str]:
    fd, info = _open_regular(path)
    try:
        size = info.st_size
        checksum = _stream_fd_digest(fd, size)
        return size, checksum
    finally:
        os.close(fd)


def _baseline_cache_key(baseline_id: str, single_file: bool, logical_name: str) -> str:
    return digest({
        "version": _CACHE_VERSION,
        "baseline_id": baseline_id,
        "single_file": single_file,
        "logical_name": logical_name if single_file else "",
    })[:32]


def _has_symlink(*paths: Path) -> bool:
    return any(path.is_symlink() for path in paths)


def _safe_is_symlink(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return False


def _load_baseline_cache(
    cache_root: Path,
    entry_dir: Path,
    expected_id: str,
    single_file: bool,
    logical_name: str,
) -> tuple[str, tuple[Path, str, dict[str, dict]] | None]:
    try:
        if cache_root.is_symlink() or entry_dir.is_symlink():
            return "refuse", None
        if cache_root.exists() and not cache_root.is_dir():
            return "refuse", None
        if not entry_dir.exists():
            return "miss", None
        if not entry_dir.is_dir():
            return "corrupt", None
    except OSError:
        return "refuse", None

    meta_path = entry_dir / "meta.json"
    repo_dir = entry_dir / "repo"
    head_path = repo_dir / "HEAD"
    objects_dir = repo_dir / "objects"
    info_dir = objects_dir / "info"
    alt_path = info_dir / "alternates"
    pack_dir = objects_dir / "pack"
    try:
        if _has_symlink(
            meta_path, repo_dir, head_path, objects_dir, info_dir, alt_path, pack_dir,
        ):
            return "refuse", None
        if (
            alt_path.exists()
            or not repo_dir.is_dir()
            or not objects_dir.is_dir()
            or not info_dir.is_dir()
            or not pack_dir.is_dir()
            or not head_path.is_file()
        ):
            return "corrupt", None
    except OSError:
        return "corrupt", None

    try:
        fd, info = _open_regular(meta_path)
    except ValueError:
        return ("refuse" if _safe_is_symlink(meta_path) else "corrupt"), None
    except OSError:
        return "corrupt", None
    try:
        if info.st_size > _META_SIZE_LIMIT:
            return "corrupt", None
        raw = _read_exact(fd, info.st_size)
    except (OSError, SnapshotChanged):
        return "corrupt", None
    finally:
        os.close(fd)

    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError):
        return "corrupt", None
    expected_logical = logical_name if single_file else ""
    if (
        not isinstance(doc, dict)
        or doc.get("version") != _CACHE_VERSION
        or doc.get("baseline_id") != expected_id
        or doc.get("single_file") is not single_file
        or doc.get("logical_name") != expected_logical
    ):
        return "corrupt", None
    commit_oid = doc.get("commit_oid")
    raw_entries = doc.get("entries")
    raw_packs = doc.get("pack_files")
    if (
        not isinstance(commit_oid, str)
        or not _OID_RE.match(commit_oid)
        or not isinstance(raw_entries, dict)
        or not raw_entries
        or not isinstance(raw_packs, dict)
        or not raw_packs
    ):
        return "corrupt", None

    entries: dict[str, dict] = {}
    for name, pair in raw_entries.items():
        if (
            not isinstance(name, str)
            or not isinstance(pair, list)
            or len(pair) != 2
            or type(pair[0]) is not int
            or not (0 <= pair[0] <= 0o7777)
            or not isinstance(pair[1], str)
            or not _SHA256_RE.match(pair[1])
        ):
            return "corrupt", None
        entries[name] = {"mode": pair[0], "sha256": pair[1]}

    cached_id = (
        entries[logical_name]["sha256"]
        if single_file and list(entries) == [logical_name]
        else None if single_file else digest(entries)
    )
    if cached_id != expected_id:
        return "corrupt", None

    try:
        with os.scandir(objects_dir) as obj_entries:
            for item in obj_entries:
                if item.is_symlink():
                    return "refuse", None
                if item.name not in ("info", "pack") or not item.is_dir(follow_symlinks=False):
                    return "corrupt", None
        with os.scandir(info_dir) as info_entries:
            for item in info_entries:
                if item.is_symlink():
                    return "refuse", None
                return "corrupt", None
    except OSError:
        return "corrupt", None

    pack_stems: set[str] = set()
    idx_stems: set[str] = set()
    observed_names: set[str] = set()
    try:
        with os.scandir(pack_dir) as pack_entries:
            for item in pack_entries:
                if item.is_symlink():
                    return "refuse", None
                if not item.is_file(follow_symlinks=False):
                    return "corrupt", None
                observed_names.add(item.name)
                if item.name.endswith(".pack"):
                    pack_stems.add(item.name[:-5])
                elif item.name.endswith(".idx"):
                    idx_stems.add(item.name[:-4])
                else:
                    return "corrupt", None
    except OSError:
        return "corrupt", None

    if not (pack_stems and pack_stems == idx_stems) or observed_names != set(raw_packs):
        return "corrupt", None

    for pack_name, spec in raw_packs.items():
        if (
            not isinstance(pack_name, str)
            or "/" in pack_name
            or "\\" in pack_name
            or not isinstance(spec, list)
            or len(spec) != 2
            or type(spec[0]) is not int
            or spec[0] < 0
            or not isinstance(spec[1], str)
            or not _SHA256_RE.match(spec[1])
        ):
            return "corrupt", None
        pack_path = pack_dir / pack_name
        try:
            actual_size, actual_sha = _hash_pack_file(pack_path)
        except ValueError:
            return ("refuse" if _safe_is_symlink(pack_path) else "corrupt"), None
        except OSError:
            return "corrupt", None
        if actual_size != spec[0] or actual_sha != spec[1]:
            return "corrupt", None

    try:
        resolved_objects = objects_dir.resolve()
    except OSError:
        return "refuse", None
    return "hit", (resolved_objects, commit_oid, entries)


def _rmtree_best_effort(path: Path) -> None:
    stack = [str(path)]
    while stack:
        current = stack.pop()
        with suppress(OSError):
            st = os.lstat(current)
            if stat.S_ISDIR(st.st_mode):
                os.chmod(current, 0o700)
                with os.scandir(current) as entries:
                    for entry in entries:
                        if not entry.is_symlink():
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(entry.path)
                            else:
                                with suppress(OSError):
                                    os.chmod(entry.path, 0o600)
    with suppress(OSError):
        shutil.rmtree(path, ignore_errors=True)


def _evict_corrupt_entry(cache_root: Path, entry_dir: Path) -> bool:
    try:
        if cache_root.is_symlink() or entry_dir.is_symlink():
            return False
        trash = cache_root / f".snap-stale-{uuid.uuid4().hex}"
        entry_dir.rename(trash)
        if not trash.is_symlink() and stat.S_ISDIR(os.lstat(trash).st_mode):
            _rmtree_best_effort(trash)
        else:
            trash.unlink()
    except OSError:
        return False
    return True


def _build_baseline_cache(
    cache_root: Path,
    entry_dir: Path,
    expected0: str,
    single_file: bool,
    paths0: dict[str, str | Path],
    logical_name: str,
    env: dict[str, str],
) -> tuple[Path, str, dict[str, dict]] | None:
    try:
        if cache_root.is_symlink():
            return None
        cache_root.mkdir(parents=True, exist_ok=True)
        if cache_root.is_symlink() or entry_dir.is_symlink():
            return None
    except OSError:
        return None

    staging = cache_root / f".snap-tmp-{uuid.uuid4().hex}"
    try:
        staging.mkdir(mode=0o700)
    except OSError:
        return None

    try:
        stage_repo = staging / "repo"
        subprocess.run(
            ["git", "init", "--quiet", "--bare", "--template=", str(stage_repo)],
            env=env, check=True, capture_output=True,
        )
        command = [
            "git", "-C", str(stage_repo), "-c", "fastimport.unpackLimit=0",
            "fast-import", "--quiet", "--done",
        ]
        entries0: dict[str, dict] = {}
        with subprocess.Popen(
            command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        ) as child:
            assert child.stdin is not None and child.stdout is not None
            try:
                child.stdin.write(b"commit refs/heads/baseline\nmark :1\n")
                child.stdin.write(
                    b"committer InferRSI <snapshot@example.invalid> 1 +0000\ndata 0\n"
                )
                entries0 = {
                    name: _write_blob(child.stdin, name, path, None)
                    for name, path in paths0.items()
                }
                received = entries0[logical_name]["sha256"] if single_file else digest(entries0)
                if received != expected0:
                    raise SnapshotChanged("Streamed bytes differ from the retained snapshot")
                child.stdin.write(b"\nget-mark :1\ndone\n")
                child.stdin.close()
                commit_oid = child.stdout.read().decode("ascii").strip()
            except BaseException:
                child.kill()
                with suppress(OSError):
                    child.stdin.close()
                raise
            if returncode := child.wait():
                raise subprocess.CalledProcessError(returncode, command)

        if not _OID_RE.match(commit_oid):
            return None

        pack_dir = stage_repo / "objects" / "pack"
        pack_files: dict[str, list] = {}
        pack_stems: set[str] = set()
        idx_stems: set[str] = set()
        with os.scandir(pack_dir) as pack_entries:
            for item in pack_entries:
                if item.is_symlink() or not item.is_file(follow_symlinks=False):
                    return None
                if item.name.endswith(".pack"):
                    pack_stems.add(item.name[:-5])
                elif item.name.endswith(".idx"):
                    idx_stems.add(item.name[:-4])
                else:
                    return None
                size, sha = _hash_pack_file(Path(item.path))
                pack_files[item.name] = [size, sha]
        if not (pack_stems and pack_stems == idx_stems):
            return None

        payload = {
            "version": _CACHE_VERSION,
            "baseline_id": expected0,
            "single_file": single_file,
            "logical_name": logical_name if single_file else "",
            "commit_oid": commit_oid,
            "pack_files": pack_files,
            "entries": {name: [meta["mode"], meta["sha256"]] for name, meta in entries0.items()},
        }
        raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        if len(raw) > _META_SIZE_LIMIT:
            return None
        meta_path = staging / "meta.json"
        with os.fdopen(os.open(meta_path, _WRITE_EXCL_FLAGS, 0o600), "wb") as stream:
            stream.write(raw)

        try:
            staging.rename(entry_dir)
        except OSError:
            status, loaded = _load_baseline_cache(
                cache_root, entry_dir, expected0, single_file, logical_name,
            )
            if status == "hit" and loaded is not None:
                return loaded
            return None
        return ((entry_dir / "repo" / "objects").resolve(), commit_oid, entries0)
    except (SnapshotChanged, ValueError):
        raise
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        with suppress(OSError):
            if staging.exists():
                _rmtree_best_effort(staging)


def _import_with_cached_baseline(
    repo: Path,
    snapshots: tuple,
    logical_name: str,
    env: dict[str, str],
    objects_dir: Path,
    base_commit_oid: str,
    base_entries: dict[str, dict],
) -> str:
    info_dir = repo / "objects" / "info"
    info_dir.mkdir(parents=True, exist_ok=True)
    alt_file = info_dir / "alternates"
    alt_file.write_bytes(_quoted(objects_dir.as_posix()) + b"\n")

    command = [
        "git", "-C", str(repo), "-c", "fastimport.unpackLimit=0",
        "fast-import", "--quiet", "--done",
    ]
    role0 = snapshots[0][0]
    remaining = snapshots[1:]
    overwrites_role0 = any(role == role0 for role, _, _ in remaining)
    with subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as child:
        assert child.stdin is not None and child.stdout is not None
        try:
            previous = base_entries
            last_mark = None
            for index, (role, source, expected_id) in enumerate(remaining, 2):
                ref = f"refs/heads/{role}".encode("ascii")
                child.stdin.write(b"commit " + ref + b"\nmark :%d\n" % index)
                child.stdin.write(
                    b"committer InferRSI <snapshot@example.invalid> 1 +0000\ndata 0\n"
                )
                if index == 2:
                    child.stdin.write(b"from " + base_commit_oid.encode("ascii") + b"\n")
                else:
                    child.stdin.write(b"from :%d\n" % (index - 1))
                single_file, paths = _scan_snapshot(source, logical_name)
                for removed in sorted(previous.keys() - paths.keys()):
                    child.stdin.write(b"D " + _quoted(removed) + b"\n")
                entries = {
                    name: _write_blob(child.stdin, name, path, previous.get(name))
                    for name, path in paths.items()
                }
                received = entries[logical_name]["sha256"] if single_file else digest(entries)
                if received != expected_id:
                    raise SnapshotChanged("Streamed bytes differ from the retained snapshot")
                child.stdin.write(b"\n")
                previous = entries
                last_mark = index
            if not overwrites_role0:
                ref0 = f"refs/heads/{role0}".encode("ascii")
                child.stdin.write(
                    b"reset " + ref0 + b"\nfrom " + base_commit_oid.encode("ascii") + b"\n\n"
                )
            if last_mark is not None:
                child.stdin.write(b"get-mark :%d\ndone\n" % last_mark)
            else:
                child.stdin.write(b"done\n")
            child.stdin.close()
            revision = child.stdout.read().decode("ascii").strip()
        except BaseException:
            child.kill()
            with suppress(OSError):
                child.stdin.close()
            with suppress(OSError):
                alt_file.unlink()
            raise
        if returncode := child.wait():
            with suppress(OSError):
                alt_file.unlink()
            raise subprocess.CalledProcessError(returncode, command)
    return revision if last_mark is not None else base_commit_oid


def _import_direct(repo: Path, snapshots: tuple, logical_name: str, env: dict[str, str]) -> str:
    alt_file = repo / "objects" / "info" / "alternates"
    with suppress(FileNotFoundError):
        alt_file.unlink()
    command = [
        "git", "-C", str(repo), "-c", "fastimport.unpackLimit=0",
        "fast-import", "--quiet", "--done",
    ]
    with subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as child:
        assert child.stdin is not None and child.stdout is not None
        try:
            _write_snapshots(child.stdin, snapshots, logical_name)
            child.stdin.close()
            revision = child.stdout.read()
        except BaseException:
            child.kill()
            with suppress(OSError):
                child.stdin.close()
            raise
        if returncode := child.wait():
            raise subprocess.CalledProcessError(returncode, command)
    return revision.decode("ascii").strip()


def import_snapshots(
    repo: Path,
    snapshots,
    *,
    single_file_name: str = "candidate.py",
    cache_dir: Path | None = None,
):
    """Write each snapshot to a bare repository in one streaming fast-import."""
    logical_name = _validate_single_file_name(single_file_name)
    items = tuple(snapshots)
    if not items:
        raise ValueError("At least one snapshot is required")
    env = _git_environment()
    subprocess.run(
        ["git", "init", "--quiet", "--bare", "--template=", str(repo)],
        env=env, check=True, capture_output=True,
    )

    can_cache = (
        cache_dir is not None
        and all(len(item) == 3 and _valid_role_name(item[0]) for item in items)
        and isinstance(items[0][1], Path)
        and isinstance(items[0][2], str)
    )
    if can_cache:
        cache_root = Path(cache_dir)
        _, source0, expected0 = items[0]
        single0, paths0 = _scan_snapshot(source0, logical_name)
        key = _baseline_cache_key(expected0, single0, logical_name)
        entry_dir = cache_root / f"baseline-v{_CACHE_VERSION}-{key}"
        status, cached = _load_baseline_cache(
            cache_root, entry_dir, expected0, single0, logical_name,
        )
        if status == "hit" and cached is not None:
            objects_dir, base_commit_oid, cached_entries = cached
            actual_entries = _verify_snapshot_entries(paths0, single0, logical_name, expected0)
            if actual_entries == cached_entries:
                try:
                    return _import_with_cached_baseline(
                        repo, items, logical_name, env,
                        objects_dir, base_commit_oid, cached_entries,
                    )
                except (subprocess.CalledProcessError, BrokenPipeError):
                    _evict_corrupt_entry(cache_root, entry_dir)
                    status = "miss"
            else:
                status = "corrupt"
        if status == "corrupt":
            _evict_corrupt_entry(cache_root, entry_dir)
            status = "miss"
        if status == "miss":
            built = _build_baseline_cache(
                cache_root, entry_dir, expected0, single0, paths0, logical_name, env,
            )
            if built is not None:
                objects_dir, base_commit_oid, base_entries = built
                try:
                    return _import_with_cached_baseline(
                        repo, items, logical_name, env,
                        objects_dir, base_commit_oid, base_entries,
                    )
                except (subprocess.CalledProcessError, BrokenPipeError):
                    _evict_corrupt_entry(cache_root, entry_dir)

    return _import_direct(repo, items, logical_name, env)


def _write_snapshots(stream, snapshots, logical_name):
    previous = {}
    index = 0
    for index, (role, source, expected_id) in enumerate(snapshots, 1):
        ref = f"refs/heads/{role}".encode("ascii")
        stream.write(b"commit " + ref + b"\nmark :%d\n" % index)
        stream.write(b"committer InferRSI <snapshot@example.invalid> 1 +0000\ndata 0\n")
        if index > 1:
            stream.write(b"from :%d\n" % (index - 1))
        single_file, paths = _scan_snapshot(source, logical_name)
        for removed in sorted(previous.keys() - paths.keys()):
            stream.write(b"D " + _quoted(removed) + b"\n")
        entries = {
            name: _write_blob(stream, name, path, previous.get(name))
            for name, path in paths.items()
        }
        received = entries[logical_name]["sha256"] if single_file else digest(entries)
        if received != expected_id:
            raise SnapshotChanged("Streamed bytes differ from the retained snapshot")
        stream.write(b"\n")
        previous = entries
    if not index:
        raise ValueError("At least one snapshot is required")
    stream.write(b"get-mark :%d\ndone\n" % index)


def _write_blob(stream, name, path, inherited):
    fd, info = _open_regular(path)
    try:
        permissions = stat.S_IMODE(info.st_mode)
        size = info.st_size
        if size <= _CHUNK_SIZE:
            payload = _read_exact(fd, size)
            checksum = hashlib.sha256(payload).hexdigest()
            if (
                inherited is not None
                and inherited["mode"] == permissions
                and checksum == inherited["sha256"]
            ):
                return inherited
            mode = b"100755" if info.st_mode & stat.S_IXUSR else b"100644"
            stream.write(b"M " + mode + b" inline " + _quoted(name) + b"\ndata %d\n" % size)
            stream.write(payload)
            stream.write(b"\n")
            return {"mode": permissions, "sha256": checksum}

        if inherited is not None and inherited["mode"] == permissions:
            if _stream_fd_digest(fd, size) == inherited["sha256"]:
                return inherited
            os.lseek(fd, 0, os.SEEK_SET)
        mode = b"100755" if info.st_mode & stat.S_IXUSR else b"100644"
        stream.write(b"M " + mode + b" inline " + _quoted(name) + b"\ndata %d\n" % size)
        checksum = _stream_fd_digest(fd, size, stream)
        stream.write(b"\n")
        return {"mode": permissions, "sha256": checksum}
    finally:
        os.close(fd)


def main():
    from ._git_worker import await_launch

    repo, source, snapshot_id, deadline = sys.argv[1:]
    repo = Path(repo)
    if await_launch(repo.parent, float(deadline)):
        print(import_snapshots(repo, (("candidate", Path(source), snapshot_id),)))


if __name__ == "__main__":
    main()
