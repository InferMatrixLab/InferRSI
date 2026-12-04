"""Expose retained files as Git objects without a working tree, filters or hooks."""

import hashlib
import os
import stat
import subprocess
import sys
from contextlib import suppress
from pathlib import Path, PurePosixPath

from ..records.artifact_primitives import digest
from .candidates import members, private_git_environment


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


def _quoted(name):
    # fast-import uses Git's C-style quoting. Escape bytes, not Unicode code points.
    raw = os.fsencode(name)
    return b'"' + b"".join(
        bytes((v,)) if 32 <= v < 127 and v not in (34, 92) else b"\\%03o" % v
        for v in raw
    ) + b'"'


class SnapshotChanged(ValueError):
    """The streamed bytes or file modes differ from the retained input identity."""


def import_snapshots(repo: Path, snapshots, *, single_file_name: str = "candidate.py"):
    """Write each snapshot to a bare repository in one streaming fast-import."""
    logical_name = _validate_single_file_name(single_file_name)
    env = private_git_environment()
    git = ["git", "-C", str(repo)]
    subprocess.run(["git", "init", "--quiet", "--bare", "--template=", str(repo)],
                   env=env, check=True, capture_output=True)
    # The private repository can serve its objects directly from the import pack.
    command = [*git, "-c", "fastimport.unpackLimit=0", "fast-import", "--quiet", "--done"]
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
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


def _write_snapshots(stream, snapshots, logical_name):
    previous = {}
    index = 0
    for index, (role, source, expected_id) in enumerate(snapshots, 1):
        ref = f"refs/heads/{role}".encode("ascii")
        stream.write(b"commit " + ref + b"\nmark :%d\n" % index)
        stream.write(b"committer InferRSI <snapshot@example.invalid> 1 +0000\ndata 0\n")
        if index > 1:
            stream.write(b"from :%d\n" % (index - 1))
        paths = members(source)
        single_file = source.is_file()
        if single_file:
            paths = {logical_name: source}  # Both packaged arms share a logical name.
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
    with path.open("rb") as data:
        info = os.fstat(data.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Snapshot inputs must be regular files")
        permissions = stat.S_IMODE(info.st_mode)
        buffer = memoryview(bytearray(min(info.st_size, 1024 * 1024)))
        if inherited is not None and inherited["mode"] == permissions:
            if _blob_digest(data, info.st_size, buffer) == inherited["sha256"]:
                return inherited
            data.seek(0)
        mode = b"100755" if info.st_mode & stat.S_IXUSR else b"100644"
        stream.write(b"M " + mode + b" inline " + _quoted(name) + b"\n")
        stream.write(b"data %d\n" % info.st_size)
        checksum = _blob_digest(data, info.st_size, buffer, stream)
        stream.write(b"\n")
        return {"mode": permissions, "sha256": checksum}


def _blob_digest(data, remaining, buffer, stream=None):
    hasher = hashlib.sha256()
    while remaining:
        size = data.readinto(buffer[:remaining])
        if not size:
            break
        chunk = buffer[:size]
        if stream is not None:
            stream.write(chunk)
        hasher.update(chunk)
        remaining -= size
    if remaining or data.read(1):
        raise SnapshotChanged("Snapshot length changed during import")
    return hasher.hexdigest()


def main():
    from ._git_worker import await_launch

    repo, source, snapshot_id, deadline = sys.argv[1:]
    repo = Path(repo)
    if await_launch(repo.parent, float(deadline)):
        print(import_snapshots(repo, (("candidate", Path(source), snapshot_id),)))


if __name__ == "__main__":
    main()
