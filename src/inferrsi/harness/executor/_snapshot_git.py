"""Expose retained files as Git objects without a working tree, filters or hooks."""

import hashlib
import os
import stat
import subprocess
import sys
import tempfile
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
    with tempfile.TemporaryFile(dir=repo) as stream:
        previous = {}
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
            entries = {}
            for name, path in paths.items():
                start = stream.tell()
                entries[name] = _write_blob(stream, name, path)
                if entries[name] == previous.get(name):
                    stream.seek(start)  # Reuse the verified blob inherited from the first tree.
            received = entries[logical_name]["sha256"] if single_file else digest(entries)
            if received != expected_id:
                raise SnapshotChanged("Streamed bytes differ from the retained snapshot")
            stream.write(b"\n")
            previous = entries
        stream.write(b"done\n")
        stream.truncate()
        stream.seek(0)
        subprocess.run([*git, "fast-import", "--quiet"], env=env, stdin=stream,
                       capture_output=True, check=True)
    return subprocess.check_output(
        [*git, "rev-parse", ref.decode("ascii")], env=env, text=True
    ).strip()


def _write_blob(stream, name, path):
    with path.open("rb") as data:
        info = os.fstat(data.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Snapshot inputs must be regular files")
        mode = b"100755" if info.st_mode & stat.S_IXUSR else b"100644"
        stream.write(b"M " + mode + b" inline " + _quoted(name) + b"\n")
        stream.write(b"data %d\n" % info.st_size)
        hasher = hashlib.sha256()
        start = stream.tell()
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            stream.write(chunk)
            hasher.update(chunk)
        if stream.tell() - start != info.st_size:
            raise SnapshotChanged("Snapshot length changed during import")
        stream.write(b"\n")
        return {"mode": stat.S_IMODE(info.st_mode), "sha256": hasher.hexdigest()}


def main():
    from ._git_worker import await_launch

    repo, source, snapshot_id, deadline = sys.argv[1:]
    repo = Path(repo)
    if await_launch(repo.parent, float(deadline)):
        print(import_snapshots(repo, (("candidate", Path(source), snapshot_id),)))


if __name__ == "__main__":
    main()
