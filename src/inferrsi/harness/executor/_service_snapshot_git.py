"""Seal one retained service candidate through a supervised Git import."""

import hashlib
import stat
import subprocess
import sys
from contextlib import suppress
from os import fstat
from pathlib import Path

from ..records.artifact_primitives import digest
from ._snapshot_git import SnapshotChanged, _quoted
from .candidates import members, private_git_environment

_CANDIDATE_REF = "refs/heads/candidate"


def _write_candidate_blob(stream, name, path):
    with path.open("rb") as data:
        info = fstat(data.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Snapshot inputs must be regular files")
        mode = b"100755" if info.st_mode & stat.S_IXUSR else b"100644"
        stream.write(b"M " + mode + b" inline " + _quoted(name) + b"\n")
        stream.write(b"data %d\n" % info.st_size)

        hasher = hashlib.sha256()
        remaining = info.st_size
        buffer = memoryview(bytearray(min(remaining, 1024 * 1024)))
        # Git expects exactly the declared byte count before the next command.
        while remaining:
            length = data.readinto(buffer[:remaining])
            if not length:
                break
            chunk = buffer[:length]
            stream.write(chunk)
            hasher.update(chunk)
            remaining -= length
        if remaining or data.read(1):
            raise SnapshotChanged("Snapshot length changed during import")
        stream.write(b"\n")
        return {"mode": stat.S_IMODE(info.st_mode), "sha256": hasher.hexdigest()}


def seal_candidate(repo: Path, source: Path, expected_id: str) -> str:
    """Write the existing candidate commit format to Git without an input spool."""
    env = private_git_environment()
    git = ["git", "-C", str(repo)]
    subprocess.run(["git", "init", "--quiet", "--bare", "--template=", str(repo)],
                   env=env, check=True, capture_output=True)
    paths = members(source)
    single_file = source.is_file()
    if single_file:
        paths = {"candidate.py": source}

    # Keep the finished pack as the private repository's object store.
    command = [*git, "-c", "fastimport.unpackLimit=0", "fast-import", "--quiet", "--done"]
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
        assert child.stdin is not None and child.stdout is not None
        stream = child.stdin
        try:
            header = (
                f"commit {_CANDIDATE_REF}\nmark :1\n"
                "committer InferRSI <snapshot@example.invalid> 1 +0000\ndata 0\n"
            )
            stream.write(header.encode("ascii"))
            entries = {
                name: _write_candidate_blob(stream, name, path) for name, path in paths.items()
            }
            received = entries["candidate.py"]["sha256"] if single_file else digest(entries)
            if received != expected_id:
                raise SnapshotChanged("Streamed bytes differ from the retained snapshot")
            stream.write(b"\nget-mark :1\ndone\n")
            stream.close()
            revision = child.stdout.read()
        except BaseException:
            child.kill()
            with suppress(OSError):
                child.stdin.close()
            raise
        if returncode := child.wait():
            raise subprocess.CalledProcessError(returncode, command)

    return revision.decode("ascii").strip()


def main():
    from ._git_worker import await_launch

    repo, source, snapshot_id, deadline = sys.argv[1:]
    repo = Path(repo)
    if await_launch(repo.parent, float(deadline)):
        print(seal_candidate(repo, Path(source), snapshot_id))


if __name__ == "__main__":
    main()
