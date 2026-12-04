"""Seal one retained service candidate through a supervised Git import."""

import subprocess
import sys
from contextlib import suppress
from pathlib import Path

from ..records.artifact_primitives import digest
from ._snapshot_git import SnapshotChanged, _write_blob
from .candidates import members, private_git_environment

_CANDIDATE_REF = "refs/heads/candidate"


class _CountingWriter:
    def __init__(self, pipe):
        self._pipe = pipe
        self._position = 0

    def write(self, data):
        written = self._pipe.write(data)
        self._position += written
        return written

    def tell(self):
        return self._position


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

    command = [*git, "fast-import", "--quiet", "--done"]
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.DEVNULL) as child:
        assert child.stdin is not None
        stream = _CountingWriter(child.stdin)
        try:
            header = (
                f"commit {_CANDIDATE_REF}\nmark :1\n"
                "committer InferRSI <snapshot@example.invalid> 1 +0000\ndata 0\n"
            )
            stream.write(header.encode("ascii"))
            entries = {name: _write_blob(stream, name, path) for name, path in paths.items()}
            received = entries["candidate.py"]["sha256"] if single_file else digest(entries)
            if received != expected_id:
                raise SnapshotChanged("Streamed bytes differ from the retained snapshot")
            stream.write(b"\ndone\n")
            child.stdin.close()
        except BaseException:
            child.kill()
            with suppress(OSError):
                child.stdin.close()
            raise
        if returncode := child.wait():
            raise subprocess.CalledProcessError(returncode, command)

    return subprocess.check_output([*git, "rev-parse", _CANDIDATE_REF], env=env, text=True).strip()


def main():
    from ._git_worker import await_launch

    repo, source, snapshot_id, deadline = sys.argv[1:]
    repo = Path(repo)
    if await_launch(repo.parent, float(deadline)):
        print(seal_candidate(repo, Path(source), snapshot_id))


if __name__ == "__main__":
    main()
