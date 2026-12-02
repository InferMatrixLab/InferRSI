# ruff: noqa: E501, F402
"""Read both sides of a candidate from immutable Git objects."""
from __future__ import annotations

import io
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


def git(repo: Path, *args: str, stdin: bytes | None = None,
        allow_no_matches: bool = False) -> bytes:
    result = subprocess.run(["git", "--no-replace-objects", "--no-optional-locks", "-C", str(repo), *args],
                            input=stdin, capture_output=True)
    if result.returncode and not (allow_no_matches and result.returncode == 1):
        raise ValueError(result.stderr.decode(errors="replace").strip() or "Git 读取失败")
    return result.stdout


def commit_id(repo: Path, ref: str) -> str:
    return git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()


@dataclass(frozen=True)
class Change:
    status: str
    old_path: str | None
    new_path: str | None
    old_mode: str
    new_mode: str
    old_oid: str
    new_oid: str


def changes_between(repo: Path, base: str, candidate: str) -> list[Change]:
    raw = git(repo, "diff", "--raw", "-z", "--no-abbrev", "--find-renames",
              "--no-ext-diff", "--no-textconv", "--ignore-submodules=none", base, candidate, "--")
    fields = iter(raw.split(b"\0")[:-1])
    changes = []
    for entry in fields:
        old_mode, new_mode, old_oid, new_oid, status = entry[1:].decode("ascii").split()
        path = os.fsdecode(next(fields))
        dest = os.fsdecode(next(fields)) if status[0] in "RC" else path
        changes.append(Change(status, None if status[0] in "AC" else path,
                              None if status == "D" else dest, old_mode, new_mode, old_oid, new_oid))
    return changes


HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def changed_lines(repo: Path, old_oid: str, new_oid: str) -> tuple[set[int], set[int]]:
    old, new = set(), set()
    if old_oid != new_oid:
        patch = git(repo, "diff", "--text", "--unified=0", "--inter-hunk-context=0",
                    "--no-color", "--no-ext-diff", "--no-textconv", old_oid, new_oid, "--")
        for left, nleft, right, nright in HUNK.findall(patch):
            old.update(range(int(left), int(left) + int(nleft or 1)))
            new.update(range(int(right), int(right) + int(nright or 1)))
    return old, new


def blobs(repo: Path, object_ids):
    """Read batches without starting one Git process for every module in the import graph."""
    ids = list(dict.fromkeys(object_ids))
    for i in range(0, len(ids), 64):
        batch = ids[i:i + 64]
        data = io.BytesIO(git(repo, "cat-file", "--batch", stdin=("\n".join(batch) + "\n").encode("ascii")))
        for oid in batch:
            fields = data.readline().split()
            if len(fields) != 3 or fields[:2] != [oid.encode("ascii"), b"blob"]:
                raise ValueError(f"无法读取 Git blob {oid}")
            content = data.read(int(fields[2]))
            if data.read(1) != b"\n":
                raise ValueError(f"Git blob 不完整 {oid}")
            yield oid, content


def python_sources(repo: Path, commit: str, skip_dirs: set[str]):
    paths = {}
    listing = git(repo, "ls-tree", "-rz", "--full-tree", commit)
    for entry in listing.split(b"\0")[:-1]:
        header, raw_path = entry.split(b"\t", 1)
        mode, _, oid = header.decode("ascii").split()
        path = os.fsdecode(raw_path)
        if mode.startswith("100") and path.endswith(".py") and not skip_dirs.intersection(path.split("/")[:-1]):
            paths.setdefault(oid, []).append(path)
    for oid, content in blobs(repo, paths):
        for path in paths[oid]:
            yield path, content
