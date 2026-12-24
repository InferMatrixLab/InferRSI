# ruff: noqa: E501, F402
"""Read both sides of a candidate from immutable Git objects."""
from __future__ import annotations

import os
import re
import subprocess
from bisect import bisect_right
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


def _git_command(repo: Path, *args: str) -> list[str]:
    return ["git", "--no-replace-objects", "--no-optional-locks", "-C", str(repo), *args]


def git(repo: Path, *args: str, stdin: bytes | None = None,
        allow_no_matches: bool = False) -> bytes:
    result = subprocess.run(_git_command(repo, *args), input=stdin, capture_output=True)
    if result.returncode and not (allow_no_matches and result.returncode == 1):
        raise ValueError(result.stderr.decode(errors="replace").strip() or "Git 读取失败")
    return result.stdout


def commit_id(repo: Path, ref: str) -> str:
    return git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()


def resolve_commit_and_tree(repo: Path, base_ref: str, candidate_ref: str) -> tuple[str, str, str, str]:
    """Resolve base and candidate commit and tree OIDs in one Git call."""
    if any(ch in ref for ref in (base_ref, candidate_ref) for ch in ("\n", "\r", "\0")):
        raise ValueError("Git 提交引用非法")
    specs = (
        f"{base_ref}^{{commit}}",
        f"{base_ref}^{{tree}}",
        f"{candidate_ref}^{{commit}}",
        f"{candidate_ref}^{{tree}}",
    )
    out = git(
        repo,
        "cat-file",
        "--batch-check=%(objectname) %(objecttype)",
        stdin=("\n".join(specs) + "\n").encode("utf-8"),
    ).decode("ascii", errors="replace").splitlines()
    expected = ("commit", "tree", "commit", "tree")
    if len(out) != 4:
        raise ValueError("Git 提交解析失败")
    oids: list[str] = []
    for line, want in zip(out, expected):
        parts = line.split()
        if len(parts) != 2 or parts[1] != want:
            raise ValueError("Git 提交解析失败")
        oids.append(parts[0])
    return oids[0], oids[1], oids[2], oids[3]


def tree_id(repo: Path, ref: str) -> str:
    return git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{tree}").decode().strip()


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


@dataclass(frozen=True)
class LineChanges:
    old: set[int]
    new: set[int]
    offsets: list[tuple[int, int]]

    def prior_line(self, line: int) -> int | None:
        if line in self.new:
            return None
        end = bisect_right(self.offsets, line, key=lambda row: row[0])
        return line + self.offsets[end - 1][1]


def changed_lines(repo: Path, old_oid: str, new_oid: str) -> LineChanges:
    old, new = set(), set()
    offsets = [(1, 0)]
    if old_oid != new_oid:
        patch = git(repo, "diff", "--text", "--unified=0", "--inter-hunk-context=0",
                    "--no-color", "--no-ext-diff", "--no-textconv", old_oid, new_oid, "--")
        for left, nleft, right, nright in HUNK.findall(patch):
            left, nleft, right, nright = int(left), int(nleft or 1), int(right), int(nright or 1)
            old.update(range(left, left + nleft))
            new.update(range(right, right + nright))
            # Git anchors empty ranges at the preceding line, including line zero.
            old_end, new_end = left + max(1, nleft), right + max(1, nright)
            offsets.append((new_end, old_end - new_end))
    return LineChanges(old, new, offsets)


def _read_blob(output, oid):
    fields = output.readline().split()
    if len(fields) != 3 or fields[:2] != [oid, b"blob"] or not fields[2].isdigit():
        raise ValueError(f"无法读取 Git blob {oid.decode('ascii')}")
    length = int(fields[2])
    content = output.read(length)
    if len(content) != length or output.read(1) != b"\n":
        raise ValueError(f"Git blob 不完整 {oid.decode('ascii')}")
    return content


# Seven SHA-1 or SHA-256 IDs with line delimiters fit even in a 512-byte pipe.
_QUERY_BATCH = 7


def blobs(repo: Path, object_ids):
    """Read one complete blob at a time from a single Git process."""
    ids = list(dict.fromkeys(object_ids))
    if not ids:
        return
    command = _git_command(repo, "cat-file", "--batch")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        assert child.stdin is not None and child.stdout is not None
        try:
            for start in range(0, len(ids), _QUERY_BATCH):
                batch = ids[start:start + _QUERY_BATCH]
                requested = [oid.encode("ascii") for oid in batch]
                # This fits in an empty input pipe even if Git is blocked on output.
                child.stdin.write(b"\n".join(requested) + b"\n")
                child.stdin.flush()
                for oid, raw_oid in zip(batch, requested):
                    yield oid, _read_blob(child.stdout, raw_oid)
            child.stdin.close()
            if child.stdout.read(1):
                raise ValueError("Git blob 输出包含额外数据")
            if status := child.wait():
                raise ValueError(f"Git blob 读取失败（退出码 {status}）")
        finally:
            if child.poll() is None:
                child.kill()
            with suppress(OSError):
                child.stdin.close()


def python_source_oids(repo: Path, commit: str, skip_dirs: set[str]) -> list[tuple[str, str]]:
    """List regular .py (path, blob_oid) pairs from a Git tree without fetching blobs."""
    entries: list[tuple[str, str]] = []
    listing = git(repo, "ls-tree", "-rz", "--full-tree", commit)
    for entry in listing.split(b"\0")[:-1]:
        header, raw_path = entry.split(b"\t", 1)
        mode, _, oid = header.decode("ascii").split()
        path = os.fsdecode(raw_path)
        if mode.startswith("100") and path.endswith(".py") and (
            not skip_dirs or not skip_dirs.intersection(path.split("/")[:-1])
        ):
            entries.append((path, oid))
    return entries


def python_sources(repo: Path, commit: str, skip_dirs: set[str]):
    paths: dict[str, list[str]] = {}
    for path, oid in python_source_oids(repo, commit, skip_dirs):
        paths.setdefault(oid, []).append(path)
    for oid, content in blobs(repo, paths):
        for path in paths[oid]:
            yield path, content
