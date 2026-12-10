"""Directory-tree substrate: digests, forks, and stack overlays (not git)."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def tree_digest(root: Path) -> str:
    """Stable sha256 over relative file paths + contents (excludes __pycache__)."""
    hasher = hashlib.sha256()
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.name.endswith(".pyc"):
            continue
        rel = path.relative_to(root).as_posix()
        files.append(rel)
        hasher.update(rel.encode())
        hasher.update(b"\0")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        hasher.update(digest.digest())
    hasher.update(json.dumps(files).encode())
    return hasher.hexdigest()


def fork_tree(head: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", "--exclude", "__pycache__", str(head) + "/", str(dest) + "/"],
        check=True,
    )


def _paths_matching(root: Path, globs: list[str]) -> set[str]:
    import fnmatch

    found: set[str] = set()
    for path in root.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root).as_posix()
        for pattern in globs:
            if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, pattern.rstrip("/") + "/*"):
                found.add(rel)
                break
            # directory-style glob "foo/*" also matches under foo/
            if pattern.endswith("/*") and (rel == pattern[:-2] or rel.startswith(pattern[:-1])):
                found.add(rel)
                break
    return found


def changed_files(work: Path, head: Path, globs: list[str]) -> dict[str, Path]:
    """Map relative path -> work file for in-glob files that differ from head."""
    allowed = _paths_matching(work, globs)
    out: dict[str, Path] = {}
    for rel in sorted(allowed):
        src = work / rel
        if not src.is_file():
            continue
        base = head / rel
        if base.is_file() and base.read_bytes() == src.read_bytes():
            continue
        out[rel] = src
    return out


def globs_overlap(left: list[str], right: list[str]) -> bool:
    """Conservative overlap: identical patterns or shared path prefix tokens."""
    for a in left:
        for b in right:
            if a == b:
                return True
            a_pref = a.rstrip("*").rstrip("/")
            b_pref = b.rstrip("*").rstrip("/")
            if a_pref and b_pref and (a_pref.startswith(b_pref) or b_pref.startswith(a_pref)):
                return True
    return False


def stack_onto_head(
    head: Path,
    members: list[tuple[list[str], Path]],
    dest: Path,
) -> tuple[Path, list[str]]:
    """Copy HEAD then apply each member's in-glob diffs. Returns (dest, conflict rels)."""
    fork_tree(head, dest)
    conflicts: list[str] = []
    written: dict[str, int] = {}
    for index, (globs, work) in enumerate(members):
        changes = changed_files(work, head, globs)
        for rel, src in changes.items():
            if rel in written and written[rel] != index:
                conflicts.append(rel)
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            written[rel] = index
    return dest, sorted(set(conflicts))
