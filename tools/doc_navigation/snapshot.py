"""Resolve comparisons once, then read only the tracked objects in those trees."""

from __future__ import annotations

import io
import os
import subprocess
from dataclasses import dataclass

from tools.knowledge.git_read import GIT_READ, check_git_version


class Unchecked(ValueError):
    """A required input could not be checked."""


def git(*args: str, data: bytes | None = None) -> bytes:
    result = subprocess.run([*GIT_READ, *args], input=data, capture_output=True)
    if result.returncode:
        raise Unchecked(f"git {' '.join(args)} failed (exit {result.returncode})")
    return result.stdout


def commit(ref: str) -> str:
    return git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()


def revisions(
    base: str | None, head: str, *, ready: bool, expected_base: str | None
) -> dict[str, str]:
    check_git_version("Documentation navigation")
    tip = commit(head)
    if ready:
        if (base, head, expected_base) != ("HEAD^1", "HEAD", None):
            raise Unchecked("Ready requires --base HEAD^1 --head HEAD and event SHAs")
        parents = git("show", "-s", "--format=%P", tip).decode().split()
        event = [os.getenv("PR_BASE_SHA"), os.getenv("PR_HEAD_SHA")]
        if len(parents) != 2 or parents != event:
            raise Unchecked(f"{tip}: expected ordered event parents {event}, got {parents}")
        commit(parents[1])
        return {"mode": "ready", "base": parents[0], "pr_head": parents[1], "head": tip}
    if base is None:
        if expected_base is not None:
            raise Unchecked("--expected-base requires --base")
        return {"mode": "audit", "head": tip}
    local = commit(base)
    if expected_base is not None and local != expected_base:
        raise Unchecked(f"{base} resolved to {local}, expected {expected_base}")
    ancestors = git("merge-base", "--all", local, tip).decode().split()
    if len(ancestors) != 1:
        raise Unchecked(f"ambiguous merge base for {local} and {tip}")
    return {"mode": "local", "base_tip": local, "base": ancestors[0], "head": tip}


@dataclass
class Snapshot:
    tree: str
    blobs: dict[str, str]

    @classmethod
    def load(cls, revision: str) -> Snapshot:
        tree = git("rev-parse", "--verify", revision + "^{tree}").decode().strip()
        blobs = {}
        for record in git("ls-tree", "-rz", "--full-tree", tree).split(b"\0"):
            if record:
                metadata, name = record.split(b"\t", 1)
                mode, _, oid = metadata.split()
                if mode in (b"100644", b"100755"):
                    blobs[name.decode()] = oid.decode()
        return cls(tree, blobs)

    def read(self, paths: set[str]) -> dict[str, str]:
        """Batch each dependency layer. Never ask Git to resolve paths as revspecs."""
        if not paths:
            return {}
        requests = {path: self.blobs[path] for path in sorted(paths)}
        data = "".join(f"{oid}\n" for oid in requests.values()).encode()
        stream = io.BytesIO(git("cat-file", "--batch", data=data))
        texts = {}
        for path, oid in requests.items():
            header = stream.readline().split()
            if len(header) != 3 or header[:2] != [oid.encode(), b"blob"]:
                raise Unchecked(f"{path}: missing blob {oid}")
            try:
                texts[path] = stream.read(int(header[2])).decode("utf-8-sig")
            except UnicodeDecodeError as error:
                raise Unchecked(f"{path}: expected UTF-8") from error
            if stream.read(1) != b"\n":
                raise Unchecked(f"{path}: truncated blob {oid}")
        return texts
