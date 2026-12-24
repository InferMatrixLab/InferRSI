"""Resolve comparisons once, then read only the tracked objects in those trees."""

from __future__ import annotations

import io
import os
import re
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


def _merge_ref(tip: str) -> str:
    """Bind HEAD to the run's simulated merge, independently of its parents."""
    ref = os.getenv("GITHUB_REF", "")
    match = re.fullmatch(r"refs/pull/([1-9][0-9]*)/merge", ref)
    if not (
        match
        and os.getenv("GITHUB_ACTIONS") == "true"
        and os.getenv("GITHUB_EVENT_NAME") == "pull_request"
        and os.getenv("GITHUB_BASE_REF") == "main"
    ):
        raise Unchecked(f"{tip}: cannot verify the pull_request merge for main")
    # actions/checkout fetches +<GITHUB_SHA>:refs/remotes/pull/<number>/merge.
    tracking = f"refs/remotes/pull/{match[1]}/merge"
    if git("show-ref", "--verify", "--hash", tracking).decode().strip() != tip:
        raise Unchecked(f"{tracking} does not point to {tip}")
    return ref


def _ready_revisions(tip: str) -> dict[str, str]:
    parents = git("show", "-s", "--format=%P", tip).decode().split()
    base_sha = os.getenv("PR_BASE_SHA", "")
    head_sha = os.getenv("PR_HEAD_SHA", "")
    if (
        len(parents) != 2 or parents[1] != head_sha or parents[0] == parents[1]
        or not re.fullmatch(r"[0-9a-f]{40}", base_sha)
        or base_sha in {"0" * 40, head_sha, tip}
    ):
        raise Unchecked(
            f"{tip}: expected ordered event parents {[base_sha, head_sha]}, got {parents}"
        )
    if os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("GITHUB_SHA") != tip:
        raise Unchecked(f"{tip}: checkout does not match GITHUB_SHA")
    commit(parents[1])
    refs = {"base": parents[0], "pr_head": parents[1], "head": tip}
    if parents[0] == base_sha:
        return {"mode": "ready", **refs}
    return {
        "mode": "ready-merge", "merge_ref": _merge_ref(tip), **refs,
        "event_base": base_sha, "event_base_status": "unchecked",
    }


def revisions(
    base: str | None, head: str, *, ready: bool, expected_base: str | None
) -> dict[str, str]:
    check_git_version("Documentation navigation")
    tip = commit(head)
    if ready:
        if (base, head, expected_base) != ("HEAD^1", "HEAD", None):
            raise Unchecked("Ready requires --base HEAD^1 --head HEAD and event SHAs")
        return _ready_revisions(tip)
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
