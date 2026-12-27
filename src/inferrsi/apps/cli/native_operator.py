"""Read a pinned Ascend operator guide for a verified local checkout."""

from __future__ import annotations

import os
import re
import subprocess
from copy import copy
from pathlib import Path

from ...knowledge.atomic._skill_owners import checkout_project
from ...knowledge.atomic.knowledge_find import find
from ...knowledge.atomic.knowledge_operations import KnowledgeReader
from .arguments import _read_parser
from .atomic_knowledge import AtomicKnowledgeCLI

_GUIDE_REF = "checkout:kernel-writing-guide"
READY_STATUSES = frozenset({"guide_ready", "source_guide_ready"})
_GIT_CHECKOUT_OVERRIDES = {
    "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
}
_COMMIT_ID = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")


def _git(cwd: Path, *args: str) -> str:
    env = {
        name: value for name, value in os.environ.items()
        if name.upper() not in _GIT_CHECKOUT_OVERRIDES
    }
    env["GIT_NO_LAZY_FETCH"] = "1"
    result = subprocess.run(
        ["git", "--no-optional-locks", "--no-replace-objects", *args],
        cwd=cwd, env=env, capture_output=True, timeout=10, check=False,
        encoding="utf-8", errors="surrogateescape",
    )
    return result.stdout.removesuffix("\n") if result.returncode == 0 else ""


def native_operator_preflight(
    knowledge: AtomicKnowledgeCLI | None, *, target: str, revision: str, context: str,
    target_checkout: Path | None = None, skill_root: Path | None = None,
) -> dict:
    """Return a read-only preflight result, including the pinned guide when delivered."""
    result = {"target": target, "target_revision": revision}
    if target_checkout is None:
        return {**result, "status": "target_checkout_unconfirmed"}
    cwd = Path.cwd()
    try:
        root = _git(cwd, "rev-parse", "--show-toplevel")
        if not root:
            return {**result, "status": "checkout_unavailable"}
        if not Path(root).samefile(target_checkout):
            return {
                **result, "status": "target_checkout_mismatch",
                "checkout_root": root, "target_checkout": str(target_checkout),
            }
        head = _git(cwd, "rev-parse", "--verify", "HEAD^{commit}")
        if not head:
            return {**result, "status": "checkout_unavailable"}
        result["checkout_commit"] = head
        full_commit = _COMMIT_ID.fullmatch(revision) is not None
        revision_object = revision
        if not full_commit:
            tag = "refs/tags/" + revision.removeprefix("refs/tags/")
            revision_object = _git(cwd, "show-ref", "--verify", "--hash", tag)
        commit = (
            _git(cwd, "rev-parse", "--verify", "--end-of-options", revision_object + "^{commit}")
            if revision_object else ""
        )
    except (OSError, subprocess.TimeoutExpired):
        return {**result, "status": "checkout_unavailable"}
    if not commit or (full_commit and commit != revision.lower()):
        return {**result, "status": "target_version_unavailable"}
    if commit != head:
        return {**result, "status": "checkout_revision_mismatch", "target_commit": commit}
    query = f"kernel-writing-guide {target} {revision} {context}".strip()
    result["find_query"] = query
    resource = (
        "playbooks/optimization/kernel-writing-guide/references/"
        f"{target}-custom-operator-development.md"
    )
    if knowledge is not None:
        return {**result, **_sealed_guide(knowledge, query, resource)}
    if skill_root is None:
        return {**result, "status": "installed_knowledge_unavailable"}
    return {**result, **_library_guide(skill_root, query, resource)}


def _sealed_guide(knowledge: AtomicKnowledgeCLI, query: str, resource: str) -> dict:
    matches = find(
        query, knowledge.corpus(("skill",), backend="ascend"), limit=5,
        backend="ascend", registry=None, render=knowledge.find_view,
    )
    result = {"knowledge_generation": knowledge.generation}
    read_args = _guide_read_args(matches)
    if not (
        len(read_args) == 6
        and read_args[:3] == ["read", _GUIDE_REF, "--revision"]
        and read_args[4:] == ["--layer", "L0"]
        and re.fullmatch(r"sha256:[0-9a-f]{64}", read_args[3])
    ):
        return {**result, "status": "pinned_guide_unavailable"}

    selection = _read_parser().parse_args(read_args)
    base_guide = knowledge.read(selection)
    result["read_args"] = read_args
    if base_guide["status"] != "delivered":
        return {**result, "status": "pinned_guide_unavailable", "read_status": base_guide["status"]}
    attachment = copy(selection)
    attachment.layer = "L3"
    attachment.resource = resource
    guide = knowledge.read(attachment)
    delivered = guide["status"] == "delivered" and guide.get("content")
    return {
        **result,
        "status": "guide_ready" if delivered else "guide_resource_unavailable",
        "guide": guide,
    }


def _guide_read_args(matches: dict) -> list[str]:
    return next((
        item.get("read_args", []) for item in matches["items"]
        if item.get("kind") == "skill" and item.get("id") == "kernel-writing-guide"
    ), [])


def _library_guide(root: Path, query: str, resource: str) -> dict:
    """Only for an unsealed installation (editable or wheel) selected by _skill_library."""
    source = "source_checkout" if checkout_project(root) is not None else "packaged_data"
    result = {"knowledge_source": source, "status": "pinned_guide_unavailable"}
    try:
        reader = KnowledgeReader(skill_root=root)
        matches = reader.find(query, kinds=("skill",), backend="ascend", registry=None)
        args = _guide_read_args(matches)
        if args[:2] != ["read", _GUIDE_REF] or "--revision" not in args:
            return result
        pin = _read_parser().parse_args(args).revision
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", pin or ""):
            return result
        result.update(read_args=args, guide_revision=pin)
        content = reader.resource(_GUIDE_REF, resource, revision=pin).decode("utf-8")
    except (OSError, ValueError):
        return result
    if not content.strip():
        return {**result, "status": "guide_resource_unavailable"}
    return {
        **result, "status": "source_guide_ready",
        "guide": {"ref": _GUIDE_REF, "revision": pin, "resource": resource, "content": content},
    }
