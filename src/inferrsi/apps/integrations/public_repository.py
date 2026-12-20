"""Fetch a bounded, pinned set of public documentation and search it locally."""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request

from .project_binding import grant_digest, matches_checkout
from .provider_http import open_provider_request
from .session_assist import _run_until

_MAX_FILES = 12
_MAX_FILE_BYTES = 128 * 1024
_MAX_TREE_BYTES = 8 * 1024 * 1024
_SPEC = re.compile(r"([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100})"
                   r"@([a-f0-9]{40})(?::([A-Za-z0-9_./-]{1,256}))?")


def _safe_path(path):
    return (0 < len(path) <= 512 and all(p not in ("", ".", "..") for p in path.split("/"))
            and path.isprintable() and "\\" not in path)


def repository_spec(value):
    """Only an operator-specified repository and full commit can authorize a fetch."""
    match = _SPEC.fullmatch(value)
    if not match or not _safe_path(match[1]) or (match[3] and not _safe_path(match[3])):
        raise ValueError("Expected OWNER/REPO@40-lowercase-hex-commit[:directory]")
    return value


def _approval(project_id, spec):
    """Read operator policy outside the checkout. A launch flag cannot create a grant."""
    if not re.fullmatch("[a-f0-9]{64}", project_id):
        return None
    path = Path.home() / ".config/inferrsi/public-repositories" / (project_id + ".json")
    try:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_size > 8192
                or (os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
            return None
        grant = json.loads(path.read_bytes())
        root = Path(grant["project"])
        if (not root.is_absolute() or hashlib.sha256(os.fsencode(root)).hexdigest() != project_id
                or grant["source"] != spec or grant["allow_model_previews"] is not True
                or not _safe_path(grant["license_path"])
                or not matches_checkout(root, grant["checkout"])):
            return None
        return grant_digest(grant)
    except (KeyError, TypeError, OSError, ValueError, RecursionError):
        return None


def _get(url, limit):
    # Anonymous requests to fixed origins only, with no redirects or environment proxies.
    request = Request(url, headers={"User-Agent": "InferRSI-public-docs"})
    with open_provider_request(request, timeout=5, direct_only=True) as response:
        raw = response.read(limit + 1)
        if response.status != 200 or len(raw) > limit:
            raise ValueError("Invalid public documentation response")
        return raw


def _snapshot(spec):
    """The worker receives only the frozen grant. No model input affects its requests."""
    repo, revision, directory = _SPEC.fullmatch(repository_spec(spec)).groups()
    api = f"https://api.github.com/repos/{repo}/git"
    commit = json.loads(_get(f"{api}/commits/{revision}", 256 * 1024))
    tree = commit["tree"]["sha"]
    if commit["sha"] != revision or not re.fullmatch("[a-f0-9]{40}", tree):
        raise ValueError("Wrong public commit")
    listing = json.loads(_get(f"{api}/trees/{tree}?recursive=1", _MAX_TREE_BYTES))
    if listing["sha"] != tree or listing["truncated"] is not False:
        raise ValueError("Incomplete public tree")
    candidates = {}
    truncated = False
    for row in listing["tree"]:
        path = row["path"]
        if row["type"] != "blob" or row["mode"] not in ("100644", "100755"):
            continue
        if directory and not path.startswith(directory + "/"):
            continue
        name = path.rsplit("/", 1)[-1]
        if not path.lower().endswith(".md") or not (
            directory or name == "SKILL.md" or path == "README.md" or path.startswith("docs/")
        ):
            continue
        if not _safe_path(path) or not 0 < row["size"] <= _MAX_FILE_BYTES:
            truncated = True
            continue
        candidates[path] = row
    paths = sorted(candidates, key=lambda p: (p.rsplit("/", 1)[-1] != "SKILL.md", p))
    documents = []
    for path in paths[:_MAX_FILES]:
        row = candidates[path]
        raw = _get(f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(path)}",
                   _MAX_FILE_BYTES)
        blob = b"blob %d\0" % len(raw) + raw
        if (len(raw) != row["size"] or b"\0" in raw
                or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != row["sha"]):
            raise ValueError("Unexpected public document content")
        documents.append({"path": path, "sha256": hashlib.sha256(raw).hexdigest(),
                          "body": raw.decode("utf-8")})
    return {"documents": documents, "truncated": truncated or len(paths) > _MAX_FILES}


def _snippet(body, literal, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    result = subprocess.run(
        ["rg", "--no-config", "--fixed-strings", "--ignore-case", "--color=never",
         "--no-filename", "--no-line-number", "--column", "--max-count=1",
         "--encoding", "none", "-e", literal, "-"],
        input=body.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=remaining,
    )
    if result.returncode == 1 and not result.stdout:
        return None
    column, _, line = result.stdout.partition(b":")
    if result.returncode or not column.isdigit() or not 1 <= int(column) <= len(line):
        raise ValueError("Public document search failed")
    offset = int(column) - 1
    return (line[:offset].decode()[-80:] + line[offset:].decode().rstrip("\r\n"))[:240]


def search_public(spec, literal, *, project_id, deadline):
    """Keep the deadline even if DNS, response headers or a response body stalls."""
    repo, revision, _ = _SPEC.fullmatch(repository_spec(spec)).groups()
    approval = _approval(project_id, spec)
    if approval is None:
        return {"state": "not_enabled", "items": []}
    deadline = min(time.monotonic() + 20, deadline - 1)
    if not shutil.which("rg") or deadline <= time.monotonic():
        return {"state": "unavailable", "items": []}
    try:
        output = _run_until(
            [sys.executable, "-m", __name__], stage="public snapshot", data=json.dumps(spec),
            cwd=Path(__file__).resolve().parents[3], deadline=deadline,
        )
        snapshot = json.loads(output)
        items, files = [], []
        for document in snapshot["documents"]:
            body = document.pop("body")
            files.append(document)
            snippet = _snippet(body, literal, deadline)
            if snippet is not None:
                path = document["path"]
                items.append({**document, "kind": "public_document", "locally_verified": False,
                              "title": path, "repository": repo, "revision": revision,
                              "url": f"https://github.com/{repo}/blob/{revision}/{quote(path)}",
                              "snippet": snippet})
        if _approval(project_id, spec) != approval:
            return {"state": "not_enabled", "items": []}
        return {"state": "ok", "grant_sha256": approval,
                "files": files, "truncated": snapshot["truncated"],
                "matched": len(items), "items": items}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"state": "unavailable", "items": []}


if __name__ == "__main__":
    print(json.dumps(_snapshot(json.load(sys.stdin))))
