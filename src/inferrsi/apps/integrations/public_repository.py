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
import unicodedata
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request

from ...knowledge.atomic.channels import DiscoveryResult
from .project_binding import grant_digest, matches_checkout
from .provider_http import open_provider_request
from .session_assist import _run_until

_MAX_FILES = 12
_MAX_FILE_BYTES = 128 * 1024
_MAX_TREE_BYTES = 8 * 1024 * 1024
_SPEC = re.compile(r"([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100})"
                   r"@([a-f0-9]{40})(?::([A-Za-z0-9_./-]{1,256}))?")


def _safe_path(path):
    return (isinstance(path, str) and 0 < len(path) <= 512
            and all(p not in ("", ".", "..") for p in path.split("/"))
            and path.isprintable() and "\\" not in path)


def repository_spec(value):
    """Only an operator-specified repository and full commit can authorize a fetch."""
    match = _SPEC.fullmatch(value)
    if not match or not _safe_path(match[1]) or (match[3] and not _safe_path(match[3])):
        raise ValueError("Expected OWNER/REPO@40-lowercase-hex-commit[:directory]")
    return value


def _policy_bytes(project_id):
    """Walk the system policy directory without following links or trusting HOME."""
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as files:
        parent = None
        for name in ("/", "etc", "inferrsi", "public-repositories"):
            parent = os.open(name, flags, dir_fd=parent)
            files.callback(os.close, parent)
            info = os.fstat(parent)
            if info.st_uid != 0 or info.st_mode & 0o022:
                raise ValueError("Untrusted public policy directory")
        fd = os.open(project_id + ".json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=parent)
        files.callback(os.close, fd)
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022
                or info.st_size > 8192):
            raise ValueError("Untrusted public policy file")
        # A short read need not mean EOF. Probe one extra byte to detect growth.
        raw = bytearray()
        while len(raw) <= info.st_size:
            chunk = os.read(fd, info.st_size + 1 - len(raw))
            if not chunk:
                break
            raw.extend(chunk)
        if len(raw) != info.st_size:
            raise ValueError("Public policy changed while reading")
        return bytes(raw)


def _runtime_uid():
    if os.name != "posix" or os.getuid() != os.geteuid() or not os.geteuid():
        return None
    return os.geteuid()


def _catalog(grant):
    """Expose only reviewed public locators and limits in the launch plan."""
    entries = grant["sources"]
    if ("source" in grant or grant.get("allow_source_selection") is not True
            or not isinstance(entries, list) or not 1 <= len(entries) <= 8):
        raise ValueError("Invalid authorized source list")
    seen = set()
    for entry in entries:
        if (not isinstance(entry, dict)
                or set(entry) != {"source", "license_path", "max_files", "max_bytes"}
                or not _safe_path(entry["license_path"])
                or any(type(entry[k]) is not int or entry[k] <= 0
                       for k in ("max_files", "max_bytes"))):
            raise ValueError("Invalid public source")
        repo, pin = repository_spec(entry["source"]).split("@")
        # GitHub repository names are case-insensitive, tree paths are not.
        key = (repo.lower(), pin)
        if key in seen:
            raise ValueError("Repeated public source")
        seen.add(key)
    if (sum(e["max_files"] for e in entries) > 64
            or sum(e["max_bytes"] for e in entries) > 4 * 1024 * 1024):
        raise ValueError("Approved public sources exceed the snapshot budget")
    return {"sources": entries, "grant_sha256": grant_digest(grant)}


def _approved_grant(project_id, spec):
    """A public lookup requires a live administrator grant for this non-root UID."""
    uid = _runtime_uid()
    if uid is None or not re.fullmatch("[a-f0-9]{64}", project_id):
        return None
    try:
        grant = json.loads(_policy_bytes(project_id))
        root = Path(grant["project"])
        if (type(grant["uid"]) is not int or grant["uid"] != uid
                or not root.is_absolute()
                or hashlib.sha256(os.fsencode(root)).hexdigest() != project_id
                or grant["allow_model_previews"] is not True
                or type(grant.get("allow_path_ranking", False)) is not bool
                or not matches_checkout(root, grant["checkout"])):
            return None
        if isinstance(spec, str):
            if ("sources" in grant or grant["source"] != spec
                    or not _safe_path(grant["license_path"])):
                return None
        else:
            # The launch freezes both the source list and the full grant digest.
            catalog = _catalog(grant)
            if spec is not None and catalog != spec:
                return None
        return grant
    except (KeyError, TypeError, OSError, ValueError, RecursionError):
        return None


def approved_sources(root):
    """Resolve a project policy at intake without making a network request."""
    key = hashlib.sha256(os.fsencode(root.resolve(strict=True))).hexdigest()
    grant = _approved_grant(key, None)
    if grant is None:
        raise ValueError("--public-sources requires a valid administrator source list")
    return _catalog(grant)


def recipient_approval(project_id, policy, recipient):
    """Bind the approval to the same file read that authorized this recipient."""
    grant = _approved_grant(project_id, policy)
    if (not grant or not isinstance(recipient, dict) or not recipient.get("model")
            or grant.get("recipient") != recipient):
        return None
    return grant_digest(grant)


def approval(project_id, spec):
    if not isinstance(spec, (str, dict)):
        return None
    grant = _approved_grant(project_id, spec)
    return grant_digest(grant) if grant is not None else None


class _Revoked(Exception):
    """Stop scheduling new requests if the operator withdraws or changes the grant."""


def _get(url, limit):
    # Anonymous requests to fixed origins only, with no redirects or environment proxies.
    request = Request(url, headers={"User-Agent": "InferRSI-public-docs"})
    with open_provider_request(request, timeout=5, direct_only=True) as response:
        raw = response.read(limit + 1)
        if response.status != 200 or len(raw) > limit:
            raise ValueError("Invalid public documentation response")
        return raw


def _terms(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _window(candidates, terms):
    # Stable ties preserve the old Skill-first order. Never build a URL from a term.
    paths = sorted(candidates, key=lambda p: (p.rsplit("/", 1)[-1] != "SKILL.md", p))
    if len(paths) <= _MAX_FILES:
        return paths, "all"
    if not terms:
        return paths[:_MAX_FILES], "fixed"

    phrase = " " + " ".join(terms) + " "
    words = set(terms)

    def score(path):
        tokens = _terms(path[:-3])  # Drop .md, keep parent names for SKILL.md.
        return phrase in (" " + " ".join(tokens) + " "), len(words.intersection(tokens))

    ranked = sorted(paths, key=score, reverse=True)
    if not score(ranked[0])[1]:
        return paths[:_MAX_FILES], "fixed"
    selected = set(ranked[:_MAX_FILES])
    if selected == set(paths[:_MAX_FILES]):
        return paths[:_MAX_FILES], "fixed"
    # GitHub can observe the subset, but should not learn the relevance order.
    return [path for path in paths if path in selected], "path_terms"


def _snapshot(spec, project_id, expected, path_terms=(), catalog=None):
    """Check the same grant before each request, including individual file downloads."""
    def fetch(url, limit):
        if not expected or approval(project_id, policy) != expected:
            raise _Revoked
        return _get(url, limit)

    policy = spec if catalog is None else catalog
    if catalog is not None:
        if (path_terms or not isinstance(catalog, dict)
                or not expected or approval(project_id, catalog) != expected):
            raise _Revoked
        entry = next((e for e in catalog["sources"] if e["source"] == spec), None)
        if entry is None:
            raise _Revoked
    elif path_terms:
        grant = _approved_grant(project_id, spec)
        if not grant or grant_digest(grant) != expected or not grant.get("allow_path_ranking"):
            raise _Revoked
    repo, revision, directory = _SPEC.fullmatch(repository_spec(spec)).groups()
    api = f"https://api.github.com/repos/{repo}/git"
    commit = json.loads(fetch(f"{api}/commits/{revision}", 256 * 1024))
    tree = commit["tree"]["sha"]
    if commit["sha"] != revision or not re.fullmatch("[a-f0-9]{40}", tree):
        raise ValueError("Wrong public commit")
    listing = json.loads(fetch(f"{api}/trees/{tree}?recursive=1", _MAX_TREE_BYTES))
    if listing["sha"] != tree or listing["truncated"] is not False:
        raise ValueError("Incomplete public tree")
    if catalog is not None and not any(
        row["path"] == entry["license_path"] and row["type"] == "blob"
        and row["mode"] in ("100644", "100755") for row in listing["tree"]
    ):
        raise ValueError("Reviewed licence path missing from pinned tree")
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
        if (not _safe_path(path) or type(row["size"]) is not int
                or not 0 < row["size"] <= _MAX_FILE_BYTES):
            truncated = True
            continue
        candidates[path] = row
    if catalog is None:
        paths, method = _window(candidates, path_terms)
    else:
        # A snapshot's file list never depends on a search phrase.
        paths, method = [], "snapshot"
        remaining = entry["max_bytes"]
        for path in sorted(candidates):
            if len(paths) == entry["max_files"]:
                break
            if candidates[path]["size"] <= remaining:
                paths.append(path)
                remaining -= candidates[path]["size"]
    documents = []
    for path in paths:
        row = candidates[path]
        raw = fetch(f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(path)}",
                    row["size"])
        blob = b"blob %d\0" % len(raw) + raw
        if (len(raw) != row["size"] or b"\0" in raw
                or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != row["sha"]):
            raise ValueError("Unexpected public document content")
        documents.append({"path": path, "sha256": hashlib.sha256(raw).hexdigest(),
                          "body": raw.decode("utf-8")})
    return {"documents": documents, "truncated": truncated or len(candidates) > len(paths),
            "selection": {"method": method, "eligible": len(candidates), "fetched": len(paths)}}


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


@dataclass(frozen=True)
class GitHubSource:
    """One pinned Markdown scope. Only the registry can select it for the assistant."""

    name: str
    project_id: str
    policy: str | dict
    expected_grant: str

    def approval(self) -> str | None:
        current = approval(self.project_id, self.policy)
        return current if current == self.expected_grant else None

    def lookup(self, query: str, *, deadline: float) -> DiscoveryResult:
        catalog = self.policy if isinstance(self.policy, dict) else None
        result = search_public(self.name, query, project_id=self.project_id, deadline=deadline,
                               catalog=catalog, expected_grant=self.expected_grant)
        previews = tuple(item["snippet"] for item in result["items"])
        metadata = [{k: v for k, v in item.items() if k != "snippet"} for item in result["items"]]
        return DiscoveryResult({**result, "items": metadata}, previews)


def search_public(spec, literal, *, project_id, deadline, catalog=None, expected_grant=None):
    """Keep the deadline even if DNS, response headers or a response body stalls."""
    repo, revision, _ = _SPEC.fullmatch(repository_spec(spec)).groups()
    policy = spec if catalog is None else catalog
    grant = _approved_grant(project_id, policy)
    if grant is None:
        return {"state": "not_enabled", "items": []}
    deadline = min(time.monotonic() + 20, deadline - 1)
    if not shutil.which("rg") or deadline <= time.monotonic():
        return {"state": "unavailable", "items": []}
    expected = grant_digest(grant)
    if expected_grant is not None and expected_grant != expected:
        return {"state": "not_enabled", "items": []}
    request = {"spec": spec, "project_id": project_id, "expected": expected}
    if catalog is not None:
        if not isinstance(catalog, dict) or spec not in {e["source"] for e in grant["sources"]}:
            return {"state": "not_enabled", "items": []}
        request["catalog"] = catalog
    elif grant.get("allow_path_ranking"):
        request["path_terms"] = _terms(literal)
    try:
        output = _run_until(
            [sys.executable, "-m", __name__], stage="public snapshot",
            data=json.dumps(request),
            cwd=Path(__file__).resolve().parents[3], deadline=deadline,
        )
        snapshot = json.loads(output)
        if snapshot is None:
            return {"state": "not_enabled", "items": []}
        items, files = [], []
        for raw in snapshot["documents"]:
            document = {"path": raw["path"], "sha256": raw["sha256"]}
            files.append(document)
            snippet = _snippet(raw["body"], literal, deadline)
            if snippet is not None:
                path = document["path"]
                items.append({**document, "kind": "public_document", "locally_verified": False,
                              "title": path, "repository": repo, "revision": revision,
                              "url": f"https://github.com/{repo}/blob/{revision}/{quote(path)}",
                              "snippet": snippet})
        if approval(project_id, policy) != expected:
            return {"state": "not_enabled", "items": []}
        return {"state": "ok", "grant_sha256": expected,
                "files": files, "truncated": snapshot["truncated"],
                "selection": snapshot["selection"],
                "matched": len(items), "items": items}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"state": "unavailable", "items": []}


if __name__ == "__main__":
    try:
        print(json.dumps(_snapshot(**json.load(sys.stdin))))
    except _Revoked:
        print("null")
