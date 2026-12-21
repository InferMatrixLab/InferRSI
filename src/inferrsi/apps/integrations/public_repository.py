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
from . import discovery_sources as sources
from .project_binding import grant_digest, matches_checkout
from .provider_http import open_provider_request
from .session_assist import _run_until, valid_preview_recipient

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
        if (not isinstance(entry, dict) or not isinstance(entry.get("source"), str)
                or any(type(entry[k]) is not int or entry[k] <= 0
                       for k in ("max_files", "max_bytes"))):
            raise ValueError("Invalid public source")
        if sources.kind(entry["source"]) == "github":
            if (set(entry) != {"source", "license_path", "max_files", "max_bytes"}
                    or not _safe_path(entry["license_path"])):
                raise ValueError("Invalid GitHub source")
            repo, pin = repository_spec(entry["source"]).split("@")
            key = ("github", repo.lower(), pin)
        else:
            key = sources.validate_entry(entry, _safe_path)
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
    if not valid_preview_recipient(grant.get("recipient")):
        raise ValueError("--public-sources requires a valid administrator-approved recipient "
                         "with a model and, for chat, the final /chat/completions endpoint")
    return _catalog(grant)


def recipient_approval(project_id, policy, recipient):
    """Bind the approval to the same file read that authorized this recipient."""
    grant = _approved_grant(project_id, policy)
    if (not grant or not valid_preview_recipient(recipient)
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


class _ResponseTooLarge(ValueError):
    """A tree entry with unknown size did not fit the remaining download budget."""


def _get(url, limit):
    # Anonymous requests to fixed origins only, with no redirects or environment proxies.
    request = Request(url, headers={"User-Agent": "InferRSI-public-docs"})
    with open_provider_request(request, timeout=5, direct_only=True) as response:
        raw = response.read(limit + 1)
        if response.status != 200:
            raise ValueError("Invalid public documentation response")
        if len(raw) > limit:
            raise _ResponseTooLarge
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


def _snapshot(spec, project_id, expected, path_terms=(), catalog=None, remote_query=None):
    """Check the same grant before each request, including individual file downloads."""
    def fetch(url, limit):
        if not expected or approval(project_id, policy) != expected:
            raise _Revoked
        if channel in {"web", "docs"}:
            return sources.public_https(url, limit)
        return _get(url, limit)

    channel = sources.kind(spec)
    if catalog is None and channel != "github":
        raise _Revoked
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
    if channel in sources.QUERY_APIS:
        return sources.query_service(entry, remote_query, fetch)
    if channel == "docs":
        return sources.documentation(entry, fetch)
    if channel == "github":
        repo, revision, directory = _SPEC.fullmatch(repository_spec(spec)).groups()
        api = f"https://api.github.com/repos/{repo}/git"
        commit = json.loads(fetch(f"{api}/commits/{revision}", 256 * 1024))
        tree = commit["tree"]["sha"]
        if commit["sha"] != revision or not re.fullmatch("[a-f0-9]{40}", tree):
            raise ValueError("Wrong public commit")
        listing = json.loads(fetch(f"{api}/trees/{tree}?recursive=1", _MAX_TREE_BYTES))
        if listing["sha"] != tree or listing["truncated"] is not False:
            raise ValueError("Incomplete public tree")
        base = f"https://github.com/{repo}/blob/{revision}"
        tree, truncated = listing["tree"], False

        def read(row, limit):
            url = f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(row['path'])}"
            return fetch(url, limit)
    else:
        tree, directory, read, base, truncated = sources.git_listing(spec, fetch)

    if catalog is not None and not any(
        row["path"] == entry["license_path"] and row["type"] == "blob"
        and row["mode"] in ("100644", "100755") for row in tree
    ):
        raise ValueError("Reviewed licence path missing from pinned tree")
    candidates = {}
    for row in tree:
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
        size = row.get("size")
        invalid_size = size is not None and (
            type(size) is not int or not 0 < size <= _MAX_FILE_BYTES
        )
        if not _safe_path(path) or (size is None and channel == "github") or invalid_size:
            truncated = True
            continue
        candidates[path] = row
    if catalog is None:
        paths, method = _window(candidates, path_terms)
        remaining, count = _MAX_FILES * _MAX_FILE_BYTES, _MAX_FILES
    else:
        paths, method = sorted(candidates), "snapshot"
        remaining, count = entry["max_bytes"], entry["max_files"]
    documents = []
    for path in paths:
        if count <= 0 or remaining <= 0:
            break
        row = candidates[path]
        size = row.get("size")
        if size is not None and size > remaining:
            continue
        count -= 1
        limit = size if size is not None else min(_MAX_FILE_BYTES, remaining)
        try:
            raw = read(row, limit)
        except _ResponseTooLarge:
            if size is not None or channel != "gitlab":
                raise
            # GitLab's tree omits sizes. Charge this attempt even when we skip the file.
            remaining -= limit
            truncated = True
            continue
        blob = b"blob %d\0" % len(raw) + raw
        if ((size is not None and len(raw) != size) or len(raw) > min(_MAX_FILE_BYTES, remaining)
                or b"\0" in raw
                or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != row["sha"]):
            raise ValueError("Unexpected public document content")
        remaining -= len(raw)
        documents.append({"path": path, "url": f"{base}/{quote(path)}",
                          "sha256": hashlib.sha256(raw).hexdigest(),
                          "body": raw.decode("utf-8")})
    return {"documents": documents, "truncated": truncated or len(candidates) > len(documents),
            "selection": {"method": method, "eligible": len(candidates),
                          "fetched": len(documents)}}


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
class PublicSource:
    """One grant-bound source with separate per-consultation query-export consent."""

    name: str
    project_id: str
    policy: str | dict
    expected_grant: str
    export_queries: tuple[str, ...] = ()

    def allows_query(self, literal):
        channel = sources.kind(self.name)
        return (channel not in sources.QUERY_APIS
                or sources.can_export(channel, literal, self.export_queries))

    def approval(self) -> str | None:
        if (sources.kind(self.name) in sources.QUERY_APIS
                and not any(self.allows_query(q) for q in self.export_queries)):
            return None
        current = approval(self.project_id, self.policy)
        return current if current == self.expected_grant else None

    def lookup(self, query: str, *, deadline: float) -> DiscoveryResult:
        catalog = self.policy if isinstance(self.policy, dict) else None
        result = search_public(self.name, query, project_id=self.project_id, deadline=deadline,
                               catalog=catalog, expected_grant=self.expected_grant,
                               export_queries=self.export_queries)
        previews = tuple(item["snippet"] for item in result["items"])
        metadata = [{k: v for k, v in item.items() if k != "snippet"} for item in result["items"]]
        return DiscoveryResult({**result, "items": metadata}, previews)


def search_public(spec, literal, *, project_id, deadline, catalog=None, expected_grant=None,
                  export_queries=()):
    """Keep the deadline even if DNS, response headers or a response body stalls."""
    channel = sources.kind(spec)
    remote = channel in sources.QUERY_APIS
    if remote and (not isinstance(catalog, dict)
                   or not sources.can_export(channel, literal, export_queries)):
        return {"state": "not_enabled", "items": []}
    if channel == "github":
        repo, revision, _ = _SPEC.fullmatch(repository_spec(spec)).groups()
    elif channel in ("gitlab", "gitee"):
        repo, revision = spec.split("@", 1)
        revision = revision.split(":", 1)[0]
    else:
        repo, revision = spec, ""
    policy = spec if catalog is None else catalog
    grant = _approved_grant(project_id, policy)
    if grant is None:
        return {"state": "not_enabled", "items": []}
    deadline = min(time.monotonic() + 20, deadline - 1)
    if (not remote and not shutil.which("rg")) or deadline <= time.monotonic():
        return {"state": "unavailable", "items": []}
    expected = grant_digest(grant)
    if expected_grant is not None and expected_grant != expected:
        return {"state": "not_enabled", "items": []}
    request = {"spec": spec, "project_id": project_id, "expected": expected}
    if catalog is not None:
        if not isinstance(catalog, dict) or spec not in {e["source"] for e in grant["sources"]}:
            return {"state": "not_enabled", "items": []}
        request["catalog"] = catalog
        if remote:
            request["remote_query"] = literal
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
            snippet = raw["preview"] if remote else _snippet(raw["body"], literal, deadline)
            if snippet is not None:
                path = document["path"]
                items.append({**document, "kind": "public_document", "locally_verified": False,
                              "title": raw.get("title", path), "repository": repo,
                              "revision": raw.get("revision", revision), "url": raw["url"],
                              "snippet": snippet})
        if approval(project_id, policy) != expected:
            return {"state": "not_enabled", "items": []}
        return {"state": "ok", "grant_sha256": expected, "provider": channel,
                "query_exported": remote,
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
