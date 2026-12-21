"""Enforce the project grant and budget for one explicit public lookup."""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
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

_MAX_FILE_BYTES = 128 * 1024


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
        key = sources.validate_entry(entry)
        if key in seen:
            raise ValueError("Repeated public source")
        seen.add(key)
    if (sum(e["max_files"] for e in entries) > 64
            or sum(e["max_bytes"] for e in entries) > 4 * 1024 * 1024):
        raise ValueError("Approved public sources exceed the snapshot budget")
    return {"sources": entries, "grant_sha256": grant_digest(grant)}


def _live_catalog(project_id, expected=None):
    """Read one operator grant. Recheck the checkout, caller and full grant on every use."""
    uid = _runtime_uid()
    if uid is None or not re.fullmatch("[a-f0-9]{64}", project_id):
        return None, None
    try:
        grant = json.loads(_policy_bytes(project_id))
        root = Path(grant["project"])
        if (type(grant["uid"]) is not int or grant["uid"] != uid
                or not root.is_absolute()
                or hashlib.sha256(os.fsencode(root)).hexdigest() != project_id
                or grant["allow_model_previews"] is not True
                or not matches_checkout(root, grant["checkout"])):
            return None, None
        catalog = _catalog(grant)
        if expected is not None and catalog["grant_sha256"] != expected:
            return None, None
        return catalog, grant.get("recipient")
    except (KeyError, TypeError, OSError, ValueError, RecursionError):
        return None, None


def approved_sources(root):
    """Resolve a project policy at intake without making a network request."""
    key = hashlib.sha256(os.fsencode(root.resolve(strict=True))).hexdigest()
    catalog, recipient = _live_catalog(key)
    if catalog is None:
        raise ValueError("--public-sources requires a valid administrator source list")
    if not valid_preview_recipient(recipient):
        raise ValueError("--public-sources requires a valid administrator-approved recipient "
                         "with a model and, for chat, the final /chat/completions endpoint")
    return catalog


def approved_channels(project_id, policy, recipient, export_queries):
    """Bind source selection to the same grant that approved the recipient."""
    catalog, approved = _live_catalog(project_id)
    if (not catalog or catalog != policy or not valid_preview_recipient(recipient)
            or recipient != approved):
        return ()
    return tuple(PublicSource(entry["source"], project_id, catalog["grant_sha256"], export_queries)
                 for entry in catalog["sources"])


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


def _snapshot(spec, project_id, expected, remote_query=None):
    """Load only the selected entry from the live grant. Stop on any change."""
    catalog, _ = _live_catalog(project_id, expected)
    if not catalog or not expected:
        raise _Revoked
    entry = next((e for e in catalog["sources"] if e["source"] == spec), None)
    channel = sources.kind(spec)
    if entry is None or (channel not in sources.QUERY_APIS and remote_query is not None):
        raise _Revoked

    def fetch(url, limit):
        if not _live_catalog(project_id, expected)[0]:
            raise _Revoked
        if channel in {"web", "docs"}:
            return sources.public_https(url, limit)
        return _get(url, limit)

    if channel in sources.QUERY_APIS:
        return sources.query_service(entry, remote_query, fetch)
    if channel == "docs":
        return sources.documentation(entry, fetch)
    tree, directory, read, base, truncated = sources.git_listing(spec, fetch)
    if not any(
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
        if not sources.safe_path(path) or (size is None and channel == "github") or invalid_size:
            truncated = True
            continue
        candidates[path] = row
    remaining, count = entry["max_bytes"], entry["max_files"]
    documents = []
    for path, row in sorted(candidates.items()):
        if count <= 0 or remaining <= 0:
            break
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
            "selection": {"method": "snapshot", "eligible": len(candidates),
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
        catalog, _ = _live_catalog(self.project_id, self.expected_grant)
        return self.expected_grant if catalog else None

    def lookup(self, query: str, *, deadline: float) -> DiscoveryResult:
        """ChannelRegistry checks approval before dispatch and before returning the result."""
        if not self.allows_query(query):
            return DiscoveryResult({"state": "not_enabled", "items": []})
        channel = sources.kind(self.name)
        remote = channel in sources.QUERY_APIS
        deadline = min(time.monotonic() + 20, deadline - 1)
        if deadline <= time.monotonic() or (not remote and not shutil.which("rg")):
            return DiscoveryResult({"state": "unavailable", "items": []})
        request = {"spec": self.name, "project_id": self.project_id,
                   "expected": self.expected_grant}
        if remote:
            request["remote_query"] = query
        try:
            # A separate worker enforces the wall clock even when a network call stalls.
            output = _run_until(
                [sys.executable, "-m", __name__], stage="public snapshot",
                data=json.dumps(request),
                cwd=Path(__file__).resolve().parents[3], deadline=deadline,
            )
            snapshot = json.loads(output)
            if snapshot is None:
                return DiscoveryResult({"state": "not_enabled", "items": []})
            repo, _, revision = self.name.partition("@")
            items, files, previews = [], [], []
            for raw in snapshot["documents"]:
                path = raw["path"]
                document = {"path": path, "sha256": raw["sha256"]}
                files.append(document)
                text = raw["preview"] if remote else _snippet(raw["body"], query, deadline)
                if text is not None:
                    previews.append(text)
                    items.append({**document, "kind": "public_document", "locally_verified": False,
                                  "title": raw.get("title", path), "repository": repo,
                                  "revision": raw.get("revision", revision.partition(":")[0]),
                                  "url": raw["url"]})
        except subprocess.TimeoutExpired:
            return DiscoveryResult({"state": "unavailable", "items": []})
        return DiscoveryResult({
            "state": "ok", "grant_sha256": self.expected_grant, "provider": channel,
            "query_exported": remote, "files": files, "truncated": snapshot["truncated"],
            "selection": snapshot["selection"], "matched": len(items), "items": items,
        }, tuple(previews))


if __name__ == "__main__":
    try:
        print(json.dumps(_snapshot(**json.load(sys.stdin))))
    except _Revoked:
        print("null")
