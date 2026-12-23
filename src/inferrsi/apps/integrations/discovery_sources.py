"""Read approved Git revisions and digest-pinned documentation for local search."""

import base64
import hashlib
import ipaddress
import json
import re
import socket
import ssl
from html.parser import HTMLParser
from http.client import HTTPResponse
from urllib.parse import quote, urlencode, urlsplit

_MAX_TREE_BYTES = 8 * 1024 * 1024
_GIT = re.compile(r"(?:(gitlab|gitee):)?([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)"
                  r"@([0-9a-f]{40})(?::([A-Za-z0-9_./-]+))?")
_GITHUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}")
_HOST = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
_COMMON = {"source", "max_files", "max_bytes"}


def kind(name):
    prefix, sep, _ = name.partition(":")
    return prefix if sep and prefix in {"gitlab", "gitee", "docs"} else "github"


def _url(url):
    if (not isinstance(url, str) or len(url) > 2048 or not url.isascii()
            or not url.isprintable() or " " in url or "\\" in url):
        raise ValueError("Invalid public URL")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not _HOST.fullmatch(parsed.netloc)
            or parsed.query or parsed.fragment):
        raise ValueError("Expected a public HTTPS URL without credentials")
    return parsed


def safe_path(path):
    return (isinstance(path, str) and 0 < len(path) <= 512
            and all(p not in ("", ".", "..") for p in path.split("/"))
            and path.isprintable() and "\\" not in path)


def validate_entry(entry):
    """Return a canonical key for duplicate detection. No resolver or I/O at intake."""
    name = entry["source"]
    channel = kind(name)
    target = name.partition(":")[2]
    if channel in {"github", "gitlab", "gitee"}:
        match = _GIT.fullmatch(name)
        if (set(entry) != _COMMON | {"license_path"} or not match
                or not safe_path(match[2]) or (match[4] and not safe_path(match[4]))
                or (channel == "github" and (not _GITHUB_REPO.fullmatch(match[2])
                                             or len(match[4] or "") > 256))
                or (channel == "gitee" and match[2].count("/") != 1)
                or not safe_path(entry["license_path"])):
            raise ValueError("Invalid pinned Git source")
        return channel, match[2].lower(), match[3], match[4]
    _url(entry.get("terms_url"))
    pages = entry.get("pages")
    if (set(entry) != _COMMON | {"terms_url", "pages"} or not _HOST.fullmatch(target)
            or not isinstance(pages, dict) or not 1 <= len(pages) <= entry["max_files"]):
        raise ValueError("Expected a bounded list of approved documentation pages")
    for url, digest in pages.items():
        if (_url(url).hostname != target or not isinstance(digest, str)
                or not re.fullmatch("[a-f0-9]{64}", digest)):
            raise ValueError("Documentation must match host and SHA-256")
    return channel, target


def public_https(url, limit):
    """Connect to one checked address with hostname verification and no proxy or redirects."""
    parsed = _url(url)
    host = parsed.hostname
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not addresses:
        raise ValueError("No public address")
    for _, _, _, _, address in addresses:
        ip = ipaddress.ip_address(address[0])
        if (not ip.is_global or ip.is_multicast
                or (ip.version == 6 and ip not in ipaddress.ip_network("2000::/3"))):
            raise ValueError("Expected a public unicast address")
    family, socktype, protocol, _, address = addresses[0]
    target = parsed.path or "/"
    request = (f"GET {target} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: InferRSI-public-docs\r\n"
               "Accept-Encoding: identity\r\nConnection: close\r\n\r\n").encode("ascii")
    with socket.socket(family, socktype, protocol) as sock:
        sock.settimeout(5)
        sock.connect(address)
        with ssl.create_default_context().wrap_socket(sock, server_hostname=host) as conn:
            conn.sendall(request)
            with HTTPResponse(conn) as response:
                response.begin()
                if (response.status != 200
                        or response.getheader("Content-Encoding", "identity") != "identity"):
                    raise ValueError("Unexpected public response")
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError("Source exceeds its byte budget")
                return raw


def git_listing(name, fetch, *, license_path):
    """Expose the three forge APIs through one tree and file reader."""
    host, repo, revision, directory = _GIT.fullmatch(name).groups()
    if host is None:  # Unprefixed Git pins refer to GitHub.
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
        return tree, directory, read, base, truncated

    if host == "gitlab":
        api = f"https://gitlab.com/api/v4/projects/{quote(repo, safe='')}/repository"
        remaining = _MAX_TREE_BYTES

        def pages(path, *, recursive):
            nonlocal remaining
            params = {"ref": revision, "recursive": str(recursive).lower(), "per_page": 100}
            if path:
                params["path"] = path
            for page in range(1, 9):
                if remaining <= 0:
                    raise ValueError("GitLab listing exceeded its byte budget")
                query = urlencode({**params, "page": page})
                raw = fetch(f"{api}/tree?{query}", remaining)
                remaining -= len(raw)
                rows = json.loads(raw)
                if not isinstance(rows, list) or len(rows) > 100:
                    raise ValueError("Unexpected GitLab tree")
                yield rows
                if len(rows) < 100:
                    break

        tree = []
        for rows in pages(directory, recursive=True):
            tree.extend({**row, "sha": row["id"], "size": None} for row in rows)
        truncated = len(rows) == 100

        # A directory pin usually excludes the repository licence. Check its
        # parent at the same commit without searching unrelated subtrees.
        if not any(row["path"] == license_path for row in tree):
            parent = license_path.rpartition("/")[0]
            for rows in pages(parent, recursive=False):
                license_row = next((row for row in rows if row["path"] == license_path), None)
                if license_row:
                    tree.append({**license_row, "sha": license_row["id"], "size": None})
                    break

        def blob(sha, limit):
            return fetch(f"{api}/blobs/{sha}/raw", limit)

        base = f"https://gitlab.com/{repo}/-/blob/{revision}"
    else:
        api = f"https://gitee.com/api/v5/repos/{repo}/git"
        listing = json.loads(fetch(f"{api}/trees/{revision}?recursive=1", _MAX_TREE_BYTES))
        tree, truncated = listing["tree"], listing.get("truncated", False)

        def blob(sha, limit):
            result = json.loads(fetch(f"{api}/blobs/{sha}", 2 * limit + 4096))
            if result["sha"] != sha or result["encoding"] != "base64":
                raise ValueError("Unexpected Gitee blob")
            raw = base64.b64decode("".join(result["content"].split()), validate=True)
            if len(raw) > limit:
                raise ValueError("Gitee blob exceeds its byte budget")
            return raw

        base = f"https://gitee.com/{repo}/blob/{revision}"

    def read(row, limit):
        if not re.fullmatch("[a-f0-9]{40}", row["sha"]):
            raise ValueError("Invalid Git object ID")
        return blob(row["sha"], limit)

    return tree, directory, read, base, bool(truncated)


class _Text(HTMLParser):
    """Extract visible prose and code without following links or loading subresources."""

    hidden = {"script", "style", "noscript", "svg", "template", "nav"}

    blocks = {"p", "div", "pre", "li", "section", "h1", "h2", "h3", "h4", "h5", "h6",
              "tr", "td", "th", "br", "dl", "dt", "dd", "blockquote", "article"}

    def __init__(self):
        super().__init__()
        self.preformatted = False
        self.parts = []
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.hidden:
            self.depth += 1
        elif not self.depth and tag in self.blocks:
            self.parts.append("\n")
            if tag == "pre":
                self.preformatted = True

    def handle_endtag(self, tag):
        if tag in self.hidden:
            self.depth = max(0, self.depth - 1)
        elif not self.depth and tag in self.blocks:
            if tag == "pre":
                self.preformatted = False
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data if self.preformatted else re.sub(r"\s+", " ", data))


def _text(value):
    parser = _Text()
    parser.feed(value)
    parser.close()
    return "\n".join(" ".join(line.split()) for line in "".join(parser.parts).splitlines())


def documentation(entry, fetch):
    remaining, docs = entry["max_bytes"], []
    for url, expected in sorted(entry["pages"].items()):
        raw = fetch(url, remaining)
        remaining -= len(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected or b"\0" in raw:
            raise ValueError("Documentation content does not match its approved digest")
        body = _text(raw.decode("utf-8"))
        if not body.strip():
            raise ValueError("No visible page content")
        docs.append({"path": _url(url).path or "/", "url": url, "revision": digest,
                     "sha256": digest, "body": body})
    return {"documents": docs, "truncated": False,
            "selection": {"method": "pages", "eligible": len(docs), "fetched": len(docs)}}
