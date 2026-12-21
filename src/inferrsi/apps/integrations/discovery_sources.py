"""Approved public sources. Only the query APIs receive the selected search text."""

import base64
import hashlib
import ipaddress
import json
import re
import socket
import ssl
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from http.client import HTTPResponse
from urllib.parse import quote, urlencode, urlsplit

_MAX_TREE_BYTES = 8 * 1024 * 1024
_GIT = re.compile(r"(?:(gitlab|gitee):)?([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)"
                  r"@([0-9a-f]{40})(?::([A-Za-z0-9_./-]+))?")
_GITHUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}")
_HOST = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
_CATEGORY = re.compile(r"(?:all|[a-z][a-z0-9-]*(?:\.[A-Z]{2})?)")
_ARXIV_ID = re.compile(r"(?:[a-zA-Z.-]+/\d{7}|\d{4}\.\d{4,5})v[1-9]\d*")
QUERY_APIS = {"arxiv", "web"}
_COMMON = {"source", "max_files", "max_bytes"}


def kind(name):
    prefix, sep, _ = name.partition(":")
    return prefix if sep and prefix in {"gitlab", "gitee", "docs", "arxiv", "web"} else "github"


def _url(url, *, result=False):
    if (not isinstance(url, str) or len(url) > 2048 or not url.isascii()
            or not url.isprintable() or " " in url or "\\" in url):
        raise ValueError("Invalid public URL")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not _HOST.fullmatch(parsed.netloc)
            or (not result and (parsed.query or parsed.fragment))):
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
    if channel == "docs":
        pages = entry.get("pages")
        if (set(entry) != _COMMON | {"terms_url", "pages"} or not _HOST.fullmatch(target)
                or not isinstance(pages, dict) or not 1 <= len(pages) <= entry["max_files"]):
            raise ValueError("Expected a bounded list of approved documentation pages")
        for url, digest in pages.items():
            if (_url(url).hostname != target or not isinstance(digest, str)
                    or not re.fullmatch("[a-f0-9]{64}", digest)):
                raise ValueError("Documentation must match host and SHA-256")
    elif channel in QUERY_APIS:
        pattern = _CATEGORY if channel == "arxiv" else _HOST
        if (set(entry) != _COMMON | {"terms_url", "allow_query_export"}
                or entry["allow_query_export"] is not True
                or not (pattern.fullmatch(target) or name == "web:bing-rss")
                or entry["max_files"] > 12):
            raise ValueError("Invalid query service or missing query export consent")
    else:
        raise ValueError("Unknown discovery source")
    return channel, target


def public_https(url, limit):
    """Connect to one checked address with hostname verification and no proxy or redirects."""
    parsed = _url(url, result=True)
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
    target = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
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


def git_listing(name, fetch):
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
        tree = []
        remaining = _MAX_TREE_BYTES
        for page in range(1, 9):
            params = urlencode({"ref": revision, "recursive": "true",
                                "per_page": 100, "page": page})
            raw = fetch(f"{api}/tree?{params}", remaining)
            remaining -= len(raw)
            rows = json.loads(raw)
            if not isinstance(rows, list) or len(rows) > 100:
                raise ValueError("Unexpected GitLab tree")
            tree.extend({**row, "sha": row["id"], "size": None} for row in rows)
            if len(rows) < 100:
                break
        truncated = len(rows) == 100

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

    def __init__(self):
        super().__init__()
        self.parts = []
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.hidden:
            self.depth += 1

    def handle_endtag(self, tag):
        if tag in self.hidden:
            self.depth = max(0, self.depth - 1)
        elif tag in {"p", "div", "pre", "li", "section", "h1", "h2", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)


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


def _feed(raw):
    text = raw.decode("utf-8")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("Unexpected XML declaration")
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("Invalid search feed") from exc


def can_export(channel, query, approved):
    """arXiv's phrase delimiter cannot occur inside a verbatim search term."""
    return (isinstance(approved, tuple) and isinstance(query, str) and query in approved
            and (channel == "web" or (channel == "arxiv" and '"' not in query)))


def _arxiv(target, query, limit, fetch, max_bytes):
    if '"' in query:
        raise ValueError("arXiv cannot search this phrase verbatim")
    phrase = f'all:"{query}"'
    if target != "all":
        phrase = f"cat:{target} AND {phrase}"
    params = urlencode({"search_query": phrase, "start": 0, "max_results": limit})
    root = _feed(fetch("https://export.arxiv.org/api/query?" + params, max_bytes))
    atom = "{http://www.w3.org/2005/Atom}"
    if root.tag != atom + "feed":
        raise ValueError("Invalid Atom feed")
    total = root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    rows = []
    for node in root.findall(atom + "entry"):
        ident = node.findtext(atom + "id", "").strip()
        paper = re.sub(r"^https?://arxiv\.org/abs/", "", ident)
        if not _ARXIV_ID.fullmatch(paper):
            raise ValueError("Invalid arXiv result")
        rows.append(("https://arxiv.org/abs/" + paper, node.findtext(atom + "title", ""),
                     node.findtext(atom + "summary", ""), paper))
    return rows, total is not None and int(total) > limit


def _web(target, query, limit, fetch, max_bytes):
    # The operator selects exactly one engine. Never redirect or silently try a second one.
    if target == "bing-rss":
        params = urlencode({"q": query, "format": "rss"})
        root = _feed(fetch("https://www.bing.com/search?" + params, max_bytes))
        if root.tag != "rss" or root.find("channel") is None:
            raise ValueError("Expected an RSS search feed")
        rows = [{"url": item.findtext("link"), "title": item.findtext("title"),
                 "content": item.findtext("description")} for item in root.findall("channel/item")]
    else:
        params = urlencode({"q": query, "format": "json"})
        data = json.loads(fetch(f"https://{target}/search?{params}", max_bytes))
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list) or (not rows and data.get("unresponsive_engines")):
            raise ValueError("Invalid or unavailable search response")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("title"), str):
            continue
        url = row.get("url")
        try:
            _url(url, result=True)
        except ValueError:
            continue
        content = row.get("content")
        yield (url, _text(row["title"]), _text(content) if isinstance(content, str) else "", None)


def query_service(entry, query, fetch):
    source, target = entry["source"].split(":", 1)
    if (entry["allow_query_export"] is not True or not isinstance(query, str)
            or not query.strip() or not query.isprintable() or len(query.encode()) > 256):
        raise ValueError("A bounded single-line query is required")
    limit = entry["max_files"]
    if source == "arxiv":
        rows, truncated = _arxiv(target, query, limit, fetch, entry["max_bytes"])
    else:
        rows = _web(target, query, limit, fetch, entry["max_bytes"])
        truncated = False
    documents, seen = [], set()
    for url, title, excerpt, revision in rows:
        if url in seen:
            continue
        if len(documents) == limit:
            truncated = True
            break
        seen.add(url)
        title, excerpt = " ".join(title.split()), " ".join(excerpt.split())
        digest = hashlib.sha256(json.dumps([url, title, excerpt]).encode()).hexdigest()
        documents.append({"path": f"result-{len(documents) + 1}", "url": url,
                          "title": title[:256], "revision": revision or "result-sha256:" + digest,
                          "sha256": digest, "preview": (excerpt or title)[:240]})
    return {"documents": documents, "truncated": truncated,
            "selection": {"method": source, "fetched": len(documents), "limit": limit}}
