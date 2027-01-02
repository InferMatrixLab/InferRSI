"""Bounded local Git-history discovery; no session or managed retrieval semantics."""

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

MAX_COMMITS = 500
MAX_BYTES = 1024 * 1024
MAX_SECONDS = 30
_INPUT_BYTES = 16384
_OBJECT_BYTES = 256 * 1024
_GIT_BYTES = 1024 * 1024
_TEXT_BYTES = 16 * 1024 * 1024
_SIGNALS = ("batch", "cache", "fusion", "latency", "memory", "parallel", "scheduler", "throughput")
_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_TOPIC_MATCHER = """import json, re, sys
request = json.load(sys.stdin)
patterns = [re.compile(p, re.IGNORECASE) for p in request['patterns']]
json.dump([[bool(p.search(text)) for p in patterns] for text in request['texts']], sys.stdout)
"""


def report_bytes(report: dict) -> bytes:
    return (json.dumps(report, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("Repository history scan timeout; no partial result returned")
    return remaining


class _Git:
    def __init__(self, repo, deadline):
        self.repo, self.deadline = repo, deadline
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
                        GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="",
                        GIT_GRAFT_FILE=os.devnull, GIT_ATTR_NOSYSTEM="1",
                        GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", LC_ALL="C")

    def __call__(self, *args, cap=_GIT_BYTES):
        command = ["git", "--no-replace-objects", "--no-lazy-fetch", "--no-pager",
                   "-c", "core.ignoreCase=false",
                   "-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.devnull,
                   "-c", "core.attributesFile=" + os.devnull, "-C", str(self.repo), *args]
        data = []
        try:
            with subprocess.Popen(command, env=self.env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
                def read():
                    data.append(process.stdout.read(cap + 1))
                    if len(data[0]) > cap:
                        process.kill()

                reader = threading.Thread(target=read, daemon=True)
                reader.start()
                try:
                    process.wait(timeout=_remaining(self.deadline))
                except (subprocess.TimeoutExpired, ValueError):
                    process.kill()
                    process.wait()
                    raise ValueError("Repository history scan timeout; no partial result returned")
                finally:
                    reader.join()
                if len(data[0]) > cap:
                    raise ValueError("Git read exceeds the per-command byte limit")
                if process.returncode:
                    raise ValueError("Git read failed; verify repository, revision and objects "
                                     "(Git >= 2.45 required; no network fallback)")
        except OSError:
            raise ValueError("Cannot start local Git reader") from None
        _remaining(self.deadline)
        return data[0]


def _text(value, name, maximum=_INPUT_BYTES):
    if not isinstance(value, str) or "\0" in value or len(value) > maximum:
        raise ValueError(f"Invalid {name} text or size")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise ValueError(f"Invalid {name} UTF-8 text") from None
    if size > maximum:
        raise ValueError(f"Invalid {name} text or size")
    return value


def _count(value, name, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")


def _inputs(query, diagnosis, paths, topics):
    text = _text(query, "query") if query is not None else ""
    source = "argument"
    if diagnosis is not None:
        try:
            if not isinstance(diagnosis, (str, Path)) or not Path(diagnosis).is_file():
                raise ValueError("diagnosis must name a regular UTF-8 file")
            with Path(diagnosis).open("rb") as stream:
                raw = stream.read(_INPUT_BYTES + 1)
            if len(raw) > _INPUT_BYTES:
                raise ValueError("diagnosis exceeds input byte limit")
            diagnostic = raw.decode("utf-8")
            if Path(diagnosis).suffix.lower() == ".json":
                document = json.loads(diagnostic)
                if not isinstance(document, dict):
                    raise ValueError("diagnosis JSON must be an object")
                diagnostic = "\n".join(_text(document.get(key, ""), "diagnosis")
                                       for key in ("bottleneck", "measurement_summary"))
        except (OSError, UnicodeError, RecursionError):
            raise ValueError("Cannot read a bounded UTF-8 diagnosis file") from None
        text = text + "\n" + diagnostic
        source = "diagnosis+argument" if query else "diagnosis"
    _text(text, "combined query", 2 * _INPUT_BYTES + 1)
    terms = sorted(set(re.findall(r"[\w]{2,64}", text.casefold())))
    if not text.strip() or not terms or len(terms) > 128:
        raise ValueError("Supply a query or diagnosis with 1 to 128 searchable terms")
    if not isinstance(paths, (list, tuple)) or len(paths) > 32:
        raise ValueError("Supply at most 32 path filters")
    normalized = []
    for path in paths:
        _text(path, "path filter", 1024)
        pure = PurePosixPath(path)
        if (not path or pure.is_absolute() or ".." in pure.parts or "\\" in path
                or ":" in path or pure.as_posix() == "."):
            raise ValueError("Each path filter must be a repository-relative file or directory")
        normalized.append(pure.as_posix())
    if not isinstance(topics, dict) or len(topics) > 16:
        raise ValueError("Supply at most 16 named topic regex filters")
    for name, pattern in topics.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("Invalid topic name")
        _text(pattern, "topic regex", 256)
        try:
            re.compile(pattern)
        except re.error:
            raise ValueError("Invalid topic regex") from None
    return terms, source, sorted(set(normalized)), dict(sorted(topics.items()))


def _commit(raw):
    header, separator, body = raw.partition(b"\n\n")
    if not separator:
        raise ValueError("Invalid local commit object")
    parents = [line[7:].decode("ascii") for line in header.splitlines()
               if line.startswith(b"parent ")]
    if len(parents) > 64 or any(not _SHA.fullmatch(p) for p in parents):
        raise ValueError("Invalid commit parents or more than 64 parents")
    committer = next((line for line in header.splitlines() if line.startswith(b"committer ")), b"")
    try:
        timestamp = int(committer.rsplit(b" ", 2)[1])
        date = datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d")
    except (IndexError, ValueError, OverflowError, OSError):
        raise ValueError("Invalid commit date") from None
    text = body.decode("utf-8", "replace")
    subject, _, message = text.partition("\n")
    return parents, timestamp, date, subject, message.strip()


def _changes(raw):
    paths, insertions, deletions, binaries = [], 0, 0, 0
    for record in raw.split(b"\0"):
        if not record:
            continue
        fields = record.split(b"\t", 2)
        if len(fields) != 3:
            raise ValueError("Invalid Git numstat output")
        added, removed, path = fields
        try:
            paths.append(path.decode("utf-8"))
        except UnicodeError:
            raise ValueError("Changed path is not valid UTF-8") from None
        if added == removed == b"-":
            binaries += 1
        else:
            if not added.isdigit() or not removed.isdigit():
                raise ValueError("Invalid Git numstat counts")
            insertions += int(added)
            deletions += int(removed)
    return sorted(paths), {"files": len(paths), "insertions": insertions,
                           "deletions": deletions, "binary_files": binaries}


def _topic_matches(topics, texts, deadline):
    if not topics:
        return [[] for _ in texts]
    request = json.dumps({"patterns": list(topics.values()), "texts": texts}).encode()
    try:
        result = subprocess.run([sys.executable, "-I", "-S", "-c", _TOPIC_MATCHER],
                                input=request, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=_remaining(deadline), check=False)
    except subprocess.TimeoutExpired:
        raise ValueError("Repository history scan timeout during topic regex matching") from None
    if result.returncode:
        raise ValueError("Topic regex matching failed")
    return [[name for name, hit in zip(topics, row) if hit] for row in json.loads(result.stdout)]


def _rank(commit, terms, paths, matched_topics):
    if paths and not any(p == f or p.startswith(f + "/") for p in commit["paths"] for f in paths):
        return None
    reasons, matched = [], set()
    score = 0
    for field, weight in (("subject", 4), ("body_excerpt", 2), ("paths", 1)):
        text = commit[field] if field != "paths" else "\n".join(commit[field])
        words = set(re.findall(r"[\w]{2,64}", text.casefold()))
        for term in terms:
            if term in words:
                matched.add(term)
                score += weight
                reasons.append(f"{field.removesuffix('_excerpt')}:{term}:+{weight}")
    if not matched:
        return None
    signals = [signal for signal in _SIGNALS if signal in matched]
    for topic in matched_topics:
        reasons.append(f"topic:{topic}:+3")
        score += 3
    if paths:
        reasons.append("path_filter:+2")
        score += 2
    for signal in signals:
        reasons.append(f"signal:{signal}:+1")
        score += 1
    return dict(commit, matched_terms=sorted(matched), matched_topics=matched_topics,
                signals=signals, score=score, reasons=reasons)


def research_history(repo: str | Path, *, revision: str = "HEAD", query: str | None = None,
                     diagnosis: str | Path | None = None, paths: tuple | list = (),
                     topics: dict | None = None, limit: int = 20, max_commits: int = MAX_COMMITS,
                     max_bytes: int = MAX_BYTES, timeout: float = MAX_SECONDS,
                     output: str | Path | None = None) -> dict:
    """Discover unvalidated commit leads; only an explicit new output file may be written."""
    _count(limit, "limit", 1, MAX_COMMITS)
    _count(max_commits, "max_commits", 1, MAX_COMMITS)
    _count(max_bytes, "max_bytes", 4096, MAX_BYTES)
    if (type(timeout) not in (int, float) or not math.isfinite(timeout)
            or not 0 < timeout <= MAX_SECONDS):
        raise ValueError("timeout must be finite and in (0, 30] seconds")
    deadline = time.monotonic() + timeout
    terms, source, paths, topics = _inputs(
        query, diagnosis, paths, {} if topics is None else topics,
    )
    _text(revision, "revision", 256)
    if not revision or revision.startswith("-"):
        raise ValueError("Invalid revision")
    if not isinstance(repo, (str, Path)) or not str(repo).strip():
        raise ValueError("Supply a local repository root")
    root = Path(repo).resolve()
    if not root.is_dir():
        raise ValueError("Local repository directory does not exist")
    git = _Git(root, deadline)
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("Repository history scan rejects shallow history")
    actual_root = Path(os.fsdecode(git("rev-parse", "--show-toplevel")).strip()).resolve()
    if actual_root != root:
        raise ValueError("repo must be the repository checkout root")
    attributes = Path(os.fsdecode(git("rev-parse", "--path-format=absolute", "--git-path",
                                     "info/attributes")).strip())
    if attributes.exists() or attributes.is_symlink():
        raise ValueError("Local info/attributes overrides prevent deterministic history stats")
    settings = git("config", "--includes", "--null", "--name-only", "--list").lower().split(b"\0")
    if any(name == b"core.bigfilethreshold"
           or (name.startswith(b"diff.") and name.endswith(b".binary")) for name in settings):
        raise ValueError("Local diff configuration prevents deterministic history stats "
                         "(diff.<driver>.binary or core.bigFileThreshold)")
    destination = None
    if output is not None:
        if not isinstance(output, (str, Path)) or not str(output).strip():
            raise ValueError("output must name a new report file")
        destination = Path(output)
        resolved = destination.resolve()
        git_dir = Path(os.fsdecode(git("rev-parse", "--absolute-git-dir")).strip()).resolve()
        common_dir = Path(os.fsdecode(git("rev-parse", "--path-format=absolute",
                                          "--git-common-dir")).strip()).resolve()
        if (destination.is_symlink() or destination.exists() or not resolved.parent.is_dir()
                or any(resolved.is_relative_to(p) for p in (root, git_dir, common_dir))):
            raise ValueError("output must be a new file outside the repository and Git metadata")
        destination = resolved
    pin = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    if not _SHA.fullmatch(pin):
        raise ValueError("Invalid resolved commit revision")
    stack, seen, commits, texts = [pin], set(), [], []
    merges, text_bytes = 0, 0
    while stack and len(seen) < max_commits:
        sha = stack.pop()
        if sha in seen:
            continue
        seen.add(sha)
        parents, timestamp, date, subject, body = _commit(git("cat-file", "commit", sha,
                                                             cap=_OBJECT_BYTES))
        stack.extend(sorted(set(parents) - seen, reverse=True))
        if len(parents) > 1:
            merges += 1
            continue
        changed, stats = _changes(git("--attr-source=" + sha, "diff-tree", "--root", "-r",
                                     "--no-commit-id", "--numstat", "-z", "--no-renames",
                                     "--no-ext-diff", "--no-textconv", "--no-relative",
                                     "--no-color", "--diff-algorithm=myers",
                                     "--no-indent-heuristic", "--ignore-submodules=all", sha, "--"))
        searchable = subject + "\n" + body + "\n" + "\n".join(changed)
        text_bytes += len(searchable.encode("utf-8"))
        if text_bytes > _TEXT_BYTES:
            raise ValueError("Repository history searchable text exceeds 16 MiB limit")
        commits.append({"sha": sha, "date": date, "subject": subject[:512],
                        "body_excerpt": body[:2048], "paths": changed, "stats": stats,
                        "source_url": None, "_timestamp": timestamp})
        texts.append(searchable)
    matches = _topic_matches(topics, texts, deadline)
    items = []
    for commit, matched_topics in zip(commits, matches):
        if topics and not matched_topics:
            continue
        ranked = _rank(commit, terms, paths, matched_topics)
        if ranked is not None:
            items.append(ranked)
    items.sort(key=lambda item: (-item["score"], -item["_timestamp"], item["sha"]))
    for item in items:
        del item["_timestamp"]
    history_truncated = bool(set(stack) - seen)
    report = {
        "schema_version": 1, "kind": "repository_history_research",
        "status": "candidate_unvalidated",
        "repository": {"revision": pin, "remote": None, "shallow": False,
                       "reachable_commits": None if history_truncated else len(seen)},
        "query": {"text": None, "source": source},
        "filters": {"paths": paths, "topics": topics, "limit": limit},
        "scan": {"order": "depth_first_parent_sha_ascending", "max_commits": max_commits,
                 "max_bytes": max_bytes, "timeout_seconds": timeout,
                 "visited_commits": len(seen), "merge_commits": merges,
                 "ranked_candidates": len(items), "history_truncated": history_truncated,
                 "result_limit_reached": len(items) > limit, "output_truncated": False,
                 "truncated": history_truncated or len(items) > limit},
        "items": items[:limit],
        "limitations": [
            "Candidate discovery only; commits require semantic review and local validation.",
            "No performance or accuracy claim is made; this report is not a managed Read receipt.",
            "Merges are traversed but unranked; merge-resolution-only changes are not discovered.",
            "The bounded depth-first window is not a chronological or exhaustive history search.",
            "Subject/body excerpts are limited to 512/2048 characters; lexical ranking uses these.",
            "No repository path, remote, raw query or diagnosis is emitted. Commit content, terms, "
            "paths and filters may still be sensitive; review/redact before sharing.",
            "No session authorization is inferred; restricted benchmark history rules still apply.",
        ],
    }
    raw = report_bytes(report)
    if len(raw) > max_bytes:
        report["scan"].update(output_truncated=True, truncated=True)
        retained = report["items"]
        lower, upper = 0, len(retained)
        while lower < upper:
            _remaining(deadline)
            middle = (lower + upper + 1) // 2
            report["items"] = retained[:middle]
            if len(report_bytes(report)) <= max_bytes:
                lower = middle
            else:
                upper = middle - 1
        report["items"] = retained[:lower]
        raw = report_bytes(report)
        if len(raw) > max_bytes:
            raise ValueError("Report metadata exceeds max_bytes")
    _remaining(deadline)
    if destination is not None:
        try:
            descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(raw)
        except OSError:
            raise ValueError("Cannot create output as a new report file") from None
    return report
