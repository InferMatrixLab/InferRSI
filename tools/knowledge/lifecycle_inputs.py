"""Read fixed Git objects for the two lifecycle comparisons and storage accounting."""

from __future__ import annotations

import io
import re
import subprocess
from dataclasses import dataclass
from typing import Iterable

from tools.evidence.evidence_archives import EVIDENCE_ROOT, parse_json, safe_name
from tools.knowledge.git_read import GIT_READ, check_git_version

KNOWLEDGE = "src/inferrsi/knowledge/"
DATA = KNOWLEDGE + "data/"
RECORDS = DATA + "skill_library/records/"
GRANT = ".github/release-knowledge/grant.json"
# The fixed #1393 baseline and historical PR heads predate the #1402 layout.
TOOLS_CUTOVER = "1a5cf62c0f05cf580e6e4bc4c789b14755248f74"
INVENTORIES = ("tools/evidence/evidence_inventory.json", "tools/evidence_inventory.json")
EVIDENCE_PREFIXES = (EVIDENCE_ROOT + "/", "evidence/")
FIXTURES = tuple("tests/fixtures/" + name + "/" for name in ("atomic-reader", "find", "indexer"))
_FULL_OID = re.compile(r"[a-f0-9]{40}(?:[a-f0-9]{24})?")


class Incomplete(ValueError):
    """Unavailable inputs leave the corresponding comparison unknown."""


class ParentMismatch(Incomplete):
    """Keep the report error stable and bound the separate console diagnostic."""

    def __init__(self, base: str, head: str, candidate: str, parents: list[str]):
        super().__init__("candidate must have the ordered event parents")
        self.diagnostic = None
        if all(_FULL_OID.fullmatch(oid) for oid in (base, head, candidate, *parents)):
            shown = ",".join(parents[:2]) + (",..." if len(parents) > 2 else "")
            self.diagnostic = (
                f"Knowledge lifecycle comparison not run. candidate={candidate} "
                f"expected_parents=[{base},{head}] actual_count={len(parents)} "
                f"actual_parents=[{shown}]"
            )


def _git(*args: str, data: bytes | None = None) -> bytes:
    result = subprocess.run([*GIT_READ, *args], input=data, capture_output=True)
    if result.returncode:
        raise Incomplete(f"git {args[0]} failed (exit {result.returncode})")
    return result.stdout


def _commit(oid: str) -> str:
    if (not _FULL_OID.fullmatch(oid)
            or _git("rev-parse", "--verify", oid + "^{commit}").decode().strip() != oid):
        raise Incomplete(f"expected a full commit ID, got {oid!r}")
    return oid


def _ancestor(older: str, newer: str) -> bool:
    result = subprocess.run(
        [*GIT_READ, "merge-base", "--is-ancestor", older, newer], capture_output=True,
    )
    if result.returncode in (0, 1):
        return result.returncode == 0
    raise Incomplete(f"git merge-base failed (exit {result.returncode})")


def _checked_out_base(base: str, head: str, candidate: str, parents: list[str]) -> str:
    """Use --base, or HEAD^1 when that parent is a descendant and HEAD^2 is --head."""
    if parents == [base, head]:
        return base
    if (len(parents) == 2 and parents[1] == head and parents[0] != parents[1]
            and _FULL_OID.fullmatch(parents[0]) and _ancestor(base, _commit(parents[0]))):
        return parents[0]
    raise ParentMismatch(base, head, candidate, parents)


def revisions(head: str, base: str | None) -> dict[str, str]:
    """A proposal is fork..head. Deployment impact is the checked-out base..merge."""
    check_git_version("Knowledge lifecycle")
    _commit(head)
    if base is None:
        return {"head": head}
    _commit(base)
    if _git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise Incomplete("shallow history cannot certify a unique merge base")
    candidate = _git("rev-parse", "--verify", "HEAD").decode().strip()
    parents = _git("show", "-s", "--format=%P", candidate).decode().split()
    compared = _checked_out_base(base, head, candidate, parents)
    common = _git("merge-base", "--all", compared, head).decode().split()
    if len(common) != 1:
        raise Incomplete("expected one merge base")
    pins = {"base": compared, "head": head, "fork": common[0], "candidate": candidate}
    if compared != base:
        pins["event_base"] = base
    return pins


@dataclass(frozen=True)
class Blob:
    oid: str
    size: int
    mode: str


@dataclass
class Tree:
    revision: str
    files: dict[str, Blob]

    @classmethod
    def load(cls, revision: str) -> Tree:
        files = {}
        raw = _git("ls-tree", "-rlz", "--full-tree", _commit(revision))
        for entry in raw.split(b"\0"):
            if not entry:
                continue
            meta, name = entry.split(b"\t", 1)
            mode, kind, oid, size = meta.decode().split()
            if kind != "blob" or not size.isdecimal():
                raise Incomplete(f"unmeasured object {name!r} at {revision}")
            files[name.decode()] = Blob(oid, int(size), mode)
        return cls(revision, files)

    def read(self, paths: Iterable[str]) -> dict[str, bytes]:
        """Batch only the requested regular blobs. Never run a filter or follow a link."""
        names = sorted(set(paths))
        if not names:
            return {}
        for name in names:
            if name not in self.files:
                raise Incomplete(f"missing {name} at {self.revision}")
            if self.files[name].mode not in ("100644", "100755"):
                raise ValueError(f"not a regular file: {name}")
        ids = "".join(self.files[name].oid + "\n" for name in names)
        stream = io.BytesIO(_git("cat-file", "--batch", data=ids.encode()))
        result = {}
        for name in names:
            blob = self.files[name]
            if stream.readline() != f"{blob.oid} blob {blob.size}\n".encode():
                raise Incomplete(f"missing blob for {name} at {self.revision}")
            result[name] = stream.read(blob.size)
            if stream.read(1) != b"\n":
                raise Incomplete(f"truncated blob for {name}")
        return result


def compare(before: Tree, after: Tree) -> dict:
    """Do not let equal-size replacements or relocated inputs disappear into a net delta."""
    left, right = before.files, after.files
    return {
        path: {"before": left[path].size if path in left else None,
               "after": right[path].size if path in right else None}
        for path in sorted(left.keys() | right.keys()) if left.get(path) != right.get(path)
    }


def evidence_prefix(tree: Tree) -> str:
    """Resolve each Git tree independently so the fixed baseline stays readable."""
    roots = []
    for prefix in EVIDENCE_PREFIXES:
        if prefix[:-1] in tree.files:
            raise ValueError("expected a directory for evidence")
        if any(path.startswith(prefix) for path in tree.files):
            roots.append(prefix)
    if len(roots) > 1:
        raise ValueError("ambiguous evidence roots")
    return roots[0] if roots else EVIDENCE_PREFIXES[0]


def _archive_refs(tree: Tree) -> dict[str, str | None]:
    matches = [name for name in INVENTORIES if name in tree.files]
    if not matches:
        raise Incomplete("missing evidence inventory")
    if len(matches) != 1:
        raise ValueError("ambiguous evidence inventory")
    name, = matches
    if name == INVENTORIES[1]:
        if _git("rev-parse", "--is-shallow-repository").strip() != b"false":
            raise Incomplete("shallow history cannot verify the historical inventory")
        roots = _git("merge-base", "--all", tree.revision, TOOLS_CUTOVER).decode().split()
        if len(roots) != 1:
            raise Incomplete("expected one merge base with the tools cutover")
        if roots[0] == TOOLS_CUTOVER:
            raise ValueError("retired inventory path after the tools cutover")
    inventory = parse_json(tree.read(matches)[name])
    if (not isinstance(inventory, dict) or type(inventory.get("version")) is not int
            or inventory["version"] != 1 or not isinstance(inventory.get("bundles"), dict)):
        raise ValueError("unknown evidence inventory")
    prefix = evidence_prefix(tree)
    children = (p.removeprefix(prefix) for p in tree.files if p.startswith(prefix))
    actual = {name.partition("/")[0] for name in children if "/" in name}
    if actual != set(inventory["bundles"]):
        raise Incomplete("evidence inventory and tracked directories differ")
    refs, seen = {}, set()
    for bundle, record in inventory["bundles"].items():
        if not isinstance(record, dict) or not isinstance(record.get("manifests"), list):
            raise ValueError(f"invalid evidence inventory entry: {bundle}")
        for entry in record["manifests"]:
            if not isinstance(entry, dict) or not {"schema", "path"} <= entry.keys():
                raise ValueError(f"invalid evidence manifest entry: {bundle}")
            path = f"{prefix}{bundle}/" + safe_name(entry["path"])
            if path in seen:
                raise ValueError(f"duplicate evidence manifest: {path}")
            seen.add(path)
            if entry["schema"] in ("bundle-sha256", "historical-sha256"):
                continue
            if entry["schema"] != "archive-sha256":
                raise ValueError("unknown evidence manifest schema")
            if "field" in entry and entry["field"] != "archive":
                raise ValueError(f"invalid archive pointer: {path}")
            refs[path] = entry.get("field")
    return refs


def _external(tree: Tree) -> dict:
    """Include historical manifests outside the narrower artifacts.json budget view."""
    refs = _archive_refs(tree)
    assets, legacy = {}, set()
    for path, raw in tree.read(refs).items():
        meta = parse_json(raw)
        if not isinstance(meta, dict) or ("archive" in meta) != (refs[path] == "archive"):
            raise ValueError(f"archive pointer disagrees with manifest: {path}")
        if "archive" in meta:
            meta = meta["archive"]
        if not isinstance(meta, dict):
            raise ValueError(f"invalid archive object: {path}")
        digest, size = meta.get("sha256"), meta.get("bytes")
        if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                or type(size) is not int or size < 0):
            raise ValueError(f"invalid archive declaration: {path}")
        item = assets.setdefault(digest, {"bytes": size, "paths": []})
        if item["bytes"] != size:
            raise ValueError(f"conflicting archive sizes: {path}")
        item["paths"].append(path)
        if path.endswith("/results/artifacts.json"):
            legacy.add(digest)
    return {
        "assets": assets, "bytes": sum(a["bytes"] for a in assets.values()),
        "legacy_budget_bytes": sum(assets[d]["bytes"] for d in legacy),
        "physical_bytes": None,
    }


def _bucket(path: str) -> str | None:
    if path in (GRANT, DATA + "skill_library/skill-index.json") or path.startswith((
        KNOWLEDGE + "atoms/", KNOWLEDGE + "compositions/", DATA + "skill_library/_compiled/",
    )):
        return "derived"
    if path.startswith(DATA):
        return "source"
    if path.startswith(EVIDENCE_PREFIXES):
        return "evidence"
    if path.startswith(FIXTURES):
        return "fixtures"
    return None


def accounting(tree: Tree, *, extra_fixtures: Iterable[str] = ()) -> dict:
    """Count tracked bytes by path once, separately from declared external assets."""
    buckets = ("derived", "source", "evidence", "fixtures")
    totals = {key: {"files": 0, "bytes": 0} for key in buckets}
    extra = set(extra_fixtures)
    for path, blob in tree.files.items():
        key = _bucket(path) or ("fixtures" if path in extra else None)
        if key:
            totals[key]["files"] += 1
            totals[key]["bytes"] += blob.size
    return {**totals, "external": _external(tree)}
