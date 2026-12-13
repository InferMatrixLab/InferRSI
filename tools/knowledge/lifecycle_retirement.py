"""Inspect a proposed retirement and compare actual source and pinned removals."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

from inferrsi.knowledge.atomic.json import member_spans
from tools.knowledge.git_read import GIT_READ
from tools.knowledge.lifecycle_inputs import GRANT, KNOWLEDGE, RECORDS, Incomplete, Tree
from tools.knowledge.lifecycle_records import Records, _edge
from tools.knowledge.lifecycle_release import Release


@dataclass
class Snapshot:
    tree: Tree
    authored: Records
    release: Release


def _inspect(tree: Tree, refs: set[str], exclude: set[str]) -> list[str]:
    """Also surface literal citations outside the graph, including frozen historical files."""
    if not refs:
        return []
    patterns = "".join(ref.removeprefix("package:") + "\n" for ref in sorted(refs))
    grep = subprocess.run(
        [*GIT_READ, "grep", "--no-textconv", "-l", "-z", "-F", "-f", "-", tree.revision, "--"],
        input=patterns.encode(), capture_output=True,
    )
    if grep.returncode not in (0, 1):
        raise Incomplete("could not search for surviving literal references")
    names = {p.decode().removeprefix(tree.revision + ":") for p in grep.stdout.split(b"\0") if p}
    return sorted(names - exclude - {GRANT})


def _paths(refs: set[str]) -> set[str]:
    return {RECORDS + ref.removeprefix("package:") + ".json" for ref in refs}


def _related(release: Release, refs: set[str]) -> set[str]:
    paths = _paths(refs)
    roots = {ref for ref, row in release.catalog.items()
             if ref in refs or row.get("source", {}).get("path") in paths}
    return roots | {ref for ref, row in release.catalog.items() if row.get("parent") in roots}


def _methods(records: Records) -> dict[str, set[str]]:
    methods = {}
    for ref, row in records.rows.items():
        for path in row.get("skill_documents", {}).values():
            methods.setdefault(KNOWLEDGE + path, set()).add(ref)
    return methods


def _released_methods(before: Snapshot, after: Snapshot) -> dict:
    """Surface detached methods at both commits, including edits to a surviving Record."""
    old = _methods(before.authored), _methods(before.release.records)
    author, pin = _methods(after.authored), _methods(after.release.records)
    paths = {path for prior, current in zip(old, (author, pin))
             for path, users in prior.items() if users - current.get(path, set())}
    return {
        path: {"tracked": path in after.tree.files, "authored": sorted(author.get(path, ())),
               "pinned": sorted(pin.get(path, ()))}
        for path in sorted(paths)
    }


def _targets(records: Records, targets: list[dict]) -> tuple[set, set]:
    if not isinstance(targets, list) or not targets:
        raise ValueError("expected at least one retirement target")
    refs, keys = set(), set()
    for t in targets:
        if (not isinstance(t, dict) or not all(isinstance(v, str) for v in t.values())
                or t.get("ref") not in records.rows):
            raise ValueError("unknown retirement target")
        ref = t["ref"]
        key = (ref, t.get("id"))
        if t.keys() == {"ref"} and ref not in refs:
            refs.add(ref)
        elif t.keys() == {"ref", "id"} and key in records.items and key not in keys:
            keys.add(key)
        else:
            raise ValueError("invalid or duplicate retirement target")
    if any(key[0] in refs for key in keys):
        raise ValueError("overlapping retirement targets")
    return refs, keys


def preview(before: Snapshot, targets: list[dict]) -> dict:
    records, catalog = before.authored, before.release.catalog
    refs, keys = _targets(records, targets)
    related = _related(before.release, refs)
    paths = _paths(refs) | {catalog[ref]["path"] for ref in related}
    files = {p: before.tree.files[p].size for p in sorted(paths)}
    members, blocked = [], []
    for key in sorted(keys):
        pointer = records.items[key].pointer
        span = member_spans(records.originals[key[0]])[pointer]
        members.append({**_edge(key), "pointer": pointer, "bytes": span.end - span.start})
    removed = keys | {key for key in records.items if key[0] in refs}
    for key in sorted(records.items.keys() - removed):
        item = records.items[key]
        for dependency in item.requires:
            if dependency in removed:
                blocked.append({"from": _edge(key), "to": _edge(dependency), "via": "requires"})
        if item.replacement in removed:
            blocked.append({"from": _edge(key), "to": _edge(item.replacement),
                            "via": "replaced_by"})
    for ref in sorted(catalog.keys() - related):
        for dependency in catalog[ref].get("requires", []):
            if dependency in related:
                blocked.append({"from": ref, "to": dependency, "via": "node"})
    methods = {path: sorted(users - refs) for path, users in _methods(records).items()
               if users & refs}
    return {
        "files": files, "members": members, "methods": methods,
        "grants": sorted(ref for ref in related if catalog[ref].get("revision")),
        "blocked_by": blocked,
        "inspect": _inspect(before.tree, refs | {key[0] for key in keys}, paths),
        "tracked_bytes_if_removed": None if blocked else sum(files.values()),
        "member_bytes": sum(member["bytes"] for member in members),
        "installed_bytes_if_removed": None,
    }


def _removed(old: Records, new: Records) -> list[dict]:
    refs = old.rows.keys() - new.rows.keys()
    return ([{"ref": ref} for ref in sorted(refs)]
            + [_edge(key) for key in sorted(old.items.keys() - new.items.keys())
               if key[0] not in refs])


def changes(before: Snapshot, after: Snapshot) -> dict:
    """The author and grant commits can differ. Count the rebuilt generation only once."""
    authored = _removed(before.authored, after.authored)
    pinned = _removed(before.release.records, after.release.records)
    refs = {t["ref"] for t in authored + pinned if "id" not in t}
    prior = _related(before.release, refs)
    current = _related(after.release, refs)
    catalog = after.release.catalog
    paths = (_paths(refs) | {before.release.catalog[ref]["path"] for ref in prior}
             | {catalog[ref]["path"] for ref in current})
    return {
        "authored": authored, "pinned": pinned,
        "remaining_items": [t for t in authored if "id" in t
                            and (t["ref"], t["id"]) in after.release.records.items],
        "remaining_grants": sorted(ref for ref in (prior | current) & catalog.keys()
                                   if catalog[ref].get("revision")),
        "remaining_files": sorted(paths & after.tree.files.keys()),
        "detached_methods": _released_methods(before, after),
        "inspect": _inspect(after.tree, {t["ref"] for t in authored + pinned}, paths),
        "installed_delta": after.release.sizes["bytes"] - before.release.sizes["bytes"],
    }
