"""Plan mechanical atom re-pins from changed local sources and apply provable spans."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkstemp

from inferrsi.knowledge.atomic.atom_parts import atom_material, complete_original
from inferrsi.knowledge.atomic.build import _authored_inputs
from inferrsi.knowledge.atomic.composition import AtomPin
from inferrsi.knowledge.atomic.json import member_spans
from inferrsi.knowledge.atomic.skill_directory import skill_spans
from tools.knowledge.git_read import GIT_READ
from tools.knowledge.lifecycle_inputs import KNOWLEDGE, Incomplete, Tree, parse_json
from tools.knowledge.lifecycle_release import ORPHAN_RETENTION

REPOSITORY = "https://github.com/InferMatrixLab/InferRSI"
FROZEN_PINS = "tools/knowledge/frozen_pins.json"
_FULL_OID = re.compile(r"[0-9a-f]{40}")
_MAX_CANDIDATES = 10


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _encode(document: dict) -> bytes:
    return (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _git(*args: str) -> bytes:
    result = subprocess.run([*GIT_READ, *args], capture_output=True)
    if result.returncode:
        raise Incomplete(f"git {args[0]} failed (exit {result.returncode})")
    return result.stdout


def _git_at(cwd: Path, *args: str) -> bytes:
    result = subprocess.run([*GIT_READ, *args], cwd=cwd, capture_output=True)
    if result.returncode:
        raise Incomplete(f"git {args[0]} failed (exit {result.returncode})")
    return result.stdout


def _load_documents(
    tree: Tree,
) -> tuple[dict[str, tuple[bytes, dict]], dict[str, tuple[bytes, dict]]]:
    documents = {}
    for family in ("atoms", "compositions"):
        prefix = KNOWLEDGE + family + "/"
        paths = sorted(
            path for path in tree.files
            if path.startswith(prefix) and path.endswith(".json")
            and "/" not in path.removeprefix(prefix)
        )
        documents[family] = {
            path: (raw, parse_json(raw)) for path, raw in tree.read(paths).items()
        }
    return documents["atoms"], documents["compositions"]


def _ref(document: dict) -> str:
    return document.get("authority", "package") + ":" + document["metadata"]["id"]


def _frozen_refs(tree: Tree) -> set[str]:
    frozen = set()
    if ORPHAN_RETENTION in tree.files:
        manifest = parse_json(tree.read([ORPHAN_RETENTION])[ORPHAN_RETENTION])
        entries = manifest.get("retained") if isinstance(manifest, dict) else None
        if not isinstance(entries, list):
            raise ValueError("invalid orphan retention manifest")
        frozen.update(
            entry["ref"] for entry in entries
            if isinstance(entry, dict) and isinstance(entry.get("ref"), str)
        )
    if FROZEN_PINS in tree.files:
        document = parse_json(tree.read([FROZEN_PINS])[FROZEN_PINS])
        entries = document.get("frozen") if isinstance(document, dict) else None
        if (not isinstance(document, dict) or set(document) != {"schema_version", "frozen"}
                or type(document["schema_version"]) is not int
                or document["schema_version"] != 1 or not isinstance(entries, list)):
            raise ValueError("invalid frozen pin manifest")
        for entry in entries:
            if (not isinstance(entry, dict) or set(entry) != {"ref", "reason"}
                    or not isinstance(entry["ref"], str) or not isinstance(entry["reason"], str)):
                raise ValueError("invalid frozen pin entry")
            if entry["ref"] in frozen:
                raise ValueError(f"duplicate frozen pin: {entry['ref']}")
            frozen.add(entry["ref"])
    prefix = KNOWLEDGE + "compositions/"
    paths = sorted(
        path for path in tree.files
        if path.startswith(prefix) and path.endswith(".json")
        and "/" not in path.removeprefix(prefix)
    )
    for path, raw in tree.read(paths).items():
        document = parse_json(raw)
        legacy = document.get("legacy_package_resources")
        if not isinstance(legacy, dict):
            continue
        nodes = document.get("metadata", {}).get("composition", {}).get("nodes", {})
        aliases = legacy.get("aliases")
        if not isinstance(aliases, dict):
            raise ValueError(f"invalid legacy package aliases: {path}")
        for name in aliases.values():
            node = nodes.get(name)
            if not isinstance(node, dict) or not isinstance(node.get("ref"), str):
                raise ValueError(f"missing legacy package node: {path}: {name}")
            frozen.add(node["ref"])
    return frozen


def _is_frozen(document: dict, frozen: set[str]) -> bool:
    return document.get("register_skills") is not True and _ref(document) in frozen


def _part_problem(
    path: str, document: dict, name: str, old_body: bytes, new_body: bytes, detail: str,
) -> dict:
    original = document.get("parts", {}).get(name, {})
    span = original.get("byte_range") if isinstance(original, dict) else None
    old_slice = b""
    if (isinstance(span, list) and len(span) == 2
            and all(type(value) is int for value in span)
            and 0 <= span[0] <= span[1] <= len(old_body)):
        old_slice = old_body[span[0]:span[1]]
    found, truncated = _candidates(old_slice, new_body)
    return {
        "path": path, "ref": _ref(document), "reason": "part_relocation_failed",
        "part": name, "candidates": found, "candidates_truncated": truncated,
        "detail": detail,
    }


def _candidates(old_body: bytes, new_body: bytes) -> tuple[list[list[int]], bool]:
    if not old_body:
        return [], False
    found, start = [], 0
    while len(found) < _MAX_CANDIDATES:
        position = new_body.find(old_body, start)
        if position < 0:
            break
        found.append([position, position + len(old_body)])
        start = position + 1
    truncated = new_body.find(old_body, start) >= 0
    return found, truncated


def _latest_commit(head: str, path: str) -> str:
    output = _git("log", "-1", "--format=%H", head, "--", path).decode().strip()
    if not _FULL_OID.fullmatch(output):
        raise ValueError(f"missing commit for source path: {path}")
    return output


def _plan_atom(
    tree: Tree, path: str, document: dict, new_body: bytes, old_body: bytes,
    new_commit: str,
) -> tuple[dict | None, dict | None]:
    metadata = document["metadata"]
    atom = metadata["atom"]
    span = atom["source_span"]
    index = span["source_index"]
    sources = metadata["sources"]
    source = sources[index]
    source_path = span["path"]
    new_digest = _sha256(new_body)
    if _sha256(old_body) != source.get("sha256"):
        return None, {"path": path, "ref": _ref(document), "reason": "pinned_source_digest"}
    start, end = span["byte_range"]
    if not (0 <= start <= end <= len(old_body)):
        return None, {"path": path, "ref": _ref(document), "reason": "pinned_span_out_of_range"}
    full_span = (
        start == 0 and end == len(old_body)
        and span.get("sha256") == source.get("sha256")
    )
    if not full_span:
        found, truncated = _candidates(old_body[start:end], new_body)
        return None, {
            "path": path,
            "ref": _ref(document),
            "reason": "excerpt_requires_manual_relocation",
            "candidates": found,
            "candidates_truncated": truncated,
        }
    if atom.get("layer") != "L3":
        return None, {"path": path, "ref": _ref(document), "reason": "non_l3_original"}
    origin = {
        "layer": atom.get("layer"), "source": source, "source_path": source_path,
        "source_byte_range": [start, end], "sha256": span.get("sha256"),
    }
    if not complete_original(old_body, origin):
        return None, {"path": path, "ref": _ref(document), "reason": "not_complete_original"}
    commit = source["commit"]
    updated = copy.deepcopy(document)
    updated_source = updated["metadata"]["sources"][index]
    updated_span = updated["metadata"]["atom"]["source_span"]
    updated_source["commit"] = new_commit
    updated_source["sha256"] = new_digest
    updated_span["byte_range"] = [0, len(new_body)]
    updated_span["sha256"] = new_digest
    parts = updated.get("parts", {})
    if parts:
        is_skill = PurePosixPath(source_path).name == "SKILL.md"
        try:
            members = skill_spans(new_body) if is_skill else member_spans(new_body)
        except (ValueError, UnicodeDecodeError) as exc:
            first = next(iter(parts))
            return None, _part_problem(
                path, document, first, old_body, new_body, str(exc)
            )
        for name, part in parts.items():
            try:
                if is_skill:
                    section = part.get("skill_section")
                    if not isinstance(section, str) or section not in members:
                        raise ValueError(f"missing Skill section {section!r} for part {name}")
                    layer, part_start, part_end = members[section]
                    if (part.get("layer") != layer
                            or not 0 <= part_start < part_end <= len(new_body)):
                        raise ValueError(f"invalid Skill section span for part {name}")
                else:
                    pointers = part.get("pointers")
                    if (not isinstance(pointers, list) or not pointers
                            or any(pointer not in members for pointer in pointers)):
                        raise ValueError(f"missing JSON pointers for part {name}")
                    selected = [members[pointer] for pointer in pointers]
                    first = selected[0]
                    if not all(item.parent == first.parent and item.index == first.index + offset
                               for offset, item in enumerate(selected)):
                        raise ValueError(f"Non-consecutive JSON pointers for part {name}")
                    part_start, part_end = first.start, selected[-1].end
                part["byte_range"] = [part_start, part_end]
                part["sha256"] = _sha256(new_body[part_start:part_end])
            except (ValueError, UnicodeDecodeError) as exc:
                return None, _part_problem(
                    path, document, name, old_body, new_body, str(exc)
                )
    raw = _encode(updated)
    change = {
        "path": path,
        "ref": _ref(document),
        "source": {
            "path": source_path,
            "commit": {"before": commit, "after": new_commit},
            "sha256": {"before": source.get("sha256"), "after": new_digest},
        },
        "span": {
            "byte_range": {"before": [start, end], "after": [0, len(new_body)]},
            "sha256": {"before": span.get("sha256"), "after": new_digest},
        },
        "parts": {
            name: {
                "byte_range": {
                    "before": original.get("byte_range"),
                    "after": part.get("byte_range"),
                },
                "sha256": {
                    "before": original.get("sha256"), "after": part.get("sha256"),
                },
            }
            for name, part in parts.items()
            for original in [document["parts"][name]]
            if part != original
        },
    }
    return {"path": path, "raw": raw, "document": updated, "change": change}, None


def _materialize_roots(
    root: Path, atoms: dict[str, dict], compositions: dict[str, dict], cache: dict[str, Tree],
) -> dict[str, Path]:
    needed: dict[str, set[str]] = defaultdict(set)
    for document in atoms.values():
        metadata = document["metadata"]
        span = metadata["atom"]["source_span"]
        source = metadata["sources"][span["source_index"]]
        commit = source.get("commit")
        if isinstance(commit, str) and source.get("path") == span["path"]:
            needed[commit].add(span["path"])
    for document in compositions.values():
        metadata = document["metadata"]
        sources = metadata.get("sources", [])
        for source in sources:
            commit = source.get("commit")
            if (source.get("repo") == REPOSITORY and isinstance(commit, str)
                    and isinstance(source.get("path"), str)):
                needed[commit].add(source["path"])
        if "directory_resources" not in document or not sources:
            continue
        source = sources[0]
        commit = source.get("commit")
        entry = metadata.get("entrypoint")
        path = source.get("path")
        if (source.get("repo") != REPOSITORY or not isinstance(commit, str)
                or not isinstance(entry, str)
                or not isinstance(path, str) or not path.endswith(entry)):
            continue
        library_prefix = path[:-len(entry)]
        for name in document["directory_resources"]:
            needed[commit].add(library_prefix + name)
        directory = path.rsplit("/", 1)[0] + "/"
        if commit not in cache:
            cache[commit] = Tree.load(commit)
        source_tree = cache[commit]
        for candidate in source_tree.files:
            if candidate.startswith(directory):
                needed[commit].add(candidate)
    roots = {}
    for commit in sorted(needed):
        if commit not in cache:
            cache[commit] = Tree.load(commit)
        source_tree = cache[commit]
        paths = sorted(path for path in needed[commit] if path in source_tree.files)
        if not paths:
            continue
        target = root / commit
        for path, raw in source_tree.read(paths).items():
            destination = target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
        roots[commit] = target
    return roots


def _write_checkout(
    changes: list[dict], tree: Tree, checkout: Path, *, source_paths: list[str],
) -> None:
    current = _git_at(checkout, "rev-parse", "HEAD").decode().strip()
    if current != tree.revision:
        raise ValueError("checkout HEAD differs from the planned head")
    originals = tree.read([change["path"] for change in changes])
    for change in changes:
        path = checkout / change["path"]
        if not path.is_file() or path.read_bytes() != originals[change["path"]]:
            raise ValueError(f"checkout differs from the planned tree: {change['path']}")
    sources = tree.read(source_paths) if source_paths else {}
    for source_path in source_paths:
        path = checkout / source_path
        if not path.is_file() or path.read_bytes() != sources[source_path]:
            raise ValueError(f"checkout source differs from the planned tree: {source_path}")
    staged = []
    try:
        for change in changes:
            path = checkout / change["path"]
            descriptor, name = mkstemp(prefix=f".{path.name}.", dir=path.parent)
            temporary = Path(name)
            staged.append((temporary, path))
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(change["raw"])
        for temporary, path in staged:
            os.replace(temporary, path)
    finally:
        for temporary, _path in staged:
            temporary.unlink(missing_ok=True)


def plan(head: str, *, apply: bool = False, checkout: Path | None = None) -> dict:
    if not isinstance(head, str) or not _FULL_OID.fullmatch(head):
        raise ValueError("expected a full commit ID")
    tree = Tree.load(head)
    atom_docs, composition_docs = _load_documents(tree)
    frozen = _frozen_refs(tree)
    blocked = []
    atom_by_ref = {_ref(document): (path, document)
                   for path, (_raw, document) in atom_docs.items()}
    directory_groups = []
    for comp_path, (_raw, comp_document) in composition_docs.items():
        bindings = comp_document.get("directory_resources")
        if not isinstance(bindings, dict) or "legacy_package_resources" in comp_document:
            continue
        nodes = comp_document.get("metadata", {}).get("composition", {}).get("nodes", {})
        members, invalid = [], None
        for node_name in bindings.values():
            node = nodes.get(node_name) if isinstance(nodes, dict) else None
            ref = node.get("ref") if isinstance(node, dict) else None
            if not isinstance(ref, str) or ref not in atom_by_ref:
                invalid = str(node_name)
                break
            if ref not in members:
                members.append(ref)
        if invalid is not None:
            blocked.append({
                "path": comp_path, "ref": _ref(comp_document),
                "reason": "directory_group_missing_member", "detail": invalid,
            })
        elif members:
            directory_groups.append((comp_path, _ref(comp_document), members))
    cache: dict[str, Tree] = {}
    updates, atom_changes = {}, []
    local = []
    for path, (_raw, document) in atom_docs.items():
        if _is_frozen(document, frozen):
            continue
        metadata = document["metadata"]
        span = metadata["atom"]["source_span"]
        source = metadata["sources"][span["source_index"]]
        source_path = span["path"]
        if source.get("repo") != REPOSITORY or source.get("path") != source_path:
            continue
        if not isinstance(source.get("commit"), str) or not _FULL_OID.fullmatch(source["commit"]):
            blocked.append({"path": path, "ref": _ref(document), "reason": "invalid_source_commit"})
            continue
        if source_path not in tree.files:
            blocked.append({"path": path, "ref": _ref(document), "reason": "source_path_missing"})
            continue
        local.append((path, document, source, span, source_path))
    if local:
        current_bodies = tree.read(sorted({item[4] for item in local}))
        changed_refs = {
            _ref(document) for _path, document, source, _span, source_path in local
            if _sha256(current_bodies[source_path]) != source.get("sha256")
        }
        ref_to_groups = defaultdict(list)
        for index, (_comp_path, _comp_ref, members) in enumerate(directory_groups):
            for ref in members:
                ref_to_groups[ref].append(index)
        queue = [
            index for index, (_path, _comp_ref, members) in enumerate(directory_groups)
            if any(ref in changed_refs for ref in members)
        ]
        queued = set(queue)
        forced_commits = {}
        position = 0
        while position < len(queue):
            index = queue[position]
            position += 1
            comp_path, comp_ref, members = directory_groups[index]
            frozen_members = sorted(
                ref for ref in members if _is_frozen(atom_by_ref[ref][1], frozen)
            )
            if frozen_members:
                blocked.append({
                    "path": comp_path, "ref": comp_ref,
                    "reason": "directory_group_mixed_frozen",
                    "detail": ", ".join(frozen_members),
                })
                continue
            incomplete = []
            for ref in members:
                _atom_path, document = atom_by_ref[ref]
                metadata = document["metadata"]
                span = metadata["atom"]["source_span"]
                source = metadata["sources"][span["source_index"]]
                source_path = span["path"]
                if (source.get("repo") != REPOSITORY or source.get("path") != source_path
                        or source_path not in current_bodies):
                    incomplete.append(ref)
            if incomplete:
                blocked.append({
                    "path": comp_path, "ref": comp_ref,
                    "reason": "directory_group_incomplete", "detail": ", ".join(incomplete),
                })
                continue
            for ref in members:
                forced_commits[ref] = tree.revision
                for other in ref_to_groups[ref]:
                    if other not in queued:
                        queued.add(other)
                        queue.append(other)
        pending = []
        for path, document, source, span, source_path in local:
            new_body = current_bodies[source_path]
            ref = _ref(document)
            if _sha256(new_body) == source.get("sha256") and ref not in forced_commits:
                continue
            pending.append((path, document, source, span, source_path, new_body))
        old_paths: dict[str, set[str]] = defaultdict(set)
        for _path, _document, source, _span, source_path, _new in pending:
            old_paths[source["commit"]].add(source_path)
        old_bodies = {}
        for commit, paths in old_paths.items():
            old_tree = Tree.load(commit)
            existing = sorted(path for path in paths if path in old_tree.files)
            old_bodies.update({(commit, path): body
                               for path, body in old_tree.read(existing).items()})
        latest_commits = {}
        for path, document, source, span, source_path, new_body in pending:
            old_body = old_bodies.get((source["commit"], source_path))
            if old_body is None:
                blocked.append({"path": path, "ref": _ref(document),
                                "reason": "pinned_source_missing"})
                continue
            if source_path not in latest_commits:
                try:
                    candidate = _latest_commit(head, source_path)
                    blob = _git("rev-parse", f"{candidate}:{source_path}").decode().strip()
                    if blob != tree.files[source_path].oid:
                        candidate = head
                except (Incomplete, ValueError):
                    candidate = head
                latest_commits[source_path] = candidate
            new_commit = forced_commits.get(_ref(document), latest_commits[source_path])
            update, problem = _plan_atom(
                tree, path, document, new_body, old_body, new_commit
            )
            if problem is not None:
                blocked.append(problem)
            elif update is not None:
                updates[path] = update
                atom_changes.append(update["change"])
    if blocked:
        return {
            "schema_version": 1, "head": head, "status": "blocked",
            "atom_changes": sorted(atom_changes, key=lambda row: row["path"]),
            "composition_changes": [], "blocked": sorted(blocked, key=lambda row: row["path"]),
            "grant_modified": False,
        }
    if not updates:
        return {
            "schema_version": 1, "head": head, "status": "empty",
            "atom_changes": [], "composition_changes": [], "blocked": [],
            "grant_modified": False,
        }
    updated_ref_sources = {}
    path_updates: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for update in updates.values():
        metadata = update["document"]["metadata"]
        span = metadata["atom"]["source_span"]
        source = metadata["sources"][span["source_index"]]
        path = span["path"]
        value = (source["commit"], source["sha256"])
        updated_ref_sources[update["change"]["ref"]] = (path, *value)
        path_updates[path].add(value)
    work_atoms = {path: update["document"] for path, update in updates.items()}
    all_atoms = {path: document for path, (_raw, document) in atom_docs.items()}
    all_atoms.update(work_atoms)
    work_comps = {}
    comp_meta: dict[str, dict] = {}
    for path, (_raw, document) in composition_docs.items():
        updated = copy.deepcopy(document)
        node_changes, source_changes = {}, {}
        # Update declared local source pins from the bound atom, not from path collisions.
        if "legacy_package_resources" not in document:
            metadata = updated["metadata"]
            bindings = updated.get("directory_resources")
            entry = metadata.get("entrypoint")
            nodes = metadata.get("composition", {}).get("nodes", {})
            entry_node = bindings.get(entry) if isinstance(bindings, dict) else None
            for index, source in enumerate(metadata.get("sources", [])):
                path_source = source.get("path")
                if source.get("repo") != REPOSITORY or not isinstance(path_source, str):
                    continue
                new_pin = None
                if (isinstance(bindings, dict) and isinstance(entry, str)
                        and path_source.endswith(entry)):
                    node = nodes.get(entry_node) if isinstance(nodes, dict) else None
                    ref = node.get("ref") if isinstance(node, dict) else None
                    entry_update = updated_ref_sources.get(ref)
                    if entry_update is not None and entry_update[0] == path_source:
                        new_pin = (entry_update[1], entry_update[2])
                else:
                    linked = {
                        (update[1], update[2])
                        for node in (nodes.values() if isinstance(nodes, dict) else ())
                        if isinstance(node, dict)
                        for update in [updated_ref_sources.get(node.get("ref"))]
                        if update is not None and update[0] == path_source
                    }
                    if len(linked) == 1:
                        new_pin = next(iter(linked))
                    elif not linked and len(path_updates.get(path_source, ())) == 1:
                        new_pin = next(iter(path_updates[path_source]))
                if new_pin is None:
                    continue
                new_commit, new_sha = new_pin
                if source.get("commit") != new_commit or source.get("sha256") != new_sha:
                    source_changes[str(index)] = {
                        "commit": {"before": source.get("commit"), "after": new_commit},
                        "sha256": {"before": source.get("sha256"), "after": new_sha},
                    }
                    source["commit"] = new_commit
                    source["sha256"] = new_sha
        work_comps[path] = updated
        comp_meta[path] = {
            "ref": _ref(document), "node_changes": node_changes,
            "source_changes": source_changes,
            "original": document,
        }
    with TemporaryDirectory(prefix="pin-") as temporary:
        base = Path(temporary)
        roots = _materialize_roots(base / "roots", all_atoms, work_comps, cache)
        atom_dir = base / "atoms"
        atom_dir.mkdir()
        for path, (raw, _document) in atom_docs.items():
            (atom_dir / Path(path).name).write_bytes(
                updates[path]["raw"] if path in updates else raw
            )
        material = {}
        revisions = {}
        for _stem, pin, bundle, _register, _recipe in _authored_inputs(
            atom_dir, "atom", material, roots
        ):
            revisions[pin.ref] = pin.revision
            material[pin] = atom_material(bundle, bundle.view())
        for path, document in work_comps.items():
            meta = comp_meta[path]
            if "legacy_package_resources" in document:
                continue
            for name, node in document["metadata"]["composition"]["nodes"].items():
                if node["ref"] in frozen:
                    continue
                new_revision = revisions.get(node["ref"])
                if new_revision is not None and new_revision != node["revision"]:
                    meta["node_changes"][name] = {
                        "ref": node["ref"],
                        "revision": {"before": node["revision"], "after": new_revision},
                    }
                    node["revision"] = new_revision
        comp_dir = base / "compositions"
        comp_dir.mkdir()
        final_comps = {}
        for path, (_raw, _document) in composition_docs.items():
            raw = _encode(work_comps[path])
            final_comps[path] = raw
            (comp_dir / Path(path).name).write_bytes(raw)
        sidecars = sorted(
            path for path in tree.files
            if path.startswith(KNOWLEDGE + "compositions/") and not path.endswith(".json")
            and "/" not in path.removeprefix(KNOWLEDGE + "compositions/")
        )
        for path, raw in tree.read(sidecars).items():
            (comp_dir / Path(path).name).write_bytes(raw)
        comp_revisions = {}
        for _stem, pin, bundle, _register, _recipe in _authored_inputs(
            comp_dir, "composition", material, roots
        ):
            comp_revisions[pin.ref] = pin.revision
            view = bundle.view()
            for node in view["composition"]["nodes"].values():
                node_pin = AtomPin(node["ref"], node["revision"])
                if node_pin not in material:
                    raise ValueError(f"Missing pinned atom {node_pin.ref} at {node_pin.revision}")
    changed_compositions = {
        path for path, (_raw, document) in composition_docs.items()
        if work_comps[path] != document
    }
    composition_changes = []
    for path in sorted(changed_compositions):
        ref = comp_meta[path]["ref"]
        composition_changes.append({
            "path": path,
            "ref": ref,
            "nodes": comp_meta[path]["node_changes"],
            "sources": comp_meta[path]["source_changes"],
            "revision": comp_revisions.get(ref),
        })
    for change in atom_changes:
        change["revision"] = revisions.get(change["ref"])
    writes = [{"path": path, "raw": update["raw"]} for path, update in sorted(updates.items())]
    writes += [{"path": path, "raw": raw} for path, raw in sorted(final_comps.items())
               if path in changed_compositions]
    applied = False
    if apply:
        _write_checkout(
            writes, tree, checkout or Path.cwd(), source_paths=sorted(path_updates),
        )
        applied = True
    return {
        "schema_version": 1, "head": head,
        "status": "planned" if writes else "empty",
        "atom_changes": sorted(atom_changes, key=lambda row: row["path"]),
        "composition_changes": sorted(composition_changes, key=lambda row: row["path"]),
        "blocked": [], "applied": applied, "grant_modified": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, help="full commit ID to plan against")
    parser.add_argument(
        "--apply", action="store_true", help="write planned descriptors in checkout"
    )
    args = parser.parse_args(argv)
    report = {"schema_version": 1, "head": args.head}
    try:
        result = plan(args.head, apply=args.apply)
    except (ValueError, KeyError, TypeError, Incomplete) as exc:
        report.update(status="invalid", error=str(exc), grant_modified=False)
        code = 2
    else:
        report = result
        code = 2 if result["status"] == "blocked" else 0
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
    print("Knowledge pin plan", report["status"],
          json.dumps({key: len(report.get(key, [])) for key in
                      ("atom_changes", "composition_changes", "blocked")}),
          file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
