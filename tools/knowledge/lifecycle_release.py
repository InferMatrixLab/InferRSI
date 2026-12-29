"""Rebuild the authorized generation in temporary storage and reconcile fixed references."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from inferrsi.knowledge.atomic.atom_parts import atom_material, atom_source_span, complete_original
from inferrsi.knowledge.atomic.generation import (
    RELEASE_INTAKE_PIN,
    SEAL,
    InstalledGeneration,
    filesystem_root,
    inventory,
)
from tools.knowledge.lifecycle_inputs import (
    GRANT,
    KNOWLEDGE,
    RECORDS,
    Incomplete,
    Tree,
    _ancestor,
    parse_json,
)
from tools.knowledge.lifecycle_records import Records
from tools.release.stage_release_knowledge import descriptor_withheld, rebuild_generation

REGISTRY = "src/inferrsi/knowledge/data/skill_library/skill-index.json"
ORPHAN_RETENTION = "tools/knowledge/orphan_retention.json"
FROZEN_PINS = "tools/knowledge/frozen_pins.json"
MIXED_DIRECTORY_EXCEPTIONS = {
    KNOWLEDGE + "compositions/performance-ceiling-analysis.json": frozenset({
        "checkout:performance-ceiling-analysis.17939c60.original",
        "checkout:performance-ceiling-analysis.17939c60.acceptance-criteria",
    }),
}
_FULL_OID = re.compile(r"[0-9a-f]{40}")


def frozen_refs(tree: Tree) -> set[str]:
    """Return atoms whose pins are recorded as frozen historical snapshots."""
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


def is_frozen(document: dict, frozen: set[str]) -> bool:
    """The rolling registry marker is the only active marker exception."""
    ref = document.get("authority", "package") + ":" + document["metadata"]["id"]
    return document.get("register_skills") is not True and ref in frozen


def validate_directory_groups(tree: Tree) -> dict:
    """Reject current directory compositions that mix frozen and rolling members."""
    described = descriptors(tree)
    atom_paths = sorted({
        row["path"] for row in described.values() if row["kind"] == "atom"
    })
    atoms = {}
    for path, raw in tree.read(atom_paths).items():
        document = parse_json(raw)
        ref = document.get("authority", "package") + ":" + document["metadata"]["id"]
        atoms[ref] = document
    frozen = frozen_refs(tree)
    composition_paths = sorted({
        row["path"] for row in described.values() if row["kind"] == "composition"
    })
    groups = rolling = frozen_groups = exceptions = 0
    mixed = []
    for path, raw in tree.read(composition_paths).items():
        document = parse_json(raw)
        bindings = document.get("directory_resources")
        if not isinstance(bindings, dict) or "legacy_package_resources" in document:
            continue
        nodes = document.get("metadata", {}).get("composition", {}).get("nodes", {})
        members = []
        for node_name in bindings.values():
            node = nodes.get(node_name) if isinstance(nodes, dict) else None
            ref = node.get("ref") if isinstance(node, dict) else None
            if not isinstance(ref, str) or ref not in atoms:
                raise ValueError(f"directory group has unresolved member: {path}: {node_name}")
            if ref not in members:
                members.append(ref)
        if not members:
            continue
        groups += 1
        frozen_members = [ref for ref in members if is_frozen(atoms[ref], frozen)]
        if not frozen_members:
            rolling += 1
        elif len(frozen_members) == len(members):
            frozen_groups += 1
        elif set(frozen_members) == MIXED_DIRECTORY_EXCEPTIONS.get(path):
            exceptions += 1
        else:
            mixed.append(f"{path}: {', '.join(frozen_members)}")
    if mixed:
        raise ValueError("mixed frozen directory groups: " + "; ".join(mixed))
    return {
        "groups": groups, "rolling": rolling, "frozen": frozen_groups,
        "exceptions": exceptions,
    }


def validate_registry_marker(tree: Tree) -> dict | None:
    """Validate the released registry marker against the current skill index blob."""
    atoms = KNOWLEDGE + "atoms/"
    paths = sorted(
        path for path in tree.files
        if path.startswith(atoms) and path.endswith(".json")
        and "/" not in path.removeprefix(atoms)
    )
    if not paths:
        return None
    markers = []
    atom_bytes = tree.read(paths)
    for path in paths:
        descriptor = parse_json(atom_bytes[path])
        if descriptor.get("register_skills") is True:
            markers.append((path, descriptor))
    if len(markers) != 1:
        raise ValueError(f"expected exactly one register_skills marker, found {len(markers)}")
    marker_path, descriptor = markers[0]
    metadata = descriptor["metadata"]
    if metadata.get("entrypoint") != "skill-index.json":
        raise ValueError("registry marker entrypoint must be skill-index.json")
    if descriptor.get("content") != {"skill-index.json": {"source_span": True}}:
        raise ValueError("registry marker must bind the complete source span")
    source, path, start, end = atom_source_span(metadata)
    commit = source.get("commit")
    if not isinstance(commit, str) or not _FULL_OID.fullmatch(commit):
        raise ValueError("registry marker requires a full Git commit")
    if not _ancestor(commit, tree.revision):
        raise ValueError("registry marker source commit is not an ancestor of the checked tree")
    if path != REGISTRY:
        raise ValueError("registry marker must pin skill-index.json")
    source_tree = Tree.load(commit)
    raw = source_tree.read([REGISTRY])[REGISTRY]
    digest = hashlib.sha256(raw).hexdigest()
    if source.get("sha256") != digest:
        raise ValueError("registry marker source digest differs from the pinned blob")
    span = metadata["atom"]["source_span"]
    if [start, end] != [0, len(raw)] or span.get("sha256") != digest:
        raise ValueError("registry marker span does not cover the complete pinned blob")
    registry = parse_json(raw)
    if (not isinstance(registry, dict) or registry.get("schema_version") != 1
            or not isinstance(registry.get("skills"), dict)):
        raise ValueError("registry marker content is not a valid skill registry")
    if tree.read([REGISTRY])[REGISTRY] != raw:
        raise ValueError("registry marker source differs from current skill-index.json")
    return {
        "path": marker_path,
        "source_commit": commit,
        "sha256": digest,
        "entries": len(registry["skills"]),
    }


def descriptors(tree: Tree) -> dict[str, dict]:
    """Start at authorship, including non-distributable roots and all named children."""
    result = {}
    for kind in ("atom", "composition"):
        directory = KNOWLEDGE + kind + "s/"
        paths = [p for p in tree.files if p.startswith(directory) and p.endswith(".json")
                 and "/" not in p.removeprefix(directory)]
        for path, raw in tree.read(paths).items():
            doc = parse_json(raw)
            ref = doc.get("authority", "package") + ":" + doc["metadata"]["id"]
            withheld = descriptor_withheld(doc, kind)
            parts = doc.get("parts", {})
            if not isinstance(parts, dict):
                raise ValueError(f"invalid descriptor parts: {path}")
            for name in [None, *parts]:
                identity = ref if name is None else ref + "." + name
                if identity in result:
                    raise ValueError(f"duplicate descriptor reference: {identity}")
                result[identity] = {
                    "path": path, "kind": kind if name is None else "part",
                    "parent": None if name is None else ref,
                    "withheld": withheld, "revision": None,
                }
    return result


def validate_orphan_retention(tree: Tree, marker: dict | None) -> dict | None:
    """Require every atom unreachable from composition nodes to be listed with its consumer."""
    described = descriptors(tree)
    atoms = {ref for ref, row in described.items() if row["kind"] == "atom"}
    if not atoms:
        return None
    if ORPHAN_RETENTION not in tree.files:
        raise ValueError("missing orphan retention manifest")
    manifest = parse_json(tree.read([ORPHAN_RETENTION])[ORPHAN_RETENTION])
    if (not isinstance(manifest, dict)
            or set(manifest) != {"schema_version", "retained"}
            or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != 1
            or not isinstance(manifest["retained"], list)):
        raise ValueError("invalid orphan retention manifest")
    retained = {}
    for entry in manifest["retained"]:
        if (not isinstance(entry, dict)
                or set(entry) != {"ref", "reason", "consumers"}
                or not isinstance(entry["ref"], str)
                or not isinstance(entry["reason"], str) or not entry["reason"].strip()
                or not isinstance(entry["consumers"], list) or not entry["consumers"]
                or not all(isinstance(path, str) and path for path in entry["consumers"])):
            raise ValueError("invalid orphan retention entry")
        ref = entry["ref"]
        if ref in retained:
            raise ValueError(f"duplicate orphan retention entry: {ref}")
        if ref not in atoms:
            raise ValueError(f"stale orphan retention entry: {ref}")
        missing = [path for path in entry["consumers"] if path not in tree.files]
        if missing:
            raise ValueError(f"orphan retention consumer is missing: {missing[0]}")
        retained[ref] = entry
    reachable = set()
    paths = sorted({
        row["path"] for row in described.values() if row["kind"] == "composition"
    })
    composition_bytes = tree.read(paths)
    for path in paths:
        nodes = parse_json(composition_bytes[path])["metadata"]["composition"]["nodes"]
        if not isinstance(nodes, dict):
            raise ValueError(f"invalid composition nodes: {path}")
        for node in nodes.values():
            ref = node.get("ref") if isinstance(node, dict) else None
            row = described.get(ref)
            if not isinstance(ref, str) or row is None:
                raise ValueError(f"unknown composition node reference: {ref}")
            if row["kind"] == "atom":
                reachable.add(ref)
            elif row["kind"] == "part":
                reachable.add(row["parent"])
    if marker is not None:
        marker_refs = [
            ref for ref, row in described.items()
            if row["kind"] == "atom" and row["path"] == marker["path"]
        ]
        if len(marker_refs) != 1:
            raise ValueError("registry marker descriptor is missing")
        reachable.add(marker_refs[0])
    orphans = atoms - reachable
    unlisted = sorted(orphans - retained.keys())
    if unlisted:
        raise ValueError("unlisted orphan atoms: " + ", ".join(unlisted))
    stale = sorted(retained.keys() - orphans)
    if stale:
        raise ValueError("stale orphan retention entries: " + ", ".join(stale))
    return {
        "atoms": len(atoms),
        "reachable": len(atoms & reachable),
        "retained": len(orphans),
    }


def _grant(tree: Tree) -> dict:
    settings = tomllib.loads(tree.read(["pyproject.toml"])["pyproject.toml"].decode())
    release = settings["tool"]["inferrsi"]["release"]
    if release.get("knowledge_mode") != "atomic" or release.get("knowledge_grant") != GRANT:
        raise Incomplete("expected the tracked atomic release grant")
    if ("src/inferrsi/" + RELEASE_INTAKE_PIN in tree.files
            or any(p.startswith("src/inferrsi/_atomic/") for p in tree.files)):
        raise ValueError("unexpected pre-staged release input")
    return parse_json(tree.read([GRANT])[GRANT])


def _sizes(target: Path) -> dict:
    amounts = Counter(seal=(target / SEAL).stat().st_size)
    for path, data in inventory(target).items():
        if path.startswith("knowledge/atoms/"):
            key = "atoms"
        elif path.startswith("knowledge/c/"):
            key = "compositions"
        elif path.startswith("skills/"):
            key = "skills"
        else:
            key = "other"
        amounts[key] += len(data)
    return {"bytes": sum(amounts.values()), "by_root": dict(amounts)}


def _installed(described: dict, installation: InstalledGeneration) -> Records:
    catalog = installation.catalog
    if {ref for ref, row in described.items() if not row["withheld"]} != catalog.keys():
        raise ValueError("release catalog differs from the distributable descriptors and parts")
    originals = {}
    for ref, entry in catalog.items():
        row = described[ref]
        row["revision"] = entry["revision"]
        _, bundle = installation.read_resolved(ref, revision=entry["revision"])
        if row["kind"] == "composition":
            nodes = bundle.metadata["composition"]["nodes"]
            row["requires"] = sorted({node["ref"] for node in nodes.values()})
            continue
        if row["kind"] == "part":
            continue
        body, origin = atom_material(bundle, bundle.view())
        path = origin["source_path"]
        row["source"] = {
            "path": path, "commit": origin["source"]["commit"], "sha256": origin["sha256"],
        }
        if path.startswith(RECORDS) and path.endswith(".json") and complete_original(body, origin):
            if path in originals:
                raise ValueError(f"duplicate Record original: {path}")
            originals[path] = body
    return Records.from_files(originals)


@dataclass
class Release:
    generation: str
    catalog: dict[str, dict]
    records: Records
    sizes: dict
    legacy: dict[str, str]

    @classmethod
    def load(cls, tree: Tree) -> Release:
        """No checkout, execution of submitted scripts, staging marker or exported package."""
        grant = _grant(tree)
        described = descriptors(tree)
        checkout = Path.cwd().resolve()
        scratch = Path(gettempdir()).resolve()
        if scratch.is_relative_to(checkout):
            raise Incomplete("temporary directory must be outside the checkout")
        with TemporaryDirectory(prefix="knowledge-", dir=filesystem_root(scratch)) as temp:
            staged, installation = rebuild_generation(checkout, tree.revision, Path(temp), grant)
            pinned = _installed(described, installation)
            sizes = _sizes(staged / "src/inferrsi/_atomic")
            legacy = {v.pin.ref: v.pin.revision for v in installation.legacy_packages.values()}
            return cls(installation.generation, described, pinned, sizes, legacy)


def reconcile(
    authored: Records, candidate: Release, previous: Release | None = None,
) -> dict[str, dict]:
    """A matching author digest is a comparison only. Publication still requires the grant."""
    old = previous.catalog if previous else {}
    pinned = candidate.records.originals
    refs = old.keys() | candidate.catalog.keys() | authored.rows.keys() | pinned.keys()
    if previous:
        refs.update(previous.records.rows)
    report = {}
    for ref in sorted(refs):
        entry = candidate.catalog.get(ref, {})
        prior = old.get(ref, {}).get("revision")
        active = entry.get("revision")
        if entry.get("withheld"):
            distribution = "withheld"
        elif active:
            distribution = "granted"
        else:
            distribution = "removed" if prior else "not_granted"
        author = None
        if ref in authored.originals:
            if ref not in pinned or not active:
                author = "unpublished"
            elif pinned[ref] != authored.originals[ref]:
                author = "unpublished_change"
            else:
                author = "matches_pin"
        elif ref in pinned:
            author = "missing"
        report[ref] = {"previous": prior, "candidate": active, "distribution": distribution,
                       "author": author}
    return report
