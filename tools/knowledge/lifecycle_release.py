"""Rebuild the authorized generation in temporary storage and reconcile fixed references."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from inferrsi.knowledge.atomic.build import _complete_original
from inferrsi.knowledge.atomic.generation import (
    RELEASE_INTAKE_PIN,
    SEAL,
    InstalledGeneration,
    filesystem_root,
    inventory,
)
from inferrsi.knowledge.atomic.reader import atom_material
from tools.knowledge.lifecycle_inputs import GRANT, KNOWLEDGE, RECORDS, Incomplete, Tree, parse_json
from tools.knowledge.lifecycle_records import Records
from tools.release.stage_release_knowledge import descriptor_withheld, rebuild_generation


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
        if path.startswith(RECORDS) and path.endswith(".json") and _complete_original(body, origin):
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
