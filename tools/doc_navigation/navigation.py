"""Pilot scope. Follow dependencies even when the entry itself was unchanged."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass

from .facts import KNOWLEDGE, REGISTRY, Inventory, claims, inventory
from .interface import CLI, OPERATIONS
from .markdown import Finding, links, parse, tables
from .snapshot import Snapshot, Unchecked

PROMPTS = "docs/guides/prompt-cases/README.md"


@dataclass(frozen=True)
class Entry:
    owner: str
    dependency: str = "linked paths and headings"
    coverage: str = "curated"


ENTRIES = {
    "AGENTS.md": Entry("repository"),
    "README.md": Entry("repository"),
    "docs/README.md": Entry("repository"),
    "tools/README.md": Entry("repository"),
    OPERATIONS: Entry("repository", CLI),
    PROMPTS: Entry("repository", "sibling case pages", "exhaustive under #cases"),
    KNOWLEDGE[0]: Entry("repository", REGISTRY),
    KNOWLEDGE[1]: Entry("knowledge", REGISTRY),
}


def missing_cases(paths, index, listed):
    directory = posixpath.dirname(PROMPTS)
    expected = {
        path for path in paths if posixpath.dirname(path) == directory
        and path.endswith(".md") and posixpath.basename(path) not in {"README.md", "_template.md"}
    }
    heading = next((line for line in index.lines if line.section == "cases"), None)
    if heading is None:
        raise Unchecked(f"{PROMPTS}: missing #cases")
    for target in sorted(expected - listed):
        yield Finding(
            "missing-case", PROMPTS, "cases", heading.number, target,
            "Link this case from the Cases section.",
        )


def inspect(snapshot: Snapshot) -> tuple[list[str], list[Finding], Inventory | None]:
    pages = ENTRIES.keys() & snapshot.blobs.keys()
    paths = set(pages)
    if pages.intersection(KNOWLEDGE):
        if REGISTRY not in snapshot.blobs:
            raise Unchecked(f"{REGISTRY}: missing registry")
        paths.add(REGISTRY)
    sources = snapshot.read(paths)
    raw = sources.pop(REGISTRY, None)
    docs = {p: parse(p, text) for p, text in sources.items()}
    if not docs:
        raise Unchecked("no pilot entry pages found")
    findings = []
    fragments = []
    listed = set()
    facts = None
    if raw is not None:
        facts = inventory(raw, set(snapshot.blobs))
        for name, target in sorted(facts.missing.items()):
            findings.append(Finding(
                "missing-skill", REGISTRY, "skills", 1, f"{name} -> {target}",
                "Restore the registered document or update its full registry path.",
            ))
        for page in KNOWLEDGE:
            if page in docs:
                findings.extend(claims(page, docs[page], facts))
    directories = {""}
    for path in snapshot.blobs:
        parts = path.split("/")
        directories.update("/".join(parts[:n]) for n in range(1, len(parts)))

    for page, document in docs.items():
        findings.extend(tables(page, document))
        for line, target, fragment in links(page, document):
            if page == PROMPTS and line.section == "cases":
                listed.add(target)
            if target in directories or target == ".":
                if not fragment:
                    continue
                target = "README.md" if target == "." else target + "/README.md"
            if target not in snapshot.blobs:
                findings.append(Finding(
                    "missing-target", page, line.section, line.number,
                    target, "Restore the tracked path or update the link.",
                ))
            elif fragment:
                if not target.lower().endswith(".md"):
                    raise Unchecked(f"{page}:{line.number}: unsupported anchor on {target}")
                fragments.append((page, line, target, fragment))

    pending = {target for _, _, target, _ in fragments} - docs.keys()
    headings = {page: doc.anchors for page, doc in docs.items()}
    headings.update({p: parse(p, text).anchors for p, text in snapshot.read(pending).items()})
    for page, line, target, fragment in fragments:
        if fragment not in headings[target]:
            findings.append(Finding(
                "missing-anchor", page, line.section, line.number, f"{target}#{fragment}",
                "Update the fragment or restore the heading.",
            ))
    if PROMPTS in docs:
        findings.extend(missing_cases(snapshot.blobs, docs[PROMPTS], listed))
    return sorted(docs), findings, facts
