"""Pilot scope. Follow dependencies even when the entry itself was unchanged."""

from __future__ import annotations

from .markdown import Finding, links, parse, tables
from .snapshot import Snapshot, Unchecked

ENTRIES = {
    "AGENTS.md", "README.md", "docs/README.md", "docs/guides/operations.md",
    "docs/guides/prompt-cases/README.md", "docs/knowledge-base.md",
    "src/inferrsi/knowledge/data/skill_library/README.md",
}


def inspect(snapshot: Snapshot) -> tuple[list[str], list[Finding]]:
    docs = {p: parse(p, text) for p, text in snapshot.read(ENTRIES & snapshot.blobs.keys()).items()}
    if not docs:
        raise Unchecked("no pilot entry pages found")
    findings = []
    fragments = []
    directories = {""}
    for path in snapshot.blobs:
        parts = path.split("/")
        directories.update("/".join(parts[:n]) for n in range(1, len(parts)))

    for page, document in docs.items():
        findings.extend(tables(page, document))
        for line, target, fragment in links(page, document):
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
    return sorted(docs), findings
