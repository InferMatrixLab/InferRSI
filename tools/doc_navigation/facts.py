"""Check explicit source-library totals, independently of package export rules."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .markdown import Document, Finding
from .snapshot import Unchecked

LIBRARY = "src/inferrsi/knowledge/data/skill_library/"
REGISTRY = LIBRARY + "skill-index.json"
KNOWLEDGE = ("docs/knowledge-base.md", LIBRARY + "README.md")

TOTAL = re.compile(
    r"\b(\d+)(?:"
    r"(?P<registered>\s+(?:registered\s+(?:bundles|skills)|stable\s+skill\s+IDs)|-ID registry)"
    r"|(?P<documents>\s+(?:English\s+)?`?SKILL\.md`?\s+(?:files|documents))"
    r")\b", re.I,
)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Unchecked(f"{REGISTRY}: duplicate key {key!r}")
        result[key] = value
    return result


@dataclass
class Inventory:
    registered: dict[str, str]
    documents: list[str]
    unregistered: list[str]
    missing: dict[str, str]
    root: str = LIBRARY
    registration_basis: str = REGISTRY
    match: str = "tracked regular file named SKILL.md at any depth"
    exclusions: str = "outside the library, including test copies"


def inventory(raw: str, paths: set[str]) -> Inventory:
    try:
        registry = json.loads(raw, object_pairs_hook=_unique)
    except json.JSONDecodeError as error:
        raise Unchecked(f"{REGISTRY}: {error}") from error
    if (not isinstance(registry, dict) or type(registry.get("schema_version")) is not int
            or registry["schema_version"] != 1 or not isinstance(registry.get("skills"), dict)):
        raise Unchecked(f"{REGISTRY}: unknown registry schema")
    registered = {}
    for name, data in registry["skills"].items():
        path = data.get("path") if isinstance(data, dict) else None
        if (not name or not isinstance(path, str) or "\\" in path
                or any(part in {"", ".", ".."} for part in path.split("/"))):
            raise Unchecked(f"{REGISTRY}: invalid path for {name!r}")
        registered[name] = f"{LIBRARY}{path}/SKILL.md"

    documents = {p for p in paths if p.startswith(LIBRARY) and p.endswith("/SKILL.md")}
    missing = {key: path for key, path in registered.items() if path not in documents}
    unregistered = documents - set(registered.values())
    return Inventory(registered, sorted(documents), sorted(unregistered), missing)


def claims(page: str, doc: Document, facts: Inventory):
    """Keep the wording in the finding key even as the actual total changes."""
    for i, line in enumerate(doc.lines):
        if not line.text.strip() or not re.search(r"\d", line.text):
            continue
        parts = [line.text]
        for next_line in doc.lines[i + 1:i + 5]:
            if (next_line.number != line.number + len(parts)
                    or next_line.section != line.section or not next_line.text.strip()):
                break
            parts.append(next_line.text)
        for match in TOTAL.finditer(" ".join(parts)):
            if match.start() >= len(line.text):
                break
            actual = len(facts.registered if match["registered"] else facts.documents)
            if int(match[1]) != actual:
                yield Finding(
                    "stale-count", page, line.section, line.number,
                    " ".join(match[0].split()),
                    f"Found {actual} in {LIBRARY}. Link to the registry or coverage snapshot.",
                )
