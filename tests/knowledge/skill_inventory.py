"""Test expectations from authored paths, independent of the packaged catalog."""

import json


def skill_owners(root):
    research = root / "workflows/research/inference-engine-research"
    manifest = json.loads((research / "references/source-manifest.json").read_bytes())
    imported = {root / "systems/engines" / row["skill"] for row in manifest["sources"]}
    owners = {}
    for entry in root.rglob("SKILL.md"):
        directory = entry.parent
        relative = directory.relative_to(root)
        if directory == research or directory in imported or "sub-skills" in relative.parts:
            continue
        assert directory.name not in owners, f"Duplicate skill owner: {relative}"
        owners[directory.name] = relative.as_posix()
    assert owners
    return owners
