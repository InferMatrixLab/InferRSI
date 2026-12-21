"""Test expectations from authored paths, independent of the packaged catalog."""

import hashlib
import json
import sys
from pathlib import Path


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


def freeze_skills(root):
    """Record expected membership and bytes before a build can change either."""
    import yaml

    reviewed = json.loads((root / "skill-index.json").read_bytes())["skills"]
    owners = skill_owners(root)
    assert not reviewed.keys() - owners.keys(), sorted(reviewed.keys() - owners.keys())
    frozen = {}
    for name, path in sorted(owners.items()):
        directory = root / path
        # A description can contain "---". Parse only the first YAML document.
        header = next(yaml.safe_load_all((directory / "SKILL.md").read_bytes()))
        assert header["name"] == name, path
        fields = json.loads(header["metadata"].pop("inferrsi"))
        if not header["metadata"]:
            del header["metadata"]
        prefix = directory.relative_to(root).parts[:3]
        if name in reviewed:
            assert reviewed[name]["path"] == path, name
            backend = reviewed[name]["backend"]
        elif prefix[0] == "playbooks" or prefix == ("systems", "platforms", "host"):
            backend = "common"
        elif prefix in (("systems", "platforms", "cuda"), ("systems", "platforms", "ascend")):
            backend = prefix[2]
        else:
            backend = fields["backend"]
        files = {
            file.relative_to(directory).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(directory.rglob("*"))
            if file.is_file() and "__pycache__" not in file.relative_to(directory).parts
        }
        frozen[name] = {
            "registration": {"path": path, "backend": backend},
            "status": fields["status"],
            "inputs": {"header": header, "files": files},
        }
    return frozen


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
    Path(sys.argv[1]).write_text(json.dumps(freeze_skills(root)), encoding="utf-8")
