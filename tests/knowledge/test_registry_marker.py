"""Registry marker checks catch stale and ambiguous skill registration pointers."""

import hashlib
import json
from pathlib import Path

import pytest

from tests.knowledge import pinned_library_fixtures as fixtures
from tests.knowledge.test_lifecycle_inputs import commit, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.lifecycle_inputs import Tree
from tools.knowledge.lifecycle_release import validate_registry_marker

ATOMS = "src/inferrsi/knowledge/atoms/"
REGISTRY = "src/inferrsi/knowledge/data/skill_library/skill-index.json"


def marker(commit_sha, raw, name="skill-library.test.index"):
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "authority": "package",
        "register_skills": True,
        "metadata": {
            "id": name,
            "kind": "knowledge",
            "entrypoint": "skill-index.json",
            "sources": [{
                "type": "git",
                "repo": "https://github.com/InferMatrixLab/InferRSI",
                "commit": commit_sha,
                "path": REGISTRY,
                "sha256": digest,
            }],
            "atom": {
                "layer": "L3",
                "when": {},
                "license": "Apache-2.0",
                "permissions": {"read": True, "retain": True, "redistribute": True},
                "source_span": {
                    "source_index": 0,
                    "path": REGISTRY,
                    "byte_range": [0, len(raw)],
                    "sha256": digest,
                },
            },
        },
        "content": {"skill-index.json": {"source_span": True}},
    }


def test_valid_marker_matches_the_current_registry_blob(repo):
    raw = json.dumps({"schema_version": 1, "skills": {"alpha": {}}}).encode()
    put(REGISTRY, raw)
    base = commit()
    put(ATOMS + "skill-library.test.index.json", marker(base, raw))
    head = commit(base)
    assert validate_registry_marker(Tree.load(head)) == {
        "path": ATOMS + "skill-library.test.index.json",
        "source_commit": base,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "entries": 1,
    }


def test_marker_uses_the_declared_source_span_index(repo):
    raw = json.dumps({"schema_version": 1, "skills": {"alpha": {}}}).encode()
    put(REGISTRY, raw)
    base = commit()
    descriptor = marker(base, raw)
    descriptor["metadata"]["sources"].insert(0, {
        "type": "git",
        "repo": "https://github.com/InferMatrixLab/InferRSI",
        "commit": base,
        "path": "src/inferrsi/knowledge/data/skill_library/old-index.json",
        "sha256": "0" * 64,
    })
    descriptor["metadata"]["atom"]["source_span"]["source_index"] = 1
    put(ATOMS + "skill-library.test.index.json", descriptor)
    head = commit(base)
    assert validate_registry_marker(Tree.load(head))["entries"] == 1


def test_stale_marker_fails_when_skill_index_changes(repo):
    raw = json.dumps({"schema_version": 1, "skills": {"alpha": {}}}).encode()
    put(REGISTRY, raw)
    base = commit()
    put(ATOMS + "skill-library.test.index.json", marker(base, raw))
    head = commit(base)
    put(REGISTRY, json.dumps({"schema_version": 1, "skills": {"alpha": {}, "beta": {}}}).encode())
    stale = commit(head)
    with pytest.raises(ValueError, match="differs from current skill-index.json"):
        validate_registry_marker(Tree.load(stale))


def test_missing_or_multiple_markers_fail(repo):
    raw = json.dumps({"schema_version": 1, "skills": {}}).encode()
    put(REGISTRY, raw)
    base = commit()
    put(ATOMS + "unrelated.json", {"metadata": {"id": "unrelated"}})
    head = commit(base)
    with pytest.raises(ValueError, match="exactly one register_skills marker"):
        validate_registry_marker(Tree.load(head))
    put(ATOMS + "one.json", marker(base, raw, "skill-library.one.index"))
    put(ATOMS + "two.json", marker(base, raw, "skill-library.two.index"))
    duplicate = commit(head)
    with pytest.raises(ValueError, match="exactly one register_skills marker"):
        validate_registry_marker(Tree.load(duplicate))


def test_tree_without_atoms_is_ignored(repo):
    put(REGISTRY, b"{}")
    assert validate_registry_marker(Tree.load(commit())) is None


def test_registry_marker_replays_offline_when_live_registry_changes(tmp_path, monkeypatch):
    atoms = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/atoms"
    descriptor = fixtures.release_skill_index(atoms)
    source = json.loads(descriptor.read_bytes())["metadata"]["sources"][0]
    checkout = tmp_path / "checkout"
    live = checkout / REGISTRY
    live.parent.mkdir(parents=True)
    live.write_bytes(b'{"changed": true}\n')
    monkeypatch.setattr(fixtures, "REPO", checkout)
    author = tmp_path / "author"
    (author / "atoms").mkdir(parents=True)
    pinned = tmp_path / "pinned"
    pinned.mkdir()
    raw = fixtures.stage_library_atom(descriptor, author, pinned)
    assert hashlib.sha256(raw).hexdigest() == source["sha256"]
