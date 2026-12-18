import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pytest

from inferrsi.knowledge import knowledge_operations
from inferrsi.knowledge.knowledge_operations import Bundle, RevisionConflict


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


@pytest.fixture
def bundle():
    content = {
        "support/z.txt": b"last reference",
        "SKILL.md": "Core procedure: café".encode(),
        "support/a.txt": b"first reference",
    }
    members = {path: _hash(data) for path, data in content.items() if path.startswith("support/")}
    return Bundle(
        {
            "id": "fixture",
            "kind": "skill",
            "sources": [{"type": "unknown"}],
            "applicability": {},
            "state": "candidate",
            "limitations": [],
            "attribution": "fixture",
            "entrypoint": "SKILL.md",
            "required_resources": ["SKILL.md", "support/a.txt"],
        },
        content,
        {
            "support/a.txt": "sha256:" + _hash(content["support/a.txt"]),
            "support": "sha256:" + _hash(_json(members)),
        },
    )


def test_manifest_and_revision_preserve_complete_digest_formula(bundle):
    expected = {
        "metadata": bundle.metadata,
        "resources": {path: _hash(data) for path, data in sorted(bundle.content.items())},
        "dependencies": dict(sorted(bundle.dependencies.items())),
    }
    manifest = bundle.manifest()
    assert manifest == expected
    assert list(manifest["resources"]) == sorted(bundle.content)
    assert bundle.revision == "sha256:" + _hash(_json(expected))
    assert bundle.view(material=True) == {
        **bundle.metadata,
        "revision": bundle.revision,
        "resources": expected["resources"],
        "dependencies": expected["dependencies"],
        "content": bundle.content["SKILL.md"].decode(),
    }


@pytest.fixture
def hash_calls(monkeypatch):
    calls = Counter()

    def counted(data):
        calls[data] += 1
        return _hash(data)

    # Patch implementation globals; the root module is a static re-export shell.
    assert Bundle.manifest.__globals__ is vars(knowledge_operations)
    monkeypatch.setattr(knowledge_operations, "_hash", counted)
    return calls


def test_manifest_hashes_each_resource_once_per_call(bundle, hash_calls):
    for count in (1, 2):
        bundle.manifest()
        assert all(hash_calls[data] == count for data in bundle.content.values())
        assert sum(hash_calls.values()) == count * (len(bundle.content) + 1)


def test_reuse_keys_on_complete_bytes_and_rechecks_dependencies(bundle, hash_calls):
    original = bundle.content["SKILL.md"]
    with knowledge_operations.reuse_resource_digests():
        revision = bundle.revision
        bundle.content["SKILL.md"] = bytes(bytearray(original))
        assert bundle.revision == revision
        assert hash_calls[original] == 1
        bundle.content["SKILL.md"] = b"x" * len(original)
        assert bundle.revision != revision
        bundle.content["../unsafe"] = original
        with pytest.raises(ValueError, match="Unsafe bundle path"):
            bundle.manifest()
        del bundle.content["../unsafe"]
        bundle.content["support/a.txt"] = original
        with pytest.raises(RevisionConflict):
            bundle.manifest()


@pytest.mark.parametrize(("entries", "budget"), [(1, 100), (10, 4)])
def test_reuse_limits_do_not_change_digests(entries, budget, hash_calls, monkeypatch):
    monkeypatch.setattr(knowledge_operations, "_RESOURCE_CACHE_ENTRIES", entries)
    monkeypatch.setattr(knowledge_operations, "_RESOURCE_CACHE_BYTES", budget)
    content = {"a": b"abc", "b": b"de", "c": b"large"}
    expected = {k: _hash(v) for k, v in content.items()}
    with knowledge_operations.reuse_resource_digests():
        for _ in range(2):
            assert knowledge_operations._resource_hashes(content) == expected
    assert hash_calls == {b"abc": 1, b"de": 2, b"large": 2}


def test_reuse_is_local_to_one_scope(bundle, hash_calls):
    data = bundle.content["SKILL.md"]
    with knowledge_operations.reuse_resource_digests():
        bundle.manifest()
        with knowledge_operations.reuse_resource_digests():
            bundle.manifest()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(bundle.manifest).result()
        bundle.manifest()
        assert hash_calls[data] == 3
        copied = copy_context()
    copied.run(bundle.manifest)
    bundle.manifest()
    assert hash_calls[data] == 5


def test_manifest_rechecks_changed_bytes_and_metadata(bundle):
    original = bundle.revision
    bundle.content["SKILL.md"] = b"Changed core procedure"
    changed = bundle.revision
    assert changed != original
    assert bundle.manifest()["resources"]["SKILL.md"] == _hash(bundle.content["SKILL.md"])
    bundle.metadata["state"] = "changed"
    assert bundle.revision != changed


@pytest.mark.parametrize("path", ["support/a.txt", "support/z.txt"])
def test_manifest_rechecks_replaced_dependency_bytes(bundle, path):
    bundle.manifest()
    bundle.content[path] = b"Changed reference"
    with pytest.raises(RevisionConflict, match="Dependency bytes disagree"):
        bundle.manifest()


@pytest.mark.parametrize(
    ("path", "message"),
    [("SKILL.md", "Missing entrypoint"), ("support/a.txt", "Missing required resource")],
)
def test_manifest_rechecks_deleted_resources(bundle, path, message):
    bundle.manifest()
    del bundle.content[path]
    with pytest.raises(ValueError, match=message):
        bundle.manifest()


@pytest.mark.parametrize("path", ["../outside", "/absolute", "a\\b", "C:/outside", "a/../b"])
def test_manifest_rechecks_new_unsafe_content_paths(bundle, path):
    bundle.manifest()
    bundle.content[path] = b"Unsafe resource"
    with pytest.raises(ValueError, match="Unsafe bundle path"):
        bundle.manifest()


@pytest.mark.parametrize(
    ("required", "error", "message"),
    [
        ("missing.txt", ValueError, "Missing required resource"),
        ("../outside", ValueError, "Unsafe bundle path"),
        (1, TypeError, None),
        (["SKILL.md"], TypeError, None),
    ],
)
def test_manifest_rechecks_changed_required_resources(bundle, required, error, message):
    bundle.manifest()
    bundle.metadata["required_resources"].append(required)
    with pytest.raises(error, match=message):
        bundle.manifest()


@pytest.mark.parametrize(
    ("path", "revision", "error", "message"),
    [
        ("support/a.txt", "sha256:" + "0" * 64, RevisionConflict, "bytes disagree"),
        ("support/a.txt", "unresolved", ValueError, "resolved content revision"),
        ("absent", "sha256:" + "0" * 64, ValueError, "Missing dependency"),
        ("../outside", "sha256:" + "0" * 64, ValueError, "Unsafe bundle path"),
    ],
)
def test_manifest_rechecks_changed_dependencies(bundle, path, revision, error, message):
    bundle.manifest()
    bundle.dependencies[path] = revision
    with pytest.raises(error, match=message):
        bundle.manifest()
