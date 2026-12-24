"""A host can re-use only the exact private directory already delivered to it."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from inferrsi.apps.host.knowledge_transfer import acknowledge, can_omit, restore_directory
from inferrsi.harness.records.artifact_primitives import digest

IDENTIFIER = "directory-" + "a" * 32
FILE = "cases/one.md"
RECORD = f"knowledge/{IDENTIFIER}.json"


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def snapshot(root, *, content=b"ctx", diagnosis="d1", task="t1", name=FILE):
    plan = {"task_source": "benchmark", "knowledge_allowed": True, "task": task}
    write(root / "plan.json", plan)
    receipt = {
        "context_id": IDENTIFIER, "request": {"relevance_method": "directory-v1"},
        "diagnosis_binding": {"diagnosis_id": diagnosis},
        "items": [{"file": name, "bytes": len(content),
                   "sha256": write(root / IDENTIFIER / FILE, content)}],
    }
    ref = {"path": RECORD, "kind": "knowledge_directory", "diagnosis_id": diagnosis,
           "sha256": write(root / RECORD, receipt)}
    write(root / "state.json", {"schema_version": 1, "plan_digest": digest(plan),
                                "contexts": [ref], "pending": None})
    return root


def test_round_trip_keeps_the_complete_receipt_and_independent_bytes(tmp_path):
    prior = snapshot(tmp_path / "prior")
    token = acknowledge(prior, IDENTIFIER)
    current = snapshot(tmp_path / "current")
    write(current / "knowledge/citation.json", {"current": 1})
    assert not can_omit(current, IDENTIFIER, None)
    assert not can_omit(current, IDENTIFIER, "0" * 64)
    assert can_omit(current, IDENTIFIER, token)
    staged = shutil.copytree(current, tmp_path / "staged",
                             ignore=shutil.ignore_patterns(IDENTIFIER))
    restore_directory(staged, prior, IDENTIFIER, token)
    assert acknowledge(staged, IDENTIFIER) == token
    for path in current.rglob("*"):
        if path.is_file():
            copy = staged / path.relative_to(current)
            assert copy.read_bytes() == path.read_bytes()
            assert not copy.samefile(path)
    assert not (staged / IDENTIFIER / FILE).samefile(prior / IDENTIFIER / FILE)
    with pytest.raises(ValueError, match="overwrite"):
        restore_directory(staged, prior, IDENTIFIER, token)


@pytest.mark.parametrize("change", [
    {"content": b"new"}, {"diagnosis": "new"}, {"task": "other"},
])
def test_changed_binding_requires_complete_delivery(tmp_path, change):
    prior = snapshot(tmp_path / "prior")
    token = acknowledge(prior, IDENTIFIER)
    current = snapshot(tmp_path / "current", **change)
    assert not can_omit(current, IDENTIFIER, token)
    staged = shutil.copytree(current, tmp_path / "staged",
                             ignore=shutil.ignore_patterns(IDENTIFIER))
    with pytest.raises(ValueError, match="Unacknowledged"):
        restore_directory(staged, prior, IDENTIFIER, token)
    assert not (staged / IDENTIFIER).exists()


@pytest.mark.parametrize("problem", ["extra", "damaged", "changed_receipt", "missing", "pending"])
def test_no_partial_restore_or_unverified_omission(tmp_path, problem):
    prior = snapshot(tmp_path / "prior")
    token = acknowledge(prior, IDENTIFIER)
    staged = shutil.copytree(prior, tmp_path / "staged", ignore=shutil.ignore_patterns(IDENTIFIER))
    if problem == "extra":
        write(prior / IDENTIFIER / "extra.txt", b"more")
    elif problem == "damaged":
        write(prior / IDENTIFIER / FILE, b"bad")
    elif problem == "changed_receipt":
        write(prior / RECORD, {})
    elif problem == "pending":
        write(prior / ".directory.pending", {})
    else:
        (prior / IDENTIFIER / FILE).unlink()
    assert not can_omit(prior, IDENTIFIER, token)
    before = set(staged.iterdir())
    with pytest.raises((ValueError, OSError)):
        restore_directory(staged, prior, IDENTIFIER, token)
    assert set(staged.iterdir()) == before


@pytest.mark.parametrize("path", ["../a.md", "/a.md", "C:/a.md", "a/./b", "a\\b", "NUL.md"])
def test_no_path_aliases_even_with_a_matching_inventory_digest(tmp_path, path):
    with pytest.raises(ValueError):
        acknowledge(snapshot(tmp_path, name=path), IDENTIFIER)


def test_reject_link_in_the_private_snapshot(tmp_path):
    prior = snapshot(tmp_path / "prior")
    token = acknowledge(prior, IDENTIFIER)
    other = tmp_path / "other"
    other.hardlink_to(prior / IDENTIFIER / FILE)
    assert not can_omit(prior, IDENTIFIER, token)
