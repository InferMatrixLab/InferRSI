"""Release and author inventories have different authority and can move separately."""

from dataclasses import replace
from pathlib import Path

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tests.knowledge.test_lifecycle_records import snapshot
from tests.knowledge.test_record_contract import key, record
from tools.knowledge.lifecycle_inputs import GRANT, KNOWLEDGE, Tree
from tools.knowledge.lifecycle_records import Records
from tools.knowledge.lifecycle_release import Release, descriptors, reconcile


def descriptor(name="other", redistribute=False):
    return {
        "authority": "checkout", "parts": {"excerpt": {}},
        "metadata": {"id": name, "atom": {"permissions": {"redistribute": redistribute}}},
    }


def test_descendants_inherit_exclusion_and_cannot_collide_with_granted_roots(repo):
    first = KNOWLEDGE + "atoms/first.json"
    put(first, descriptor())
    put(KNOWLEDGE + "atoms/sibling.json", descriptor("other.reusable", True))
    tree = Tree.load(commit())
    catalog = descriptors(tree)
    assert {k for k, v in catalog.items() if v["withheld"]} == {
        "checkout:other", "checkout:other.excerpt",
    }
    assert catalog["checkout:other.excerpt"]["parent"] == "checkout:other"
    assert catalog["checkout:other.excerpt"]["path"] == first
    put(KNOWLEDGE + "atoms/shadow.json", descriptor("other.excerpt", True))
    with pytest.raises(ValueError, match="duplicate"):
        descriptors(Tree.load(commit()))


def test_union_does_not_grant_new_author_content_or_hide_removed_references(repo):
    source = record()
    ref = key(source)[0]
    old = snapshot(source)
    new = snapshot(dict(source, title="updated"), record("extra"))
    # Only the installed copy is bound to an exact revision.
    previous = Release("old", {ref: {"revision": "v1"}, "checkout:old": {"revision": "x"}},
                       old, {}, {})
    candidate = Release("new", {ref: {"revision": "v1"},
                                "checkout:private": {"revision": None, "withheld": True}},
                        old, {}, {})
    report = reconcile(new, candidate, previous)
    assert report[ref]["author"] == "unpublished_change"
    assert report[ref]["candidate"] == "v1" and report[ref]["previous"] == "v1"
    assert report[key(record("extra"))[0]]["author"] == "unpublished"
    assert report["checkout:old"]["distribution"] == "removed"
    assert report["checkout:private"]["distribution"] == "withheld"
    assert reconcile(old, candidate)[ref]["author"] == "matches_pin"
    assert reconcile(Records.from_files({}), candidate)[ref]["author"] == "missing"
    assert reconcile(new, replace(candidate, catalog={}))[ref]["distribution"] == "not_granted"


@pytest.mark.parametrize("fault", ["marker", "mode", "duplicate", "path"])
def test_tracked_release_settings_are_required_before_rebuild(repo, fault):
    mode = "legacy" if fault == "mode" else "atomic"
    grant = ".github/other.json" if fault == "path" else GRANT
    put("pyproject.toml", (f'[tool.inferrsi.release]\nknowledge_mode="{mode}"\n'
                           f'knowledge_grant="{grant}"\n').encode())
    put(GRANT, b'{"pins":{},"pins":{}}' if fault == "duplicate" else {})
    if fault == "marker":
        put("src/inferrsi/_release_intake_generation.txt", b"stale")
    original = Path(GRANT).read_bytes()
    with pytest.raises(ValueError, match="release|Duplicate"):
        Release.load(Tree.load(commit()))
    assert Path(GRANT).read_bytes() == original
    assert not Path("src/inferrsi/_atomic").exists()
