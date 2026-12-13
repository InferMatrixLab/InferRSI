"""Compare actual candidates, cumulative fixed ceilings, and declared storage separately."""

from pathlib import Path

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, inventory, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.lifecycle_capacity import BASELINE, LIMITS, capacity, measure
from tools.knowledge.lifecycle_inputs import DATA, INVENTORIES, Tree

FIXTURE = "tests/fixtures/find/a.txt"
SOURCE = DATA + "skill_library/records/a.json"
ASSET = "evidence/legacy/raw.json"


def initial():
    put(FIXTURE, b"fixture")
    put("tests/fixtures/unrelated/old.dat", b"old")
    put(SOURCE, b"before\n")
    inventory(INVENTORIES[0], [{"path": "raw.json", "schema": "archive-sha256"}])
    put(ASSET, {"bytes": 100, "sha256": "a" * 64})
    tree = Tree.load(commit())
    return tree, Tree(BASELINE, tree.files)


def test_totals_are_against_fixed_limits_even_if_latest_change_shrinks(repo):
    tree, anchor = initial()
    put(SOURCE, b"after!\n")
    put("outside/renamed.data", b"fixture")
    put("examples/fixtures/more.md", b"more")
    put("tests/examples/a.txt", b"abc")
    put("tutorials/demo", b"new")
    put("tests/test_code.py", b"def test_something(): pass\n")
    put(DATA + "skill_library/_compiled/gen.json", b"{}")
    changed = Tree.load(commit(tree.revision))
    before = measure(tree, {"bytes": LIMITS["installed"] + 10}, anchor=anchor)
    after = measure(changed, {"bytes": LIMITS["installed"] + 2}, anchor=anchor,
                    extra_fixtures={"tutorials/demo", FIXTURE})
    report = capacity(after, before)
    assert report["baseline"] == BASELINE and report["over_limit"] == ["installed"]
    assert report["buckets"]["fixtures"]["after"] == 7 + 7 + 4 + 3 + 3
    assert report["buckets"]["fixtures"]["delta"] == 17
    assert report["extra_fixture_bytes"]["tests/examples/a.txt"] == {"before": None, "after": 3}
    assert report["regressions"] == []
    assert capacity(before, after)["regressions"] == ["installed"]
    unchanged = capacity(before, before)
    assert unchanged["over_limit"] == ["installed"] and unchanged["regressions"] == []
    assert report["buckets"]["installed"]["delta"] == -8
    assert report["buckets"]["installed"]["vs_limit"] == 2
    assert report["buckets"]["source"]["delta"] == 0
    assert report["buckets"]["derived"]["delta"] == 2
    assert report["source_edits"] == {SOURCE: {"added": 1, "removed": 1}}
    assert report["changed_files"] == 7
    assert report == capacity(after, before)


def test_declared_decrease_is_never_remote_release_and_equal_digests_must_agree(repo):
    tree, anchor = initial()
    before = measure(tree, {"bytes": 50}, anchor=anchor)
    put(ASSET, {"bytes": 25, "sha256": "b" * 64})
    after = measure(Tree.load(commit(tree.revision)), {"bytes": 50}, anchor=anchor)
    report = capacity(after, before)
    assert report["buckets"]["external"]["delta"] == -75
    assert report["declarations"] == {
        "added": ["b" * 64], "dropped": ["a" * 64], "physical_reclaimed": None,
    }
    put(ASSET, {"bytes": 25, "sha256": "a" * 64})
    conflict = measure(Tree.load(commit(tree.revision)), {"bytes": 50}, anchor=anchor)
    with pytest.raises(ValueError, match="conflicting"):
        capacity(conflict, before)
    assert Path(ASSET).exists()


def test_single_revision_can_report_expansion_without_claiming_a_delta(repo):
    tree, anchor = initial()
    report = capacity(measure(tree, {"bytes": 12}, anchor=anchor))
    assert report["buckets"]["source"]["vs_limit"] == 7 - 5934508
    assert report["buckets"]["source"]["delta"] is None
    assert report["regressions"] is None
    assert report["source_edits"] is None and report["changed_files"] is None
    assert report["declarations"] is None
    partial = capacity(measure(tree, {"bytes": 12}, anchor=None))
    assert partial["unknown"] == ["fixtures"]
    assert partial["buckets"]["fixtures"]["after"] is None
    assert partial["buckets"]["fixtures"]["vs_limit"] is None
    with pytest.raises(ValueError, match="baseline"):
        measure(tree, {"bytes": 12}, anchor=tree)
    with pytest.raises(ValueError, match="missing"):
        measure(tree, {"bytes": 12}, anchor=anchor, extra_fixtures={"other/nonexistent"})
