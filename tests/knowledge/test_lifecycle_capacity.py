"""Compare actual candidates, cumulative fixed ceilings, and declared storage separately."""

from pathlib import Path

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, inventory, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.lifecycle_capacity import BASELINE, LIMITS, capacity, measure
from tools.knowledge.lifecycle_inputs import DATA, INVENTORIES, Tree

FIXTURE = "tests/fixtures/find/a.txt"
SOURCE = DATA + "skill_library/records/a.json"
ASSET = "trace/evidence/legacy/raw.json"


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


@pytest.mark.parametrize(("bucket", "original", "ceiling"), [
    ("source", 5_934_508, 6_136_225),
    ("fixtures", 936_540, 1_870_000),
    ("evidence", 23_833_029, 24_506_434),
])
def test_cutover_ceiling_preserves_baseline_and_flags_one_extra_byte(
    repo, bucket, original, ceiling,
):
    tree, anchor = initial()
    before = measure(tree, {"bytes": 50}, anchor=anchor)
    before.totals[bucket]["bytes"] = ceiling
    first = capacity(before)
    row = first["buckets"][bucket]
    assert row["baseline_bytes"] == original
    assert row["vs_baseline"] == ceiling - original
    assert row["limit"] == ceiling and row["vs_limit"] == 0
    assert first["over_limit"] == []
    for name, entry in first["buckets"].items():
        if name not in ("source", "fixtures", "evidence"):
            assert entry["limit"] == entry["baseline_bytes"]
    after = measure(tree, {"bytes": 1}, anchor=anchor)
    after.totals[bucket]["bytes"] = ceiling + 1
    report = capacity(after, before)
    assert report["over_limit"] == report["regressions"] == [bucket]
    assert report["buckets"][bucket]["vs_limit"] == 1


def test_single_revision_can_report_expansion_without_claiming_a_delta(repo):
    tree, anchor = initial()
    report = capacity(measure(tree, {"bytes": 12}, anchor=anchor))
    assert report["buckets"]["source"]["vs_baseline"] == 7 - 5_934_508
    assert report["buckets"]["source"]["vs_limit"] == 7 - 6_136_225
    assert report["buckets"]["source"]["delta"] is None
    assert report["regressions"] is None
    assert report["source_edits"] is None and report["changed_files"] is None
    assert report["declarations"] is None
    partial = capacity(measure(tree, {"bytes": 12}, anchor=None))
    assert partial["unknown"] == ["fixtures"]
    assert partial["buckets"]["fixtures"]["after"] is None
    assert partial["buckets"]["fixtures"]["vs_limit"] is None
    assert partial["buckets"]["fixtures"]["vs_baseline"] is None
    with pytest.raises(ValueError, match="baseline"):
        measure(tree, {"bytes": 12}, anchor=tree)
    with pytest.raises(ValueError, match="missing"):
        measure(tree, {"bytes": 12}, anchor=anchor, extra_fixtures={"other/nonexistent"})

def test_e2e_infrastructure_is_excluded_while_e2e_data_and_fixtures_count(repo):
    tree, anchor = initial()
    put("tests/e2e/Dockerfile", b"docker")
    put("tests/e2e/hunyuan/Dockerfile.gpu", b"gpu")
    put("tests/e2e/fetch-omni-main.sh", b"#!/bin/sh\n")
    put("tests/e2e/task/README.md", b"readme\n")
    put("tests/e2e/task/agent.json", b"{}")
    put("tests/e2e/qwen_http/SHA256SUMS", b"abc\n")
    put("tests/e2e/qwen4_ttft/acceptance.json", b"{}")
    put("tests/fixtures/unrelated/new.dat", b"data")
    changed = Tree.load(commit(tree.revision))
    measured = measure(changed, {"bytes": 1}, anchor=anchor)
    extra = set(measured.extra_fixtures)
    assert not {path for path in extra if path.startswith("tests/e2e/") and (
        path.endswith((".sh", ".md")) or path.rsplit("/", 1)[-1].startswith("Dockerfile"))}
    assert {
        "tests/e2e/task/agent.json", "tests/e2e/qwen_http/SHA256SUMS",
        "tests/e2e/qwen4_ttft/acceptance.json", "tests/fixtures/unrelated/new.dat",
    } <= extra
    assert measured.totals["fixtures"]["bytes"] == 7 + 4 + 2 + 4 + 2
    declared = measure(
        changed, {"bytes": 1}, anchor=anchor, extra_fixtures={"tests/e2e/Dockerfile"},
    )
    assert "tests/e2e/Dockerfile" in declared.extra_fixtures
