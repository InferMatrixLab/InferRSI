"""A retirement is a proposed edit set with surviving references, never permission to delete."""

from pathlib import Path

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, git, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tests.knowledge.test_record_contract import action, edge, key, record
from tools.knowledge.lifecycle_inputs import GRANT, KNOWLEDGE, RECORDS, Tree
from tools.knowledge.lifecycle_records import Records
from tools.knowledge.lifecycle_release import Release
from tools.knowledge.lifecycle_retirement import Snapshot, changes, preview

METHOD = "data/skill_library/methods/shared/SKILL.md"
DESCRIPTOR = KNOWLEDGE + "atoms/original.json"
COMPOSER = KNOWLEDGE + "compositions/first.json"


def source(row):
    return RECORDS + row["id"] + ".json"


def view(*rows, other=False):
    first = rows[0]
    ref = key(first)[0]
    for row in rows:
        put(source(row), row)
    put(KNOWLEDGE + METHOD, b"method")
    put(DESCRIPTOR, b"atom")
    put(COMPOSER, b"composition")
    put(GRANT, {"pins": {ref: "a"}})
    put("docs/consumer.md", first["id"].encode())
    put("trace/evidence/frozen/history", first["id"].encode())
    tree = Tree.load(commit())
    records = Records.load(tree)
    catalog = {
        ref: {"path": COMPOSER, "requires": [ref + ".original"], "revision": "a"},
        ref + ".original": {"path": DESCRIPTOR, "source": {"path": source(first)},
                             "revision": "b"},
        ref + ".original.claim": {"path": DESCRIPTOR, "parent": ref + ".original",
                                   "revision": "c"},
    }
    if other:
        catalog["package:another"] = {"path": "keep.json",
                                      "requires": [ref + ".original.claim"], "revision": "d"}
    return Snapshot(tree, records, Release("old", catalog, records, {"bytes": 100}, {}))


def test_all_surviving_edges_and_a_shared_method_are_visible(repo):
    first, second = record(), record("other")
    first["skill_documents"] = second["skill_documents"] = {"original": METHOD}
    second["recommendations"] = [action(edge(first))]
    before = view(first, second, other=True)
    original = git("status", "--porcelain")
    ref = key(first)[0]
    report = preview(before, [{"ref": ref}])
    assert report["blocked_by"] == [
        {"from": edge(second, "audit"), "to": edge(first), "via": "requires"},
        {"from": "package:another", "to": ref + ".original.claim", "via": "node"},
    ]
    assert report["methods"][KNOWLEDGE + METHOD] == {
        "authored": [key(second)[0]], "pinned": [key(second)[0]], "catalog": [],
    }
    assert report["grants"] == [ref, ref + ".original", ref + ".original.claim"]
    assert set(report["files"]) == {source(first), DESCRIPTOR, COMPOSER}
    assert report["tracked_bytes_if_removed"] is None
    assert report["inspect"] == [
        "docs/consumer.md", source(second), "trace/evidence/frozen/history",
    ]
    assert git("status", "--porcelain") == original
    assert all(Path(p).exists() for p in report["files"])


def test_selected_members_do_not_claim_whole_files_or_implicitly_drop_actions(repo):
    first, second = record(), record("other")
    second["recommendations"] = [action(edge(first))]
    before = view(first, second)
    one = preview(before, [edge(first)])
    assert one["blocked_by"][0]["from"] == edge(second, "audit")
    assert one["members"][0]["pointer"] == "/claims/0"
    assert 0 < one["members"][0]["bytes"] < len(before.authored.originals[key(first)[0]])
    both = preview(before, [edge(first), edge(second, "audit")])
    assert both["blocked_by"] == [] and both["grants"] == []
    assert both["files"] == {} and both["tracked_bytes_if_removed"] == 0
    assert both["member_bytes"] == sum(item["bytes"] for item in both["members"])
    assert "trace/evidence/frozen/history" in both["inspect"]
    assert len(both["members"]) == 2 and both["installed_bytes_if_removed"] is None
    for invalid in ([edge(first, "unknown")], [edge(first), edge(first)],
                    [{"ref": key(first)[0]}, edge(first)], [], [{"ref": "*"}]):
        with pytest.raises(ValueError):
            preview(before, invalid)


def test_same_original_in_old_grant_cannot_be_reported_as_cleaned_up(repo):
    first, second = record(), record("other")
    first["skill_documents"] = {"original": METHOD}
    before = view(first, second)
    ref = key(first)[0]
    planned = preview(before, [{"ref": ref}])
    assert planned["methods"][KNOWLEDGE + METHOD] == {
        "authored": [], "pinned": [], "catalog": [],
    }
    assert planned["tracked_bytes_if_removed"] == Path(source(first)).stat().st_size + 15
    assert planned["installed_bytes_if_removed"] is None
    Path(source(first)).unlink()
    after = Tree.load(commit(before.tree.revision))
    staged = Snapshot(after, Records.load(after), before.release)
    first_stage = changes(before, staged)
    assert first_stage["authored"] == [{"ref": ref}]
    assert first_stage["pinned"] == []
    assert first_stage["remaining_grants"] == planned["grants"]
    assert first_stage["detached_methods"][KNOWLEDGE + METHOD] == {
        "authored": [], "pinned": [ref], "catalog": [], "tracked": True,
    }
    assert set(first_stage["remaining_files"]) == {COMPOSER, DESCRIPTOR}
    assert first_stage["installed_delta"] == 0
    Path(DESCRIPTOR).unlink()
    Path(COMPOSER).unlink()
    put(GRANT, {"pins": {}})
    last = Tree.load(commit(after.revision))
    released = Snapshot(last, staged.authored,
                        Release("new", {}, staged.authored, {"bytes": 64}, {}))
    final = changes(staged, released)
    assert final["pinned"] == [{"ref": ref}]
    assert final["remaining_grants"] == final["remaining_files"] == []
    assert final["installed_delta"] == -36
    assert final["detached_methods"][KNOWLEDGE + METHOD] == {
        "authored": [], "pinned": [], "catalog": [], "tracked": True,
    }
    assert final["inspect"] == ["docs/consumer.md", "trace/evidence/frozen/history"]
    assert Path(KNOWLEDGE + METHOD).exists() and Path("trace/evidence/frozen/history").exists()
    assert changes(before, before)["authored"] == []


def test_detaching_one_document_does_not_retire_another_consumer(repo):
    first, second = record(), record("other")
    first["skill_documents"] = second["skill_documents"] = {"original": METHOD}
    before = view(first, second)
    del first["skill_documents"]
    after = view(first, second)
    report = changes(before, after)
    assert report["authored"] == report["pinned"] == []
    assert report["detached_methods"][KNOWLEDGE + METHOD] == {
        "authored": [key(second)[0]], "pinned": [key(second)[0]], "catalog": [], "tracked": True,
    }


@pytest.mark.parametrize("document", [METHOD, "data/skill_library/methods/shared/guide.md"])
def test_standalone_composition_and_part_grants_without_record_citations(repo, document):
    row = record()
    ref = key(row)[0]
    path = KNOWLEDGE + document
    put(path, b"method")

    def snapshot():
        result = view(row)
        result.release.catalog.update({
            "checkout:skill": {"source": {"path": path}, "revision": "a"},
            "checkout:skill.part": {"parent": "checkout:skill", "revision": "b"},
            "checkout:consumer": {"requires": ["checkout:skill.part"], "revision": "c"},
        })
        return result

    before = snapshot()
    before.release.catalog[ref]["requires"].append("checkout:skill")
    retained = ["checkout:consumer", "checkout:skill", "checkout:skill.part"]
    planned = preview(before, [{"ref": ref}])
    assert planned["methods"][path] == {"authored": [], "pinned": [], "catalog": retained}
    after = snapshot()
    detached = changes(before, after)["detached_methods"][path]
    assert detached == {"tracked": True, "authored": [], "pinned": [], "catalog": retained}
    assert changes(after, after)["detached_methods"] == {}


def test_catalog_loss_alone_lists_the_method_with_both_record_citations(repo):
    row = record()
    row["skill_documents"] = {"original": METHOD}
    path = KNOWLEDGE + METHOD
    before, after = view(row), view(row)
    for snapshot in (before, after):
        snapshot.release.catalog["checkout:guide"] = {"source": {"path": path}, "revision": "a"}
    before.release.catalog["checkout:route"] = {"requires": ["checkout:guide"], "revision": "b"}
    assert changes(before, after)["detached_methods"] == {
        path: {"authored": [key(row)[0]], "pinned": [key(row)[0]],
               "catalog": ["checkout:guide"], "tracked": True},
    }


def test_removed_action_still_pinned_until_the_grant_changes(repo):
    first = record()
    first["recommendations"] = [action(edge(first))]
    before = view(first)
    del first["recommendations"][:]
    put(source(first), first)
    after = Tree.load(commit(before.tree.revision))
    report = changes(before, Snapshot(after, Records.load(after), before.release))
    assert report["remaining_items"] == [edge(first, "audit")]
    assert report["installed_delta"] == 0
