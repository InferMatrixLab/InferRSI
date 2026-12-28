"""Keep every unreachable atom accountable through an explicit retention manifest."""

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.lifecycle_inputs import Tree
from tools.knowledge.lifecycle_release import ORPHAN_RETENTION, validate_orphan_retention

ATOMS = "src/inferrsi/knowledge/atoms/"
COMPOSITIONS = "src/inferrsi/knowledge/compositions/"


def descriptor(ref, *, parts=None):
    doc = {"metadata": {"id": ref}}
    if parts is not None:
        doc["parts"] = parts
    return doc


def composition(ref, nodes):
    return {
        "metadata": {
            "id": ref,
            "composition": {
                "nodes": {name: {"ref": node} for name, node in nodes.items()},
            },
        }
    }


def retained(ref, *consumers):
    return {
        "ref": ref,
        "reason": "exercised by the fixture test",
        "consumers": list(consumers),
    }


def test_reachability_keeps_parts_marker_and_manifest_accountable(repo):
    put(ATOMS + "base.json", descriptor("base", parts={"child": {}}))
    put(ATOMS + "partsonly.json", descriptor("partsonly", parts={"piece": {}}))
    put(ATOMS + "unreachable.json", descriptor("unreachable"))
    put(ATOMS + "marker.json", descriptor("marker"))
    put(COMPOSITIONS + "use.json", composition("use", {
        "base": "package:base",
        "piece": "package:partsonly.piece",
    }))
    put("tests/test_orphan.py", b"def test_placeholder(): pass\n")
    put(ORPHAN_RETENTION, {
        "schema_version": 1,
        "retained": [retained("package:unreachable", "tests/test_orphan.py")],
    })
    head = commit()

    assert validate_orphan_retention(
        Tree.load(head), {"path": ATOMS + "marker.json"}
    ) == {"atoms": 4, "reachable": 3, "retained": 1}


def test_unlisted_orphan_fails(repo):
    put(ATOMS + "known.json", descriptor("known"))
    put(ATOMS + "new.json", descriptor("new"))
    put(ORPHAN_RETENTION, {
        "schema_version": 1,
        "retained": [retained("package:known", "tests/test_orphan.py")],
    })
    put("tests/test_orphan.py", b"")
    head = commit()
    with pytest.raises(ValueError, match="unlisted orphan atoms: package:new"):
        validate_orphan_retention(Tree.load(head), None)


def test_reachable_or_missing_entries_fail_as_stale(repo):
    put(ATOMS + "used.json", descriptor("used"))
    put(COMPOSITIONS + "use.json", composition("use", {"used": "package:used"}))
    put("tests/test_orphan.py", b"")
    put(ORPHAN_RETENTION, {
        "schema_version": 1,
        "retained": [
            retained("package:used", "tests/test_orphan.py"),
            retained("package:gone", "tests/test_orphan.py"),
        ],
    })
    head = commit()
    with pytest.raises(ValueError, match="stale orphan retention entry: package:gone"):
        validate_orphan_retention(Tree.load(head), None)
    put(ORPHAN_RETENTION, {
        "schema_version": 1,
        "retained": [retained("package:used", "tests/test_orphan.py")],
    })
    stale = commit(head)
    with pytest.raises(ValueError, match="stale orphan retention entries: package:used"):
        validate_orphan_retention(Tree.load(stale), None)


def test_manifest_schema_consumers_and_duplicates_are_checked(repo):
    put(ATOMS + "one.json", descriptor("one"))
    put(ORPHAN_RETENTION, {
        "schema_version": 1,
        "retained": [retained("package:one", "tests/absent.py")],
    })
    head = commit()
    with pytest.raises(ValueError, match="consumer is missing: tests/absent.py"):
        validate_orphan_retention(Tree.load(head), None)
    put("tests/absent.py", b"")
    put(ORPHAN_RETENTION, {
        "schema_version": 1,
        "retained": [
            retained("package:one", "tests/absent.py"),
            retained("package:one", "tests/absent.py"),
        ],
    })
    duplicate = commit(head)
    with pytest.raises(ValueError, match="duplicate orphan retention entry: package:one"):
        validate_orphan_retention(Tree.load(duplicate), None)
    put(ORPHAN_RETENTION, {"schema_version": 2, "retained": []})
    invalid = commit(duplicate)
    with pytest.raises(ValueError, match="invalid orphan retention manifest"):
        validate_orphan_retention(Tree.load(invalid), None)


def test_atomless_or_manifestless_trees_are_distinct(repo):
    put("README.md", b"no knowledge\n")
    assert validate_orphan_retention(Tree.load(commit()), None) is None
    put(ATOMS + "one.json", descriptor("one"))
    with pytest.raises(ValueError, match="missing orphan retention manifest"):
        validate_orphan_retention(Tree.load(commit()), None)
