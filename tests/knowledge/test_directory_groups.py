"""Current directory Skill groups may be all rolling or all frozen, never mixed."""

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.lifecycle_inputs import Tree
from tools.knowledge.lifecycle_release import FROZEN_PINS, validate_directory_groups

ATOMS = "src/inferrsi/knowledge/atoms/"
COMPOSITIONS = "src/inferrsi/knowledge/compositions/"


def atom(ref, *, register=False):
    document = {"metadata": {"id": ref}}
    if register:
        document["register_skills"] = True
    return document


def directory_composition(ref, bindings, *, legacy=False):
    document = {
        "metadata": {
            "id": ref,
            "composition": {
                "nodes": {
                    name: {"ref": node_ref} for name, node_ref in bindings.values()
                },
            },
        },
        "directory_resources": {
            path: name for path, (name, _node_ref) in bindings.items()
        },
    }
    if legacy:
        document["legacy_package_resources"] = {
            "revision": "sha256:" + "0" * 64,
            "aliases": {},
        }
    return document


def frozen_manifest(*refs):
    return {
        "schema_version": 1,
        "frozen": [{"ref": ref, "reason": "historical fixture"} for ref in refs],
    }


def test_rolling_and_fully_frozen_directory_groups_are_valid(repo):
    put(ATOMS + "rolling.json", atom("rolling"))
    put(ATOMS + "frozen-a.json", atom("frozen-a"))
    put(ATOMS + "frozen-b.json", atom("frozen-b"))
    put(COMPOSITIONS + "rolling.json", directory_composition(
        "rolling-group", {"skill/SKILL.md": ("original", "package:rolling")},
    ))
    put(COMPOSITIONS + "frozen.json", directory_composition(
        "frozen-group", {
            "skill/SKILL.md": ("original", "package:frozen-a"),
            "skill/reference.md": ("reference", "package:frozen-b"),
        },
    ))
    put(FROZEN_PINS, frozen_manifest("package:frozen-a", "package:frozen-b"))
    head = commit()

    assert validate_directory_groups(Tree.load(head)) == {
        "groups": 2, "rolling": 1, "frozen": 1,
    }


def test_mixed_frozen_directory_group_fails(repo):
    put(ATOMS + "rolling.json", atom("rolling"))
    put(ATOMS + "frozen.json", atom("frozen"))
    put(COMPOSITIONS + "mixed.json", directory_composition(
        "mixed-group", {
            "skill/SKILL.md": ("original", "package:rolling"),
            "skill/reference.md": ("reference", "package:frozen"),
        },
    ))
    put(FROZEN_PINS, frozen_manifest("package:frozen"))
    head = commit()

    with pytest.raises(ValueError, match="mixed frozen directory groups: .*mixed.json"):
        validate_directory_groups(Tree.load(head))


def test_directory_group_with_missing_member_fails(repo):
    put(ATOMS + "rolling.json", atom("rolling"))
    put(COMPOSITIONS + "missing.json", directory_composition(
        "missing-group", {"skill/SKILL.md": ("original", "package:absent")},
    ))
    head = commit()

    with pytest.raises(ValueError, match="directory group has unresolved member"):
        validate_directory_groups(Tree.load(head))


def test_legacy_package_composition_is_not_a_directory_group(repo):
    put(ATOMS + "rolling.json", atom("rolling"))
    put(COMPOSITIONS + "legacy.json", directory_composition(
        "legacy-group", {"skill/SKILL.md": ("original", "package:rolling")},
        legacy=True,
    ))
    head = commit()

    assert validate_directory_groups(Tree.load(head)) == {
        "groups": 0, "rolling": 0, "frozen": 0,
    }
