"""Current directory Skill groups may be all rolling or all frozen, never mixed."""

import subprocess
from pathlib import Path

import pytest

from tests.knowledge.test_lifecycle_inputs import commit, put
from tests.knowledge.test_lifecycle_inputs import repo as repo
from tools.knowledge.lifecycle_inputs import Tree
from tools.knowledge.lifecycle_release import (
    FROZEN_PINS,
    MIXED_DIRECTORY_EXCEPTIONS,
    validate_directory_groups,
)
from tools.knowledge.plan_pins import plan

ATOMS = "src/inferrsi/knowledge/atoms/"
COMPOSITIONS = "src/inferrsi/knowledge/compositions/"


def atom(ref, *, register=False, authority="package"):
    document = {"metadata": {"id": ref}}
    if authority != "package":
        document["authority"] = authority
        document["metadata"]["atom"] = {"permissions": {"redistribute": True}}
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
        "groups": 2, "rolling": 1, "frozen": 1, "exceptions": 0,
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
        "groups": 0, "rolling": 0, "frozen": 0, "exceptions": 0,
    }


def test_current_tree_directory_groups_and_pin_plan_are_clean(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    groups = validate_directory_groups(Tree.load(head))
    assert groups["frozen"] == 0
    assert groups["exceptions"] == len(MIXED_DIRECTORY_EXCEPTIONS) == 1
    assert groups["groups"] == groups["rolling"] + groups["exceptions"]
    assert plan(head)["status"] == "empty"


def test_only_permitted_mixed_directory_group_is_valid(repo):
    path, frozen_refs = next(iter(MIXED_DIRECTORY_EXCEPTIONS.items()))
    name = path.removeprefix(COMPOSITIONS).removesuffix(".json")
    frozen = sorted(frozen_refs)
    put(ATOMS + "rolling.json", atom("rolling"))
    for index, ref in enumerate(frozen):
        put(ATOMS + f"frozen-{index}.json", atom(
            ref.removeprefix("checkout:"), authority="checkout",
        ))
    put(path, directory_composition(
        name, {
            "skill/SKILL.md": ("original", frozen[0]),
            "skill/reference.md": ("reference", frozen[1]),
            "skill/other.md": ("other", "package:rolling"),
        },
    ))
    put(FROZEN_PINS, frozen_manifest(*frozen))
    head = commit()
    assert validate_directory_groups(Tree.load(head)) == {
        "groups": 1, "rolling": 0, "frozen": 0, "exceptions": 1,
    }


def test_permitted_path_with_unlisted_frozen_member_fails(repo):
    path, _frozen_refs = next(iter(MIXED_DIRECTORY_EXCEPTIONS.items()))
    name = path.removeprefix(COMPOSITIONS).removesuffix(".json")
    put(ATOMS + "rolling.json", atom("rolling"))
    put(ATOMS + "frozen.json", atom("frozen"))
    put(path, directory_composition(
        name, {
            "skill/SKILL.md": ("original", "package:rolling"),
            "skill/reference.md": ("reference", "package:frozen"),
        },
    ))
    put(FROZEN_PINS, frozen_manifest("package:frozen"))
    head = commit()
    with pytest.raises(ValueError, match="mixed frozen directory groups: .*performance-ceiling"):
        validate_directory_groups(Tree.load(head))
