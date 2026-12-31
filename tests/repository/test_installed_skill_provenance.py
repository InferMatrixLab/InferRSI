"""Exercise the standalone release smoke with real installed Skill replies."""

import ast
import hashlib
import re
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic.library import InstalledKnowledge
from inferrsi.knowledge.atomic.read_contract import PinnedRead
from tests.knowledge.test_atomic_blackwell import installed_blackwell as installed_blackwell
from tests.knowledge.test_atomic_moe import installed_moe as installed_moe


@pytest.fixture(scope="module")
def checker():
    # Release copies only this script and it runs unrelated wheel checks on import.
    path = Path(__file__).with_name("check_installed.py")
    script = ast.parse(path.read_text(encoding="utf-8"))
    (check,) = (
        node for node in script.body
        if isinstance(node, ast.ClassDef) and node.name == "InstalledDirectorySkill"
    )
    scope = {"hashlib": hashlib, "re": re}
    exec(compile(ast.Module([check], []), str(path), "exec"), scope)
    return scope[check.name]


@pytest.fixture(params=["blackwell", "moe"])
def replies(request):
    installed, _ = request.getfixturevalue("installed_" + request.param)
    ref = f"checkout:reason-{request.param}-kernels"
    library = InstalledKnowledge(installed)
    collect = library.collect_inventory(ids=[ref], revisions={}, kind=None, limit=1, max_bytes=None)
    revision = installed.compositions[ref]["revision"]
    _, skill = installed.read_resolved(ref, revision=revision)
    directory = installed.compositions[ref]["skill_registration"]["path"]
    first = directory + "/SKILL.md"
    second = next(path for path in skill.content if path.startswith(directory + "/references/"))

    def read(path):
        return library.read(PinnedRead(ref, revision, layer="L3", resource=path))

    return installed, ref, collect, read(first), read(second)


def test_reject_wrong_source_commit_with_unchanged_body(checker, replies):
    installed, ref, collect, _, payload = replies
    check = checker(installed, ref, collect)
    path = payload["content_resource"]
    check.check_resource(path, payload)
    (row,) = payload["receipt"]["delivered"]
    row["source"]["commit"] = "0" * 40
    with pytest.raises(AssertionError):
        check.check_resource(path, payload)


def test_reject_sibling_atom_with_unchanged_body(checker, replies):
    installed, ref, collect, sibling, payload = replies
    check = checker(installed, ref, collect)
    check.check_resource(sibling["content_resource"], sibling)
    path = payload["content_resource"]
    check.check_resource(path, payload)
    (other,) = sibling["receipt"]["delivered"]
    (row,) = payload["receipt"]["delivered"]
    assert other["ref"] != row["ref"] and other["revision"] != row["revision"]
    row["ref"], row["revision"] = other["ref"], other["revision"]
    with pytest.raises(AssertionError):
        check.check_resource(path, payload)


def test_reject_wrong_collect_revision_before_read(checker, replies):
    installed, ref, collect, sibling, _ = replies
    checker(installed, ref, collect)
    # Make every Collect echo agree on a valid but unrelated revision.
    (item,) = collect["items"]
    wrong = sibling["receipt"]["delivered"][0]["revision"]
    item["revision"] = item["receipt"]["selection"]["revision"] = wrong
    item["read_args"][3] = wrong
    with pytest.raises(AssertionError):
        checker(installed, ref, collect)


def test_reject_conflicting_source_path(checker, replies):
    installed, ref, collect, sibling, payload = replies
    check = checker(installed, ref, collect)
    path = payload["content_resource"]
    check.check_resource(path, payload)
    (row,) = payload["receipt"]["delivered"]
    row["source_path"] = sibling["receipt"]["delivered"][0]["source"]["path"]
    with pytest.raises(AssertionError):
        check.check_resource(path, payload)
