"""Small tracked-tree counterexamples for the navigation pilot."""

import json

import pytest

from tools.doc_navigation.__main__ import check, render
from tools.doc_navigation.facts import KNOWLEDGE, LIBRARY, REGISTRY, inventory
from tools.doc_navigation.interface import CLI, OPERATIONS, SECTION, surface
from tools.doc_navigation.navigation import PROMPTS
from tools.doc_navigation.snapshot import Snapshot, Unchecked


@pytest.fixture
def compare(monkeypatch):
    def diff(before, after):
        files = {"old": before, "new": after}
        monkeypatch.setattr(Snapshot, "load", lambda ref: Snapshot(ref, files[ref]))
        monkeypatch.setattr(Snapshot, "read", lambda self, paths: {
            key: self.blobs[key] for key in sorted(paths)
        })
        return check({"mode": "local", "base": "old", "head": "new"})

    return diff


def test_only_cases_requires_all_sibling_pages(compare):
    folder = PROMPTS.rsplit("/", 1)[0] + "/"
    index = "# Prompt cases\n## Cases\n\n## Add a case\n[example](new.md)"
    old = {
        PROMPTS: index, folder + "_template.md": "", folder + "nested/subcase.md": "",
        "docs/README.md": "# Curated list", "docs/other.md": "",
    }
    new = {**old, folder + "new.md": "", "some/README.md": ""}
    report = compare(old, new)
    issue, = report["findings"]
    assert issue["rule"] == "missing-case" and issue["target"] == folder + "new.md"
    assert issue["section"] == "cases"
    assert report["out_of_scope"] == ["some/README.md"]
    new[PROMPTS] = index.replace("## Cases", "## Cases\n- [new](new.md)")
    assert not compare(old, new)["findings"]


def test_unchanged_tools_index_flags_removed_tool(compare):
    page = "tools/README.md"
    tool = "tools/governance/check_pr_references.py"
    files = {page: "[Check PR references](governance/check_pr_references.py)", tool: ""}
    report = compare(files, {page: files[page]})
    issue, = report["findings"]
    assert issue["rule"] == "missing-target" and issue["target"] == tool


def test_two_links_from_unmodified_agents_page(compare):
    path = "docs/contributing.md"
    ref = "[validation](docs/contributing.md#validation-levels)"
    files = {"AGENTS.md": f"# First\n{ref}\n## Second\n{ref}", path: "## Validation levels"}
    report = compare(files, {**files, path: "## Changed"})
    assert [(f["section"], f["line"]) for f in report["findings"]] == [("first", 2), ("second", 4)]


def registry(*names):
    return json.dumps({"schema_version": 1, "skills": {k: {"path": "apps/" + k} for k in names}})


def test_navigation_counts_only_the_tracked_index(compare):
    known = LIBRARY + "apps/foo/SKILL.md"
    added = LIBRARY + "playbooks/new/SKILL.md"
    before = {REGISTRY: registry("foo"), KNOWLEDGE[0]: "", known: ""}
    report = compare(before, {**before, added: ""})
    head = report["inventory"]["head"]
    assert head["registration_basis"] == REGISTRY
    assert head["registered"] == {"foo": known} and head["unregistered"] == [added]
    assert "(head): 1 in Git skill-index.json, 2 documents, 1 outside that index" in render(report)
    assert not report["findings"]


def test_registered_path_moved_to_same_name(compare):
    source = LIBRARY + "apps/foo/SKILL.md"
    moved = LIBRARY + "apps/foo/nested/foo/SKILL.md"
    files = {
        REGISTRY: registry("foo"), KNOWLEDGE[0]: "", source: "", "tests/" + source: "",
        LIBRARY + "SKILL.md.old": "", LIBRARY + "apps/skill.md": "",
    }
    after = {**files, moved: ""}
    after.pop(source)
    report = compare(files, after)
    old, new = (report["inventory"][side] for side in ("base", "head"))
    assert old["documents"] == [source] and new["documents"] == new["unregistered"] == [moved]
    assert old["registered"] == new["registered"] == new["missing"] == {"foo": source}
    issue, = report["findings"]
    assert issue["target"] == f"foo -> {source}"
    assert not compare(files, {**files, moved: ""})["findings"]


@pytest.mark.parametrize("raw", [
    "null", "broken json", '{"schema_version": 2, "skills": {}}', registry("../escape"),
    '{"schema_version": 1, "skills": {"a": {}, "a": {}}}',
])
def test_unknown_registry_fails_visibly(raw):
    with pytest.raises(Unchecked, match="skill-index.json"):
        inventory(raw, set())


def test_seven_claims_do_not_repeat_when_truth_changes_again(compare):
    pages = {
        KNOWLEDGE[0]: "1 `SKILL.md` files, 1 registered skills and a 1-ID registry.",
        KNOWLEDGE[1]: (
            "1 registered bundles and 1 English\n`SKILL.md` documents.\n"
            "1 stable skill IDs in the 1-ID registry.\nThese 21 documents.\n"
            "```txt\n98 registered skills\n```\n"
        ),
    }

    def library(*names):
        return {
            **pages, REGISTRY: registry(*names),
            **{LIBRARY + f"apps/{name}/SKILL.md": "" for name in names},
        }

    one, two, three = library("a"), library("a", "b"), library("a", "b", "c")
    first = compare(one, two)
    assert len(first["findings"]) == 7 and not first["existing"]
    assert {item["page"] for item in first["findings"]} == set(KNOWLEDGE)
    three[KNOWLEDGE[0]] = "\n\n" + three[KNOWLEDGE[0]]
    next_report = compare(two, three)
    assert next_report["existing"] == 7 and not next_report["findings"]
    three[KNOWLEDGE[0]] += "\n42 registered skills."
    assert [f["target"] for f in compare(two, three)["findings"]] == ["42 registered skills"]
    assert compare(two, {**three, KNOWLEDGE[0]: "", KNOWLEDGE[1]: ""})["fixed"] == 7
    with pytest.raises(Unchecked, match="not comparable"):
        compare({"README.md": ""}, {"README.md": "", **one})


BASE_CLI = """
def parser():
    root, commands = _parser_root()
    skills = commands.add_parser("skills")
    actions = skills.add_subparsers()
    enter = actions.add_parser("enter")
    _read_arguments(commands)

def _read_arguments(commands):
    read = commands.add_parser("read")
    read.add_argument("--session")

def unrelated(actions):
    read = actions.add_parser("status")
    read.add_argument("--task")
"""
GUIDE = (
    "### Browse the installed Knowledge directory\nUse skills enter.\n"
    "```sh\ninferrsi skills enter foo\n```\n### Doctor\nCheck the setup."
)


def test_interface_hint_checks_only_its_section(compare):
    new_cli = BASE_CLI.replace('"--session"', '"--task"')
    assert surface(BASE_CLI) == {"skills enter"}
    assert surface(new_cli) == {"read --task", "skills enter"}
    old = {CLI: BASE_CLI, OPERATIONS: GUIDE}
    head = {CLI: new_cli, OPERATIONS: GUIDE.replace("Check the setup", "Try doctor")}
    report = compare(old, head)
    hint, = report["review"]
    assert hint == {
        "symbol": "read --task", "change": "added", "page": OPERATIONS, "section": SECTION,
        "status": "review needed", "compatibility": True,
    }
    assert "review needed" in render(report)
    head[OPERATIONS] = GUIDE.replace("inferrsi skills enter", "inferrsi read --task")
    assert compare(old, head)["review"][0]["status"] == "section touched"
    assert compare(head, old)["review"][0]["change"] == "removed"
    internal = "\n" + BASE_CLI.replace("status", "export").replace("--task", "--root")
    assert not compare(old, {**old, CLI: internal})["review"]
    with pytest.raises(Unchecked, match="arguments.py"):
        compare(old, {**old, CLI: "unreadable("})
