import json
from pathlib import Path

import pytest

from tools.governance import audit_issue_labels as audit
from tools.governance import check_labels as check

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / ".github/labels.json").read_text(encoding="utf-8"))
EXTERNAL = json.loads((ROOT / ".github/external-labels.json").read_text(encoding="utf-8"))
EXTERNAL_NAMES = {entry["name"] for entry in EXTERNAL}
LIVE = [{"name": entry["name"], "description": entry["description"]} for entry in MANIFEST]


def entry(name, group=None, description="Meaning"):
    return {"name": name, "group": group or name.split(":")[0], "description": description}


def write_lines(path, labels):
    path.write_text("".join(json.dumps(label) + "\n" for label in labels), encoding="utf-8")
    return str(path)


def test_repository_manifest_is_valid():
    assert check.manifest_problems(MANIFEST) == []


def test_repository_external_list_is_valid():
    assert check.external_problems(EXTERNAL, MANIFEST) == []


def test_templates_and_configs_reference_only_listed_labels():
    references = check.referenced_labels(ROOT)
    assert references[".github/ISSUE_TEMPLATE/scoped-task.md"] == ["kind:task"]
    assert references[".github/ISSUE_TEMPLATE/campaign-acceptance.yml"] == ["kind:acceptance"]
    assert references["tools/skill_eval/pr/auto_config.json"] == ["skill-eval:execute"]
    assert check.drift(MANIFEST, LIVE, references, EXTERNAL_NAMES) == []


def test_protocol_templates_route_to_one_kind_label_each():
    references = check.referenced_labels(ROOT)
    assert references[".github/ISSUE_TEMPLATE/scoped-task.md"] == ["kind:task"]
    assert references[".github/ISSUE_TEMPLATE/campaign-acceptance.yml"] == ["kind:acceptance"]


def test_issue_kind_manifest_has_six_purposes_and_a_single_kind_is_valid():
    assert {entry["name"] for entry in MANIFEST if entry["group"] == "kind"} == {
        "kind:task", "kind:bug", "kind:rfc", "kind:tracking", "kind:acceptance", "kind:docs",
    }
    item = {
        "number": 1,
        "html_url": "https://github.com/InferMatrixLab/InferRSI/issues/1",
        "state": "open",
        "created_at": audit.METRIC_RULE_AT,
        "updated_at": audit.METRIC_RULE_AT,
        "labels": [{"name": "kind:task"}, {"name": "area:process"}],
        "body": "",
        "user": {"login": "owner"},
    }
    findings = audit.audit_object(item, [], {}, {}, None)["findings"]
    assert not any(row["code"] == "issue-kind-count" for row in findings)


def test_conflicting_issue_kinds_are_reported_after_the_kind_rule():
    item = {
        "number": 2,
        "html_url": "https://github.com/InferMatrixLab/InferRSI/issues/2",
        "state": "open",
        "created_at": audit.METRIC_RULE_AT,
        "updated_at": audit.METRIC_RULE_AT,
        "labels": [{"name": "kind:task"}, {"name": "kind:bug"}, {"name": "area:process"}],
        "body": "",
        "user": {"login": "owner"},
    }
    findings = audit.audit_object(item, [], {}, {}, None)["findings"]
    assert any(row["code"] == "issue-kind-count" for row in findings)


@pytest.mark.parametrize("bad, message", [
    (entry("bug", group="kind"), "form <group>:<value>"),
    (entry("kind:bug", group="type"), "form <group>:<value>"),
    (entry("kind:bug", description=""), "description must have"),
    (entry("kind:bug", description="x" * 101), "description must have"),
    ({"name": "kind:bug", "group": "kind"}, "exactly name, group and description"),
])
def test_invalid_manifest_entries_are_reported(bad, message):
    [problem] = check.manifest_problems([bad])
    assert message in problem


def test_duplicate_names_are_reported():
    assert check.manifest_problems([entry("kind:bug"), entry("kind:bug")]) == [
        "kind:bug: listed more than once"
    ]


@pytest.mark.parametrize("bad", ["kind:bug", None, [], 7, True])
def test_nonobject_entries_are_reported_in_both_manifests(bad):
    assert check.manifest_problems([entry("kind:bug"), bad]) == [
        "labels.json entry 2: expected an object"
    ]
    assert check.external_problems([{"name": "bot-reviewed", "owner": "app"}, bad], []) == [
        "external-labels.json entry 2: expected an object"
    ]


def test_invalid_entries_do_not_hide_duplicates_or_overlap():
    manifest = [None, entry("kind:bug"), entry("kind:bug")]
    assert check.manifest_problems(manifest) == [
        "labels.json entry 1: expected an object",
        "kind:bug: listed more than once",
    ]
    external = [None, {"name": "kind:bug", "owner": "app"},
                {"name": "kind:bug", "owner": "app"}]
    assert check.external_problems(external, manifest) == [
        "external-labels.json entry 1: expected an object",
        "kind:bug: listed more than once",
        "kind:bug: external labels cannot also be in labels.json",
    ]


@pytest.mark.parametrize("name", [["a", "b"], {"a": 1}, 7, None])
def test_unusable_managed_names_do_not_reach_duplicate_checks(name):
    bad = {"name": name, "group": "kind", "description": "Meaning"}
    problems = check.manifest_problems([bad, bad])
    assert len(problems) == 2
    assert all("name must have the form" in problem for problem in problems)


@pytest.mark.parametrize("bad, message", [
    ({"name": "bot-reviewed"}, "exactly name and owner"),
    ({"name": "bot-reviewed", "owner": "a", "note": "b"}, "exactly name and owner"),
    ({"name": "", "owner": "a"}, "nonempty string"),
    ({"name": "   ", "owner": "a"}, "nonempty string"),
    ({"name": None, "owner": "a"}, "nonempty string"),
    ({"name": "bot-reviewed", "owner": "  "}, "owner must name the app"),
])
def test_invalid_external_entries_are_reported(bad, message):
    [problem] = check.external_problems([bad], [])
    assert message in problem


@pytest.mark.parametrize("name", [["a", "b"], {"a": 1}, 7])
def test_an_unhashable_or_nonstring_external_name_is_reported_not_raised(name):
    # An unusable name must not reach the duplicate/overlap sets and crash the check.
    [problem] = check.external_problems([{"name": name, "owner": "app"}], [entry("kind:bug")])
    assert "name must be a nonempty string" in problem


def test_external_duplicates_and_overlap_with_the_manifest_are_reported():
    external = [{"name": "bot-reviewed", "owner": "app"}, {"name": "bot-reviewed", "owner": "app"},
                {"name": "kind:bug", "owner": "app"}]
    assert check.external_problems(external, [entry("kind:bug")]) == [
        "bot-reviewed: listed more than once",
        "kind:bug: external labels cannot also be in labels.json",
    ]


def test_drift_reports_missing_extra_changed_and_unlisted_references():
    manifest = [entry("kind:bug"), entry("status:proposed", description="Waiting")]
    repository = [{"name": "status:proposed", "description": None},
                  {"name": "bug", "description": "Something isn't working"}]
    assert check.drift(manifest, repository, {"form.yml": ["kind:bug", "acceptance"]}, set()) == [
        "kind:bug: in labels.json, missing from the repository",
        "bug: in the repository, missing from labels.json",
        "status:proposed: repository description differs from labels.json",
        "acceptance: referenced by form.yml, missing from labels.json",
    ]


def test_drift_accepts_an_external_label_in_the_repository():
    manifest = [entry("kind:bug")]
    repository = [{"name": "kind:bug", "description": "Meaning"},
                  {"name": "bot-reviewed", "description": None}]
    assert check.drift(manifest, repository, {}, {"bot-reviewed"}) == []
    # Absence is also accepted: an outside app owns whether the label exists.
    assert check.drift(manifest, repository[:1], {}, {"bot-reviewed"}) == []


def test_drift_still_rejects_a_template_reference_to_an_external_label():
    manifest = [entry("kind:bug")]
    repository = [{"name": "kind:bug", "description": "Meaning"},
                  {"name": "bot-reviewed", "description": None}]
    assert check.drift(manifest, repository, {"form.yml": ["bot-reviewed"]},
                       {"bot-reviewed"}) == [
        "bot-reviewed: referenced by form.yml, missing from labels.json",
    ]


def test_template_and_config_label_forms(tmp_path):
    templates = tmp_path / ".github/ISSUE_TEMPLATE"
    templates.mkdir(parents=True)
    (templates / "task.md").write_bytes(
        b"---\r\nname: Task\r\nlabels: kind:task, area:process\r\n---\r\n\r\n## Goal\r\n---\r\n")
    (templates / "form.yml").write_text(
        "name: Form\nlabels:\n  - kind:acceptance\nbody: []\n", encoding="utf-8")
    (templates / "config.yml").write_text("blank_issues_enabled: false\n", encoding="utf-8")
    (tmp_path / "tools/skill_eval/pr").mkdir(parents=True)
    (tmp_path / "tools/skill_eval/historical").mkdir()
    (tmp_path / "tools/skill_eval/pr/auto_config.json").write_text(
        json.dumps({"label": "skill-eval:execute"}), encoding="utf-8")
    (tmp_path / "tools/skill_eval/historical/config.json").write_text("{}", encoding="utf-8")
    assert check.referenced_labels(tmp_path) == {
        ".github/ISSUE_TEMPLATE/form.yml": ["kind:acceptance"],
        ".github/ISSUE_TEMPLATE/task.md": ["kind:task", "area:process"],
        "tools/skill_eval/pr/auto_config.json": ["skill-eval:execute"],
    }


def test_markdown_template_without_front_matter_fails(tmp_path):
    templates = tmp_path / ".github/ISSUE_TEMPLATE"
    templates.mkdir(parents=True)
    (templates / "task.md").write_text("## Goal\n", encoding="utf-8")
    with pytest.raises(ValueError, match="front matter"):
        check.referenced_labels(tmp_path)


def test_main_passes_silently_when_repository_matches(tmp_path, capsys):
    live = LIVE + [{"name": name, "description": None} for name in sorted(EXTERNAL_NAMES)]
    assert check.main([write_lines(tmp_path / "labels.jsonl", live)]) == 0
    assert capsys.readouterr().out == ""


def test_main_reports_each_drift_line_and_fails(tmp_path, capsys):
    live = LIVE[1:] + [{"name": "::error::x", "description": None}]
    assert check.main([write_lines(tmp_path / "labels.jsonl", live)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[:2] == [
        f"label drift: {MANIFEST[0]['name']}: in labels.json, missing from the repository",
        "label drift: ::error::x: in the repository, missing from labels.json",
    ]
    assert "labels.json" in out[2] and len(out) == 3


@pytest.mark.parametrize("filename", ["labels.json", "external-labels.json"])
@pytest.mark.parametrize("bad", ["kind:bug", None])
def test_main_reports_nonobject_entries_and_fails_without_drift(
        tmp_path, monkeypatch, capsys, filename, bad):
    github = tmp_path / ".github"
    github.mkdir()
    for name, entries in [("labels.json", MANIFEST), ("external-labels.json", EXTERNAL)]:
        (github / name).write_text(json.dumps([bad] if name == filename else entries),
                                  encoding="utf-8")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    # No ISSUE_TEMPLATE directory exists: drift/reference reads must not run after validation fails.
    assert check.main([write_lines(tmp_path / "labels.jsonl", LIVE)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"label drift: {filename} entry 1: expected an object",
        check.ADVICE,
    ]
