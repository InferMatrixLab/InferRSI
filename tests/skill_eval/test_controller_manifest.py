"""Offline v2 freeze, dispatch and authenticated replay contracts."""

import hashlib
import json
import subprocess

import pytest

from tools.skill_eval.compare import core as compare
from tools.skill_eval.pr import core as pr
from tools.skill_eval.pr import retained


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=repo, text=True,
    ).strip()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def controller_tree(tmp_path):
    repo = tmp_path / "repo"
    for name in pr.CONTROLLERS:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}" if name.endswith(".json") else b"# offline fixture\n")
    return repo


def test_every_controller_is_mandatory(controller_tree):
    for names in (pr.CONTROLLERS, compare.CONTROLLERS):
        plan = compare.controller_manifest(controller_tree, names)
        compare.verify_controllers(plan, controller_tree, names)
        for version in (1, 2.0, True, None, 3):
            with pytest.raises(ValueError, match="version"):
                compare.verify_controllers({**plan, "controller_version": version},
                                           controller_tree, names)
        hashes = plan["controllers"]
        for path in names:
            expected = hashes.pop(path)
            with pytest.raises(ValueError, match="file set"):
                compare.verify_controllers(plan, controller_tree, names)
            hashes[path] = "0" * 64
            with pytest.raises(ValueError, match="changed"):
                compare.verify_controllers(plan, controller_tree, names)
            hashes[path] = expected
        hashes["tools/" + "skill_eval_compare.py"] = "0" * 64
        with pytest.raises(ValueError, match="file set"):
            compare.verify_controllers(plan, controller_tree, names)


def test_missing_policy_only_allows_blocked_advisory(controller_tree, monkeypatch):
    monkeypatch.setattr(compare, "ROOT", controller_tree)
    policy = controller_tree / pr.AUTO_CONFIG
    policy.unlink()
    plan = {**pr.controller_manifest(blocked=True), "execution_blocked": "no trusted config"}
    target = controller_tree / "pr-plan.json"
    target.write_text(json.dumps(plan))
    assert pr.read_plan(controller_tree)["controllers"][pr.AUTO_CONFIG] is None
    with pytest.raises(ValueError, match="blocked"):
        pr.execute(controller_tree, {})
    del plan["execution_blocked"]
    target.write_text(json.dumps(plan))
    with pytest.raises(FileNotFoundError):
        pr.read_plan(controller_tree)
    policy.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        pr.read_plan(controller_tree)


def test_v2_uses_original_git_bytes_and_is_report_only(controller_tree, tmp_path):
    repo = controller_tree
    (repo / ".gitattributes").write_bytes(b"* -text\n")
    (repo / pr.ADAPTER).write_bytes(b"""
def import_results(raw, output):
    assert raw == b'inert'
def reports(output):
    try:
        execute(None)
    except RuntimeError:
        return [{"isolated": True}]
    raise AssertionError("execution enabled in report mode")
""")
    git(repo, "init", "--quiet")
    git(repo, "add", ".")
    git(repo, "commit", "--quiet", "-m", "trusted v2")
    revision = git(repo, "rev-parse", "HEAD")
    plan = compare.controller_manifest(repo, pr.CONTROLLERS)
    plan.update(adapter_sha256=plan["controllers"][pr.ADAPTER],
                mapping_sha256=plan["controllers"][pr.CASES])
    (repo / pr.AUTO_CONFIG).write_bytes(b'{"changed":true}')
    git(repo, "commit", "-am", "renderer")
    renderer = git(repo, "rev-parse", "HEAD")
    code, data, home = (tmp_path / d for d in ("code", "data", "home"))
    retained._trusted_code(repo, revision, renderer, plan, code)
    assert (code / pr.AUTO_CONFIG).read_bytes() == b"{}"
    data.mkdir()
    home.mkdir()
    (data / "results.zip").write_bytes(b"inert")
    assert retained._regrade(code, data, home, legacy=False) == [{"isolated": True}]
    with pytest.raises(ValueError, match="changed"):
        retained._trusted_code(repo, renderer, renderer, plan, tmp_path / "bad")
    for field in ("controllers", "controller_version"):
        mixed = plan.copy()
        del mixed[field]
        with pytest.raises(ValueError):
            retained._trusted_code(repo, revision, renderer, mixed, tmp_path / field)
    with pytest.raises(ValueError, match="Missing historical Git binding"):
        retained._trusted_code(repo, revision, renderer, {}, tmp_path / "downgrade")


def test_retained_comparison_must_match_pr_protocol(controller_tree, tmp_path):
    code = controller_tree
    files = {"selected/plan/tasks.json": b"[]", "selected/plan/schema.json": b"{}"}
    plan = {**compare.controller_manifest(code, pr.CONTROLLERS),
            "head": "b" * 40, "base": "c" * 40}
    frozen = {**compare.controller_manifest(code, compare.CONTROLLERS),
              "skill": "selected", "exam": {},
              "arms": {"candidate": {"git_revision": plan["head"]},
                       "baseline": {"git_revision": plan["base"]}},
              "files": {name.removeprefix("selected/"): digest(raw) for name, raw in files.items()}}

    def replay():
        raw = json.dumps(frozen).encode()
        files["selected/plan/freeze.json"] = raw
        plan["comparisons"] = [{"skill": "selected", "exam": {}, "plan_sha256": digest(raw)}]
        files["pr-plan.json"] = json.dumps(plan).encode()
        return retained._materialize(files, plan, tmp_path / "out", code)

    assert replay()["selected"]["tasks"] == []
    frozen["controller_version"] = 1
    with pytest.raises(ValueError, match="version"):
        replay()
    del frozen["controller_version"]
    with pytest.raises(ValueError, match="version"):
        replay()
    frozen["controller_version"] = 2
    del plan["controller_version"], plan["controllers"]
    with pytest.raises(ValueError, match="Mixed"):
        replay()
