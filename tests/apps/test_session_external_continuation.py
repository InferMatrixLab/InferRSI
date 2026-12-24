"""Both session sources use the same verified external Read and citation projection."""

import json

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.cli.arguments import parser
from inferrsi.apps.integrations.cannbot import project as channel
from inferrsi.apps.views.dashboard import dashboard_snapshot
from inferrsi.apps.views.round_citations import read_round_receipt
from tests.apps.test_optimization_session import diagnose, round_arguments
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start

LOCATOR = "ops/ascendc/apis/synthetic"
REVISION = "a" * 40
CARD_SHA256 = "b" * 64


@pytest.mark.parametrize("command", [
    ("cannbot", "read", LOCATOR),
    ("mindie", "explain", "--input", "unit.json"),
])
def test_provider_wrappers_are_not_public_commands(command):
    assert parser(historical=True).parse_args(command)
    with pytest.raises(SystemExit) as error:
        parser().parse_args(command)
    assert error.value.code == 2


def _forbid_provider(*args, **kwargs):
    pytest.fail("Offline or rejected operation accessed the provider")


def _snapshot(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _start(source, project, task, tmp_path, capsys, monkeypatch):
    repo, _, _, root = project
    marker = repo / ".git"
    marker.mkdir()
    upstream = tmp_path / "approved-cannbot"
    (upstream / "knowledge").mkdir(parents=True)
    script = upstream / channel._SCRIPT
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.chdir(repo)
    calls = []

    def read(locator, *, expected_revision, expected_sha256, page, root, **options):
        assert (locator, expected_revision, expected_sha256, root) == (
            LOCATOR, REVISION, CARD_SHA256, repo.resolve(),
        )
        calls.append(page)
        return {"state": "ok", "locator": locator, "revision": REVISION,
                "card_sha256": CARD_SHA256, "page": page, "pages": 2, "text": f"Page {page}"}

    monkeypatch.setattr(channel, "describe", lambda *a, **kw: {"state": "ok", "revision": REVISION})
    monkeypatch.setattr(channel, "load_grant", lambda root: {
        "backend": "ascend", "upstream": str(upstream),
    })
    monkeypatch.setattr(channel, "search", lambda *a, **kw: {"revision": REVISION, "items": [
        {"locator": LOCATOR, "card_sha256": CARD_SHA256, "score": 7, "summary": "Synthetic"},
    ]})
    monkeypatch.setattr(channel, "read", read)
    if source == "project":
        start(project, capsys, extra=("--cannbot-platform", "a3", "--rounds", "2"))
        (repo / "config.json").write_text('{"metric": 12}', encoding="utf-8")
        submit = ["session", "round", "--session", str(root), "--candidate", str(repo),
                  "--hypothesis", "Test external knowledge citation"]
    else:
        root = tmp_path / "benchmark"
        assert main(["session", "start", "benchmark", task.name, "--session", str(root),
                     "--rounds", "2", "--max-minutes", "5", "--condition", "synthetic",
                     "--evaluation-timeout-seconds", "15", "--evaluation-args", "",
                     "--cannbot-platform", "a3"]) == 0
        capsys.readouterr()
        diagnose(root, capsys)
        submit = round_arguments(root, 2)
    return root, marker, submit, calls


@pytest.mark.parametrize("source", ["project", "benchmark"])
def test_external_read_and_round_receipt(source, project, task, tmp_path, capsys, monkeypatch):
    from inferrsi.apps.workflows import session_knowledge

    root, marker, submit, calls = _start(source, project, task, tmp_path, capsys, monkeypatch)
    assert main(["find", "device memory", "--session", str(root)]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["external"]["items"]
    read_args = hit["read_args"]
    assert read_args == ["read", "--session", str(root), "--search-ref",
                         found["external"]["reference"]["path"], "--locator", LOCATOR]

    assert main(read_args) == 0
    first = json.loads(capsys.readouterr().out)
    args = parser().parse_args(read_args)
    assert first["receipt"]["page"] == 1
    assert first["reference"]["round"] == 1

    before = _snapshot(root)
    for override, message in [
        ({"search_ref": found["reference"]["path"]}, "external Find reference"),
        ({"search_ref": str(tmp_path / args.search_ref)}, "external Find reference"),
        ({"locator": "missing"}, "from the recorded external Find"),
        ({"page": 0}, "positive integer"),
        ({"id": "local"}, "Use only"),
    ]:
        with pytest.raises(ValueError, match=message):
            session_knowledge.read_in_session(type(args)(**(vars(args) | override)), None)
    saved = marker.with_name("saved-git")
    marker.rename(saved)
    marker.mkdir()
    with pytest.raises(ValueError, match="not_enabled"):
        session_knowledge.read_in_session(args, None)
    marker.rmdir()
    saved.rename(marker)
    assert _snapshot(root) == before
    assert calls == [1]

    assert main(submit) == 0
    capsys.readouterr()
    assert main(first["next_read_args"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["receipt"]["page"] == 2
    assert second["reference"]["round"] == 2
    assert "next_read_args" not in second
    assert calls == [1, 2]

    if source == "project":
        (marker.parent / "config.json").write_text('{"metric": 13}', encoding="utf-8")
    else:
        submit = round_arguments(root, 3)
    assert main([*submit, "--knowledge-ref", second["reference"]["path"]]) == 0
    capsys.readouterr()
    assert main(["find", "device memory", "--session", str(root)]) == 0
    exhausted = json.loads(capsys.readouterr().out)
    assert exhausted["external"]["reference"]["round"] is None
    new_hit, = exhausted["external"]["items"]
    for continuation in (read_args, new_hit["read_args"]):
        assert main(continuation) == 0
        assert json.loads(capsys.readouterr().out)["reference"]["round"] is None

    for operation in ("describe", "search", "read"):
        monkeypatch.setattr(channel, operation, _forbid_provider)
    before = _snapshot(root)
    round_receipt = read_round_receipt(root, 2)
    assert main(["session", "status", "--session", str(root), "--round-receipt", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == round_receipt
    dashboard = dashboard_snapshot(root)["data"]
    expected = [{"source": "cannbot-knowledge", "retrieval_round": 2, "ref": LOCATOR,
                 "revision": REVISION, "card_sha256": CARD_SHA256,
                 "content_sha256": CARD_SHA256, "page": 2}]
    assert round_receipt["knowledge_uses"] == expected
    assert dashboard["candidates"][1]["knowledge_uses"] == expected
    assert _snapshot(root) == before


def test_external_read_discards_response_after_diagnosis_changes(
    project, task, tmp_path, capsys, monkeypatch,
):
    from inferrsi.apps.workflows import session_knowledge

    root, _, _, calls = _start("benchmark", project, task, tmp_path, capsys, monkeypatch)
    assert main(["find", "device memory", "--session", str(root)]) == 0
    hit, = json.loads(capsys.readouterr().out)["external"]["items"]
    read = channel.read
    after_diagnosis = None

    def read_after_new_diagnosis(*args, **kwargs):
        nonlocal after_diagnosis
        diagnose(root, capsys)
        after_diagnosis = _snapshot(root)
        return read(*args, **kwargs)

    monkeypatch.setattr(channel, "read", read_after_new_diagnosis)
    with pytest.raises(ValueError, match="different diagnosis or condition epoch"):
        session_knowledge.read_in_session(parser().parse_args(hit["read_args"]), None)
    assert calls == [1]
    assert _snapshot(root) == after_diagnosis
