"""Paired Knowledge-On vs. Knowledge-Off replay tests for retrieval routing policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.integrations.cannbot import project as cannbot_channel
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start

ROOT = Path(__file__).resolve().parents[2]
TASK_PERFORMANCE_SKILL = (
    ROOT / "src/inferrsi/knowledge/data/skill_library/tasks/task-performance/SKILL.md"
)
ENTRY_SKILL = ROOT / "plugins/inferrsi/skills/inferrsi/SKILL.md"

_LOCATOR = "ops/ascendc/apis/synthetic"
_REVISION = "a" * 40
_CARD_SHA256 = "b" * 64


def _setup_cannbot_grant(repo: Path, tmp_path: Path, monkeypatch) -> Path:
    (repo / ".git").mkdir(exist_ok=True)
    upstream = tmp_path / "approved-cannbot"
    (upstream / "knowledge").mkdir(parents=True, exist_ok=True)
    script = upstream / cannbot_channel._SCRIPT
    script.parent.mkdir(parents=True, exist_ok=True)
    script.touch()
    monkeypatch.chdir(repo)
    return upstream


def _make_recorder(capsys):
    dispatched: list[list[str]] = []

    def invoke(argv: list[str]) -> dict:
        dispatched.append(list(argv))
        assert main(argv) == 0
        return json.loads(capsys.readouterr().out)

    return dispatched, invoke


def _replay_skill_round(
    *,
    repo: Path,
    session_root: Path,
    invoke,
    metric: int,
) -> tuple[dict, dict]:
    status = invoke(["session", "status", "--session", str(session_root)])
    plan = json.loads((session_root / "plan.json").read_text(encoding="utf-8"))
    knowledge_allowed = plan.get("knowledge_allowed") is not False

    knowledge_refs: list[str] = []
    if knowledge_allowed:
        local_only = invoke(
            [
                "find",
                "vllm ascend constraint pitfall",
                "--session",
                str(session_root),
                "--kinds",
                "case,record",
                "--no-external",
            ]
        )
        assert "external" not in local_only

        if "external_knowledge" in status:
            found = invoke(
                [
                    "find",
                    "device memory",
                    "--session",
                    str(session_root),
                    "--backend",
                    "ascend",
                ]
            )
            hit, = found["external"]["items"]
            assert hit["read_args"][:2] == ["read", "--session"]
            delivered = invoke(hit["read_args"])
            assert delivered["receipt"]["page"] == 1
            assert delivered["receipt"]["locator"] == _LOCATOR
            assert delivered["reference"]["kind"] == "external_read"
            knowledge_refs.append(delivered["reference"]["path"])

    (repo / "config.json").write_text(json.dumps({"metric": metric}), encoding="utf-8")
    round_argv = [
        "session",
        "round",
        "--session",
        str(session_root),
        "--candidate",
        str(repo),
        "--hypothesis",
        "Replay candidate under frozen knowledge routing policy",
    ]
    for ref in knowledge_refs:
        round_argv.extend(["--knowledge-ref", ref])
    round_result = invoke(round_argv)
    return status, round_result


def test_paired_skill_policy_replay_records_zero_find_on_off_and_positive_on_on(
    project, tmp_path, capsys, monkeypatch
):
    repo, protocol, instructions, _ = project
    upstream = _setup_cannbot_grant(repo, tmp_path, monkeypatch)

    assert "skip all lookups under\n`knowledge-off` isolation" in ENTRY_SKILL.read_text(
        encoding="utf-8"
    )
    assert "skip this step completely under `knowledge-off` isolation" in (
        TASK_PERFORMANCE_SKILL.read_text(encoding="utf-8")
    )

    external_searches: list[str] = []
    external_reads: list[int] = []

    def fake_describe(*args, **kwargs):
        return {"state": "ok", "revision": _REVISION}

    def fake_load_grant(root):
        return {"backend": "ascend", "upstream": str(upstream)}

    def fake_search(query, *args, **kwargs):
        external_searches.append(query)
        return {
            "revision": _REVISION,
            "items": [
                {
                    "locator": _LOCATOR,
                    "card_sha256": _CARD_SHA256,
                    "score": 9.0,
                    "summary": "Synthetic Ascend API card",
                }
            ],
        }

    def fake_read(locator, *, expected_revision, expected_sha256, page, root, **options):
        assert (locator, expected_revision, expected_sha256) == (
            _LOCATOR,
            _REVISION,
            _CARD_SHA256,
        )
        external_reads.append(page)
        return {
            "state": "ok",
            "locator": locator,
            "revision": _REVISION,
            "card_sha256": _CARD_SHA256,
            "page": page,
            "pages": 1,
            "text": "Verified synthetic Ascend API details",
        }

    monkeypatch.setattr(cannbot_channel, "describe", fake_describe)
    monkeypatch.setattr(cannbot_channel, "load_grant", fake_load_grant)
    monkeypatch.setattr(cannbot_channel, "search", fake_search)
    monkeypatch.setattr(cannbot_channel, "read", fake_read)

    on_root = tmp_path / "campaign-knowledge-on"
    on_project = (repo, protocol, instructions, on_root)
    on_start = start(
        on_project,
        capsys,
        extra=("--knowledge", "on", "--cannbot-platform", "a3", "--rounds", "2"),
    )
    assert "external_knowledge" in on_start

    on_dispatched, on_invoke = _make_recorder(capsys)
    on_status, on_round = _replay_skill_round(
        repo=repo,
        session_root=on_root,
        invoke=on_invoke,
        metric=12,
    )
    assert "external_knowledge" in on_status
    assert on_round["completed_rounds"] == 1
    assert len([argv for argv in on_dispatched if argv[0] == "find"]) == 2
    assert len([argv for argv in on_dispatched if argv[0] == "read"]) == 1
    assert external_searches == ["device memory"]
    assert external_reads == [1]

    on_state = json.loads((on_root / "state.json").read_text(encoding="utf-8"))
    assert len(on_state["contexts"]) >= 3

    def forbid_external(*args, **kwargs):
        pytest.fail("Knowledge-off session must never invoke external provider")

    monkeypatch.setattr(cannbot_channel, "describe", forbid_external)
    monkeypatch.setattr(cannbot_channel, "search", forbid_external)
    monkeypatch.setattr(cannbot_channel, "read", forbid_external)

    (repo / "config.json").write_text(json.dumps({"metric": 10}), encoding="utf-8")
    off_root = tmp_path / "campaign-knowledge-off"
    off_project = (repo, protocol, instructions, off_root)
    off_start = start(off_project, capsys, extra=("--knowledge", "off", "--rounds", "2"))
    assert "external_knowledge" not in off_start
    assert "read_args for external hits" not in off_start.get("instructions", "")

    off_dispatched, off_invoke = _make_recorder(capsys)
    off_status, off_round = _replay_skill_round(
        repo=repo,
        session_root=off_root,
        invoke=off_invoke,
        metric=12,
    )
    assert "external_knowledge" not in off_status
    assert off_round["completed_rounds"] == 1
    assert [argv for argv in off_dispatched if argv[0] == "find"] == []
    assert [argv for argv in off_dispatched if argv[0] == "read"] == []
    assert external_searches == ["device memory"]
    assert external_reads == [1]

    off_state = json.loads((off_root / "state.json").read_text(encoding="utf-8"))
    assert off_state["contexts"] == []


def test_knowledge_off_cli_refuses_forced_find_defense_in_depth(
    project, tmp_path, capsys, monkeypatch
):
    repo, protocol, instructions, _ = project
    _setup_cannbot_grant(repo, tmp_path, monkeypatch)

    def forbid_external(*args, **kwargs):
        pytest.fail("Knowledge-off session must never invoke external provider")

    monkeypatch.setattr(cannbot_channel, "describe", forbid_external)
    monkeypatch.setattr(cannbot_channel, "search", forbid_external)
    monkeypatch.setattr(cannbot_channel, "read", forbid_external)

    off_root = tmp_path / "campaign-knowledge-off-forced"
    off_project = (repo, protocol, instructions, off_root)
    start(off_project, capsys, extra=("--knowledge", "off", "--rounds", "2"))

    for blocked_argv in (
        [
            "find",
            "vllm ascend constraint pitfall",
            "--session",
            str(off_root),
            "--kinds",
            "case,record",
            "--no-external",
        ],
        [
            "find",
            "device memory",
            "--session",
            str(off_root),
            "--backend",
            "ascend",
        ],
    ):
        with pytest.raises(SystemExit) as error:
            main(blocked_argv)
        assert error.value.code == 2
        captured = capsys.readouterr()
        assert "knowledge delivery is disabled" in captured.err.lower()

    off_state = json.loads((off_root / "state.json").read_text(encoding="utf-8"))
    assert off_state["contexts"] == []
