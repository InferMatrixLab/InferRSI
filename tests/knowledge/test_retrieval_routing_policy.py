"""Verify Skill-layer retrieval trigger, routing, and post-stagnation policy."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.cli.arguments import parser
from inferrsi.apps.integrations.cannbot import project as cannbot_channel
from tests.apps.test_project_optimization import project as project  # noqa: F401
from tests.apps.test_project_optimization import start

ROOT = Path(__file__).resolve().parents[2]
POLICY_FILES = (
    ROOT / "plugins/inferrsi/skills/inferrsi/SKILL.md",
    ROOT / "plugins/inferrsi/skills/inferrsi/references/knowledge-search.md",
    ROOT / "src/inferrsi/knowledge/data/skill_library/tasks/task-performance/SKILL.md",
    ROOT / (
        "src/inferrsi/knowledge/data/skill_library/playbooks/planning/"
        "optimization-search-policy/SKILL.md"
    ),
)

_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_PLACEHOLDER = re.compile(r"<[^>\s]+>")
_LOCATOR = "ops/ascendc/apis/synthetic"
_REVISION = "a" * 40
_CARD_SHA256 = "b" * 64


def _documented_find_templates() -> list[tuple[Path, str, list[str]]]:
    templates: list[tuple[Path, str, list[str]]] = []
    for path in POLICY_FILES:
        text = path.read_text(encoding="utf-8")
        for match in _CODE_SPAN.finditer(text):
            raw = match.group(1).strip()
            if not (raw.startswith("find ") or raw.startswith("inferrsi find ")):
                continue
            normalized = raw.removeprefix("inferrsi ")
            concrete = _PLACEHOLDER.sub("placeholder", normalized)
            argv = shlex.split(concrete)
            if argv and argv[0] == "find":
                templates.append((path, raw, argv))
    return templates


def test_documented_find_templates_are_cli_valid_and_session_safe():
    templates = _documented_find_templates()
    assert len(templates) >= 8
    cli_parser = parser()
    seen_managed = 0
    seen_standalone = 0

    for path, raw, argv in templates:
        args = cli_parser.parse_args(argv)
        assert args.command == "find", f"{path}: {raw}"
        assert args.query, f"{path}: {raw}"
        if args.session is not None:
            seen_managed += 1
            # Mirrors src/inferrsi/apps/cli/__init__.py::_session_find() restrictions.
            assert not args.decision_cards, f"Managed template uses --decision-cards: {raw}"
            assert args.input is None, f"Managed template uses --input: {raw}"
            assert args.external_source is None, f"Managed template uses --external-source: {raw}"
            assert args.platform is None, f"Managed template uses --platform: {raw}"
            assert not args.searchspace_coordinate, (
                f"Managed template uses --searchspace-coordinate: {raw}"
            )
            assert not args.show_searchspace_coordinates, (
                f"Managed template uses --show-searchspace-coordinates: {raw}"
            )
            assert args.external_limit is None, f"Managed template uses --external-limit: {raw}"
            assert args.external_timeout == 8.0, f"Managed template changes timeout: {raw}"
        else:
            seen_standalone += 1

    assert seen_managed >= 5
    assert seen_standalone >= 2

    for path in POLICY_FILES:
        body = path.read_text(encoding="utf-8")
        assert "cannbot read" not in body, f"Legacy command remains in {path}"
        assert "mindie explain" not in body, f"Legacy command remains in {path}"
        assert "read_args" in body, f"Missing unified read_args guidance in {path}"


def test_skill_policy_covers_triggers_routing_external_gate_and_post_stagnation():
    entry = POLICY_FILES[0].read_text(encoding="utf-8")
    search_ref = POLICY_FILES[1].read_text(encoding="utf-8")
    task_perf = POLICY_FILES[2].read_text(encoding="utf-8")
    opt_policy = POLICY_FILES[3].read_text(encoding="utf-8")

    assert "knowledge-off" in entry
    assert "--no-external" in entry
    assert "--external-source mindie-agent" in entry
    assert "not locally verified" in entry

    assert "## Information-gap trigger and non-search boundaries" in search_ref
    assert "## Four-factor query formulation" in search_ref
    assert "## Managed vs. standalone routing and external verification" in search_ref
    assert "next_read_args" in search_ref

    assert "constraint pitfall" in task_perf
    assert "knowledge-off" in task_perf
    assert "post-stagnation retrieval" in task_perf

    assert "### Post-stagnation retrieval" in opt_policy
    assert "revisit_when" in opt_policy
    assert "work elimination" in opt_policy
    assert "agents dispatch" in opt_policy


def _setup_cannbot_grant(repo: Path, tmp_path: Path, monkeypatch):
    (repo / ".git").mkdir(exist_ok=True)
    upstream = tmp_path / "approved-cannbot"
    (upstream / "knowledge").mkdir(parents=True, exist_ok=True)
    script = upstream / cannbot_channel._SCRIPT
    script.parent.mkdir(parents=True, exist_ok=True)
    script.touch()
    monkeypatch.chdir(repo)
    return upstream


def test_paired_knowledge_on_and_off_replay_enforces_routing_and_isolation(
    project, tmp_path, capsys, monkeypatch  # noqa: F811
):
    repo, protocol, instructions, _ = project
    upstream = _setup_cannbot_grant(repo, tmp_path, monkeypatch)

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

    # Arm 1: Knowledge-On with frozen external channel.
    on_root = tmp_path / "campaign-knowledge-on"
    on_project = (repo, protocol, instructions, on_root)
    on_start = start(
        on_project,
        capsys,
        extra=("--knowledge", "on", "--cannbot-platform", "a3", "--rounds", "2"),
    )
    assert "external_knowledge" in on_start

    # Local-only interim constraint check skips external channel cleanly.
    assert (
        main(
            [
                "find",
                "vllm ascend constraint pitfall",
                "--session",
                str(on_root),
                "--kinds",
                "case,record",
                "--no-external",
            ]
        )
        == 0
    )
    local_only = json.loads(capsys.readouterr().out)
    assert external_searches == []
    assert "external" not in local_only

    # Managed external query emits unified `read` read_args and records a verified read receipt.
    assert (
        main(
            [
                "find",
                "device memory",
                "--session",
                str(on_root),
                "--backend",
                "ascend",
            ]
        )
        == 0
    )
    found = json.loads(capsys.readouterr().out)
    assert len(external_searches) == 1
    hit, = found["external"]["items"]
    assert hit["read_args"][:2] == ["read", "--session"]
    assert main(hit["read_args"]) == 0
    delivered = json.loads(capsys.readouterr().out)
    assert delivered["receipt"]["page"] == 1
    assert delivered["receipt"]["locator"] == _LOCATOR
    assert delivered["reference"]["kind"] == "external_read"
    assert external_reads == [1]

    on_state = json.loads((on_root / "state.json").read_text(encoding="utf-8"))
    assert len(on_state["contexts"]) >= 3

    # Arm 2: Knowledge-Off isolation — external provider must never be called and no prompts leak.
    def forbid_external(*args, **kwargs):
        pytest.fail("Knowledge-off session must never invoke external provider")

    monkeypatch.setattr(cannbot_channel, "describe", forbid_external)
    monkeypatch.setattr(cannbot_channel, "search", forbid_external)
    monkeypatch.setattr(cannbot_channel, "read", forbid_external)

    off_root = tmp_path / "campaign-knowledge-off"
    off_project = (repo, protocol, instructions, off_root)
    off_start = start(off_project, capsys, extra=("--knowledge", "off", "--rounds", "2"))
    assert "external_knowledge" not in off_start
    assert "read_args for external hits" not in off_start.get("instructions", "")

    assert main(["session", "status", "--session", str(off_root)]) == 0
    off_status = json.loads(capsys.readouterr().out)
    assert "external_knowledge" not in off_status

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
