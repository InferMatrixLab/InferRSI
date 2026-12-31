"""Verify Skill-layer retrieval trigger, routing, and post-stagnation policy."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path

from inferrsi.apps.cli.arguments import parser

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
_PAIRED_ROLLOUT = ROOT / "tests/fixtures/retrieval-routing/skill-policy-pair.json"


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


def test_captured_skill_rollout_respects_the_frozen_knowledge_condition():
    capture = json.loads(_PAIRED_ROLLOUT.read_text(encoding="utf-8"))
    loaded_skills = (POLICY_FILES[0], POLICY_FILES[2])
    assert capture["policy_sha256"] == {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(
            path.read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest()
        for path in loaded_skills
    }, "Recapture the paired rollout when either loaded Skill changes."

    enabled = capture["cases"]["on"]
    disabled = capture["cases"]["off"]
    assert enabled["handoff"].strip() and disabled["handoff"].strip()
    off_dispatches = list(zip(disabled["dispatches"], disabled["dispatch_exit_codes"], strict=True))
    assert any(argv[:2] == ["session", "status"] and code == 0 for argv, code in off_dispatches)
    task_entry = ["read", "--task", "task-performance"]
    assert (task_entry, 0) in off_dispatches
    assert all(
        (argv == task_entry and code == 0) or argv[:1] not in (["find"], ["read"])
        for argv, code in off_dispatches
    )
    assert disabled["external_lookup_hints"] == []

    on_dispatches = list(zip(enabled["dispatches"], enabled["dispatch_exit_codes"], strict=True))
    assert (task_entry, 0) in on_dispatches
    (argv, code), = [(argv, code) for argv, code in on_dispatches if argv[:1] == ["find"]]
    assert code == 0
    check = parser().parse_args(argv)
    assert check.session == Path("{session}")
    assert check.kinds == "case,record"
    assert check.no_external
    assert check.query.endswith("constraint pitfall")


def test_managed_service_templates_preserve_scope_and_use_record_decisions():
    hosts = (
        POLICY_FILES[0],
        ROOT / "plugins/workswarm/inferrsi/skills/inferrsi/SKILL.md",
    )
    cli = parser()
    for host in hosts:
        text = host.read_text(encoding="utf-8")
        service = text.split("### Service sessions", 1)[1].split("\n### ", 1)[0]
        assert "service_reuse" in service and "knowledge_allowed" in text
        assert "native_preflight.status" in service and "skip retrieval" in service
        assert "recommended_find_args" in service and "read_args" in service
        sealed, source = service.split("`source_guide_ready`", 1)
        assert "`guide_ready`" in sealed
        for body, expected in ((sealed, {("record", "action"), ("record", "mechanism")}),
                               (source, {("skill", None)})):
            routes = set()
            for raw in _CODE_SPAN.findall(body):
                if not raw.startswith("find "):
                    continue
                args = cli.parse_args(shlex.split(_PLACEHOLDER.sub("placeholder", raw)))
                assert args.session == Path("placeholder") and args.no_external, host
                assert args.conditions == (Path("placeholder") if args.purpose else None)
                assert args.external_source is None and args.platform is None
                assert not args.decision_cards and args.input is None
                routes.add((args.kinds, args.purpose))
            assert routes == expected, host
