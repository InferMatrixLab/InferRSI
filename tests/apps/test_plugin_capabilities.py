"""Plugin protocol and capability discovery without host/project authorization."""

import copy
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi import __version__
from inferrsi.apps import cli
from inferrsi.apps.cli.arguments import command_parser, parser
from inferrsi.apps.cli.plugin import capabilities, validate_capabilities

REPO = Path(__file__).resolve().parents[2]


def test_capabilities_source_runtime_and_legacy_main_call(capsys, monkeypatch):
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE", raising=False)
    legacy = capabilities()
    assert legacy["protocol_minor"] == 0 and "cli_actions" not in legacy
    assert "skill_reference" not in legacy
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    assert cli.main(["plugin", "capabilities", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    actions = result.pop("cli_actions")
    commands = {action["id"]: action["command"] for action in actions}
    assert len(commands) == len(actions) == 15
    reference = result.pop("skill_reference")
    assert (REPO / "plugins/inferrsi/skills/inferrsi" / reference).is_file()
    assert {a["component"] for a in actions} == {
        "Session", "Knowledge", "Profiler", "Analyzer", "Evaluation",
    }
    knowledge = [a for a in actions if a["component"] == "Knowledge"]
    assert {a["id"]: a["command"] for a in knowledge} == {
        "knowledge.directory": "knowledge directory",
    }
    assert all(a["effect"] == "session_write" for a in knowledge)
    assert "--cite" in knowledge[0]["inputs"]
    for token in ("knowledge_directory", "--cite", "delivered_context", "reference.path",
                  "--knowledge-ref"):
        assert token in knowledge[0]["returns"]
    assert commands["candidate.evaluate"] == "session round"
    status, = (a for a in actions if a["id"] == "session.status")
    assert (status["command"], status["inputs"], status["effect"]) == (
        "session status", "--session DIR", "observe",
    )
    assert "local CPU" in status["returns"] and "replay" in status["returns"]
    for term in ("local CPU", "replay", "trace count and size", "polling"):
        assert term in status["purpose"]
    for action in actions:
        assert action["effect"] and action["inputs"] and action["returns"]
    evaluate, = (a for a in actions if a["id"] == "candidate.evaluate")
    assert "--hypothesis" in evaluate["inputs"]
    assert "[--knowledge-ref RECEIPT]" in evaluate["inputs"]
    assert result == {
        "protocol_major": 1, "protocol_minor": 1, "runtime_version": __version__,
        "content_sha256": None,
        "operations": [{
            "id": "task.preview", "effect": "read_only",
            "input_schema": "inferrsi.task.v1", "output_schema": "inferrsi.task-preview.v1",
            "available": True, "reason_code": None,
        }],
    }


def test_extended_mode_adds_trace_to_the_existing_component_catalog(monkeypatch):
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE", raising=False)
    assert "cli_actions" not in capabilities()
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    extended = capabilities()
    assert extended["skill_reference"] == "references/agent-trace.md"
    actions = extended["cli_actions"]
    assert len({action["id"] for action in actions}) == 20
    assert {a["command"] for a in actions if a["component"] == "Trace"} == {
        "trace decision", "trace span-start", "trace span-end", "trace artifact", "trace report",
    }
    monkeypatch.delenv("INFERRSI_AGENT_TRACE")
    assert [a for a in actions if a["component"] != "Trace"] == capabilities()["cli_actions"]


@pytest.mark.parametrize("trace", ["0", "1"])
def test_cli_discovery_matches_installed_parser_without_executing_actions(monkeypatch, trace):
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", trace)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    root = parser()
    for action in capabilities()["cli_actions"]:
        current = root
        for token in action["command"].split():
            if token.startswith("--"):
                assert token in current.format_help()
            else:
                current = command_parser(current, token)
        for token in action["inputs"].replace("[", "").replace("(", "").split():
            if token.startswith("--"):
                assert token in current.format_help(), action["id"]


def test_opt_in_preserves_existing_round_and_status_arguments(monkeypatch):
    def flags():
        session = command_parser(parser(), "session")
        return [command_parser(session, name).format_help() for name in ("round", "status")]

    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE", raising=False)
    legacy = flags()
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    assert flags() == legacy


def test_default_session_help_does_not_prompt_new_work(monkeypatch):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    for flag in ("0", "1", "true", "2"):
        monkeypatch.setenv("INFERRSI_AGENT_TRACE", flag)
        session = command_parser(parser(), "session")
        round_help = command_parser(session, "round").format_help()
        status_help = command_parser(session, "status").format_help()
        assert ("Before blocking" in round_help) == (flag == "1")
        assert ("--attempt" in status_help) == (flag == "1")


def test_capabilities_keep_bundle_identity(capsys):
    identity = {"runtime_version": __version__, "content_sha256": "a" * 64}
    assert cli.main(["plugin", "capabilities", "--json"], bundle_identity=identity) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["runtime_version"] == identity["runtime_version"]
    assert result["content_sha256"] == identity["content_sha256"]


@pytest.mark.parametrize("identity", [
    {}, {"runtime_version": "different", "content_sha256": "a" * 64},
    {"runtime_version": __version__},
    *({"runtime_version": __version__, "content_sha256": digest}
      for digest in (None, "", "A" * 64, "g" * 64, "a" * 63, "a" * 64 + "\n", 1)),
])
def test_bad_bundle_identity_is_a_cli_error(identity):
    with pytest.raises(SystemExit) as exc:
        cli.main(["plugin", "capabilities", "--json"], bundle_identity=identity)
    assert exc.value.code == 2


def test_missing_pyyaml_disables_preview_but_not_discovery(tmp_path):
    (tmp_path / "yaml.py").write_text("raise ImportError('unavailable')\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "inferrsi", "plugin", "capabilities", "--json"],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=False,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), str(REPO / "src")])),
    )
    assert result.returncode == 0, result.stderr
    operation, = json.loads(result.stdout)["operations"]
    assert operation["available"] is False and operation["reason_code"] == "missing_pyyaml"


@pytest.mark.parametrize("imposter", ["namespace", "incomplete-module"])
def test_unrelated_yaml_module_is_unavailable_for_discovery_and_preview(tmp_path, imposter):
    if imposter == "namespace":
        (tmp_path / "yaml").mkdir()
        (tmp_path / "yaml/settings.yaml").write_text("setting: true\n", encoding="utf-8")
    else:
        (tmp_path / "yaml.py").write_text(
            "def compose(*args, **kwargs): pass\ndef safe_load(text): pass\n", encoding="utf-8",
        )
    raw = b"schema_version: 1\n"
    task_file = tmp_path / "task.yaml"
    task_file.write_bytes(raw)
    command = [sys.executable, "-S", "-X", "utf8", "-m", "inferrsi"]

    def invoke(*args, stdin=None):
        result = subprocess.run(
            [*command, *args], input=stdin, cwd=tmp_path, capture_output=True,
            env=dict(os.environ, PYTHONPATH=str(REPO / "src")), check=False,
        )
        assert not result.stderr, result.stderr
        return result.returncode, json.loads(result.stdout)

    code, discovered = invoke("plugin", "capabilities", "--json")
    assert code == 0
    operation, = discovered["operations"]
    assert operation["available"] is False and operation["reason_code"] == "missing_pyyaml"
    code, preview = invoke("task", "preview", str(task_file), "--json")
    assert code == 1 and preview["valid"] is False
    assert "PyYAML" in preview["errors"][0]["message"]
    code, inline = invoke("task", "preview", "--stdin", "--base-dir", str(tmp_path),
                          "--json", stdin=raw)
    assert code == 1 and inline == dict(preview, task_file=None)


def test_discovery_requires_no_network_project_probe_or_workspace_write(tmp_path, monkeypatch):
    # Import the already installed dependency before denying ambient operations.
    capabilities()
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("capability discovery must remain read-only and offline")

    for module, name in ((socket, "socket"), (subprocess, "Popen"), (os, "system"),
                         (os, "mkdir"), (os, "makedirs"), (cli, "inspect_environment")):
        monkeypatch.setattr(module, name, forbidden)
    assert capabilities()["operations"][0]["available"] is True
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("major", [2, 0, True, "1", None])
def test_unknown_or_invalid_major_is_rejected(major):
    document = capabilities()
    document["protocol_major"] = major
    with pytest.raises(ValueError, match="protocol major"):
        validate_capabilities(document)


def test_duplicate_ids_are_rejected_even_with_different_other_fields():
    document = capabilities()
    other = copy.deepcopy(document["operations"][0])
    other.update(available=False, reason_code="host_unavailable")
    document["operations"].append(other)
    with pytest.raises(ValueError, match="duplicate"):
        validate_capabilities(document)


def test_compatible_minor_can_add_unknown_fields_and_operations():
    document = capabilities()
    document.update(protocol_minor=1, extension="ignored")
    document["operations"].append({
        "id": "future.operation", "input_schema": "future.input.v1",
        "output_schema": "future.output.v1", "effect": "future_effect",
        "available": False, "reason_code": "not_supported", "future_field": [],
    })
    validate_capabilities(document)


@pytest.mark.parametrize("field,value", [
    ("id", ""), ("input_schema", None), ("output_schema", 1), ("effect", ""),
    ("available", 1), ("reason_code", "not_null"),
])
def test_invalid_operation_fields_are_rejected(field, value):
    document = capabilities()
    document["operations"][0][field] = value
    with pytest.raises(ValueError):
        validate_capabilities(document)


def test_unavailable_operation_requires_a_reason():
    document = capabilities()
    document["operations"][0]["available"] = False
    with pytest.raises(ValueError, match="nonempty reason_code"):
        validate_capabilities(document)
