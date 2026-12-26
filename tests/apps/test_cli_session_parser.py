"""Compare Session entry parsing and effects with the complete public grammar."""

import contextlib
import copy
import io
import json
import sys

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli import arguments
from inferrsi.apps.workflows import delegated_find


def _capture(argv, *, entry_protocol=None):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = ("return", cli.main(argv, entry_protocol=entry_protocol))
        except SystemExit as error:
            result = ("exit", error.code)
    return (*result, stdout.getvalue(), stderr.getvalue())


@pytest.fixture
def session_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["inferrsi"])

    def record(args):
        calls.append(copy.deepcopy(vars(args)))
        return {"namespace": json.loads(json.dumps(vars(args), default=str))}

    def command(args):
        cli._print(record(args))
        return 0

    monkeypatch.setattr(cli, "_session_command", command)
    monkeypatch.setattr(delegated_find, "ticket_command", record)
    return calls


START_COMMON = [
    "--session", "session", "--rounds", "2", "--max-minutes", "3",
    "--evaluation-timeout-seconds", "4",
]
PROJECT = [
    "session", "start", "project", "--repo", "repo", "--include", "engine.py",
    "--protocol", "protocol", "--instructions", "TASK.md", *START_COMMON,
]
VALID = [
    ("start-project", PROJECT),
    ("start-benchmark", ["session", "start", "benchmark", "synthetic-task",
                         "--evaluation-args", "[]", "--condition", "synthetic", *START_COMMON]),
    ("status", ["session", "status", "--session", "session"]),
    ("diagnose", ["session", "diagnose", "--session", "session",
                  "--bottleneck", "synthetic", "--evidence", "profile.txt"]),
    ("round", ["session", "round", "--session", "session", "--candidate", "candidate",
               "--hypothesis", "synthetic", "--alternative", "first", "--alternative", "second"]),
    ("final", ["session", "final", "--session", "session", "--end-search"]),
    ("recover", ["session", "recover", "--session", "session", "--confirm-domain-empty"]),
    ("baseline", ["session", "baseline", "--session", "session"]),
    ("refresh-references", ["session", "refresh-references", "--session", "session",
                            "--drift", "--reason", "synthetic"]),
    ("resume", ["session", "resume", "--session", "session", "--reason", "synthetic"]),
    ("profile", ["session", "profile", "--session", "session", "--round", "1"]),
    ("screen-candidates", ["session", "screen-candidates", "--session", "session",
                           "--candidate", "first", "--candidate", "second"]),
    *[("indexer-" + operation, ["session", "indexer-ticket", operation,
                                "--session", "session", "--ticket", "synthetic"])
      for operation in ("prepare", "commit", "cancel")],
]
EDGES = [
    ("empty", []), ("root-help", ["--help"]), ("root-version", ["--version"]),
    ("unknown", ["unknown"]), ("retired", ["campaign", "start"]),
    ("other-help", ["find", "--help"]), ("root-terminator", ["--", "session"]),
    ("missing-action", ["session"]), ("session-help", ["session", "--help"]),
    ("session-short-help", ["session", "-h"]), ("session-help-abbrev", ["session", "--he"]),
    ("unknown-action", ["session", "unknown"]),
    ("start-help", ["session", "start", "--help"]),
    ("project-help", ["session", "start", "project", "--help"]),
    ("benchmark-help", ["session", "start", "benchmark", "--help"]),
    ("missing-source", ["session", "start"]),
    ("missing-project-required", ["session", "start", "project"]),
    ("unknown-source", ["session", "start", "unknown"]),
    ("status-help", ["session", "status", "--help"]),
    ("help-before-unknown", ["session", "status", "--help", "--unknown"]),
    ("unknown-before-help", ["session", "status", "--unknown", "--help"]),
    ("missing-session", ["session", "status"]),
    ("missing-option-value", ["session", "status", "--session"]),
    ("unknown-option", ["session", "status", "--session", "session", "--unknown"]),
    ("unexpected-positional", ["session", "status", "--session", "session", "extra"]),
    ("terminator", ["session", "status", "--session", "session", "--", "--help"]),
    ("abbreviation", ["session", "status", "--ses", "session"]),
    ("unicode", ["session", "status", "--session", "资料😀"]),
    ("duplicate-option", ["session", "status", "--session", "first", "--session", "second"]),
    ("directory-alias", ["session", "status", "--directory=alias"]),
    ("wrong-int", ["session", "profile", "--session", "session", "--round", "bad"]),
    ("missing-round", ["session", "profile", "--session", "session"]),
    ("mutually-exclusive", ["session", "refresh-references", "--session", "session",
                            "--reason", "synthetic", "--drift", "--next-stage"]),
    ("ticket-help", ["session", "indexer-ticket", "--help"]),
    ("ticket-invalid-operation", ["session", "indexer-ticket", "invalid"]),
    ("start-wrong-float", [*PROJECT, "--max-minutes", "bad"]),
    ("start-mutually-exclusive", [*PROJECT, "--ranking-policy", "default",
                                  "--ranking-policy-file", "policy.json"]),
]


@pytest.mark.parametrize("source", ["cannbot-knowledge", "cannbot"])
def test_project_start_freezes_canonical_cannbot_source(source, session_calls):
    outcome = _capture([*PROJECT, "--external-source", source, "--cannbot-platform", "a3"])
    assert outcome[:2] == ("return", 0), outcome[3]
    call, = session_calls
    assert call["external_source"] == "cannbot-knowledge"
    assert call["cannbot_platform"] == "a3"


@pytest.mark.parametrize("argv", [argv for _, argv in VALID], ids=[name for name, _ in VALID])
def test_session_namespace_matches_complete_parser(argv, session_calls):
    expected = vars(arguments.parser().parse_args(argv))
    outcome = _capture(argv)
    assert outcome[:2] == ("return", 0)
    assert outcome[3] == ""
    assert session_calls == [expected]
    assert json.loads(outcome[2])["namespace"] == json.loads(json.dumps(expected, default=str))


@pytest.mark.parametrize("argv", [argv for _, argv in VALID + EDGES],
                         ids=[name for name, _ in VALID + EDGES])
def test_main_output_and_effect_count_match_full_parser(argv, session_calls, monkeypatch):
    actual = _capture(argv)
    actual_calls = copy.deepcopy(session_calls)
    session_calls.clear()
    # The baseline has no selective Session hook. The candidate is forced back
    # to the complete public grammar without invoking the business operation twice.
    monkeypatch.setattr(cli, "_session_parser", arguments.parser, raising=False)
    assert _capture(argv) == actual
    assert session_calls == actual_calls
    assert len(actual_calls) <= 1


def test_implicit_argv_matches_explicit_session(session_calls, monkeypatch):
    argv = ["session", "status", "--session", "session"]
    explicit = _capture(argv)
    monkeypatch.setattr(sys, "argv", ["inferrsi", *argv])
    assert _capture(None) == explicit
    assert session_calls[0] == session_calls[1]


def test_protocol_changes_are_checked_on_each_call(tmp_path, session_calls, monkeypatch):
    package = tmp_path / "inferrsi"
    package.mkdir()
    monkeypatch.setattr(arguments, "__file__", str(package / "apps/cli/arguments.py"))
    marker = package / "_entry_protocol.txt"
    argv = ["session", "status", "--session", "session"]
    for content, protocol, allowed in [
        (None, None, True), ("first", None, False), ("first", "first", True),
        ("other", "first", False), ("other", "other", True), (None, None, True),
    ]:
        if content is None:
            marker.unlink(missing_ok=True)
        else:
            marker.write_text(content, encoding="utf-8")
        before = len(session_calls)
        actual = _capture(argv, entry_protocol=protocol)
        assert len(session_calls) - before == int(allowed)
        assert actual[:2] == (("return", 0) if allowed else ("exit", 2))
        with monkeypatch.context() as reference:
            reference.setattr(cli, "_session_parser", arguments.parser, raising=False)
            assert _capture(argv, entry_protocol=protocol) == actual


def test_repeated_calls_keep_current_defaults_and_fresh_mutable_values(session_calls, monkeypatch):
    original = arguments._optimization_start
    choice = ["first"]

    def register(command, *, project):
        original(command, project=project)
        command.add_argument("--probe", action="append", default=[])
        command.add_argument("--choice-probe", choices=list(choice))

    monkeypatch.setattr(arguments, "_optimization_start", register)
    for value, extra in [("first", ["--probe", "one"]), ("second", []), ("third", [])]:
        choice[:] = [value]
        monkeypatch.setattr(sys, "executable", value + "-python")
        argv = [*PROJECT, "--choice-probe", value, *extra]
        assert _capture(argv)[:2] == ("return", 0)
        assert session_calls[-1] == vars(arguments.parser().parse_args(argv))
        assert session_calls[-1]["python"] == value + "-python"
        assert session_calls[-1]["choice_probe"] == value
    assert [call["probe"] for call in session_calls] == [["one"], [], []]


def test_session_business_error_is_reported_once_with_complete_root_usage(
    session_calls, monkeypatch,
):
    effects = []

    def fail(args):
        effects.append(vars(args))
        raise ValueError("session failure after entering the operation")

    monkeypatch.setattr(cli, "_session_command", fail)
    argv = ["session", "status", "--session", "session"]
    actual = _capture(argv)
    assert actual[:2] == ("exit", 2)
    assert len(effects) == 1
    monkeypatch.setattr(cli, "_session_parser", arguments.parser, raising=False)
    assert _capture(argv) == actual
    assert len(effects) == 2
