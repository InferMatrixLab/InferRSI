"""Keep repeated Read parsing equivalent to the complete public CLI grammar."""

import argparse
import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli import arguments
from inferrsi.apps.workflows import session_knowledge


@pytest.mark.parametrize("options", [{}, {"compact": True}, {"canonical": True}])
def test_redirected_read_json_is_utf8_even_with_a_legacy_locale(options):
    from inferrsi.knowledge.atomic.json import stable_json

    value = {"revision": "r1", "content": "带宽与时延"}
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        cli._print(value, **options)
    expected = capture.getvalue().encode("utf-8")
    assert json.loads(expected) == value
    if options.get("canonical"):
        assert expected == stable_json(value) + b"\n"

    raw = io.BytesIO()
    with io.TextIOWrapper(raw, encoding="cp936", newline="\n") as stream:
        with contextlib.redirect_stdout(stream):
            cli._print(value, **options)
        stream.flush()
        assert stream.encoding == "cp936"
        assert raw.getvalue() == expected


def _capture(argv, *, entry_protocol=None):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = ("return", cli.main(argv, entry_protocol=entry_protocol))
        except SystemExit as error:
            result = ("exit", error.code)
    return (*result, stdout.getvalue(), stderr.getvalue())


@pytest.fixture
def read_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["inferrsi"])
    monkeypatch.setattr(cli, "_knowledge_reader", lambda *args, **kwargs: None)

    def read(args, reader, **kwargs):
        calls.append(copy.deepcopy(vars(args)))
        return {"namespace": json.loads(json.dumps(vars(args), default=str))}

    monkeypatch.setattr(session_knowledge, "read_in_session", read)
    return calls


READ_ARGV = [
    ["read", "--session", "session"],
    ["read", "item", "--session", "session"],
    ["read", "--session", "session", "item"],
    ["read", "--ses", "session", "--rev", "pinned", "--res", "body.md"],
    ["read", "--session=session", "--page=2", "--locator=external"],
    ["read", "--session", "session", "--byte-range", "0", "128", "--material"],
    ["read", "--session", "session", "--byte-range", "-1", "0"],
    ["read", "--session", "session", "--layer", "L1", "--compact", "--finding", "one"],
    ["read", "--session", "session", "--max-bytes", "17", "--omit-resources"],
    ["read", "--session", "session", "--installed-library"],
    ["read", "--session", "session", "--skill-root", "skills", "--store", "store"],
    ["read", "--session", "first", "--session", "second", "--search-ref", "receipt"],
    ["read", "--session", "session", "--", "--help"],
    ["read", "--session", "session", "资料😀"],
]


@pytest.mark.parametrize("argv", READ_ARGV)
def test_read_namespace_matches_complete_parser(argv, read_calls):
    expected = vars(arguments.parser().parse_args(argv))
    outcome = _capture(argv)
    assert outcome[:2] == ("return", 0)
    assert outcome[3] == ""
    assert read_calls == [expected]
    assert json.loads(outcome[2])["namespace"] == json.loads(json.dumps(expected, default=str))


EDGE_ARGV = [
    [], ["--help"], ["--version"], ["unknown"], ["--", "read"],
    ["read"], ["read", "--help"], ["read", "-h"], ["read", "--he"],
    ["read", "--help", "--unknown"], ["read", "--unknown", "--help"],
    ["read", "--unknown"], ["read", "--session"], ["read", "--session", "-x"],
    ["read", "--session", "session", "--unknown"],
    ["read", "--session", "session", "first", "second"],
    ["read", "--session", "session", "--version"],
    ["read", "--session", "session", "--r", "x"],
    ["read", "--session", "session", "--page", "bad"],
    ["read", "--session", "session", "--layer", "invalid"],
    ["read", "--session", "session", "--byte-range", "1"],
    ["read", "--session", "session", "--byte-range", "1", "bad"],
    ["read", "--session", "session", "--skill-root", "skills", "--installed-library"],
    ["read", "--session", "session", "--", "one", "two"],
    ["read", "--page", "1"], ["read", "item", "--locator", "external"],
    ["read", "--task", "task-day-0", "--revision", "pinned"],
    ["read", "--root", "skills"],
    ["campaign"], ["campaign", "start"], ["knowledge", "search"],
    ["knowledge", "research"], ["benchmarks", "session", "knowledge"],
    ["cannbot", "search"], ["mindie", "query"], ["find", "--help"],
    ["task", "preview", "--help"], ["plan", "--help"],
]


@pytest.mark.parametrize("argv", READ_ARGV + EDGE_ARGV)
def test_main_output_and_effect_count_match_full_parser(argv, read_calls, monkeypatch):
    actual = _capture(argv)
    actual_calls = copy.deepcopy(read_calls)
    read_calls.clear()
    # On the unoptimized implementation this hook is unused. On the candidate
    # it forces exactly the original full grammar, including root error usage.
    monkeypatch.setattr(cli, "_read_parser", arguments.parser, raising=False)
    reference = _capture(argv)
    assert actual == reference
    assert read_calls == actual_calls
    assert len(actual_calls) <= 1


@pytest.mark.parametrize("options", [
    ["item"], ["--session", "session"], ["--locator", "external"],
    ["--revision", "pinned"], ["--compact"], ["--installed-library"],
])
def test_read_task_refuses_knowledge_options(options):
    outcome = _capture(["read", "--task", "task-day-0", *options])
    assert outcome[:3] == ("exit", 2, "")
    assert "--task cannot be combined with Knowledge read options" in outcome[3]


@pytest.mark.parametrize("build", [arguments.parser, arguments._read_parser])
def test_read_resource_preserves_attached_values_and_requires_an_argument(build):
    parser = build()
    args = ["read", "item"]
    assert parser.parse_args(args).resource is None
    for tail in ([], ["--"], ["--session", "session"]):
        with pytest.raises(SystemExit) as error:
            parser.parse_args([*args, "--resource", *tail])
        assert error.value.code == 2
    for value in ("", "--session", "-docs=v1", "--"):
        assert parser.parse_args([*args, f"--resource={value}"]).resource == value


def test_implicit_argv_matches_explicit_read(read_calls, monkeypatch):
    argv = ["read", "--session", "session", "--resource", "body.md"]
    explicit = _capture(argv)
    monkeypatch.setattr(sys, "argv", ["inferrsi", *argv])
    assert _capture(None) == explicit
    assert read_calls[0] == read_calls[1]


def test_protocol_changes_are_checked_on_each_call(tmp_path, read_calls, monkeypatch):
    package = tmp_path / "inferrsi"
    package.mkdir()
    monkeypatch.setattr(arguments, "__file__", str(package / "apps/cli/arguments.py"))
    marker = package / "_entry_protocol.txt"
    argv = ["read", "--session", "session"]
    for content, protocol, allowed in [
        (None, None, True), ("first", None, False), ("first", "first", True),
        ("other", "first", False), ("other", "other", True), (None, None, True),
    ]:
        if content is None:
            marker.unlink(missing_ok=True)
        else:
            marker.write_text(content, encoding="utf-8")
        before = len(read_calls)
        actual = _capture(argv, entry_protocol=protocol)
        assert len(read_calls) - before == int(allowed)
        assert actual[:2] == (("return", 0) if allowed else ("exit", 2))
        with monkeypatch.context() as reference:
            reference.setattr(cli, "_read_parser", arguments.parser, raising=False)
            assert _capture(argv, entry_protocol=protocol) == actual


def test_repeated_calls_keep_current_defaults_and_fresh_mutable_values(read_calls, monkeypatch):
    original = arguments._read_sources

    def register(command):
        original(command)
        command.add_argument("--probe", action="append", default=[])
        command.add_argument("--home-probe", type=Path, default=Path.home())

    monkeypatch.setattr(arguments, "_read_sources", register)
    for home, extra in [(Path("first-home"), ["--probe", "one"]),
                        (Path("second-home"), []), (Path("third-home"), [])]:
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        argv = ["read", "--session", "session", *extra]
        assert _capture(argv)[:2] == ("return", 0)
        assert read_calls[-1] == vars(arguments.parser().parse_args(argv))
        assert read_calls[-1]["home_probe"] == home
    assert [call["probe"] for call in read_calls] == [["one"], [], []]


def test_public_parser_keeps_custom_class_history_and_current_home(monkeypatch):
    class CustomParser(argparse.ArgumentParser):
        pass

    for home in (Path("first-home"), Path("second-home")):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        complete = arguments.parser(parser_class=CustomParser)
        assert type(complete) is CustomParser
        for command in ("read", "find", "plan", "task", "mindie", "campaign"):
            if command != "campaign":
                assert isinstance(arguments.command_parser(complete, command), CustomParser)
        args = complete.parse_args(["mindie", "enable"])
        assert args.adapter_config == home / ".config/mindie-agent/codex.json"
        historical = arguments.parser(historical=True)
        assert historical.parse_args(["cannbot", "search", "query"]).query == "query"
        assert arguments.command_parser(historical, "campaign") is not None


def test_read_business_error_is_reported_once_with_complete_root_usage(read_calls, monkeypatch):
    effects = []

    def fail(args, reader, **kwargs):
        effects.append(vars(args))
        raise ValueError("read failure after entering the operation")

    monkeypatch.setattr(session_knowledge, "read_in_session", fail)
    argv = ["read", "--session", "session"]
    actual = _capture(argv)
    assert actual[:2] == ("exit", 2)
    assert len(effects) == 1
    monkeypatch.setattr(cli, "_read_parser", arguments.parser, raising=False)
    assert _capture(argv) == actual
    assert len(effects) == 2
