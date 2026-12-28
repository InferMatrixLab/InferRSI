"""Knowledge intentions and compatibility spellings share an operation."""

import argparse

import pytest

from inferrsi.apps.cli.arguments import command_parser, parser


@pytest.fixture(scope="module")
def cli():
    return parser()


@pytest.mark.parametrize(("modern", "legacy"), (
    (["find"], ["knowledge", "navigation"]),
    (["find", "--records", "--backend", "ascend"], ["knowledge", "list", "--backend", "ascend"]),
    (["find", "kv cache", "--json"], ["find", "kv cache", "--json"]),
    (["find", "--", "--records"], ["find", "--", "--records"]),
    (["find", "--backend=ascend", "--catalog", "q"],
     ["catalog-select", "--backend=ascend", "q"]),
    (["read", "--catalog", "q", "--selection=s.json"],
     ["catalog-select", "q", "--selection=s.json"]),
    (["read", "id", "--metadata"], ["knowledge", "show", "id"]),
    (["read", "id", "--revision", "r"], ["read", "id", "--revision", "r"]),
    (["read", "--task", "T"], ["read", "--task", "T"]),
    (["read", "id", "--resource", "name"], ["read", "id", "--resource", "name"]),
    (["read", "--id=A", "--id", "B", "--revision", "A=r", "--json"],
     ["collect", "--id=A", "--id", "B", "--revision", "A=r", "--json"]),
    (["read", "--json", "--limit", "1"], ["collect", "--json", "--limit", "1"]),
    (["read", "a", "b", "--format=markdown", "--output", "o"],
     ["context", "--id", "a", "--id", "b", "--output", "o"]),
    (["read", "--format", "markdown", "--tier", "peer"], ["context", "--tier", "peer"]),
    (["read", "--format", "markdown", "--", "--output"], ["context", "--id=--output"]),
    (["read", "A", "--format", "markdown", "B"], ["context", "--id", "A", "--id", "B"]),
    (["read", "id", "--resource=--x", "--revision", "r", "--output=file"],
     ["resource", "id", "--revision", "r", "--output=file", "--", "--x"]),
    (["read", "--output", "out", "id", "--revision=r", "--resource=a b"],
     ["resource", "id", "a b", "--revision=r", "--output", "out"]),
    (["find", "q", "--session", "S", "--delegate-indexer", "--no-external"],
     ["find", "q", "--session", "S", "--delegate-indexer", "--no-external"]),
))
def test_same_operation(cli, modern, legacy):
    assert cli.parse_args(["knowledge", *modern]) == cli.parse_args(legacy)


def test_markdown_literal_ids_are_not_reparsed(cli):
    # Python 3.10 also misparses the legacy --id=--, so check literal IDs directly.
    args = cli.parse_args(["knowledge", "read", "a", "--format=markdown", "b", "--",
                           "--output", "--", "--catalog"])
    assert args.ids == ["a", "b", "--output", "--", "--catalog"]
    assert args.output is None


@pytest.mark.parametrize("args", (
    "export", "search Q", "research Q", "read --catalog Q", "find --catalog Q --selection a",
    "find --records --catalog Q", "read A --metadata --id B", "read A --metadata --format markdown",
    "read A --format pdf", "read A --format markdown --resource file --output out",
    "read A --output out", "read A --resource file --output out", "read --id A --task T",
    "read A B", "find --records Q", "read --catalog Q --selection s --id a",
))
def test_modes_are_exclusive_and_retired_syntax_stays_retired(cli, args):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["knowledge", *args.split()])
    assert error.value.code == 2


def test_retired_capture_points_to_a_working_archive_command(cli, capsys):
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["campaign", "capture-context", "--help"])
    assert error.value.code == 2
    hint = capsys.readouterr().err.split("has retired. Use inferrsi ")[-1]
    command, source_hint = hint.splitlines()
    replacement = command.split()
    assert replacement[:2] == ["knowledge", "read"]
    legacy = ["collect", "--archive", "DIR", "--capture-id", "ID", "--id", "REF"]
    assert cli.parse_args(replacement) == cli.parse_args(legacy)
    for option in ("--skill-root", "--store"):
        assert f"{option} PATH" in source_hint
        source = [option, "PATH"]
        assert cli.parse_args(replacement + source) == cli.parse_args(legacy + source)


def test_public_help_and_compatibility(monkeypatch):
    for enabled in (False, True):
        monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", str(int(enabled)))
        root = parser()
        text = command_parser(root, "knowledge").format_help()
        assert ("{find,read,directory}" if enabled else "{find,read}") in text
        assert ("directory" in text) == enabled
        with pytest.raises(SystemExit) as exit_info:
            root.parse_args(["knowledge", "directory", "--help"])
        assert exit_info.value.code == (0 if enabled else 2)
        assert "navigation" not in text and "knowledge show" not in text
        assert "catalog-select" not in root.format_help()
        for name in ("collect", "context", "resource"):
            assert name not in root.format_usage().split("{", 1)[1].split("}")[0].split(",")
        assert root.parse_args(["knowledge", "list"]).knowledge_action == "list"
        assert root.parse_args(["knowledge", "navigation"]).knowledge_action == "navigation"


@pytest.mark.parametrize(("modern", "old"), (
    ("find q --json", "find q --json"), ("read id", "read id"),
    ("read id --metadata", "knowledge show id"),
    ("read --id A --json", "collect --id A --json"),
    ("read A --format markdown", "context --id A"),
))
def test_replay_keeps_original_arguments_and_attribution(modern, old):
    from inferrsi.apps.views.codex_knowledge import decode, invocation

    argv = ["knowledge", *modern.split()]
    observed = invocation(["inferrsi", *argv])
    previous = invocation(["inferrsi", *old.split()])
    assert observed == (previous[0], argv)
    assert decode(observed, 1, "") == decode(previous, 1, "")


def test_replay_of_old_search_does_not_reopen_the_command(cli):
    from inferrsi.apps.views.codex_knowledge import decode, invocation

    old = invocation(["inferrsi", "knowledge", "search", "q"])
    assert decode(old, 1, "")[0]["query"] == "q"
    with pytest.raises(SystemExit):
        cli.parse_args(old[1])


@pytest.mark.parametrize("words", (
    "find --records", "find --catalog", "read --catalog", "read --metadata", "read --id A",
    "read --format markdown", "read A --resource a --revision r --output file",
))
def test_mode_help_uses_the_requested_public_name(cli, capsys, words):
    with pytest.raises(SystemExit) as result:
        cli.parse_args(["knowledge", *words.split(), "--help"])
    assert result.value.code == 0
    text = capsys.readouterr().out
    assert f"knowledge {words.split()[0]}" in text.splitlines()[0]
    assert not any(old in text for old in (
        "catalog-select", "knowledge list", "knowledge show", " collect ", " resource ID ",
    ))
    if "--catalog" in words:
        assert ("--selection" in text) == words.startswith("read")


def test_custom_and_replay_parsers_preserve_both_vocabularies():
    class CustomParser(argparse.ArgumentParser):
        pass

    for historical in (False, True):
        root = parser(parser_class=CustomParser, historical=historical)
        assert root.parse_args(["knowledge", "read", "A", "--format", "markdown"]) == (
            root.parse_args(["context", "--id", "A"])
        )
        assert root.parse_args(["knowledge", "find", "Q", "--catalog"]) == (
            root.parse_args(["catalog-select", "Q"])
        )
