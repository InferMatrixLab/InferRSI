"""Source-tree Record decisions never enter a session or an installed inventory."""

import json
import shutil
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI
from inferrsi.knowledge.atomic import records
from inferrsi.knowledge.atomic.generation import GENERATION_SELECTOR
from inferrsi.knowledge.atomic.json import stable_json
from tests.knowledge.test_decision_view import shared
from tests.knowledge.test_eligibility import END, NOW, TARGET
from tests.knowledge.test_installed_decisions import prepare

RECORDS = Path("src/inferrsi/knowledge/data/skill_library/records")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.delenv(GENERATION_SELECTOR, raising=False)
    monkeypatch.setattr(records, "_now", lambda: NOW)
    root = tmp_path / "A source tree"
    (root / RECORDS).mkdir(parents=True)
    (root / "pyproject.toml").write_bytes(b'[project]\nname = "inferrsi"\n')
    (root / "src/inferrsi/__init__.py").write_bytes(b"raise AssertionError\n")
    row, basis = shared()
    row.pop("skill_documents")
    basis["claims"][0]["review"]["evidence"] = "source"
    for record in (row, basis):
        (root / RECORDS / (record["id"] + ".json")).write_bytes(stable_json(record))
    facts = tmp_path / "facts.json"
    facts.write_bytes(stable_json(TARGET))
    args = ["find", "cache", "--purpose", "action", "--conditions", str(facts)]
    return root, args, root / RECORDS / (basis["id"] + ".json")


def rejected(capsys, argv, **kwargs):
    with pytest.raises(SystemExit) as exc:
        main(argv, **kwargs)
    assert exc.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert "unrecognized arguments" not in streams.err and "15.80%" not in streams.err
    return streams.err


def test_find_pins_the_actual_tree_and_rechecks_deadlines(checkout, capsys, monkeypatch):
    root, request, basis = checkout
    other = root.with_name("B")
    shutil.copytree(root, other)
    monkeypatch.chdir(root)
    assert main([*request, "--checkout", ".", "--explain", "--limit", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["knowledge_source"] == "checkout"
    hit, = result["items"]
    assert [i["id"] for i in hit["decision_view"]["items"]] == ["a", "b", "c"]
    args = hit["read_args"]
    assert args[args.index("--checkout") + 1] == str(root.resolve())
    assert hit["open_argv"][-len(args):] == args
    monkeypatch.chdir(other)
    Path(request[-1]).unlink()
    monkeypatch.setattr(records, "_now", lambda: END)
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "15.80%" not in out and "Unselected raw source text" not in out
    read = json.loads(out)
    assert read["knowledge_source"] == "checkout"
    assert read["decision_receipt"]["binding"] == hit["decision_receipt"]["binding"]
    assert [i["id"] for i in read["decision_view"]["items"]] == ["a", "c"]
    rejected(capsys, [str(other) if arg == str(root.resolve()) else arg for arg in args])
    for extra in (["--material"], ["--layer", "L3"], ["--history"],
                  ["--purpose", "action"], ["--store", "."], ["--installed-library"]):
        rejected(capsys, [*args, *extra])
    basis.write_bytes(basis.read_bytes() + b"\n")
    assert "Repeat Find" in rejected(capsys, args)


def test_explicit_source_only_for_standalone_decisions(checkout, capsys, monkeypatch):
    root, request, _ = checkout
    selection = ["--checkout", str(root)]
    for extra in (["--session", "."], ["--store", "."], ["--skill-root", "."],
                  ["--external-source", "mindie-agent"], ["--kinds", "skill"]):
        rejected(capsys, [*request, *selection, *extra])
    rejected(capsys, ["find", "cache", "--kinds", "record", *selection])
    rejected(capsys, ["read", "--task", "example", *selection])
    for host in ({"bundled_seal": "abc"}, {"bundle_identity": {}}, {"entry_protocol": "test"}):
        rejected(capsys, [*request, *selection], **host)
    monkeypatch.setenv(GENERATION_SELECTOR, "sha256:" + "0" * 64)
    rejected(capsys, [*request, *selection])
    rejected(capsys, request)


def test_release_is_default_and_explicit_checkout_never_falls_back(
    checkout, monkeypatch, capsys,
):
    root, request, basis = checkout
    installed, _, _ = prepare(monkeypatch)
    cli = AtomicKnowledgeCLI(installed.source)
    monkeypatch.setattr(AtomicKnowledgeCLI, "for_request", lambda *a, **kw: cli)
    monkeypatch.chdir(root)
    assert main(request) == 0
    release = json.loads(capsys.readouterr().out)
    assert release["knowledge_generation"] == "fixture-generation"
    assert "--checkout" not in release["items"][0]["read_args"]
    assert main([*request, "--checkout", "."]) == 0
    local = json.loads(capsys.readouterr().out)
    assert local["knowledge_generation"] != release["knowledge_generation"]
    for result in (local, release):
        view = result["items"][0]["decision_view"]
        assert [item["id"] for item in view["items"]] == ["a", "c"]
    basis.unlink()
    rejected(capsys, [*request, "--checkout", "."])
    assert main(request) == 0
    assert json.loads(capsys.readouterr().out) == release


def test_source_decisions_are_offline_data_only(checkout, monkeypatch, capsys):
    import socket

    from inferrsi.apps import cli

    root, request, _ = checkout

    def forbidden(*args, **kwargs):
        pytest.fail("Checkout decisions must not open an external source")

    def tree():
        return {p: p.read_bytes() if p.is_file() else None for p in root.rglob("*")}

    monkeypatch.setattr(cli, "_channels", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    # The fixture also raises if the target package's __init__.py is executed.
    before = tree()
    assert main([*request, "--checkout", str(root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert main(result["items"][0]["read_args"]) == 0
    assert json.loads(capsys.readouterr().out)["knowledge_source"] == "checkout"
    assert tree() == before


def test_broken_release_or_denied_record_does_not_switch_source(checkout, monkeypatch, capsys):
    from inferrsi.knowledge.atomic import checkout as local
    from inferrsi.knowledge.atomic import generation

    root, request, basis = checkout
    package = root / "src/inferrsi"
    monkeypatch.setattr(local, "__file__", str(package / "knowledge/atomic/checkout.py"))
    monkeypatch.setattr(generation, "__file__", str(package / "knowledge/atomic/generation.py"))
    marker = package / generation.RELEASE_INTAKE_PIN
    marker.write_bytes(b"invalid\n")
    assert "Invalid release" in rejected(capsys, request)
    marker.write_bytes(b"sha256:" + b"0" * 64 + b"\n")
    rejected(capsys, request)
    marker.unlink()
    read = Path.read_bytes

    def deny(path):
        if path == basis:
            raise PermissionError("denied")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", deny)
    assert "Invalid InferRSI checkout" in rejected(capsys, request)


def test_auto_source_uses_the_loaded_tree_only(checkout, tmp_path, monkeypatch, capsys):
    from inferrsi.knowledge.atomic import checkout as local

    root, request, _ = checkout
    package = root / "src/inferrsi"
    monkeypatch.setattr(local, "__file__", str(package / "knowledge/atomic/checkout.py"))
    monkeypatch.chdir(tmp_path)
    assert main(request) == 0
    hit = json.loads(capsys.readouterr().out)["items"][0]
    assert str(root.resolve()) in hit["read_args"]
    assert main(["find", "cache", "--kinds", "record", "--no-external", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == []
    rejected(capsys, request, bundle_identity={})
    (package / "_atomic").mkdir()
    rejected(capsys, request)
    module = tmp_path / "site-packages/inferrsi/knowledge/atomic/a"
    monkeypatch.setattr(local, "__file__", str(module))
    monkeypatch.chdir(root)
    rejected(capsys, request)


def test_invalid_untracked_or_changed_record_invalidates_the_snapshot(checkout, capsys):
    root, request, basis = checkout
    command = [*request, "--checkout", str(root)]
    assert main(command) == 0
    hit = json.loads(capsys.readouterr().out)["items"][0]
    path = root / RECORDS / (hit["read_args"][1].removeprefix("package:") + ".json")
    original = path.read_bytes()
    path.write_bytes(original + b" ")
    assert "Repeat Find" in rejected(capsys, hit["read_args"])
    path.write_bytes(original)
    extra = basis.with_name("unexpected.json")
    extra.write_bytes(basis.read_bytes())
    rejected(capsys, hit["read_args"])
    rejected(capsys, command)
    extra.unlink()
    basis.write_bytes(b'{"schema_version":2,"schema_version":2}')
    rejected(capsys, command)


def test_linked_source_is_rejected(checkout, tmp_path, capsys):
    root, request, basis = checkout
    moved = basis.replace(tmp_path / "outside.json")
    try:
        basis.symlink_to(moved)
    except OSError as exc:
        pytest.skip(f"Cannot create a file symlink here: {exc}")
    rejected(capsys, [*request, "--checkout", str(root)])


def test_same_record_evidence_gives_the_same_item_decisions(checkout, monkeypatch):
    from inferrsi.knowledge.atomic.checkout import CheckoutRecords
    from inferrsi.knowledge.atomic.eligibility import evaluate
    from inferrsi.knowledge.atomic.read_contract import DECISION_PURPOSES

    root, _, _ = checkout
    installed, _, _ = prepare(monkeypatch)
    release = installed.records.decision_reader()._open().snapshot
    local = CheckoutRecords(root).decision_reader()._open().snapshot
    assert local.items.keys() == release.items.keys()
    for key in release.items:
        for target in (TARGET, dict(TARGET, engine_version="other"), {}):
            for purpose in DECISION_PURPOSES:
                for now in (NOW, END):
                    assert evaluate(local, key, target, purpose, now) == evaluate(
                        release, key, target, purpose, now,
                    )


def test_checkout_decisions_across_all_operations(checkout, capsys, tmp_path, monkeypatch):
    from inferrsi.knowledge.atomic import knowledge_operations

    monkeypatch.setattr(records, "_now", lambda: END)
    monkeypatch.setattr(knowledge_operations, "_now", lambda: END)
    root, request, basis = checkout
    opts = [*request[2:], "--checkout", str(root)]
    assert main(["knowledge", "find", "cache", *opts, "--limit", "1"]) == 0
    hit, = json.loads(capsys.readouterr().out)["items"]
    assert main(["knowledge", *hit["read_args"]]) == 0
    direct = json.loads(capsys.readouterr().out)
    view = stable_json(direct["decision_view"])
    receipt = direct["decision_receipt"]
    ref = receipt["binding"]["ref"]
    name = ref.removeprefix("package:")
    for argv in (
        ["knowledge", "read", name, "--metadata"], ["knowledge", "show", name],
        ["knowledge", "find", "--records"], ["knowledge", "list", "--explain"],
        ["knowledge", "read", ref, "--format", "markdown"], ["context", "--id", ref],
    ):
        assert main([*argv, *opts]) == 0
        text = capsys.readouterr().out
        assert "15.80%" not in text and "Unselected raw source" not in text
        assert view in text.encode() and stable_json(receipt) in text.encode()
        assert '"knowledge_source":"checkout"' in text
    assert main(["knowledge", "find", "--catalog", "cache", *opts]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["knowledge_source"] == "checkout" and "15.80%" not in repr(prepared)
    assert main(["catalog-select", "cache", *opts]) == 0
    legacy = json.loads(capsys.readouterr().out)
    assert prepared["snapshot_id"] == legacy["snapshot_id"]
    assert prepared["prompt"] == legacy["prompt"]
    selection = tmp_path / "picks.json"
    selection.write_bytes(stable_json({
        "snapshot_id": prepared["snapshot_id"],
        "selections": [{"ref": ref, "questions": [], "reason": "layout", "layer": "L1"}],
    }))
    complete = ["knowledge", "read", "--catalog", "cache", "--selection", str(selection)]
    for argv in (
        ["knowledge", "read", "--id", ref, "--json"], ["collect", "--id", ref], complete,
        ["catalog-select", "cache", "--selection", str(selection)],
    ):
        assert main([*argv, *opts]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["knowledge_source"] == "checkout"
        context, = result["contexts"]
        assert context["content"].encode() == view
        assert context["decision_receipt"] == {**receipt, "max_bytes": 65536}
        assert main([*argv, *opts, "--context-bytes", "1"]) == 0
        assert not json.loads(capsys.readouterr().out)["contexts"]
    modern, old = tmp_path / "context.md", tmp_path / "old.md"
    assert main(["context", "--id", ref, "--output", str(old), *opts]) == 0
    assert main(["knowledge", "read", ref, "--format", "markdown",
                 "--output", str(modern), *opts]) == 0
    assert view in modern.read_bytes() == old.read_bytes()
    capsys.readouterr()
    basis.write_bytes(basis.read_bytes() + b"\n")
    rejected(capsys, [*complete, *opts])


def test_catalog_budget_counts_source_before_deciding_to_fall_back(checkout, capsys, monkeypatch):
    monkeypatch.setattr("inferrsi.apps.workflows.catalog_selection.perf_counter", lambda: 0.0)
    root, request, _ = checkout
    # Keep the serialized budget at five digits while varying it by one token.
    reserved = 50000
    options = [*request[2:], "--checkout", str(root), "--reserved-tokens", str(reserved)]

    def prepare(prefix, budget):
        assert main([*prefix, "cache", *options, "--token-budget", str(budget)]) == 0
        raw = capsys.readouterr().out.rstrip("\n").encode("utf-8")
        return json.loads(raw), len(raw)

    modern = ["knowledge", "find", "--catalog"]
    result, size = prepare(modern, 99999)
    assert result["knowledge_source"] == "checkout"
    assert result["accounting"]["input_bytes"] == result["accounting"]["input_tokens"] == size
    for prefix in (modern, ["catalog-select"]):
        exact, count = prepare(prefix, reserved + size)
        assert exact["status"] == "selection_required" and count == size
        short, _ = prepare(prefix, reserved + size - 1)
        assert short["status"] == "fallback" and short["model_calls"] == 0


def test_catalog_fallback_pins_the_checkout(checkout, capsys, monkeypatch, tmp_path):
    root, request, basis = checkout
    argv = ["knowledge", "find", "--catalog", "cache", *request[2:],
            "--checkout", str(root), "--token-budget", "1"]
    assert main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "fallback" and result["model_calls"] == 0
    hit = result["fallback"]["items"][0]
    monkeypatch.chdir(tmp_path)
    assert main(hit["read_args"]) == 0
    assert json.loads(capsys.readouterr().out)["decision_receipt"] == hit["decision_receipt"]
    basis.write_bytes(basis.read_bytes() + b"\n")
    rejected(capsys, hit["read_args"])


def test_catalog_checkout_explains_mixed_sources(checkout, capsys):
    root, request, _ = checkout
    for prefix in (["knowledge", "find", "--catalog"], ["catalog-select"]):
        for other in ("--skill-root", "--store"):
            error = rejected(capsys, [*prefix, "cache", *request[2:], "--checkout", str(root),
                                      other, "."])
            assert other in error and "cannot be combined" in error


def test_checkout_cannot_be_mixed_or_silently_ignored(checkout, capsys):
    root, _, _ = checkout
    for argv in (
        ["find", "--records"], ["read", "id", "--metadata"],
        ["find", "--catalog", "q"], ["read", "--id", "id"], ["read", "id", "--format", "markdown"],
        ["read", "--id", "id", "--purpose", "action", "--store", "."],
        ["find", "--catalog", "q", "--purpose", "action", "--installed-library"],
        ["read", "--id", "id", "--purpose", "action", "--archive", ".", "--capture-id", "capture"],
    ):
        rejected(capsys, ["knowledge", *argv, "--checkout", str(root)])
