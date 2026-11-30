import json
import runpy
import sys
from pathlib import Path

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli import atomic_knowledge
from inferrsi.knowledge import knowledge_find
from inferrsi.knowledge.atomic_generation import SEAL, digest
from inferrsi.knowledge.atomic_reader import AtomicReader
from inferrsi.knowledge.knowledge_operations import _json
from tests.knowledge.test_atomic_generation import build_release, file_bytes, make_author_root
from tests.knowledge.test_atomic_reader import allow

DEFAULT_COLLECT = ["collect", "--limit", "1", "--json"]
DEFAULT_FIND = ["find", "analysis-example", "--limit", "1", "--json"]


@pytest.fixture
def bundled(tmp_path, monkeypatch):
    target = tmp_path / "_atomic"
    generation = build_release(make_author_root(tmp_path), target, permits=allow)
    monkeypatch.delenv("INFERRSI_KNOWLEDGE_GENERATION", raising=False)
    monkeypatch.setattr(
        atomic_knowledge, "__file__", str(tmp_path / "apps/cli/atomic_knowledge.py"),
    )

    def legacy_reader(*_args, **_kwargs):
        pytest.fail("Installed defaults must never fall back to the legacy Knowledge reader")

    monkeypatch.setattr(cli, "_knowledge_reader", legacy_reader)
    return target, generation, digest((target / SEAL).read_bytes())


@pytest.fixture(params=["host", "standalone"])
def installed_selection(request, bundled, monkeypatch):
    target, generation, seal = bundled
    if request.param == "standalone":
        monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)
        seal = None
    return target, generation, seal


def test_collect_and_next_read_share_one_installed_generation(installed_selection, capsys):
    target, generation, seal = installed_selection
    before = file_bytes(target)

    assert cli.main(DEFAULT_COLLECT, bundled_seal=seal) == 0
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    [item] = result["items"]
    assert result["knowledge_generation"] == item["knowledge_generation"] == generation
    assert result["retrieval"]["request"]["sources"] == ["installed"]
    assert result["retrieval"]["request"]["knowledge_generation"] == generation
    assert result["material_bytes"] == len(_json(item))
    assert item["receipt"]["status"] == "delivered"
    [source] = item["receipt"]["delivered"]
    assert source["source_range_verification"] == "declared"
    assert source["source_sha256"]
    assert "content" not in item

    assert cli.main(item["read_args"], bundled_seal=seal) == 0
    read = json.loads(capsys.readouterr().out)
    assert (read["ref"], read["revision"], read["knowledge_generation"]) == (
        item["ref"], item["revision"], generation,
    )
    assert read["receipt"] == item["receipt"]
    assert read["bodies"] == [{"text": "See [criteria](references/criteria.md).\n"}]
    assert file_bytes(target) == before


def test_host_discovery_prefers_its_verified_seal_to_an_inherited_pin(bundled, monkeypatch, capsys):
    _, generation, seal = bundled
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", "sha256:" + "0" * 64)

    for args in (DEFAULT_FIND, DEFAULT_COLLECT):
        assert cli.main(args, bundled_seal=seal) == 0
        result = json.loads(capsys.readouterr().out)
        [item] = result["items"]
        assert result["knowledge_generation"] == item["knowledge_generation"] == generation
        read_args = item["read_args"]
        assert cli.main(read_args, bundled_seal=seal) == 0
        read = json.loads(capsys.readouterr().out)
        assert read["status"] == "delivered"
        assert (read["ref"], read["revision"], read["knowledge_generation"]) == (
            read_args[1],
            read_args[3],
            generation,
        )


def test_host_find_and_returned_reads_share_the_bundled_generation(bundled, monkeypatch, capsys):
    target, generation, seal = bundled
    before = file_bytes(target)
    launcher = [sys.executable, "-X", "utf8", str(target.parent / "plugin launcher.py")]
    monkeypatch.setenv("INFERRSI_LAUNCHER", json.dumps(launcher))

    def unexpected_source(*_args, **_kwargs):
        pytest.fail("The default host Find and exact Reads must use the bundled generation")

    monkeypatch.setattr(knowledge_find, "load_corpus", unexpected_source)
    monkeypatch.setattr(cli, "_channels", unexpected_source)

    assert cli.main(DEFAULT_FIND, bundled_seal=seal) == 0
    result = json.loads(capsys.readouterr().out)
    [item] = result["items"]
    assert result["knowledge_generation"] == item["knowledge_generation"] == generation
    assert item["source_location"] == "installed"
    read_args = item["read_args"]
    assert read_args[:3] == ["read", "package:entry-analysis-example", "--revision"]
    assert read_args[-2:] == ["--layer", "L0"]

    assert cli.main([*DEFAULT_FIND, "--decision-cards"], bundled_seal=seal) == 0
    [card_item] = json.loads(capsys.readouterr().out)["items"]
    for locator, layer in ((item, "L0"), (card_item["decision_card"], "L1")):
        assert locator["open_argv"] == [*launcher, *locator["read_args"]]
        assert cli.main(locator["open_argv"][len(launcher):], bundled_seal=seal) == 0
        read = json.loads(capsys.readouterr().out)
        assert (read["ref"], read["revision"], read["knowledge_generation"]) == (
            read_args[1], read_args[3], generation,
        )
        assert read["status"] == "delivered" and read["receipt"]["selection"]["layer"] == layer

    assert cli.main(read_args[:-2], bundled_seal=seal) == 0
    exact = json.loads(capsys.readouterr().out)
    assert exact["knowledge_generation"] == generation and exact["status"] == "delivered"
    assert exact["receipt"]["selection"]["layer"] == "L0"
    assert file_bytes(target) == before


def test_host_find_keeps_an_explicit_checkout_source(bundled, tmp_path, monkeypatch, capsys):
    _, _, seal = bundled
    checkout = tmp_path / "checkout"

    def load_selected(skill_root, *, kinds, searchspace_index):
        assert skill_root == checkout
        assert kinds == ("case", "skill", "record") and searchspace_index is None
        return knowledge_find.Corpus(())

    monkeypatch.setattr(knowledge_find, "load_corpus", load_selected)
    assert cli.main([*DEFAULT_FIND, "--skill-root", str(checkout), "--no-external"],
                    bundled_seal=seal) == 0
    result = json.loads(capsys.readouterr().out)
    assert "knowledge_generation" not in result and not result["items"]


def test_inventory_limits_and_exact_revisions_use_the_installed_source(installed_selection, capsys):
    _, generation, seal = installed_selection
    assert cli.main(DEFAULT_COLLECT, bundled_seal=seal) == 0
    result = json.loads(capsys.readouterr().out)
    [item] = result["items"]
    ref, revision = item["ref"], item["revision"]
    budget = len(_json(item))

    assert cli.main(
        [*DEFAULT_COLLECT, "--id", ref, "--revision", f"{ref}={revision}",
         "--max-bytes", str(budget)], bundled_seal=seal,
    ) == 0
    exact = json.loads(capsys.readouterr().out)
    assert exact["items"] == [item]
    assert exact["material_bytes"] == budget

    for extra, reason in (
        (["--max-bytes", str(budget - 1)], "output_limit"),
        (["--revision", f"{ref}=sha256:{'0' * 64}"], "unavailable_revision"),
    ):
        assert cli.main([*DEFAULT_COLLECT, "--id", ref, *extra], bundled_seal=seal) == 0
        empty = json.loads(capsys.readouterr().out)
        assert empty["knowledge_generation"] == generation
        assert empty["no_match"] and empty["items"] == [] and empty["material_bytes"] == 0
        assert empty["omissions"] == [{"id": ref, "reason": reason}]


def test_installed_collect_obeys_reader_authorization(installed_selection, monkeypatch, capsys):
    _, _, seal = installed_selection
    ref = "package:entry-analysis-example"
    original = AtomicReader.__init__

    def scoped_reader(reader, source, *, permits):
        original(reader, source, permits=lambda pin, operation: (
            pin.ref != ref and permits(pin, operation)
        ))

    monkeypatch.setattr(AtomicReader, "__init__", scoped_reader)
    assert cli.main([*DEFAULT_COLLECT, "--id", ref], bundled_seal=seal) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["no_match"] and not result["items"]
    assert result["omissions"] == [{"id": ref, "reason": "permission_denied"}]


@pytest.mark.parametrize("problem", ["missing", "empty", "different-seal", "changed-payload"])
def test_unavailable_host_generation_fails_closed(bundled, problem, capsys):
    target, _, seal = bundled
    seal_path = target / SEAL
    if problem == "missing":
        seal_path.unlink()
    elif problem == "empty":
        seal_path.write_bytes(b"")
    elif problem == "different-seal":
        seal_path.write_bytes(seal_path.read_bytes() + b"\n")
    else:
        payload = target / "skills/task-day-0/SKILL.md"
        payload.write_bytes(payload.read_bytes() + b"\n")

    for arguments in (DEFAULT_COLLECT, DEFAULT_FIND):
        with pytest.raises(SystemExit) as rejected:
            cli.main(arguments, bundled_seal=seal)
        assert rejected.value.code == 2
        output = capsys.readouterr()
        assert not output.out and "Cannot open bundled Knowledge generation" in output.err


@pytest.mark.parametrize(("problem", "diagnostic"), [
    ("empty-selector", "requires a full SHA-256 generation"),
    ("stale-selector", "Requested generation is unavailable"),
    ("missing-seal", Path(SEAL).name),
    ("changed-payload", "differ from the sealed generation"),
])
def test_unavailable_standalone_generation_fails_closed(
    bundled, problem, diagnostic, monkeypatch, capsys,
):
    target, generation, _ = bundled
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)
    assert cli.main(DEFAULT_COLLECT) == 0
    [item] = json.loads(capsys.readouterr().out)["items"]
    if problem == "empty-selector":
        generation = ""
    elif problem == "stale-selector":
        generation = f"sha256:{'0' * 64}"
    elif problem == "missing-seal":
        (target / SEAL).unlink()
    else:
        payload = target / "skills/task-day-0/SKILL.md"
        payload.write_bytes(payload.read_bytes() + b"\n")
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)

    for arguments in (DEFAULT_COLLECT, item["read_args"]):
        with pytest.raises(SystemExit) as rejected:
            cli.main(arguments)
        assert rejected.value.code == 2
        output = capsys.readouterr()
        assert not output.out and diagnostic in output.err


def test_host_manifest_preserves_the_legacy_default_until_cutover():
    project = Path(__file__).resolve().parents[2]
    launcher = project / "plugins/inferrsi/skills/inferrsi/scripts/inferrsi.py"
    source = runpy.run_path(str(launcher))["_bundled_knowledge_seal"]
    staged = {"inferrsi/_atomic/" + SEAL: "seal-digest"}
    legacy = {"inferrsi/knowledge/data/skill_library/records/record.json": "old-digest"}

    assert source(staged) == "seal-digest"
    assert source(legacy) is None
    assert source({**staged, **legacy}) is None
    with pytest.raises(ValueError, match="missing its bundled Knowledge generation seal"):
        source({"inferrsi/_atomic/skills/task-day-0/SKILL.md": "payload-digest"})
