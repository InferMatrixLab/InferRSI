import json
import sys
from pathlib import Path

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli.atomic_knowledge import bundled_knowledge_seal
from inferrsi.apps.workflows import catalog_selection
from inferrsi.knowledge import atomic_generation, knowledge_find
from inferrsi.knowledge.atomic import catalog as atomic_catalog
from inferrsi.knowledge.atomic_generation import SEAL, digest
from inferrsi.knowledge.atomic_reader import AtomicReader
from inferrsi.knowledge.knowledge_operations import KnowledgeReader, _json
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
        atomic_generation, "__file__", str(tmp_path / "knowledge/atomic/generation.py"),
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


def test_catalog_defaults_use_installed_discovery(installed_selection, monkeypatch, capsys):
    _, generation, seal = installed_selection
    args = ["catalog-select", "analysis-example", "--token-budget", "262144"]
    assert cli.main(args, bundled_seal=seal) == 0
    installed = json.loads(capsys.readouterr().out)

    def legacy_reader(*_args, **_kwargs):
        pytest.fail("Apps must use the installed catalog for its default source")

    monkeypatch.setattr(atomic_catalog, "KnowledgeStore", legacy_reader)
    monkeypatch.setenv("INFERRSI_KNOWLEDGE_GENERATION", generation)
    prepared = catalog_selection.prepare_catalog_selection(
        None, "analysis-example", token_budget=262144,
    )
    assert prepared["status"] == installed["status"] == "selection_required"
    assert prepared["model_calls"] == installed["model_calls"] == 0
    assert prepared["snapshot_id"] == installed["snapshot_id"]
    catalog = prepared["prompt"]["catalog"]
    assert catalog == installed["prompt"]["catalog"]
    assert catalog["scope"]["sources"] == ["installed"]
    assert catalog["scope"]["knowledge_generation"] == generation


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
    from inferrsi.knowledge import catalog

    _, _, seal = bundled
    checkout = tmp_path / "checkout"
    frontmatter = checkout / "analysis-example/SKILL.md"
    frontmatter.parent.mkdir(parents=True)
    frontmatter.write_text(
        "---\nname: analysis-example\ndescription: Analysis example\n---\n\nAnalysis example.\n",
        encoding="utf-8",
    )

    def unexpected_package(*_args, **_kwargs):
        pytest.fail("An explicitly selected checkout needs no bundled legacy catalog")

    monkeypatch.setattr(cli, "_knowledge_reader",
                        lambda args: KnowledgeReader(skill_root=args.skill_root))
    monkeypatch.setattr(catalog, "knowledge_records", unexpected_package)
    assert cli.main([*DEFAULT_FIND, "--skill-root", str(checkout), "--no-external"],
                    bundled_seal=seal) == 0
    result = json.loads(capsys.readouterr().out)
    assert "knowledge_generation" not in result
    [item] = result["items"]
    assert item["read_args"][:2] == ["read", "checkout:analysis-example"]


@pytest.mark.parametrize("catalog_args, source", [
    ([], None),
    ([], "mindie-agent"),
    (["--repo-type", "inferrsi"], "mindie-agent"),
])
def test_host_find_combines_its_bundled_catalog_with_selected_live_channels(
    bundled, monkeypatch, capsys, catalog_args, source,
):
    _, generation, seal = bundled
    channels = []
    monkeypatch.setattr(cli, "_channels", lambda **options: channels.append(options))
    args = [*DEFAULT_FIND, "--backend", "ascend", *catalog_args]
    if source:
        args.extend(["--external-source", source])
    assert cli.main([*args, "--no-external"], bundled_seal=seal) == 0
    local = json.loads(capsys.readouterr().out)
    assert channels == []
    assert cli.main(args, bundled_seal=seal) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["knowledge_generation"] == local["knowledge_generation"] == generation
    assert found["items"] == local["items"]
    assert channels == [{"source": source, "standalone_find": True}]
    if not catalog_args:
        [hit] = found["items"]
        assert cli.main(hit["read_args"], bundled_seal=seal) == 0
        read = json.loads(capsys.readouterr().out)
        assert read["status"] == "delivered"
        assert (read["revision"], read["knowledge_generation"]) == (hit["read_args"][3], generation)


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
    staged = {"inferrsi/_atomic/" + SEAL: "seal-digest"}
    legacy = {"inferrsi/knowledge/data/skill_library/records/record.json": "old-digest"}

    assert bundled_knowledge_seal(staged) == "seal-digest"
    assert bundled_knowledge_seal(legacy) is None
    assert bundled_knowledge_seal({**staged, **legacy}) is None
    with pytest.raises(ValueError, match="missing its bundled Knowledge generation seal"):
        bundled_knowledge_seal({"inferrsi/_atomic/skills/task-day-0/SKILL.md": "payload-digest"})
