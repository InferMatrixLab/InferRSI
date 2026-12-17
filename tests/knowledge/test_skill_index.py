import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.cli.arguments import parser
from inferrsi.knowledge.catalog import list_knowledge, search_knowledge, skill_views
from inferrsi.knowledge.knowledge_find import load_corpus
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.skill_catalog import get_skill, skill_metadata, skill_records
from inferrsi.resources.repository_packs import REPO_TYPES, repository_pack
from tests.knowledge.pinned_library_fixtures import release_skill_index, stage_library_atom
from tests.knowledge.skill_inventory import freeze_skills, skill_owners
from tools.knowledge import build_skill_index as index_builder
from tools.knowledge.build_skill_index import (
    DESTINATION,
    LIBRARY,
    build_index,
    render_index,
    source_inputs,
)

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / LIBRARY
PUBLISHED_COMMON_MLX = {
    "audit-h3-metal-fasth3-semantics", "audit-h3-runtime-residency",
    "generation-cache-lifecycle", "lazy-evaluation-stream-lifetimes", "lithos-metal",
}


def test_pinned_release_registry_scopes_apple_skills(tmp_path):
    # Release staging uses a verified Git original, independently of the development index.
    registry = release_skill_index(PROJECT / "src/inferrsi/knowledge/atoms")
    author = tmp_path / "author"
    (author / "atoms").mkdir(parents=True)
    raw = stage_library_atom(registry, author, tmp_path / "sources")
    skills = json.loads(raw)["skills"]
    assert {skills[name]["backend"] for name in PUBLISHED_COMMON_MLX} == {"mlx"}
    for name in ("kernel-writing-guide", "model-sol-analysis"):
        assert skills[name]["backend"] == "common"


@pytest.mark.parametrize("backend", ["cuda", "ascend", "mlx", None])
def test_apple_skill_scope_preserves_published_ids_and_portable_guides(backend):
    # Check eligibility before ranking: a missing top-k hit alone doesn't prove exclusion.
    corpus = load_corpus(kinds=("skill",), backend=backend)
    names = {doc.identity for doc in corpus.documents}
    expected = PUBLISHED_COMMON_MLX if backend in (None, "mlx") else set()
    assert names & PUBLISHED_COMMON_MLX == expected
    portable = {"kernel-writing-guide", "model-sol-analysis"}
    assert portable <= names

    records = list_knowledge(repo="inferrsi", backend=backend, limit=sys.maxsize)
    ids = {record["id"]: record["backend"] for record in records}
    for name in PUBLISHED_COMMON_MLX | portable:
        published = "inferrsi.common.skills." + name.replace("-", "_")
        if name in names:
            assert ids[published] == ("mlx" if name in PUBLISHED_COMMON_MLX else "common")
        else:
            assert published not in ids


def test_index_cli_reports_unsupported_git_before_reading_objects(monkeypatch, capsys):
    def old_git(command, **kwargs):
        assert command == ["git", "--version"]
        return "git version 2.43.0\n"

    monkeypatch.setattr(subprocess, "check_output", old_git)
    monkeypatch.setattr(index_builder, "_git", lambda *args: pytest.fail("read before preflight"))
    with pytest.raises(SystemExit) as exit_info:
        index_builder.main(["--source-revision", "HEAD", "--check"])
    assert exit_info.value.code == 2
    message = capsys.readouterr().err
    assert "requires Git >= 2.45 for --no-lazy-fetch" in message
    assert "git version 2.43.0. Upgrade Git and retry." in message


def _physical(relative: str) -> Path:
    """Map a pinned input name to today's checkout location.

    After the K02 re-pin the recorded prefix agrees with ``LIBRARY``. The helper
    still strips the pinned prefix so a future split would keep working.
    """
    pinned = index_builder.PINNED_LIBRARY.as_posix()
    assert relative.startswith(pinned + "/"), relative
    return PROJECT / LIBRARY / relative[len(pinned) + 1:]


@pytest.fixture(scope="module")
def inventory():
    return freeze_skills(ROOT)


def test_complete_index_retains_metadata_states_and_unknown_license(inventory):
    records = search_knowledge(repo="inferrsi", limit=len(inventory) + 1)
    registry = {name: entry["registration"] for name, entry in inventory.items()}
    assert sorted(record["name"] for record in skill_records(ROOT)) == sorted(inventory)
    assert sorted(record["skill_metadata"]["name"] for record in records) == sorted(inventory)
    seed = (ROOT / "skill-index.json").read_bytes()
    if inventory.keys() != json.loads(seed)["skills"].keys():
        revision = subprocess.check_output(
            ["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True,
        ).strip()
    else:
        manifest = json.loads((PROJECT / DESTINATION / "_provenance.json").read_bytes())
        revision = manifest["source_revision"]
    for record in records:
        metadata = record["skill_metadata"]
        name = metadata["name"]
        assert metadata == skill_metadata(ROOT, name)
        assert record["checkout_ref"] == f"checkout:{name}"
        assert record["backend"] == registry[name]["backend"]
        namespace = "common" if name in PUBLISHED_COMMON_MLX else record["backend"]
        assert record["id"] == f"inferrsi.{namespace}.skills.{name.replace('-', '_')}"
        assert record["status"] == "imported"
        assert not record["verification"]["locally_verified"]
        assert record["index_type"] == "packaged-skill"
        assert record["skill_documents"] == {
            "original": f"data/skill_library/{registry[name]['path']}/SKILL.md",
        }
        assert record["sources"][0]["commit"] == revision
        assert set(record["source_files"]) == set(record["sources"][0]["paths"])
        directory = f"{LIBRARY.as_posix()}/{registry[name]['path']}"
        owner = inventory[name]["inputs"]["files"]
        assert record["source_files"] == {
            f"{LIBRARY.as_posix()}/skill-index.json": hashlib.sha256(seed).hexdigest(),
            **{f"{directory}/{path}": digest for path, digest in owner.items()},
        }
        assert metadata["status"] == "candidate"
    titles = {r["title"] for r in records}
    assert "ascend-operator-profiling" not in titles
    assert "npu-skill-factory" not in titles


def test_generated_index_matches_reviewed_sources_without_historical_git_objects(reviewed_library):
    records = list(skill_views(reviewed_library))
    revisions = {record["sources"][0]["commit"] for record in records}
    assert len(revisions) == 1
    snapshot = json.loads((PROJECT / DESTINATION / "_provenance.json").read_text(encoding="utf-8"))
    assert snapshot["source_revision"] in revisions
    # CI uses shallow checkouts. Compare the whole generated projection and its
    # text hashes without requiring the old source commit in the local object DB.
    recorded_hashes = {
        relative: digest
        for record in records for relative, digest in record["source_files"].items()
    }
    source_files = {}
    for relative in source_inputs(reviewed_library):
        data = _physical(relative).read_bytes()
        raw_hash = hashlib.sha256(data).hexdigest()
        # Byte-preserved upstream notices can contain canonical CRLF. Ordinary
        # text may instead have platform checkout newlines; match the recorded
        # blob hash before trying that existing LF equivalence.
        source_files[relative] = (
            raw_hash if raw_hash == recorded_hashes.get(relative)
            else hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        )
    generated = render_index(reviewed_library, revisions.pop(), source_files)
    destination = PROJECT / DESTINATION
    actual = {
        path.relative_to(destination).as_posix(): path.read_text(encoding="utf-8")
        for path in destination.rglob("*") if path.is_file()
    }
    assert actual == generated


def test_committed_source_hashes_preserve_binary_and_newline_bytes(tmp_path):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True
        ).stdout

    git("init")
    git("config", "core.autocrlf", "false")
    resources = {
        "empty.md": b"",
        "crlf.md": b"first\r\nsecond\r\n",
        "space in name.bin": b"\x00\nblob 12\n\xffno-final-newline",
    }
    for name, content in resources.items():
        (tmp_path / name).write_bytes(content)
    git("add", *resources)
    git(
        "-c", "user.name=Index test fixture", "-c", "user.email=index@example.invalid",
        "commit", "-s", "-m", "Create byte-exact sources",
    )
    hashes = index_builder._source_hashes(tmp_path, "HEAD", set(resources))
    assert hashes == {
        name: hashlib.sha256(git("show", f"HEAD:{name}")).hexdigest()
        for name in resources
    }
    assert hashes == {
        name: hashlib.sha256(content).hexdigest() for name, content in resources.items()
    }


def test_replacement_refs_cannot_rewrite_indexed_source_bytes(tmp_path):
    # refs/replace/* leaves rev-parse alone but changes what cat-file returns,
    # so the pinned revision must be read with the hardened Git invocation.
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True
        ).stdout

    git("init")
    (tmp_path / "source.md").write_bytes(b"original bytes\n")
    git("add", "source.md")
    git(
        "-c", "user.name=Index test fixture", "-c", "user.email=index@example.invalid",
        "commit", "-s", "-m", "Original",
    )
    original = git("rev-parse", "HEAD").strip()
    (tmp_path / "source.md").write_bytes(b"replacement bytes\n")
    git("add", "source.md")
    git(
        "-c", "user.name=Index test fixture", "-c", "user.email=index@example.invalid",
        "commit", "-s", "-m", "Replacement",
    )
    git("replace", original, git("rev-parse", "HEAD").strip())
    hashes = index_builder._source_hashes(tmp_path, original, {"source.md"})
    assert hashes == {"source.md": hashlib.sha256(b"original bytes\n").hexdigest()}


def test_index_checks_drift_and_rejects_changed_or_added_source_inputs(tmp_path, monkeypatch):
    # A tiny committed source fixture proves a stale revision cannot attribute
    # uncommitted instructions or newly introduced metadata to old Git bytes.
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init")
    # The fixture holds its corpus at the recorded location, where the physical
    # root and the pinned prefix are the same. The repository itself separates
    # them only because K02 moved the files after their pinned revision.
    fixture_library = index_builder.PINNED_LIBRARY
    library = tmp_path / fixture_library
    root = library / "methods" / "example"
    root.mkdir(parents=True)
    (library / "skill-index.json").write_text(json.dumps({
        "schema_version": 1,
        "skills": {"example": {"path": "methods/example", "backend": "common"}},
    }), encoding="utf-8")
    source = "---\nname: example\ndescription: A source fixture\n---\nOriginal body\n"
    (root / "SKILL.md").write_text(source, encoding="utf-8")
    git("add", fixture_library.as_posix())
    git(
        "-c", "user.name=Index test fixture", "-c", "user.email=index@example.invalid",
        "commit", "-s", "-m", "Create test source",
    )
    monkeypatch.setattr(index_builder, "PROJECT", tmp_path)
    monkeypatch.setattr(index_builder, "LIBRARY", fixture_library)
    cache = root / "scripts" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "helper.cpython-311.pyc").write_bytes(b"local interpreter cache")
    assert get_skill(library, "example")["resources"] == []
    assert index_builder.main(["--source-revision", "HEAD"]) == 0
    assert index_builder.main(["--source-revision", "HEAD", "--check"]) == 0
    extra_source = cache / "notes.md"
    extra_source.write_text("Untracked skill resource", encoding="utf-8")
    assert get_skill(library, "example")["resources"] == ["scripts/__pycache__/notes.md"]
    with pytest.raises(ValueError, match="input paths differ"):
        build_index(tmp_path, "HEAD")
    extra_source.unlink()
    assert index_builder.main(["--source-revision", "HEAD", "--check"]) == 0
    generated = tmp_path / DESTINATION / "inputs.json"
    generated.write_text("changed projection", encoding="utf-8")
    assert index_builder.main(["--source-revision", "HEAD", "--check"]) == 1
    assert generated.read_text(encoding="utf-8") == "changed projection"
    assert index_builder.main(["--source-revision", "HEAD"]) == 0
    extra = tmp_path / DESTINATION / "obsolete.json"
    extra.write_text("{}", encoding="utf-8")
    assert index_builder.main(["--source-revision", "HEAD", "--check"]) == 1
    assert extra.is_file()
    (root / "SKILL.md").write_text(source + "Changed body\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs differ"):
        build_index(tmp_path, "HEAD")
    (root / "SKILL.md").write_text(source, encoding="utf-8")
    (root / "references").mkdir()
    (root / "references/notes.md").write_text("New resource", encoding="utf-8")
    with pytest.raises(ValueError, match="input paths differ"):
        build_index(tmp_path, "HEAD")
    (root / "references/notes.md").unlink()
    (root / "metadata.json").write_text('{"status": "candidate"}', encoding="utf-8")
    with pytest.raises(ValueError, match="input paths differ"):
        build_index(tmp_path, "HEAD")


def test_repinned_corpus_accepts_a_new_source_revision_at_the_checkout_path(tmp_path, monkeypatch):
    # After the explicit re-pin, the recorded prefix and the checkout path agree,
    # so a new committed source revision regenerates records under that path.
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    def commit(message):
        git("-c", "user.name=Index test fixture", "-c", "user.email=index@example.invalid",
            "commit", "-s", "-m", message)

    git("init")
    git("config", "core.autocrlf", "false")
    assert index_builder.PINNED_LIBRARY == LIBRARY
    root = tmp_path / LIBRARY / "methods" / "example"
    root.mkdir(parents=True)
    (tmp_path / LIBRARY / "skill-index.json").write_text(json.dumps({
        "schema_version": 1,
        "skills": {"example": {"path": "methods/example", "backend": "common"}},
    }), encoding="utf-8", newline="\n")
    original = "---\nname: example\ndescription: A source fixture\n---\nOriginal body\n"
    (root / "SKILL.md").write_text(original, encoding="utf-8", newline="\n")
    git("add", LIBRARY.as_posix())
    commit("Create test source")
    monkeypatch.setattr(index_builder, "PROJECT", tmp_path)
    monkeypatch.setattr(index_builder, "LIBRARY", LIBRARY)

    first = build_index(tmp_path, "HEAD")
    record = json.loads(first["inputs.json"])["example"]
    assert set(record["files"]) == {"SKILL.md"}
    assert record["files"]["SKILL.md"] == hashlib.sha256(original.encode("utf-8")).hexdigest()

    changed = original + "Changed body\n"
    (root / "SKILL.md").write_text(changed, encoding="utf-8", newline="\n")
    git("add", LIBRARY.as_posix())
    commit("Edit the skill")
    second = build_index(tmp_path, "HEAD")
    updated = json.loads(second["inputs.json"])["example"]
    assert updated["files"]["SKILL.md"] == hashlib.sha256(changed.encode("utf-8")).hexdigest()
    assert updated["files"]["SKILL.md"] != record["files"]["SKILL.md"]


def test_package_index_and_checkout_skill_have_distinct_read_boundaries():
    reader = KnowledgeReader(skill_root=ROOT)
    identity = "inferrsi.common.skills.claim_contract"
    bundle = reader.read(identity)
    assert "record.json" in bundle.content
    assert "data/skill_library/workflows/governance/claim-contract/SKILL.md" in bundle.content
    assert bundle.dependencies
    assert bundle.metadata["kind"] == "knowledge"
    # The sidecar now declares an origin, so the package record stops falling
    # back to unknown; the checkout read still resolves the skill itself.
    assert bundle.metadata["origin"] == ["first-party"]
    assert reader.resolve(identity) == f"package:{identity}"
    assert reader.resolve("claim-contract") == "checkout:claim-contract"
    assert reader.read("claim-contract").metadata["kind"] == "skill"
    owners = skill_owners(ROOT)
    collected = reader.collect(
        repo="inferrsi", kind="knowledge", limit=len(owners) + 1, material=True,
    )
    assert sorted(item["title"] for item in collected["items"]) == sorted(owners)
    assert not collected["collisions"] and not collected["omissions"]
    assert all(item["authority"] == "package" for item in collected["items"])
    assert all("record.json" in item["resources"] for item in collected["items"])
    assert all(len(item["resources"]) > 1 for item in collected["items"])
    assert reader.collect(repo="inferrsi", kind="skill")["no_match"]


def test_index_cli_search_show_context_and_execution_boundary(capsys):
    assert main([
        "knowledge", "list", "--repo-type", "inferrsi", "--json",
    ]) == 0
    records = json.loads(capsys.readouterr().out)
    assert records and all(record["repo"] == "inferrsi" for record in records)
    identity = "inferrsi.ascend.skills.ascend_performance_analysis"
    assert main(["knowledge", "show", identity]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["skill_metadata"]["name"] == "ascend-performance-analysis"
    assert main(["context", "--id", "package:" + identity]) == 0
    context = capsys.readouterr().out
    assert identity in context and "not the original skill" in context
    assert "locally_verified\": false" in context
    assert "inferrsi" not in REPO_TYPES
    with pytest.raises(ValueError, match="Unknown repository type"):
        repository_pack("inferrsi")
    with pytest.raises(SystemExit):
        parser().parse_args(["doctor", "--repo-type", "inferrsi"])


def test_hardware_filters_include_only_matching_and_shared_skills(inventory):
    owners = {name: item["registration"]["backend"] for name, item in inventory.items()}
    assert owners["torch-npu"] == owners["vllm-ascend"] == "ascend"
    assert owners["audit-afd-p2p-exchanges"] == owners["audit-flare-session-lifecycle"] == "cuda"
    assert owners["vllm-musa"] == "musa"
    shared = {name for name, backend in owners.items() if backend == "common"}
    for backend in ("ascend", "cuda", "musa", "cpu"):
        specific = {name for name, scope in owners.items() if scope == backend}
        records = search_knowledge(repo="inferrsi", backend=backend, limit=len(owners) + 1)
        assert sorted(row["title"] for row in records) == sorted(shared | specific)
        for row in records:
            assert row["backend"] == ("common" if row["title"] in shared else backend)
    assert not (PROJECT / "skills").exists()
