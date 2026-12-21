import json
import os
import re
import shutil
from pathlib import Path

import pytest

from inferrsi.knowledge.atomic.generation import filesystem_root
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.skill_catalog import (
    skill_directories,
    skill_directory,
    skill_metadata,
    skill_records,
    skill_reference,
)
from tests.knowledge.skill_inventory import skill_owners

ROOT = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"


def test_local_profiles_preserve_core_and_structured_ownership():
    records = skill_records(ROOT)
    normalized = []
    for record in records:
        directory = skill_directory(ROOT, record["name"])
        assert not (directory / "metadata.json").exists()
        metadata = skill_metadata(ROOT, record["name"])
        if metadata.get("profile") != "local-skill-v1":
            continue
        normalized.append(record["name"])
        assert metadata["name"] == record["name"] and metadata["description"]
        assert metadata["status"] == record["status"]
        assert metadata["kind"] == "skill"
        for readset in metadata["provenance_readsets"]:
            assert (directory / readset).is_file()
    # Only the pre-profile owners may omit the local profile.
    legacy = {
        "audit-fixed-workload-claim", "dwarfstar", "husky", "lily", "local-dream",
        "mistral-rs", "mlc-llm", "mlx-swift-lm", "project-maya", "splash", "vllm-metal",
    }
    assert sorted(normalized + list(legacy)) == sorted(skill_owners(ROOT))


def test_local_profiles_omit_fields_that_equal_reader_defaults():
    # Readers default absent sources/references to [] and applicability to {};
    # a stored empty or placeholder value would only repeat that default.
    placeholder = {"scope": "See procedure prerequisites and counter-signals"}
    for record in skill_records(ROOT):
        directory = skill_directory(ROOT, record["name"])
        assert not (directory / "metadata.json").exists()
        metadata = skill_metadata(ROOT, record["name"])
        assert metadata.get("sources") != [], record["name"]
        assert metadata.get("references") != [], record["name"]
        assert metadata.get("applicability") != placeholder, record["name"]


def _case_records():
    for directory in skill_directories(ROOT).values():
        for path in sorted(directory.glob("cases/*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("kind") == "case":
                yield path, record


def test_case_documents_cite_their_record_without_copying_digests():
    cases = list(_case_records())
    assert len(cases) == 9
    for path, record in cases:
        body = (path.parent / record["content"]).read_text(encoding="utf-8")
        # The JSON record is the single home for source identities and digests;
        # pinned source URLs stay in the prose as citations.
        assert f"]({path.name})" in body, path.name
        prose = re.sub(r"https://\S+", "", body)
        assert not re.search(r"\b(?:[0-9a-f]{40}|[0-9a-f]{64})\b", prose), path.name
        for source in record["sources"]:
            for key in ("url", "evidence_url", "issue"):
                if key in source:
                    assert source[key] in body, (path.name, key)


def test_case_document_links_resolve_inside_the_delivered_bundle():
    reader = KnowledgeReader(skill_root=ROOT)
    for path, record in _case_records():
        bundle = reader.read(record["id"])
        body = bundle.content[bundle.metadata["entrypoint"]].decode("utf-8")
        links = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", body)
        local = [link for link in links if "://" not in link]
        assert path.name in local, path.name
        for link in local:
            data = reader.resource(record["id"], link, revision=bundle.revision)
            assert data == (path.parent / link).read_bytes(), (path.name, link)


def test_epd_case_closure_identity_and_revision(tmp_path):
    casebook = "inference-optimization-casebook"
    source = skill_directory(ROOT, casebook) / "cases"
    case_body = skill_reference(ROOT, casebook, "cases/epd-cold-provisioning.md")
    assert case_body == source / "epd-cold-provisioning.md"
    owner = tmp_path / "owner"
    cases = owner / "cases"
    cases.mkdir(parents=True)
    (owner / "SKILL.md").write_text(
        "---\nname: owner\ndescription: Test owner\n---\n", encoding="utf-8"
    )
    for name in ("epd-cold-provisioning.md", "epd-cold-provisioning.json"):
        shutil.copyfile(source / name, cases / name)
    reader = KnowledgeReader(skill_root=tmp_path)
    identity = "case.epd-cold-provisioning"
    original = reader.read(identity)
    record_path = cases / "epd-cold-provisioning.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert original.metadata["id"] == identity
    assert original.metadata["sources"] == [
        {**source, "revision_precision": "full"} for source in record["sources"]
    ]
    assert original.content["epd-cold-provisioning.json"] == record_path.read_bytes()
    assert original.content["case.json"] == record_path.read_bytes()
    content_path = cases / record["content"]
    content_path.write_bytes(content_path.read_bytes() + b"\n")
    assert reader.read(identity).revision != original.revision
    with pytest.raises(ValueError):
        reader.resource(identity, record_path.name, revision=original.revision)
    record_path.unlink()
    # Keep the authority record discoverable, while removing its declared copy.
    authority = cases / "authority.json"
    authority.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing case resource"):
        reader.read(identity)


def test_contradictory_legacy_metadata_fails(tmp_path):
    directory = tmp_path / "selected"
    directory.mkdir()
    (directory / "SKILL.md").write_text(
        "---\nname: selected\ndescription: test\nstatus: candidate\n---\nProcedure\n"
    )
    (directory / "metadata.json").write_text('{"status":"active"}')
    with pytest.raises(ValueError, match="Conflicting.*status"):
        skill_records(tmp_path)


def test_two_real_consumers_resolve_one_authoritative_case():
    def read_case(owner):
        directory = skill_directory(ROOT, owner)
        case = skill_directory(ROOT, "inference-optimization-casebook") / "cases"
        relative = os.path.relpath(case / "admission-drain-occupancy.md", directory)
        reference = Path(relative).as_posix()
        expected = skill_reference(ROOT, owner, reference)
        if os.name == "nt":
            extended = skill_reference(filesystem_root(ROOT), owner, reference)
            assert extended == filesystem_root(expected)
        return expected

    first = read_case("inference-benchmark-design")
    second = read_case("dense-performance-evidence")
    assert first == second
    assert "## Observation" in first.read_text(encoding="utf-8")
    assert "## Interpretation" in first.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Undeclared"):
        skill_reference(ROOT, "inference-benchmark-design", "../../README.md")


@pytest.mark.parametrize("reference", ["../../outside.md", "missing.md"])
def test_declared_reference_escape_and_missing_dependency_fail(tmp_path, reference):
    directory = tmp_path / "selected"
    directory.mkdir()
    (directory / "SKILL.md").write_text("---\nname: selected\ndescription: test\n---\n")
    (directory / "metadata.json").write_text(json.dumps({"references": [reference]}))
    with pytest.raises(ValueError, match="inside|Missing"):
        skill_reference(tmp_path, "selected", reference)


@pytest.mark.skipif(os.name != "nt", reason="Windows extended paths")
def test_extended_parent_fallback_cannot_leave_then_reenter_library(tmp_path):
    root = tmp_path / "library"
    owner = root / "selected"
    owner.mkdir(parents=True)
    (owner / "SKILL.md").write_text("---\nname: selected\ndescription: test\n---\n")
    valid = "../shared.md"
    reentry = "../../library/shared.md"
    (root / "shared.md").write_text("shared")
    (owner / "metadata.json").write_text(json.dumps({"references": [valid, reentry]}))
    extended = filesystem_root(root)
    assert skill_reference(extended, "selected", valid) == extended / "shared.md"
    if ".." in (extended / "selected" / reentry).resolve().parts:
        with pytest.raises(ValueError, match="inside"):
            skill_reference(extended, "selected", reentry)


@pytest.mark.parametrize("references", ["private-notes.md", None, ["notes.md", 3], {"notes.md": 1}])
def test_malformed_references_fail_listing_and_resolution(tmp_path, references):
    # Regression: references that is not a string list is rejected by both
    # listing and reference resolution.
    directory = tmp_path / "selected"
    directory.mkdir()
    (directory / "SKILL.md").write_text("---\nname: selected\ndescription: test\n---\n")
    (directory / "metadata.json").write_text(json.dumps({"references": references}))
    with pytest.raises(ValueError, match="references"):
        skill_records(tmp_path)
    with pytest.raises(ValueError, match="references"):
        skill_reference(tmp_path, "selected", "notes.md")


def test_string_references_never_authorize_substring_paths(tmp_path):
    # Regression: a string references value used to degrade membership
    # testing to substring matching.
    directory = tmp_path / "selected"
    directory.mkdir()
    (directory / "SKILL.md").write_text("---\nname: selected\ndescription: test\n---\n")
    (directory / "notes.md").write_text("private\n", encoding="utf-8")
    (directory / "metadata.json").write_text(json.dumps({"references": "private-notes.md"}))
    with pytest.raises(ValueError, match="references"):
        skill_reference(tmp_path, "selected", "notes.md")
