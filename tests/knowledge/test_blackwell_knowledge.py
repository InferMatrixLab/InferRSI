"""Blackwell SM100 knowledge discovery and contracts, without GPU qualification."""

from pathlib import Path

from inferrsi.knowledge.catalog import get_knowledge, search_knowledge
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.skill_catalog import (
    get_skill,
    skill_metadata,
    skill_reference,
)
from tests.knowledge._catalog_find import make_package_finder

ROOT = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
NAME = "reason-blackwell-kernels"
OWNER = ROOT / "systems/platforms/cuda" / NAME
IDENTITY = "inferrsi.cuda.skills.reason_blackwell_kernels"
PREFIX = f"data/skill_library/systems/platforms/cuda/{NAME}/"
CHECKOUT_PREFIX = f"systems/platforms/cuda/{NAME}/"


def test_blackwell_discovery_keeps_cuda_scope_and_unverified_candidate_state():
    record = get_knowledge(IDENTITY)
    find_cuda_records = make_package_finder(repo="inferrsi", backend="cuda")
    for query in ("Blackwell", "SM100", "tcgen05", "TMEM", "NVFP4", "CLC"):
        assert record in find_cuda_records(query, limit=100)
    assert record not in search_knowledge(repo="inferrsi", backend="ascend", limit=100)
    assert record not in search_knowledge(repo="inferrsi", backend="cpu", limit=100)
    assert record["status"] == "imported"
    assert record["skill_metadata"]["status"] == "candidate"
    assert record["skill_metadata"]["empirical_validation"] == "not_run"
    assert record["verification"]["locally_verified"] is False
    assert record["skill_metadata"]["applicability"]["architectures"] == ["sm100", "sm100a"]
    assert "wgmma" in record["skill_metadata"]["applicability"]["excluded_mechanisms"]


def test_blackwell_package_and_checkout_retain_resources_and_declared_dependencies():
    reader = KnowledgeReader(skill_root=ROOT)
    local = reader.read(NAME)
    packaged = reader.read(IDENTITY)
    expected_resources = {
        "references/tcgen05-and-tmem.md",
        "references/clc-and-scheduling.md",
        "references/block-scaled-fp4-fp8.md",
    }
    assert expected_resources <= set(get_skill(ROOT, NAME)["resources"])
    for relative in set(get_skill(ROOT, NAME)["resources"]) | {"SKILL.md"}:
        expected = (OWNER / relative).read_bytes()
        assert local.content[CHECKOUT_PREFIX + relative] == expected
        assert packaged.content[PREFIX + relative] == expected
    for reference in skill_metadata(ROOT, NAME)["references"]:
        assert skill_reference(ROOT, NAME, reference).is_file()
    assert all(source["type"] != "unknown" for source in local.metadata["sources"])
