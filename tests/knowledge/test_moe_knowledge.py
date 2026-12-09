"""CUDA Fused MoE and grouped GEMM knowledge discovery, contrast, and contracts."""

import json
from pathlib import Path

from inferrsi.knowledge.catalog import get_knowledge, search_knowledge
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.skill_catalog import (
    get_skill,
    skill_metadata,
    skill_reference,
)
from tests.knowledge._catalog_find import find_package_records

ROOT = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
NAME = "reason-moe-kernels"
OWNER = ROOT / "systems/platforms/cuda" / NAME
IDENTITY = "inferrsi.cuda.skills.reason_moe_kernels"
BLACKWELL_IDENTITY = "inferrsi.cuda.skills.reason_blackwell_kernels"
HOPPER_IDENTITY = "inferrsi.cuda.skills.reason_hopper_kernels"
PREFIX = f"data/skill_library/systems/platforms/cuda/{NAME}/"
CHECKOUT_PREFIX = f"systems/platforms/cuda/{NAME}/"


def test_moe_discovery_keeps_cuda_scope_and_unverified_candidate_state():
    record = get_knowledge(IDENTITY)
    for query in (
        "MoE",
        "MGroupedMasked",
        "MGroupedContiguous",
        "moe_align_block_size",
        "DeepEP",
        "EPLB",
    ):
        assert record in find_package_records(query, repo="inferrsi", backend="cuda", limit=100)
    assert record not in search_knowledge(repo="inferrsi", backend="ascend", limit=100)
    assert record not in search_knowledge(repo="inferrsi", backend="cpu", limit=100)
    assert record["status"] == "imported"
    assert record["skill_metadata"]["status"] == "candidate"
    assert record["skill_metadata"]["empirical_validation"] == "not_run"
    assert record["verification"]["locally_verified"] is False
    assert record["skill_metadata"]["applicability"]["architectures"] == [
        "sm90",
        "sm90a",
        "sm100",
        "sm100a",
    ]
    assert "AscendC/TileIR" in record["skill_metadata"]["applicability"]["excluded_mechanisms"]


def test_moe_vs_dense_retrieval_contrast_preserves_owners_and_candidate_state():
    moe = get_knowledge(IDENTITY)
    blackwell = get_knowledge(BLACKWELL_IDENTITY)
    hopper = get_knowledge(HOPPER_IDENTITY)

    moe_hits = find_package_records("MoE grouped GEMM", repo="inferrsi", backend="cuda", limit=10)
    assert moe_hits and moe_hits[0] == moe

    dense_scaling_hits = find_package_records(
        "dense block scaling",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert dense_scaling_hits and dense_scaling_hits[0] == blackwell

    dense_hopper_hits = find_package_records(
        "Hopper SM90 WGMMA FP8 scaling",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert dense_hopper_hits and dense_hopper_hits[0] == hopper

    for record in (moe, blackwell, hopper):
        assert record["skill_metadata"]["status"] == "candidate"
        assert record["skill_metadata"]["empirical_validation"] == "not_run"
        assert record["verification"]["locally_verified"] is False


def test_moe_package_and_checkout_retain_resources_inventory_and_links():
    reader = KnowledgeReader(skill_root=ROOT)
    local = reader.read(NAME)
    packaged = reader.read(IDENTITY)
    expected_resources = {
        "references/grouped-gemm-layouts-and-scaling.md",
        "references/moe-dispatch-and-ep-overlap.md",
        "references/sources.md",
        "references/source-inventory.json",
    }
    assert expected_resources <= set(get_skill(ROOT, NAME)["resources"])
    for relative in set(get_skill(ROOT, NAME)["resources"]) | {"SKILL.md"}:
        expected = (OWNER / relative).read_bytes()
        assert local.content[CHECKOUT_PREFIX + relative] == expected
        assert packaged.content[PREFIX + relative] == expected
    for reference in skill_metadata(ROOT, NAME)["references"]:
        assert skill_reference(ROOT, NAME, reference).is_file()
    assert all(source["type"] != "unknown" for source in local.metadata["sources"])

    inventory = json.loads((OWNER / "references/source-inventory.json").read_text(encoding="utf-8"))
    assert inventory["empirical_validation"] == "not_run"
    assert inventory["zero_network_coverage_credit"] is True
    assert [repo["id"] for repo in inventory["repositories"]] == ["DG", "CUTLASS", "VLLM", "DEEPEP"]
    assert sum(len(repo["files"]) for repo in inventory["repositories"]) == 23
    inv_commits = {repo["repository"]: repo["commit"] for repo in inventory["repositories"]}
    for source in local.metadata["sources"]:
        assert inv_commits[source["url"]] == source["commit"]
