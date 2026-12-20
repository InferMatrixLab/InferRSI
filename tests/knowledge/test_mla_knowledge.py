"""CUDA MLA, FlashMLA, and sparse-MLA (DSA) knowledge discovery and contrast."""

import json
import sys
from pathlib import Path

from inferrsi.knowledge.catalog import get_knowledge, search_knowledge
from inferrsi.knowledge.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.skill_catalog import (
    get_skill,
    skill_metadata,
    skill_reference,
)
from tests.fixtures.skill_yaml import _record_worker_peak
from tests.knowledge import _catalog_find
from tests.knowledge._catalog_find import find_package_records, make_package_finder

ROOT = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
NAME = "reason-mla-kernels"
OWNER = ROOT / "systems/platforms/cuda" / NAME
IDENTITY = "inferrsi.cuda.skills.reason_mla_kernels"
ATTN_IDENTITY = "inferrsi.cuda.skills.diagnose_attention_bottlenecks"
MOE_IDENTITY = "inferrsi.cuda.skills.reason_moe_kernels"
BLACKWELL_IDENTITY = "inferrsi.cuda.skills.reason_blackwell_kernels"
HOPPER_IDENTITY = "inferrsi.cuda.skills.reason_hopper_kernels"
PREFIX = f"data/skill_library/systems/platforms/cuda/{NAME}/"
CHECKOUT_PREFIX = f"systems/platforms/cuda/{NAME}/"


def test_mla_queries_share_only_the_inventory_snapshot(monkeypatch):
    enumerations = []

    def inventory(*, repo, backend, limit):
        enumerations.append((repo, backend, limit))
        return [{"tags": ["mla"]}]

    monkeypatch.setattr(_catalog_find, "list_knowledge", inventory)
    monkeypatch.setattr(_catalog_find, "_find_in_inventory", lambda query, rows, limit: rows)
    lookup = make_package_finder(repo="inferrsi", backend="cuda")
    lookup("FlashMLA")[0]["tags"].clear()
    assert lookup("sparse-mla")[0]["tags"] == ["mla"]
    assert enumerations == [("inferrsi", "cuda", sys.maxsize)]
    find_package_records("FlashMLA", repo="inferrsi", backend="cuda")
    assert len(enumerations) == 2


def test_mla_discovery_keeps_cuda_scope_and_unverified_candidate_state(request):
    record = get_knowledge(IDENTITY)
    _record_worker_peak(request, "before", "mla")
    find_cuda_records = make_package_finder(repo="inferrsi", backend="cuda")
    for query in (
        "FlashMLA",
        "sparse-mla",
        "DeepSeek Sparse Attention",
        "Batch-MLA",
        "MLAPlanCapabilities",
        "skip_softmax",
        "fp8_ds_mla",
        "mla_kv_pack",
    ):
        assert record in find_cuda_records(query, limit=100)
    _record_worker_peak(request, "after", "mla")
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
        "sm103",
        "sm103a",
    ]
    excluded = record["skill_metadata"]["applicability"]["excluded_mechanisms"]
    assert "AscendC/TileIR" in excluded
    assert any("ascend_kernels" in item for item in excluded)


def test_mla_vs_dense_attention_and_siblings_retrieval_contrast():
    mla = get_knowledge(IDENTITY)
    attn = get_knowledge(ATTN_IDENTITY)
    moe = get_knowledge(MOE_IDENTITY)
    blackwell = get_knowledge(BLACKWELL_IDENTITY)
    hopper = get_knowledge(HOPPER_IDENTITY)

    skip_lse_hits = find_package_records(
        "Batch-MLA skip_softmax LSE",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert skip_lse_hits and skip_lse_hits[0] == mla

    mla_hits = find_package_records(
        "FlashMLA sparse MLA DSA split-KV",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert mla_hits and mla_hits[0] == mla

    dense_attn_hits = find_package_records(
        "online-softmax normalization attention bottleneck HBM traffic",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert dense_attn_hits and dense_attn_hits[0] == attn

    io_recompute_hits = find_package_records(
        "attention-kernel bottleneck after IO reduction HBM traffic scalar work",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert io_recompute_hits and io_recompute_hits[0] == attn

    moe_hits = find_package_records(
        "MoE grouped GEMM",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert moe_hits and moe_hits[0] == moe

    dense_scaling_hits = find_package_records(
        "dense block scaling",
        repo="inferrsi",
        backend="cuda",
        limit=10,
    )
    assert dense_scaling_hits and dense_scaling_hits[0] == blackwell

    for record in (mla, attn, moe, blackwell, hopper):
        assert record["skill_metadata"]["status"] == "candidate"
        assert record["skill_metadata"]["empirical_validation"] == "not_run"
        assert record["verification"]["locally_verified"] is False


def test_mla_package_and_checkout_retain_resources_inventory_and_attribution():
    reader = KnowledgeReader(skill_root=ROOT)
    local = reader.read(NAME)
    packaged = reader.read(IDENTITY)
    expected_resources = {
        "references/mla-kv-formats-and-dsa-contracts.md",
        "references/split-kv-scheduling-and-dispatch.md",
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

    dispatch_doc = (
        OWNER / "references/split-kv-scheduling-and-dispatch.md"
    ).read_text(encoding="utf-8")
    assert "_capabilities.py#L96-L122" in dispatch_doc
    assert "supports_skip_softmax_with_lse" in dispatch_doc

    kv_doc = (
        OWNER / "references/mla-kv-formats-and-dsa-contracts.md"
    ).read_text(encoding="utf-8")
    assert "ba89a3466e9470ad08ab39738d4e7bb66989e1e7" in kv_doc
    assert "DeepSeek Sparse Attention (token-level top-k sparse MLA)" in kv_doc

    sources_doc = (OWNER / "references/sources.md").read_text(encoding="utf-8")
    assert "csrc/ascend_kernels/" in sources_doc

    inventory = json.loads(
        (OWNER / "references/source-inventory.json").read_text(encoding="utf-8")
    )
    assert inventory["empirical_validation"] == "not_run"
    assert inventory["cuda_readset_boundary_excludes_ascend_kernels"] is True
    assert [repo["id"] for repo in inventory["repositories"]] == [
        "FMLA",
        "FI",
        "CUTLASS",
    ]
    assert sum(len(repo["files"]) for repo in inventory["repositories"]) == 22
    inv_commits = {
        repo["repository"]: repo["commit"] for repo in inventory["repositories"]
    }
    for source in local.metadata["sources"]:
        assert inv_commits[source["url"]] == source["commit"]
