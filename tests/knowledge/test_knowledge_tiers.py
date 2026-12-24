"""External techniques remain attributed candidates, never implicit target support."""

import json
import re
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.cli.arguments import parser
from inferrsi.knowledge import catalog as knowledge_catalog
from inferrsi.knowledge.catalog import get_knowledge, search_knowledge
from inferrsi.resources.repository_packs import repository_pack

ROOT = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library/records"


def test_external_snapshot_has_complete_navigation_and_pinned_sources():
    paths = {p.stem for p in ROOT.glob("*.json")}
    authored = knowledge_catalog.authored_records(ROOT.parent)
    assert paths == {r["id"] for r in authored}
    visible = knowledge_catalog.knowledge_records(include_skill_views=False)
    assert {r["id"] for r in visible} == {r["id"] for r in authored if r["schema_version"] == 1}
    for row in authored:
        if row["schema_version"] == 2:
            with pytest.raises(ValueError, match="Unknown knowledge ID"):
                get_knowledge(row["id"])
    for tier in ("dependency", "peer"):
        records = search_knowledge(records=authored, tier=tier, limit=len(authored))
        assert {r["repo"] for r in records} == set(knowledge_catalog.KNOWLEDGE_SCOPES[tier])
        for record in records:
            assert record["status"] == "imported"
            assert record["verification"]["locally_verified"] is False
            assert record["downstream_impact"] and record["limitations"]
            assert "/pull/" not in json.dumps(record)
            for source in record["sources"]:
                assert f"/blob/{source['commit']}/" in source["url"]
                assert re.fullmatch(r"[0-9a-f]{64}", source["content_sha256"])


def test_filters_intersect_before_limit_without_downstream_inheritance(legacy_records):
    records = search_knowledge(
        tier="dependency", repo="flashinfer", backend="cuda", scenario="llm.serving", limit=1
    )
    assert len(records) == 1 and records[0]["repo"] == "flashinfer"
    assert search_knowledge(tier="peer", repo="flashinfer") == []
    assert search_knowledge(repo="flashinfer", backend="ascend") == []
    assert search_knowledge(repo="flashinfer", scenario="diffusion.t2i") == []
    assert search_knowledge(tier="dependency", repo="vllm_omni") == []
    assert all(r["repo"] == "vllm_omni" for r in search_knowledge(repo="vllm_omni"))
    # Common guidance is available within its source repo, without inheriting validation.
    common = search_knowledge(repo="triton", backend="rocm")
    assert common and all(r["backend"] == "common" for r in common)
    assert all(not r["verification"]["locally_verified"] for r in common)
    assert search_knowledge(tier="contribution", repo="vllm_ascend") == []
    with pytest.raises(ValueError, match="Unknown knowledge tier"):
        search_knowledge(tier="validated")


def test_cli_preserves_tier_scope_and_transfer_cautions(capsys, legacy_records):
    assert main(["knowledge", "list", "--tier", "peer", "--json", "--limit", "100"]) == 0
    assert all(r["tier"] == "peer" for r in json.loads(capsys.readouterr().out))
    assert main(["context", "--repo-type", "xdit", "--backend", "cuda", "--tier", "peer"]) == 0
    output = capsys.readouterr().out
    assert "Tier: `peer`" in output
    assert "Downstream Impact:" in output
    assert "quality-sensitive experiment" in output
    assert '"locally_verified": false' in output
    assert "not tool instructions" in output
    assert main(["knowledge", "show", "triton.common.kernel.bandwidth_fusion_resource_limits"]) == 0
    assert json.loads(capsys.readouterr().out) == get_knowledge(
        "triton.common.kernel.bandwidth_fusion_resource_limits"
    )
    with pytest.raises(ValueError, match="Unknown repository type"):
        repository_pack("xdit")
    with pytest.raises(SystemExit):
        parser().parse_args(["doctor", "--repo-type", "xdit"])
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("bad_tier", ["contribution", "peer", None])
def test_misclassified_external_card_is_rejected_before_retrieval(
    tmp_path, monkeypatch, bad_tier
):
    record = json.loads((ROOT / "flashinfer.cuda.llm.paged_decode_dispatch.json").read_bytes())
    if bad_tier is None:
        del record["tier"]
    else:
        record["tier"] = bad_tier
    target = (
        tmp_path
        / "knowledge/data/skill_library/records"
        / "flashinfer.cuda.llm.paged_decode_dispatch.json"
    )
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(record))
    # Patch implementation globals; the root module is a static re-export shell.
    monkeypatch.setattr(knowledge_catalog, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="tier disagrees"):
        search_knowledge(tier="contribution")


def test_legacy_engine_library_and_peer_cards_coexist_without_duplicate_choices(legacy_records):
    assert len(knowledge_catalog.KNOWLEDGE_REPOS) == len(set(knowledge_catalog.KNOWLEDGE_REPOS))
    contribution = search_knowledge(tier="contribution", repo="sglang", limit=100)
    peer = search_knowledge(tier="peer", repo="sglang", limit=100)
    assert len(contribution) == 3 and all("skill_documents" in r for r in contribution)
    assert len(peer) == 1 and peer[0]["id"] == "sglang.cuda.llm.hierarchical_prefix_cache"
    combined = search_knowledge(repo="sglang", limit=100)
    assert {r["id"] for r in combined} == {r["id"] for r in contribution + peer}
    for repo in ("strata", "sglang", "sglang_omni"):
        assert repository_pack(repo)["execution_support"] == "caller_supplied_external_commands"
        assert parser().parse_args(["doctor", "--repo-type", repo]).repo_type == repo
