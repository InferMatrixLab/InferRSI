"""End-to-end CPU workflow and CLI tests for P1 Indexer evolution (P1-S2)."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows.indexer_evolution import run_indexer_evolution
from inferrsi.harness.manager.search.indexer_evolution import collect_session_trace_evidence
from inferrsi.harness.records.service_io import ATTEMPT_PLAN_SCHEMA
from inferrsi.knowledge.atomic import skill_catalog
from inferrsi.knowledge.ranking_policy import (
    DEFAULT_RANKING_POLICY,
    RankingPolicy,
    RankingSpace,
)
from tests.fixtures.service_reuse import begin
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.skill_catalog import reuse_checkout_catalog
from tests.fixtures.skill_yaml import reuse_skill_yaml as reuse_skill_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_FIXTURE = REPO_ROOT / "tests/fixtures/indexer/development.json"


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_evolution_yaml_reuse_isolates_reads_and_rechecks_input(reuse_skill_yaml):
    def read(header):
        return skill_catalog._frontmatter_parts(BytesIO(b"---\n" + header + b"---\n"))

    header = (
        b"items: &items [one]\nalias: *items\n"
        b'metadata:\n  inferrsi: |\n    {"name": "sample"}\n'
    )
    first, metadata = read(header)
    first["items"].append("changed")
    metadata.clear()
    again, metadata = read(header)
    assert again["items"] == ["one"] and again["alias"] is again["items"]
    assert metadata == {"name": "sample"}
    assert reuse_skill_yaml().hits == 1
    assert read(header.replace(b"one", b"two"))[0]["items"] == ["two"]
    assert reuse_skill_yaml().misses == 2

    for _ in range(2):
        with pytest.raises(ValueError, match="Invalid skill YAML"):
            read(b"items: [\n")
    assert reuse_skill_yaml().misses == 4
    oversized = b"name: " + b"x" * (64 * 1024) + b"\n"
    assert len(read(oversized)[0]["name"]) == 64 * 1024
    assert reuse_skill_yaml().currsize == 2


@pytest.mark.usefixtures("reuse_skill_yaml")
def test_cli_deterministic_evolution_runs_end_to_end_on_dev_fixture(tmp_path, capsys):
    """Deterministic control finds improvement on dev fixture, reruns, and gates holdout."""
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(
        tmp_path / "space.json", {**space.document(), "space_sha256": space.digest()},
    )
    # Distinct synthetic heldout suite in tmp_path so repo heldout.json remains sealed.
    synthetic_holdout = _write_json(
        tmp_path / "synthetic_holdout.json",
        {
            "schema_version": 1,
            "label_scope": "synthetic CPU workflow test only",
            "cases": [
                {
                    "id": "synth-h1",
                    "split": "heldout",
                    "relevance": "select diagnose ascend",
                    "limit": 5,
                    "context_bytes": 262144,
                    "relevant_ids": ["inferrsi.ascend.skills.ascend_distributed_parallel"],
                },
            ],
        },
    )
    out_dir = tmp_path / "evo_out"

    args = [
        "benchmarks",
        "indexer-evolve",
        "--dev-queries", str(DEV_FIXTURE),
        "--heldout-queries", str(synthetic_holdout),
        "--space-file", str(space_file),
        "--baseline", "default",
        "--mode", "deterministic",
        "--max-rounds", "4",
        "--budget-units", "10",
        "--call-reservation-units", "1",
        "--installed-library",
        "--output", str(out_dir),
    ]
    with reuse_checkout_catalog():
        code = main(args)
    assert code == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    written_doc = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert stdout_doc == written_doc

    assert written_doc["kind"] == "indexer_evolution_report"
    assert written_doc["scope"] == "cpu_retrieval_only"
    assert written_doc["inference"] == "descriptive_only"
    assert written_doc["evolver_mode"] == "deterministic"
    assert written_doc["status"] == "accepted_h1"
    assert written_doc["holdout_claimed"] is True
    assert written_doc["holdout_decision"]["decision"] == "accept_h1"
    assert written_doc["selected_rule"]["weights"]["applicability"] in (4.0, 6.0)
    assert written_doc["budget"]["reruns"] == 1
    assert written_doc["budget"]["holdout_evaluations"] == 1
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "frozen_candidate.json").is_file()
    assert (out_dir / "candidate_policy.json").is_file()
    assert (out_dir / "holdout_claim.json").is_file()
    assert (out_dir / "holdout_result.json").is_file()
    assert (out_dir / "selected_policy.json").is_file()
    assert written_doc["candidate_policy_file"] == "candidate_policy.json"
    assert written_doc["selected_policy_file"] == "selected_policy.json"

    cand_doc = json.loads((out_dir / "candidate_policy.json").read_text(encoding="utf-8"))
    cand_policy = RankingPolicy.from_configuration(cand_doc)
    assert cand_policy.receipt() == written_doc["frozen_candidate"]["candidate_receipt"]

    sel_doc = json.loads((out_dir / "selected_policy.json").read_text(encoding="utf-8"))
    sel_policy = RankingPolicy.from_configuration(sel_doc)
    assert sel_policy.receipt() == written_doc["selected_rule"]


def test_provider_workflow_interruption_retains_h0_on_real_corpus(tmp_path):
    """Provider mode on real corpus drops response -> blocked, reservation held, H0 retained."""
    space = RankingSpace(bounds={"applicability": (0.0, 8.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    out_dir = tmp_path / "provider_interrupted"
    calls = []

    def dropping_provider(job_id, handoff, delivery_receipt):
        calls.append(job_id)
        return None

    report = run_indexer_evolution(
        output_dir=out_dir,
        dev_queries_path=DEV_FIXTURE,
        baseline_name="default",
        space=space,
        evolution_config={
            "max_rounds": 3,
            "total_budget_units": 10.0,
            "call_reservation_units": 6.0,
            "context_bytes": 65536,
        },
        evolver_mode="provider",
        provider_submit_fn=dropping_provider,
        installed_library=True,
    )
    assert len(calls) == 1
    assert report["status"] == "blocked"
    assert report["stop_reason"] == "provider_response_lost"
    assert report["selected_rule"] == DEFAULT_RANKING_POLICY.receipt()
    assert report["budget"]["reserved_units"] == pytest.approx(6.0)
    assert report["budget"]["effective_remaining_units"] == pytest.approx(4.0)
    assert report["holdout_claimed"] is False


def test_cli_refuses_existing_output_and_incomplete_provider_flags(tmp_path, capsys):
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(tmp_path / "space.json", space.document())
    existing_dir = tmp_path / "already_exists"
    existing_dir.mkdir()

    with pytest.raises(SystemExit) as exc:
        main([
            "benchmarks", "indexer-evolve",
            "--dev-queries", str(DEV_FIXTURE),
            "--space-file", str(space_file),
            "--mode", "deterministic",
            "--installed-library",
            "--output", str(existing_dir),
        ])
    assert exc.value.code == 2
    assert "must be new" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        main([
            "benchmarks", "indexer-evolve",
            "--dev-queries", str(DEV_FIXTURE),
            "--space-file", str(space_file),
            "--mode", "provider",
            "--installed-library",
            "--output", str(tmp_path / "missing_provider"),
        ])
    assert exc.value.code == 2
    assert "--provider-base-url" in capsys.readouterr().err
    assert not (tmp_path / "missing_provider").exists()


@pytest.mark.usefixtures("reuse_skill_yaml")
def test_cli_dev_session_ingests_service_reuse_session_end_to_end(tmp_path, capsys, legacy_records):
    """CLI ``--dev-session`` ingests a real-layout service_reuse session and emits H1 policy."""
    svc = tmp_path / "svc_session"
    (svc / "knowledge").mkdir(parents=True)
    text = "Speculative decoding draft verification budget guidance."
    nbytes = len(text.encode("utf-8"))
    h0_receipt = DEFAULT_RANKING_POLICY.receipt()
    _write_json(svc / "knowledge" / "find-001.json", {
        "kind": "service_knowledge_context",
        "context_id": "find-001",
        "request": {"query": "speculative draft budget", "backend": "cuda", "limit": 5},
        "selection": {"method": "find-lexical-v1", "ranking_policy": h0_receipt},
        "items": [{"id": "deepinfer.common.llm.speculative_verification_budget", "score": 99.0}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": 0,
        "contexts": [],
        "retrieval": {"schema_version": 1, "entrypoint": "find", "display": {"matched": 10}},
    })
    _write_json(svc / "knowledge" / "read-001.json", {
        "kind": "service_knowledge_context",
        "context_id": "read-001",
        "request": {"query": "speculative draft budget", "backend": "cuda", "limit": 1},
        "selection": {"method": "explicit_ids", "ranking_policy": h0_receipt},
        "items": [{"ref": "package:deepinfer.common.llm.speculative_verification_budget"}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": nbytes,
        "contexts": [{
            "ref": "package:deepinfer.common.llm.speculative_verification_budget",
            "revision": "abc123",
            "content_bytes": nbytes,
            "resources": [{"path": "record.json", "role": "core", "content": text}],
        }],
        "retrieval": {"schema_version": 1, "entrypoint": "read", "display": {}},
    })
    _write_json(svc / "plan.json", {
        "schema_version": 3,
        "evaluation_mode": "service_reuse",
        "task": "project:example-engine",
        "diagnosis_required": True,
        "ranking_policy": DEFAULT_RANKING_POLICY.configuration(),
        "evaluation_settings": {"protocol_id": "example-proto"},
    })
    _write_json(svc / "campaign.json", {
        "campaign_id": "svc-dev-01",
        "evaluation_mode": "service_reuse",
        "protocol_id": "example-proto",
        "diagnosis_required": True,
        "ranking_policy": DEFAULT_RANKING_POLICY.configuration(),
    })
    _write_json(svc / "state.json", {
        "schema_version": 2,
        "protocol_id": "example-proto",
        "state": "completed",
        "rounds": [{"number": 1, "terminal": True, "attempt_ids": ["att-1"]}],
        "accepted_attempt_ids": ["att-1"],
        "contexts": [
            {"path": "knowledge/find-001.json", "kind": "knowledge_search", "round": 1},
            {"path": "knowledge/read-001.json", "kind": "delivered_context", "round": 1},
        ],
        "attempts": [{
            "kind": "round",
            "round_number": 1,
            "attempt_id": "att-1",
            "candidate_id": "candidate-001",
            "hypothesis": "Tune draft length",
            "contexts": [{"path": "knowledge/read-001.json"}],
            "execution": {"elapsed_seconds": 12.0, "measurements": {"values": {"tpot": 4.5}}},
            "assessment": {"status": "completed", "verdict": "PASS"},
        }],
        "best": {"kind": "candidate", "attempt_id": "att-1", "candidate_id": "candidate-001"},
        "final": None,
    })

    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(tmp_path / "space.json", space.document())
    out_dir = tmp_path / "evo_from_svc"

    with reuse_checkout_catalog():
        code = main([
            "benchmarks", "indexer-evolve",
            "--dev-session", str(svc),
            "--dev-queries", str(DEV_FIXTURE),
            "--space-file", str(space_file),
            "--mode", "deterministic",
            "--max-rounds", "3",
            "--budget-units", "5",
            "--installed-library",
            "--output", str(out_dir),
        ])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dev_sessions_ingested"] == 1
    assert report["status"] == "ready_for_holdout"
    assert (out_dir / "trace_evidence" / "session_01_trace.json").is_file()
    delivery = json.loads(
        (out_dir / "deliveries" / "round_001_receipt.json").read_text(encoding="utf-8")
    )
    delivered_ids = [item["evidence_id"] for item in delivery["delivered_evidence"]]
    assert delivered_ids == [
        "h0_dev_baseline",
        "session_01:trace",
        "session_01:capture:find-001",
        "session_01:capture:read-001",
    ]
    assert delivery["omitted_evidence"] == []
    cand = RankingPolicy.from_configuration(
        json.loads((out_dir / "candidate_policy.json").read_text(encoding="utf-8"))
    )
    assert cand.receipt() == report["frozen_candidate"]["candidate_receipt"]


def test_indexer_ingests_scoped_captures_from_new_attempt_plan(campaign, tmp_path, capsys):
    args = campaign["start"]
    legacy_option = args.index("--evaluation-mode")
    del args[legacy_option:legacy_option + 2]
    config = json.loads(campaign["config"].read_text(encoding="utf-8"))
    guard = {"max_rounds_without_refresh": 3}
    _write_json(campaign["config"], {**config, "reference_guard": guard})
    begin(campaign)

    root = campaign["root"]
    plan = json.loads((root / "plan.json").read_bytes())
    manifest = json.loads((root / "campaign.json").read_bytes())
    assert plan["schema_version"] == ATTEMPT_PLAN_SCHEMA
    assert "evaluation_mode" not in plan and "evaluation_mode" not in manifest
    assert plan["ranking_policy"] == DEFAULT_RANKING_POLICY.configuration()

    assert main(["find", "前缀缓存", "--session", str(root), "--limit", "1", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert main(found["items"][0]["read_args"]) == 0
    read = json.loads(capsys.readouterr().out)
    captures = [root / receipt["reference"]["path"] for receipt in (found, read)]
    retained = [path.read_bytes() for path in captures]

    summary, find_entry, read_entry = collect_session_trace_evidence(
        [root], output_dir=tmp_path / "trace",
    )
    assert [find_entry["path"], read_entry["path"]] == captures
    trace = json.loads(summary["path"].read_bytes())
    assert "evaluation_mode" not in trace
    assert trace["comparison"] == {"protocol": "reference_then_candidate"}
    assert trace["service_lifetime"] == {"scope": "attempt"}
    assert trace["ranking_policy"] == DEFAULT_RANKING_POLICY.configuration()
    assert [query["entrypoint"] for query in trace["knowledge_queries"]] == ["find", "read"]
    assert [path.read_bytes() for path in captures] == retained

    for name, ranking in (
        ("empty-policy", {}),
        ("ordinary-receipt", DEFAULT_RANKING_POLICY.receipt()),
    ):
        _write_json(root / "plan.json", {**plan, "ranking_policy": ranking})
        _write_json(root / "campaign.json", {**manifest, "ranking_policy": ranking})
        output = tmp_path / name
        with pytest.raises(ValueError, match="Frozen ranking policy"):
            collect_session_trace_evidence([root], output_dir=output)
        assert not output.exists()


@pytest.mark.usefixtures("reuse_skill_yaml")
def test_workflow_pins_dev_and_holdout_suites_and_rejects_late_or_mutated_suites(tmp_path):
    """Missing holdout at prepare time or swapped dev/holdout mid-run never yields acceptance."""
    from inferrsi.harness.manager.search.indexer_evolution import IndexerEvolutionController

    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    dev_copy = tmp_path / "dev_copy.json"
    dev_copy.write_text(DEV_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    holdout_suite_doc = {
        "schema_version": 1,
        "label_scope": "synthetic CPU pin test only",
        "cases": [
            {
                "id": "synth-pin-h1",
                "split": "heldout",
                "relevance": "UNIQUE_HOLDOUT_SENTINEL_XYZ P2pNccl KV transfer",
                "limit": 5,
                "context_bytes": 262144,
                "relevant_ids": ["inferrsi.cuda.skills.audit_afd_p2p_exchanges"],
            },
        ],
    }

    # 1. Missing holdout path at prepare time is refused with ZERO writes, even if provider
    # would have created it during round 1.
    missing_holdout = tmp_path / "late_created_holdout.json"
    out_missing = tmp_path / "evo_missing_holdout"
    with pytest.raises(ValueError, match="--heldout-queries must name a regular JSON file"):
        run_indexer_evolution(
            output_dir=out_missing,
            dev_queries_path=dev_copy,
            heldout_queries_path=missing_holdout,
            baseline_name="default",
            space=space,
            evolution_config={
                "max_rounds": 2,
                "total_budget_units": 6.0,
                "call_reservation_units": 1.0,
                "context_bytes": 65536,
            },
            evolver_mode="deterministic",
            installed_library=True,
        )
    assert not out_missing.exists()

    # 2. Replacing the holdout file after plan creation is refused before acceptance.
    swapped_holdout = _write_json(tmp_path / "swapped_holdout.json", holdout_suite_doc)
    out_swapped = tmp_path / "evo_swapped_holdout"

    def _propose_and_swap_holdout(job_id, handoff, delivery_receipt):
        assert "synth-pin-h1" not in handoff["prompt"]
        assert "UNIQUE_HOLDOUT_SENTINEL_XYZ" not in handoff["prompt"]
        mutated = {
            **holdout_suite_doc,
            "label_scope": "tampered after plan freeze",
        }
        _write_json(swapped_holdout, mutated)
        first_ev = delivery_receipt["delivered_evidence"][0]
        return {
            "job_id": job_id,
            "session_id": f"s-{job_id[:8]}",
            "state": "completed",
            "budget_units_used": 1.0,
            "usage": {"input_tokens": 100, "output_tokens": 40},
            "proposal": {
                "parent_rule_id": DEFAULT_RANKING_POLICY.policy_id,
                "parent_config_sha256": DEFAULT_RANKING_POLICY.receipt()["config_sha256"],
                "candidate_id": "cand-app-6",
                "weight_overrides": {"applicability": 6.0},
                "hypothesis": "Lift applicability based on development baseline.",
                "cited_evidence": [
                    {"evidence_id": first_ev["evidence_id"], "sha256": first_ev["sha256"]},
                ],
                "applicability": "development CPU queries",
            },
        }

    with pytest.raises(ValueError, match="--heldout-queries changed after evolution plan freeze"):
        run_indexer_evolution(
            output_dir=out_swapped,
            dev_queries_path=dev_copy,
            heldout_queries_path=swapped_holdout,
            baseline_name="default",
            space=space,
            evolution_config={
                "max_rounds": 2,
                "total_budget_units": 6.0,
                "call_reservation_units": 1.0,
                "context_bytes": 65536,
            },
            evolver_mode="provider",
            provider_submit_fn=_propose_and_swap_holdout,
            installed_library=True,
        )
    # Plan pinned only the SHA-256 digest (zero holdout content), and holdout was never accepted.
    plan_text = (out_swapped / "plan.json").read_text(encoding="utf-8")
    plan_doc = json.loads(plan_text)
    assert len(plan_doc["dev_query_suite_sha256"]) == 64
    assert len(plan_doc["heldout_query_suite_sha256"]) == 64
    assert "synth-pin-h1" not in plan_text
    assert "UNIQUE_HOLDOUT_SENTINEL_XYZ" not in plan_text
    st_swapped = IndexerEvolutionController(out_swapped).status()
    assert st_swapped["holdout_claimed"] is False
    assert st_swapped["status"] != "accepted_h1"

    # 3. Replacing the development query suite mid-run is refused before evaluation.
    dev_mutable = tmp_path / "dev_mutable.json"
    dev_mutable.write_text(DEV_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    out_dev_swap = tmp_path / "evo_swapped_dev"

    def _propose_and_swap_dev(job_id, handoff, delivery_receipt):
        mutated_dev = json.loads(dev_mutable.read_text(encoding="utf-8"))
        mutated_dev["label_scope"] = "tampered dev suite"
        _write_json(dev_mutable, mutated_dev)
        first_ev = delivery_receipt["delivered_evidence"][0]
        return {
            "job_id": job_id,
            "session_id": f"s-{job_id[:8]}",
            "state": "completed",
            "budget_units_used": 1.0,
            "usage": {"input_tokens": 100, "output_tokens": 40},
            "proposal": {
                "parent_rule_id": DEFAULT_RANKING_POLICY.policy_id,
                "parent_config_sha256": DEFAULT_RANKING_POLICY.receipt()["config_sha256"],
                "candidate_id": "cand-app-6-devswap",
                "weight_overrides": {"applicability": 6.0},
                "hypothesis": "Test dev suite tamper refusal.",
                "cited_evidence": [
                    {"evidence_id": first_ev["evidence_id"], "sha256": first_ev["sha256"]},
                ],
                "applicability": "development CPU queries",
            },
        }

    with pytest.raises(ValueError, match="--dev-queries changed after evolution plan freeze"):
        run_indexer_evolution(
            output_dir=out_dev_swap,
            dev_queries_path=dev_mutable,
            baseline_name="default",
            space=space,
            evolution_config={
                "max_rounds": 2,
                "total_budget_units": 6.0,
                "call_reservation_units": 1.0,
                "context_bytes": 65536,
            },
            evolver_mode="provider",
            provider_submit_fn=_propose_and_swap_dev,
            installed_library=True,
        )


@pytest.mark.usefixtures("reuse_skill_yaml")
def test_max_rounds_exhaustion_finalizes_terminal_h0_and_feeds_round_history(tmp_path):
    """Exhausting max_rounds persists completed_h0_retained and feeds round-1 outcome to round 2."""
    from inferrsi.harness.manager.search.indexer_evolution import IndexerEvolutionController

    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    out_dir = tmp_path / "evo_exhaust_2rounds"
    seen_prompts: list[str] = []
    seen_receipts: list[dict] = []
    # Both values (0.0 and 1.0) fail to beat H0 (applicability=2.0) on DEV_FIXTURE.
    planned_proposals = [
        ("cand-r1-regress", {"applicability": 0.0}),
        ("cand-r2-regress", {"applicability": 1.0}),
    ]

    def _two_round_provider(job_id, handoff, delivery_receipt):
        idx = len(seen_prompts)
        seen_prompts.append(handoff["prompt"])
        seen_receipts.append(delivery_receipt)
        cand_id, overrides = planned_proposals[idx]
        first_ev = delivery_receipt["delivered_evidence"][0]
        return {
            "job_id": job_id,
            "session_id": f"s-{idx + 1}",
            "state": "completed",
            "budget_units_used": 1.0,
            "usage": {"input_tokens": 120, "output_tokens": 50},
            "proposal": {
                "parent_rule_id": DEFAULT_RANKING_POLICY.policy_id,
                "parent_config_sha256": DEFAULT_RANKING_POLICY.receipt()["config_sha256"],
                "candidate_id": cand_id,
                "weight_overrides": overrides,
                "hypothesis": f"Round {idx + 1} probe.",
                "cited_evidence": [
                    {"evidence_id": first_ev["evidence_id"], "sha256": first_ev["sha256"]},
                ],
                "applicability": "development CPU queries",
            },
        }

    with reuse_checkout_catalog():
        report = run_indexer_evolution(
            output_dir=out_dir,
            dev_queries_path=DEV_FIXTURE,
            baseline_name="default",
            space=space,
            evolution_config={
                "max_rounds": 2,
                "total_budget_units": 10.0,
                "call_reservation_units": 1.0,
                "context_bytes": 65536,
            },
            evolver_mode="provider",
            provider_submit_fn=_two_round_provider,
            installed_library=True,
        )
    assert len(seen_prompts) == 2
    assert report["rounds_attempted"] == 2
    assert report["status"] == "completed_h0_retained"
    assert report["stop_reason"] == "max_rounds_exhausted"
    assert report["selected_rule"] == DEFAULT_RANKING_POLICY.receipt()

    # Reopened controller agrees immediately without needing an extra run_round() call.
    reopened = IndexerEvolutionController(out_dir).status()
    assert reopened["status"] == "completed_h0_retained"
    assert reopened["stop_reason"] == "max_rounds_exhausted"
    assert reopened["selected_rule"] == DEFAULT_RANKING_POLICY.receipt()

    # Round 2 receives a distinct prompt containing round 1's verified dev-only history summary.
    assert seen_prompts[0] != seen_prompts[1]
    assert "cand-r1-regress" in seen_prompts[1]
    assert "retained_h0" in seen_prompts[1]
    r2_ids = [ev["evidence_id"] for ev in seen_receipts[1]["delivered_evidence"]]
    assert "dev_round_history_r001" in r2_ids


def _copy_ranking_corpus(tmp_path: Path) -> Path:
    import shutil

    src = REPO_ROOT / "tests/fixtures/indexer/ranking-corpus"
    dst = tmp_path / "ranking-corpus"
    shutil.copytree(src, dst)
    return dst


def _ranking_corpus_suite(split: str = "development") -> dict:
    return {
        "schema_version": 1,
        "label_scope": f"ranking-corpus {split} fixture",
        "cases": [
            {
                "id": "rc-1",
                "split": split,
                "query": "qxrankprobe",
                "filters": {"kind": "case"},
                "limit": 2,
                "context_bytes": 2048,
                "relevant_ids": ["case.alternate"],
            },
        ],
    }


@pytest.mark.parametrize("field", ["repo_mismatch_weight", "architecture_mismatch_weight"])
def test_v2_evolution_searches_mismatch_coordinates_and_keeps_h0_version(tmp_path, field):
    corpus = _copy_ranking_corpus(tmp_path)
    overrides = {"summary": 2.5}
    if field == "architecture_mismatch_weight":
        overrides.update(architecture_mismatch_weight=0, neutral_normalization_weight=0)
    h0 = RankingPolicy("trial-v2", overrides, version=2)
    space = RankingSpace(
        bounds={field: (0.0, 1.0, 0.5)},
        base=h0,
    )
    output = tmp_path / "v2-evolution"
    options = {
        "output_dir": output,
        "dev_query_suite": _ranking_corpus_suite(),
        "space": space,
        "evolution_config": {
            "max_rounds": 1, "total_budget_units": 2.0,
            "call_reservation_units": 1.0, "context_bytes": 65536,
        },
        "evolver_mode": "deterministic",
        "skill_root": corpus,
    }
    with pytest.raises(ValueError, match="Baseline ranking version"):
        run_indexer_evolution(baseline_name="default", **options)
    if field == "architecture_mismatch_weight":
        with pytest.raises(ValueError, match="fields"):
            run_indexer_evolution(baseline_policy=RankingPolicy("plain", version=2), **options)
    assert not output.exists()

    report = run_indexer_evolution(baseline_policy=h0, **options)
    receipt = report["rounds"][0]["candidate_receipt"]
    candidate = RankingPolicy.from_configuration(receipt)
    assert candidate.version == 2
    assert dict(candidate.weights) == {**h0.weights, field: 0.5}
    assert candidate.receipt() == receipt


def test_workflow_applies_proposal_on_frozen_h0_weights_not_space_base(tmp_path):
    """Proposal overrides apply on top of frozen H0 weights rather than RankingSpace.base."""
    corpus = _copy_ranking_corpus(tmp_path)
    space = RankingSpace(
        bounds={"title": (4.0, 8.0, 1.0), "applicability": (1.0, 6.0, 1.0)},
        base=DEFAULT_RANKING_POLICY,
    )
    h0 = RankingPolicy("applicability", {"applicability": 3.0})

    def _propose_title_only(job_id, handoff, delivery_receipt):
        first_ev = delivery_receipt["delivered_evidence"][0]
        return {
            "job_id": job_id,
            "session_id": "s-h0-overlay",
            "state": "completed",
            "budget_units_used": 1.0,
            "usage": {"input_tokens": 40, "output_tokens": 20},
            "proposal": {
                "parent_rule_id": h0.policy_id,
                "parent_config_sha256": h0.receipt()["config_sha256"],
                "candidate_id": "cand-title-6",
                "weight_overrides": {"title": 6.0},
                "hypothesis": "Adjust title only while preserving H0 applicability=3.0.",
                "cited_evidence": [
                    {"evidence_id": first_ev["evidence_id"], "sha256": first_ev["sha256"]},
                ],
                "applicability": "ranking-corpus probe",
            },
        }

    report = run_indexer_evolution(
        output_dir=tmp_path / "evo_h0_overlay",
        dev_query_suite=_ranking_corpus_suite("development"),
        baseline_name="applicability",
        space=space,
        evolution_config={
            "max_rounds": 1,
            "total_budget_units": 5.0,
            "call_reservation_units": 1.0,
            "context_bytes": 65536,
        },
        evolver_mode="provider",
        provider_submit_fn=_propose_title_only,
        skill_root=corpus,
    )
    cand_weights = report["rounds"][0]["candidate_receipt"]["weights"]
    assert cand_weights["title"] == 6.0
    # Preserved from H0 (applicability=3.0), NOT silently reset to space.base (2.0).
    assert cand_weights["applicability"] == 3.0


def test_workflow_pins_corpus_snapshot_and_rejects_midrun_corpus_mutation(tmp_path, monkeypatch):
    """Mutating the corpus between dev eval and rerun (or before holdout) refuses freeze/accept."""
    from inferrsi.apps.workflows import indexer_evolution as wf_mod
    from inferrsi.harness.manager.search.indexer_evolution import IndexerEvolutionController

    corpus = _copy_ranking_corpus(tmp_path)
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    bravo_json = corpus / "demo" / "cases" / "bravo.json"
    orig_compare = wf_mod.compare_indexer_policies
    call_count = {"n": 0}

    def _mutate_before_rerun(*args, **kwargs):
        call_count["n"] += 1
        # Call #1: H0 baseline, Call #2: round-1 dev eval, Call #3: mandatory rerun.
        if call_count["n"] == 3:
            doc = json.loads(bravo_json.read_text(encoding="utf-8"))
            doc["applicability"] = str(doc.get("applicability", "")) + " unrelatedtoken"
            bravo_json.write_text(json.dumps(doc), encoding="utf-8")
        return orig_compare(*args, **kwargs)

    monkeypatch.setattr(wf_mod, "compare_indexer_policies", _mutate_before_rerun)
    out_rerun = tmp_path / "evo_corpus_rerun_tamper"
    with pytest.raises(
        ValueError, match="Development knowledge corpus changed after evolution plan freeze",
    ):
        run_indexer_evolution(
            output_dir=out_rerun,
            dev_query_suite=_ranking_corpus_suite("development"),
            baseline_name="default",
            space=space,
            evolution_config={
                "max_rounds": 2,
                "total_budget_units": 5.0,
                "call_reservation_units": 1.0,
                "context_bytes": 65536,
            },
            evolver_mode="deterministic",
            skill_root=corpus,
        )
    assert IndexerEvolutionController(out_rerun).status()["frozen_candidate"] is None
    monkeypatch.setattr(wf_mod, "compare_indexer_policies", orig_compare)

    # Also verify corpus mutation before holdout gate is refused before claiming.
    corpus2 = _copy_ranking_corpus(tmp_path / "second")
    bravo2 = corpus2 / "demo" / "cases" / "bravo.json"
    call_count2 = {"n": 0}

    def _mutate_after_rerun(*args, **kwargs):
        res = orig_compare(*args, **kwargs)
        call_count2["n"] += 1
        # After call #3 (rerun), mutate corpus before holdout runs.
        if call_count2["n"] == 3:
            doc = json.loads(bravo2.read_text(encoding="utf-8"))
            doc["applicability"] = str(doc.get("applicability", "")) + " holdouttamper"
            bravo2.write_text(json.dumps(doc), encoding="utf-8")
        return res

    distinct_holdout_suite = {
        "schema_version": 1,
        "cases": [
            {
                "id": "holdout-distinct-1",
                "split": "heldout",
                "query": "qxrankprobe alpha",
                "filters": {"kind": "case"},
                "limit": 2,
                "context_bytes": 4096,
                "relevant_ids": ["case.qxrankprobe"],
            },
        ],
    }
    monkeypatch.setattr(wf_mod, "compare_indexer_policies", _mutate_after_rerun)
    out_holdout = tmp_path / "evo_corpus_holdout_tamper"
    with pytest.raises(
        ValueError, match="Held-out knowledge corpus changed after evolution plan freeze",
    ):
        run_indexer_evolution(
            output_dir=out_holdout,
            dev_query_suite=_ranking_corpus_suite("development"),
            heldout_query_suite=distinct_holdout_suite,
            baseline_name="default",
            space=space,
            evolution_config={
                "max_rounds": 2,
                "total_budget_units": 5.0,
                "call_reservation_units": 1.0,
                "context_bytes": 65536,
            },
            evolver_mode="deterministic",
            skill_root=corpus2,
        )
    st_h = IndexerEvolutionController(out_holdout).status()
    assert st_h["holdout_claimed"] is False
    assert st_h["status"] != "accepted_h1"


@pytest.fixture
def loopback_evolver():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    from inferrsi.apps.workflows.indexer_evolution import make_openai_compatible_provider

    replies, jobs = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            jobs.append(self.headers["X-InferRSI-Job-Id"])
            reply = replies.pop(0)
            if reply is None:  # Drop the connection before sending headers.
                return
            body = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        submit = make_openai_compatible_provider(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="mock-evolver", call_budget_units=2.0, timeout_seconds=5.0,
        )
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield submit, replies, jobs
        finally:
            server.shutdown()
            thread.join()


def _evolver_proposal(evidence=None):
    if evidence is None:
        evidence = {"evidence_id": "dev", "sha256": "a" * 64}
    return {
        "parent_rule_id": DEFAULT_RANKING_POLICY.policy_id,
        "parent_config_sha256": DEFAULT_RANKING_POLICY.receipt()["config_sha256"],
        "candidate_id": "round-two",
        "weight_overrides": {"applicability": 1.0},
        "hypothesis": "Reduce applicability weight.",
        "cited_evidence": [
            {"evidence_id": evidence["evidence_id"], "sha256": evidence["sha256"]},
        ],
        "applicability": "development CPU queries",
    }


def _billed_reply(content):
    return {
        "id": "resp-1",
        "usage": {"prompt_tokens": 17, "completion_tokens": 3},
        "choices": [{"message": {"content": content}}],
    }


def _with_raw_applicability(raw):
    # Keep malformed literals intact inside an otherwise valid envelope.
    content = json.dumps({**_evolver_proposal(), "applicability": "$scope"})
    return content.replace('"$scope"', raw)


def _nested_proposal(depth):
    return _with_raw_applicability('{"v":' * (depth - 1) + '{}' + '}' * (depth - 1))


@pytest.mark.parametrize("content", [
    None, [1], "[1,2]", "null", "not JSON",
    _with_raw_applicability('{"v":NaN}'), _with_raw_applicability('{"v":1e500}'),
    _with_raw_applicability(r'{"v":"\ud800"}'), _with_raw_applicability(r'{"\ud800":1}'),
    _nested_proposal(129), _nested_proposal(2000),
], ids=["null", "array", "json-array", "json-null", "text", "nan", "overflow",
        "surrogate", "surrogate-key", "depth-129", "decoder-limit"])
def test_billed_unusable_content_keeps_receipt(loopback_evolver, content):
    submit, replies, _ = loopback_evolver
    replies.append(_billed_reply(content))
    reply = submit("job-1", {"prompt": "dev"}, {})
    assert reply["proposal"] is None
    assert reply["session_id"] == "resp-1"
    assert reply["usage"] == {"input_tokens": 17, "output_tokens": 3}
    assert reply["budget_units_used"] == 2.0
    assert reply["native_receipt"]["proposal_parse_error"] in {
        "TypeError", "ValueError", "JSONDecodeError", "UnicodeEncodeError", "RecursionError",
    }


def test_billed_choice_and_depth_boundaries(loopback_evolver):
    submit, replies, _ = loopback_evolver
    at_limit = _nested_proposal(128)
    replies.extend([{**_billed_reply(""), "choices": []}, _billed_reply(at_limit)])
    rejected = submit("job-1", {"prompt": "dev"}, {})
    assert rejected["proposal"] is None
    assert rejected["native_receipt"]["proposal_parse_error"] == "IndexError"
    accepted = submit("job-2", {"prompt": "dev"}, {})
    assert accepted["proposal"] == json.loads(at_limit)
    assert "proposal_parse_error" not in accepted["native_receipt"]


@pytest.mark.parametrize("change", [
    {"extra": "unknown"}, {"hypothesis": None}, {"applicability": []},
    {"weight_overrides": {"applicability": True}}, {"cited_evidence": [{"evidence_id": "dev"}]},
])
def test_unconfirmed_billing_requires_proposal_shape(loopback_evolver, change):
    submit, replies, _ = loopback_evolver
    reply = _billed_reply(json.dumps({**_evolver_proposal(), **change}))
    del reply["usage"]
    replies.append(reply)
    with pytest.raises(ValueError):
        submit("job-1", {"prompt": "dev"}, {})


@pytest.mark.parametrize("metadata", [
    {"id": None}, {"id": "  "}, {"id": True}, {"id": 123}, {"id": {}}, {"id": "\ud800"},
    {"id": "x" * 16385}, {"usage": []}, {"usage": {"completion_tokens": 3}},
    {"usage": {"prompt_tokens": False, "completion_tokens": 3}},
    {"usage": {"prompt_tokens": 1, "completion_tokens": 1.5}},
    {"usage": {"prompt_tokens": 1, "completion_tokens": -1}},
    {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": -1}},
], ids=["no-id", "blank", "bool", "int", "object", "surrogate", "oversized", "array",
        "missing-count", "bool-count", "float-count", "negative-count", "negative-total"])
def test_unconfirmed_billing_fails_closed(loopback_evolver, metadata):
    submit, replies, _ = loopback_evolver
    replies.append({**_billed_reply(json.dumps(_evolver_proposal())), **metadata})
    with pytest.raises(ValueError):
        submit("job-1", {"prompt": "dev"}, {})


@pytest.mark.parametrize(("first", "confirmed"), [
    pytest.param(_billed_reply("```json\n{}\n```"), True, id="fenced"),
    pytest.param(_billed_reply(_nested_proposal(129)), True, id="over-depth"),
    pytest.param(_billed_reply("{}"), True, id="billed-empty-object"),
    pytest.param({**_billed_reply("{}"), "usage": None}, False, id="empty-object-no-usage"),
    pytest.param({"id": "resp-1", "choices": [{"message": {"content": '{"candidate_id":"x"}'}}]},
                 False, id="incomplete-no-usage"),
    pytest.param({"id": "resp-1", "choices": []}, False, id="missing-usage"),
    pytest.param({**_billed_reply("bad"), "id": None}, False, id="missing-id"),
    pytest.param({**_billed_reply("{}"), "usage": {}}, False, id="empty-usage"),
    pytest.param(b'{"id":"A","id":"B","usage":{"prompt_tokens":17,"completion_tokens":3}}',
                 False, id="duplicate-id"),
    pytest.param(b'{"id":"resp-1","usage":null,"usage":{"prompt_tokens":17,"completion_tokens":3}}',
                 False, id="duplicate-usage"),
    pytest.param(b'{"id":"resp-1","usage":{"prompt_tokens":900,"prompt_tokens":17,"completion_tokens":3}}',
                 False, id="duplicate-count"),
    pytest.param(_billed_reply(_with_raw_applicability('{"v":1,"v":2}')),
                 True, id="billed-duplicate-proposal-key"),
    pytest.param({**_billed_reply(_with_raw_applicability('{"v":NaN,"v":2}')), "usage": None},
                 False, id="duplicate-proposal-key-no-usage"),
    *[
        pytest.param(
            b'{"id":"resp-1","usage":{"prompt_tokens":17,"completion_tokens":3,'
            b'"prompt_tokens_details":{"cached_tokens":' + token + b'}},"choices":[]}',
            False, id=f"outer-{token.decode()}",
        )
        for token in (b"NaN", b"Infinity", b"-Infinity")
    ],
    pytest.param(_billed_reply(_with_raw_applicability('{"v":NaN}')), True, id="billed-inner-nan"),
    pytest.param([], False, id="non-object"),
    pytest.param(b"not JSON", False, id="invalid-json"),
    pytest.param(None, False, id="lost"),
])
def test_provider_billing_survives_restart(tmp_path, loopback_evolver, first, confirmed):
    from inferrsi.harness.manager.search.indexer_evolution import IndexerEvolutionController

    submit, replies, jobs = loopback_evolver
    replies.append(first)

    def provide(job_id, handoff, delivery_receipt):
        if jobs:
            evidence = delivery_receipt["delivered_evidence"][0]
            proposal = _evolver_proposal(evidence)
            replies.append({
                "id": "resp-2", "choices": [{"message": {"content": json.dumps(proposal)}}],
            })
        return submit(job_id, handoff, delivery_receipt)

    out = tmp_path / "evolution"
    report = run_indexer_evolution(
        output_dir=out, dev_query_suite=_ranking_corpus_suite(), baseline_name="default",
        space=RankingSpace(bounds={"applicability": (0.0, 6.0, 1.0)}, base=DEFAULT_RANKING_POLICY),
        evolution_config={
            "max_rounds": 2, "total_budget_units": 10.0,
            "call_reservation_units": 6.0, "context_bytes": 65536,
        },
        evolver_mode="provider", provider_submit_fn=provide,
        skill_root=_copy_ranking_corpus(tmp_path),
    )
    budget = report["budget"]
    assert IndexerEvolutionController(out).status()["budget"] == budget
    settlement = out / "evolver_jobs" / "round_001" / "settlement.json"
    if not confirmed:
        assert len(jobs) == 1
        assert report["stop_reason"] == "provider_response_lost"
        assert budget["spent_units"] == 0 and budget["reserved_units"] == 6.0
        assert budget["uncertain_calls"][0]["job_id"] == jobs[0]
        assert not settlement.exists()
        return

    assert [r["outcome"] for r in report["rounds"]] == ["rejected_proposal", "retained_h0"]
    assert len(set(jobs)) == len(jobs) == 2
    assert budget["settled_job_ids"] == jobs
    assert budget["spent_units"] == 4.0 and budget["reserved_units"] == 0
    assert budget["uncertain_calls"] == []
    assert (budget["total_input_tokens"], budget["total_output_tokens"]) == (17, 3)
    assert budget["usage_tokens_known"] is False  # Valid second proposal omitted usage.
    receipt = json.loads(settlement.read_text(encoding="utf-8"))
    assert receipt["charged_units"] == 2.0 and receipt["proposal"] is None
    assert receipt["native_receipt"]["response_id"] == "resp-1"


def test_builtin_provider_enforces_fixed_call_cost_before_dispatch(tmp_path, monkeypatch):
    """Built-in provider with fixed cost 1.0 refuses dispatch when budget/reservation is 0.5."""
    from inferrsi.apps.workflows import indexer_evolution as evo_wf
    from inferrsi.apps.workflows.indexer_evolution import make_openai_compatible_provider

    corpus = _copy_ranking_corpus(tmp_path)
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    http_calls: list[object] = []

    def _fail_if_called(request, *, timeout=None, direct_only=False):
        http_calls.append(request)
        raise AssertionError("HTTP adapter should never dispatch when budget < fixed call cost")

    monkeypatch.setenv("TEST_EVOLVER_KEY", "dummy-key")
    monkeypatch.setattr(evo_wf, "_open_provider_request", _fail_if_called)
    adapter = make_openai_compatible_provider(
        base_url="https://127.0.0.1:9999/v1",
        model="mock-evolver",
        api_key_env="TEST_EVOLVER_KEY",
    )
    report = run_indexer_evolution(
        output_dir=tmp_path / "evo_under_budget",
        dev_query_suite=_ranking_corpus_suite("development"),
        baseline_name="default",
        space=space,
        evolution_config={
            "max_rounds": 2,
            "total_budget_units": 0.5,
            "call_reservation_units": 0.5,
            "context_bytes": 65536,
        },
        evolver_mode="provider",
        provider_submit_fn=adapter,
        skill_root=corpus,
    )
    assert len(http_calls) == 0
    assert report["status"] == "completed_h0_retained"
    assert report["stop_reason"] == "budget_exhausted"
    assert report["budget"]["spent_units"] == pytest.approx(0.0)
    assert report["budget"]["effective_remaining_units"] == pytest.approx(0.5)
    assert report["budget"]["evolver_calls_submitted"] == 0


def test_workflow_freezes_retrieval_context_bytes_override_in_plan(tmp_path):
    """Retrieval context_bytes_override is validated pre-plan and frozen in plan.json."""
    corpus = _copy_ranking_corpus(tmp_path)
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    cfg = {
        "max_rounds": 1,
        "total_budget_units": 5.0,
        "call_reservation_units": 1.0,
        "context_bytes": 65536,
    }

    bad_dir = tmp_path / "evo_bad_ctx"
    with pytest.raises(ValueError, match="--context-bytes must be a nonnegative integer"):
        run_indexer_evolution(
            output_dir=bad_dir,
            dev_query_suite=_ranking_corpus_suite("development"),
            baseline_name="default",
            space=space,
            evolution_config=cfg,
            evolver_mode="deterministic",
            context_bytes_override=-1,
            skill_root=corpus,
        )
    assert not bad_dir.exists()

    out_small = tmp_path / "evo_ctx_1"
    out_large = tmp_path / "evo_ctx_262144"
    rep_small = run_indexer_evolution(
        output_dir=out_small,
        dev_query_suite=_ranking_corpus_suite("development"),
        baseline_name="default",
        space=space,
        evolution_config=cfg,
        evolver_mode="deterministic",
        context_bytes_override=1,
        skill_root=corpus,
    )
    rep_large = run_indexer_evolution(
        output_dir=out_large,
        dev_query_suite=_ranking_corpus_suite("development"),
        baseline_name="default",
        space=space,
        evolution_config=cfg,
        evolver_mode="deterministic",
        context_bytes_override=262144,
        skill_root=corpus,
    )
    plan_small = json.loads((out_small / "plan.json").read_text(encoding="utf-8"))
    plan_large = json.loads((out_large / "plan.json").read_text(encoding="utf-8"))
    assert plan_small["retrieval_context_bytes_override"] == 1
    assert plan_large["retrieval_context_bytes_override"] == 262144
    assert rep_small["retrieval_context_bytes_override"] == 1
    assert rep_large["retrieval_context_bytes_override"] == 262144
    assert rep_small["rounds"][0]["dev_summary"]["baseline"]["delivery_rate"] == 0.0
    assert rep_large["rounds"][0]["dev_summary"]["baseline"]["delivery_rate"] == 1.0


def test_workflow_corpus_snapshot_preserves_backend_filter(tmp_path):
    """Queries with filters.backend snapshot the exact backend-filtered corpus."""
    corpus = _copy_ranking_corpus(tmp_path)
    # Add an extra case on a different backend so omitting backend changes the digest.
    cases_dir = corpus / "demo" / "cases"
    (cases_dir / "gamma.md").write_text("qxrankprobe cuda only\n", encoding="utf-8")
    _write_json(
        cases_dir / "gamma.json",
        {
            "id": "case.cuda_only",
            "kind": "case",
            "content": "gamma.md",
            "state": "historical_observation",
            "backend": "cuda",
            "applicability": ["qxrankprobe"],
            "limitations": [],
            "attribution": "Demo",
            "sources": [{"type": "internal", "issue": "local", "artifact": "fixture"}],
        },
    )
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    suite = _ranking_corpus_suite("development")
    suite["cases"][0]["filters"] = {"kind": "case", "backend": "ascend"}
    out = tmp_path / "evo_backend_ascend"
    report = run_indexer_evolution(
        output_dir=out,
        dev_query_suite=suite,
        baseline_name="default",
        space=space,
        evolution_config={
            "max_rounds": 2,
            "total_budget_units": 5.0,
            "call_reservation_units": 1.0,
            "context_bytes": 65536,
        },
        evolver_mode="deterministic",
        skill_root=corpus,
    )
    assert report["status"] == "ready_for_holdout"
    assert "backend=ascend,kinds=case" in report["dev_corpora_sha256"]


def test_isolated_atomic_install_runs_indexer_evolve_and_refuses_bad_backend(tmp_path):
    """Formal atomic installs without skill_library run indexer-evolve on one sealed generation."""
    import os
    import shutil
    import subprocess
    import sys

    from inferrsi.knowledge.atomic_build import build_generation
    from inferrsi.knowledge.atomic_generation import RELEASE_INTAKE_PIN
    from inferrsi.knowledge.catalog import packaged_skill_id
    from tests.knowledge.pinned_library_fixtures import stage_v034_skill_registry
    from tests.knowledge.test_atomic_reader import allow
    from tests.knowledge.test_atomic_workflows import RELEASE, workflow_sources

    skill_names = ("cite-check-downstream-pr", "claim-contract")
    author, pinned = workflow_sources(tmp_path, skill_names)
    subset_skills = json.loads(stage_v034_skill_registry(author, pinned))["skills"]
    staged_atomic = tmp_path / "staged-atomic"
    generation = build_generation(
        author,
        staged_atomic,
        permits=allow,
        source_roots={RELEASE["source_commit"]: pinned},
    )

    site = tmp_path / "site"
    pkg_dst = site / "inferrsi"
    src_pkg = REPO_ROOT / "src/inferrsi"

    def _ignore(directory: str, names: list[str]) -> set[str]:
        rel = Path(directory).relative_to(src_pkg).as_posix()
        ignored = {name for name in names if name == "__pycache__" or name.endswith(".pyc")}
        if rel == "knowledge":
            ignored |= {"atoms", "compositions"}
        elif rel == "knowledge/data":
            ignored.add("skill_library")
        return ignored

    shutil.copytree(src_pkg, pkg_dst, ignore=_ignore)
    shutil.copytree(staged_atomic, pkg_dst / "_atomic")
    (pkg_dst / RELEASE_INTAKE_PIN).write_bytes(f"{generation}\n".encode("ascii"))
    assert not (pkg_dst / "knowledge/data/skill_library").exists()

    cite_stable = packaged_skill_id(
        "cite-check-downstream-pr", subset_skills["cite-check-downstream-pr"]["backend"],
    )
    queries_file = _write_json(
        tmp_path / "atomic_dev.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "atomic-cite",
                    "split": "development",
                    "relevance": "cite check downstream pr",
                    "limit": 5,
                    "context_bytes": 262144,
                    "relevant_ids": [cite_stable],
                },
            ],
        },
    )
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(
        tmp_path / "space.json", {**space.document(), "space_sha256": space.digest()},
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    clean_env = {
        key: value for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "INFERRSI_KNOWLEDGE_GENERATION")
    }
    runner = (
        "import runpy, sys\n"
        "from pathlib import Path\n"
        "site = Path(sys.argv.pop(1)).resolve()\n"
        "sys.path.insert(0, str(site))\n"
        "import inferrsi\n"
        "pkg = Path(inferrsi.__file__).resolve().parent\n"
        "assert pkg.is_relative_to(site), pkg\n"
        "assert not (pkg / 'knowledge/data/skill_library').exists()\n"
        "runpy.run_module('inferrsi', run_name='__main__')\n"
    )

    def _run_isolated(cli_args: list[str]):
        return subprocess.run(
            [sys.executable, "-I", "-c", runner, str(site), *cli_args],
            cwd=outside,
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    out_default = tmp_path / "evo_default"
    out_installed = tmp_path / "evo_installed"
    reports = []
    for out_dir, extra in ((out_default, []), (out_installed, ["--installed-library"])):
        res = _run_isolated([
            "benchmarks", "indexer-evolve",
            "--dev-queries", str(queries_file),
            "--space-file", str(space_file),
            "--output", str(out_dir),
            "--max-rounds", "1",
            "--budget-units", "3.0",
            "--call-reservation-units", "1.0",
            "--evolver-context-bytes", "65536",
            *extra,
        ])
        assert res.returncode == 0, (extra, res.returncode, res.stderr)
        reports.append(json.loads(res.stdout))

    rep_default, rep_installed = reports
    assert rep_default["knowledge_generation"] == generation
    assert rep_installed["knowledge_generation"] == generation
    assert rep_default["dev_corpora_sha256"] == rep_installed["dev_corpora_sha256"]
    assert rep_default["rounds"][0]["dev_summary"]["baseline"]["hit_at_1"] == 1.0
    assert rep_default["rounds"][0]["dev_summary"]["baseline"]["delivery_rate"] == 1.0
    assert rep_default["status"] == "completed_h0_retained"

    # Typo backend refuses with exit 2 and creates zero output directory in both modes.
    bad_backend = _write_json(
        tmp_path / "bad_backend_dev.json",
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "bad-backend",
                    "split": "development",
                    "relevance": "cite check downstream pr",
                    "filters": {"backend": "cdua", "kinds": ["skill"]},
                    "relevant_ids": [cite_stable],
                },
            ],
        },
    )
    bad_out = tmp_path / "evo_bad_backend_never_created"
    bad_run = _run_isolated([
        "benchmarks", "indexer-evolve",
        "--dev-queries", str(bad_backend),
        "--space-file", str(space_file),
        "--output", str(bad_out),
        "--max-rounds", "1",
    ])
    assert bad_run.returncode == 2
    assert "Unknown knowledge backend" in bad_run.stderr
    assert not bad_out.exists()

    with pytest.raises(ValueError, match="Unknown knowledge backend"):
        run_indexer_evolution(
            output_dir=bad_out,
            dev_queries_path=bad_backend,
            baseline_name="default",
            space=space,
            evolution_config={
                "max_rounds": 1,
                "total_budget_units": 3.0,
                "call_reservation_units": 1.0,
                "context_bytes": 65536,
            },
            installed_library=True,
        )
    assert not bad_out.exists()

    # Copying a dev case into heldout (only changing id, split, or using checkout: alias) refuses.
    for variant, extra_filters in (
        ("default", {}),
        ("explicit_kinds", {"kinds": ["case", "skill", "record"]}),
    ):
        copied_atomic_holdout = _write_json(
            tmp_path / f"copied_atomic_holdout_{variant}.json",
            {
                "schema_version": 1,
                "cases": [
                    {
                        "id": f"renamed-atomic-cite-{variant}",
                        "split": "heldout",
                        "relevance": "cite check downstream pr",
                        "limit": 5,
                        "context_bytes": 262144,
                        "filters": extra_filters,
                        "relevant_ids": ["checkout:cite-check-downstream-pr"],
                    },
                ],
            },
        )
        overlap_out = tmp_path / f"evo_atomic_overlap_{variant}"
        overlap_run = _run_isolated([
            "benchmarks", "indexer-evolve",
            "--dev-queries", str(queries_file),
            "--heldout-queries", str(copied_atomic_holdout),
            "--space-file", str(space_file),
            "--output", str(overlap_out),
            "--max-rounds", "1",
        ])
        assert overlap_run.returncode == 2
        assert "duplicates development case" in overlap_run.stderr
        assert not overlap_out.exists()

    # Missing provider API key env var fails pre-dispatch with exit 2 and zero output directory.
    missing_key_out = tmp_path / "evo_atomic_missing_key_never_created"
    missing_key_run = _run_isolated([
        "benchmarks", "indexer-evolve",
        "--dev-queries", str(queries_file),
        "--space-file", str(space_file),
        "--mode", "provider",
        "--provider-base-url", "https://127.0.0.1:9999/v1",
        "--model", "mock-evolver",
        "--api-key-env", "INFERRSI_UNSET_EVOLVER_TEST_KEY",
        "--output", str(missing_key_out),
        "--max-rounds", "1",
    ])
    assert missing_key_run.returncode == 2
    assert "INFERRSI_UNSET_EVOLVER_TEST_KEY" in missing_key_run.stderr
    assert not missing_key_out.exists()


def test_cli_refuses_copied_dev02_holdout_and_missing_provider_key_with_zero_writes(
    tmp_path, monkeypatch, capsys,
):
    """Renaming dev02 into heldout or omitting provider API key fails before plan/dispatch."""
    from inferrsi.apps.workflows.indexer_evolution import make_openai_compatible_provider

    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(
        tmp_path / "space.json", {**space.document(), "space_sha256": space.digest()},
    )
    dev_doc = json.loads(DEV_FIXTURE.read_text(encoding="utf-8"))
    dev02 = next(case for case in dev_doc["cases"] if case["id"] == "dev02")
    # Both empty filters and explicit default kinds=["case", "skill", "record"] are rejected.
    for variant, extra_filters in (
        ("empty_filters", {}),
        ("explicit_default_kinds", {"kinds": ["case", "skill", "record"]}),
    ):
        copied_holdout = _write_json(
            tmp_path / f"copied_dev02_{variant}.json",
            {
                "schema_version": 1,
                "cases": [
                    {
                        **dev02,
                        "id": f"held-copy-dev02-{variant}",
                        "split": "heldout",
                        "filters": {**(dev02.get("filters") or {}), **extra_filters},
                    },
                ],
            },
        )
        overlap_dir = tmp_path / f"overlap_out_{variant}"
        with pytest.raises(SystemExit) as exc:
            main([
                "benchmarks", "indexer-evolve",
                "--dev-queries", str(DEV_FIXTURE),
                "--heldout-queries", str(copied_holdout),
                "--space-file", str(space_file),
                "--mode", "deterministic",
                "--installed-library",
                "--output", str(overlap_dir),
            ])
        assert exc.value.code == 2
        assert "duplicates development case 'dev02'" in capsys.readouterr().err
        assert not overlap_dir.exists()

    monkeypatch.delenv("INFERRSI_MISSING_API_KEY_ENV", raising=False)
    missing_key_dir = tmp_path / "missing_key_out"
    with pytest.raises(SystemExit) as exc2:
        main([
            "benchmarks", "indexer-evolve",
            "--dev-queries", str(DEV_FIXTURE),
            "--space-file", str(space_file),
            "--mode", "provider",
            "--provider-base-url", "https://127.0.0.1:9999/v1",
            "--model", "mock-evolver",
            "--api-key-env", "INFERRSI_MISSING_API_KEY_ENV",
            "--installed-library",
            "--output", str(missing_key_dir),
        ])
    assert exc2.value.code == 2
    assert "INFERRSI_MISSING_API_KEY_ENV" in capsys.readouterr().err
    assert not missing_key_dir.exists()

    # Defense-in-depth: direct adapter call with missing key returns not_created (never raises).
    adapter = make_openai_compatible_provider(
        base_url="https://127.0.0.1:9999/v1",
        model="mock-evolver",
        api_key_env="INFERRSI_MISSING_API_KEY_ENV",
    )
    direct = adapter("job-direct-1", {"prompt": "test"}, {})
    assert direct["creation_outcome"] == "not_created"
    assert "INFERRSI_MISSING_API_KEY_ENV" in direct["native_receipt"]["error"]


def test_provider_enforces_tls_for_remote_and_no_credentials_on_loopback_http(
    tmp_path, monkeypatch, capsys,
):
    """Remote plaintext http:// is rejected; loopback http:// enforces a no-credential boundary."""
    import io
    import urllib.request

    from inferrsi.apps.workflows.indexer_evolution import make_openai_compatible_provider

    # 1. Remote plaintext HTTP endpoints (hostname, IP, wildcard) are refused at construction.
    for bad_url in (
        "http://api.example.invalid/v1",
        "http://192.0.2.10:8000/v1",
        "http://0.0.0.0:8000/v1",
        "http://[::ffff:192.0.2.10]:8000/v1",
    ):
        with pytest.raises(ValueError, match="Remote provider base_url must use https://"):
            make_openai_compatible_provider(base_url=bad_url, model="mock-evolver")

    # Embedded userinfo credentials in URL are also refused.
    with pytest.raises(ValueError, match="userinfo"):
        make_openai_compatible_provider(
            base_url="https://user:secret@api.example.invalid/v1", model="mock-evolver",
        )

    # 2. Plaintext loopback http:// rejects explicit api_key_env (no Bearer creds over plaintext).
    for loop_url in (
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
    ):
        with pytest.raises(ValueError, match="Plaintext loopback http://"):
            make_openai_compatible_provider(
                base_url=loop_url, model="mock-evolver", api_key_env="OPENAI_API_KEY",
            )

    # 3. CLI rejects remote plaintext http:// before writing any output directory.
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(
        tmp_path / "space.json", {**space.document(), "space_sha256": space.digest()},
    )
    remote_http_out = tmp_path / "remote_http_out"
    with pytest.raises(SystemExit) as exc:
        main([
            "benchmarks", "indexer-evolve",
            "--dev-queries", str(DEV_FIXTURE),
            "--space-file", str(space_file),
            "--mode", "provider",
            "--provider-base-url", "http://api.example.invalid/v1",
            "--model", "mock-evolver",
            "--installed-library",
            "--output", str(remote_http_out),
        ])
    assert exc.value.code == 2
    assert "must use https://" in capsys.readouterr().err
    assert not remote_http_out.exists()

    # 4. Unauthenticated loopback http:// sends NO Authorization header even if env var is set;
    #    https:// sends Authorization: Bearer strictly to the configured origin and refuses
    #    redirects (301/302/303/307/308, cross-origin HTTPS or HTTP downgrade) through the real
    #    _NoRedirectHandler opener without dispatching any follow-up request.
    import urllib.response
    from email.message import Message

    captured_requests: list[urllib.request.Request] = []
    redirect_spec: dict[str, object] = {"code": None, "location": None}

    def _make_response(request: urllib.request.Request):
        captured_requests.append(request)
        code = redirect_spec["code"]
        if code is not None:
            headers = Message()
            headers["Location"] = str(redirect_spec["location"])
            resp = urllib.response.addinfourl(
                io.BytesIO(b""), headers, request.full_url, code=int(code),
            )
            resp.msg = "Redirect"
            return resp
        payload = json.dumps({
            "id": "resp-mock",
            "choices": [{"message": {"content": json.dumps({"candidate_id": "c1"})}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }).encode("utf-8")
        headers = Message()
        headers["Content-Type"] = "application/json"
        resp = urllib.response.addinfourl(
            io.BytesIO(payload), headers, request.full_url, code=200,
        )
        resp.msg = "OK"
        return resp

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setattr(
        urllib.request.HTTPHandler, "http_open", lambda self, req: _make_response(req),
    )
    monkeypatch.setattr(
        urllib.request.HTTPSHandler, "https_open", lambda self, req: _make_response(req),
    )

    local_adapter = make_openai_compatible_provider(
        base_url="http://127.0.0.1:8000/v1", model="local-dev",
    )
    local_adapter.preflight()
    local_adapter("job-local", {"prompt": "dev prompt"}, {})
    assert len(captured_requests) == 1
    assert captured_requests[0].get_header("Authorization") is None

    tls_adapter = make_openai_compatible_provider(
        base_url="https://api.example.invalid/v1", model="remote-tls",
    )
    tls_adapter.preflight()
    tls_adapter("job-tls", {"prompt": "dev prompt"}, {})
    assert len(captured_requests) == 2
    assert captured_requests[1].get_header("Authorization") == "Bearer test-only-placeholder"

    # 5. Redirects (both cross-origin HTTPS and HTTPS->HTTP downgrade) are rejected before any
    #    follow-up request is sent, keeping Authorization strictly on the configured HTTPS origin.
    for status_code, location in (
        (301, "https://other-origin.invalid/v1/chat/completions"),
        (302, "http://attacker.invalid/steal"),
        (303, "https://other-origin.invalid/other"),
        (307, "https://other-origin.invalid/v1/chat/completions"),
        (308, "http://attacker.invalid/downgrade"),
    ):
        captured_requests.clear()
        redirect_spec["code"] = status_code
        redirect_spec["location"] = location
        with pytest.raises(
            ValueError, match=f"redirects are not permitted \\(status {status_code}\\)",
        ):
            tls_adapter(f"job-redir-{status_code}", {"prompt": "dev prompt"}, {})
        assert len(captured_requests) == 1
        assert captured_requests[0].full_url == "https://api.example.invalid/v1/chat/completions"

    # 6. Plaintext loopback http:// must bypass environment proxies (direct local transport only)
    #    even when HTTP_PROXY/http_proxy/ALL_PROXY/all_proxy are set in the process environment.
    redirect_spec["code"] = None
    redirect_spec["location"] = None
    captured_requests.clear()
    for var in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(var, "http://proxy.example.invalid:3128")
    local_adapter("job-local-direct", {"prompt": "dev prompt"}, {})
    assert len(captured_requests) == 1
    assert captured_requests[0].host == "127.0.0.1:8000"
    assert captured_requests[0].selector == "/v1/chat/completions"
    assert captured_requests[0].get_header("Authorization") is None
