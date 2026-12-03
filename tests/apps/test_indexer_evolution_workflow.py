"""End-to-end CPU workflow and CLI tests for P1 Indexer evolution (P1-S2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows.indexer_evolution import run_indexer_evolution
from inferrsi.knowledge.ranking_policy import (
    DEFAULT_RANKING_POLICY,
    RankingPolicy,
    RankingSpace,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_FIXTURE = REPO_ROOT / "tests/fixtures/indexer/development.json"


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_cli_deterministic_evolution_runs_end_to_end_on_dev_fixture(tmp_path, capsys):
    """Deterministic control finds improvement on dev fixture, reruns, and gates holdout."""
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 2.0)}, base=DEFAULT_RANKING_POLICY)
    space_file = _write_json(
        tmp_path / "space.json", {**space.document(), "space_sha256": space.digest()},
    )
    # Synthetic heldout suite in tmp_path so repo heldout.json remains sealed.
    synthetic_holdout = _write_json(
        tmp_path / "synthetic_holdout.json",
        {
            "schema_version": 1,
            "label_scope": "synthetic CPU workflow test only",
            "cases": [
                {
                    "id": "synth-h1",
                    "split": "heldout",
                    "relevance": "P2pNccl KV transfer completion",
                    "limit": 5,
                    "context_bytes": 262144,
                    "relevant_ids": ["inferrsi.cuda.skills.audit_afd_p2p_exchanges"],
                },
            ],
        },
    )
    out_dir = tmp_path / "evo_out"

    code = main([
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
    ])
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


def test_cli_dev_session_ingests_service_reuse_session_end_to_end(tmp_path, capsys):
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

    code = main([
        "benchmarks", "indexer-evolve",
        "--dev-session", str(svc),
        "--dev-queries", str(DEV_FIXTURE),
        "--space-file", str(space_file),
        "--mode", "deterministic",
        "--max-rounds", "2",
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

    monkeypatch.setattr(wf_mod, "compare_indexer_policies", _mutate_after_rerun)
    out_holdout = tmp_path / "evo_corpus_holdout_tamper"
    with pytest.raises(
        ValueError, match="Held-out knowledge corpus changed after evolution plan freeze",
    ):
        run_indexer_evolution(
            output_dir=out_holdout,
            dev_query_suite=_ranking_corpus_suite("development"),
            heldout_query_suite=_ranking_corpus_suite("heldout"),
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


def test_builtin_provider_enforces_fixed_call_cost_before_dispatch(tmp_path, monkeypatch):
    """Built-in provider with fixed cost 1.0 refuses dispatch when budget/reservation is 0.5."""
    import urllib.request

    from inferrsi.apps.workflows.indexer_evolution import make_openai_compatible_provider

    corpus = _copy_ranking_corpus(tmp_path)
    space = RankingSpace(bounds={"applicability": (0.0, 6.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
    http_calls: list[object] = []

    def _fail_if_called(request, timeout=None):
        http_calls.append(request)
        raise AssertionError("HTTP adapter should never dispatch when budget < fixed call cost")

    monkeypatch.setenv("TEST_EVOLVER_KEY", "dummy-key")
    monkeypatch.setattr(urllib.request, "urlopen", _fail_if_called)
    adapter = make_openai_compatible_provider(
        base_url="http://127.0.0.1:9999/v1",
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
