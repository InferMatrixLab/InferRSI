"""End-to-end CPU workflow and CLI tests for P1 Indexer evolution (P1-S2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows.indexer_evolution import run_indexer_evolution
from inferrsi.knowledge.ranking_policy import DEFAULT_RANKING_POLICY, RankingSpace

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
    assert (out_dir / "holdout_claim.json").is_file()
    assert (out_dir / "holdout_result.json").is_file()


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
