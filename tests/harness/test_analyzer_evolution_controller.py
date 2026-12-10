"""Harness controller, interrupted-provider recovery, single-use holdout & CLI tests (P2-S2)."""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from inferrsi.apps.cli import main as cli_main
from inferrsi.apps.workflows.analyzer_evolution import (
    make_analyzer_openai_provider,
    run_analyzer_evolution,
)
from inferrsi.benchmark.analyzer_evolution import (
    canonical_weight_key,
    check_rerun_agreement,
    evaluate_holdout_gate,
    select_development_candidate,
    validate_evolution_config,
    validate_proposal_envelope,
)
from inferrsi.harness.analyzer import DEFAULT_ANALYSIS_POLICY, AnalysisSpace
from inferrsi.harness.manager.search.analyzer_evolution import (
    AnalyzerEvolutionController,
    ProviderNotCreatedError,
    pack_analyzer_evolver_context,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests/fixtures/analyzer"
DEV_SUITE = FIXTURES_DIR / "development.json"
HELDOUT_SUITE = FIXTURES_DIR / "heldout.json"

SPACE = AnalysisSpace(
    bounds={
        "paired_confirmed_regression": (0.0, 1.5, 0.5),
        "min_share": (0.0, 0.2, 0.1),
    },
    base=DEFAULT_ANALYSIS_POLICY,
)
H0_RECEIPT = DEFAULT_ANALYSIS_POLICY.receipt()


def _sha256_payload(payload: object) -> str:
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _wkey(weights: dict) -> str:
    return json.dumps(list(canonical_weight_key(weights)), separators=(",", ":"))


def _fake_report(
    split: str, status: str, *, hit_rate: float = 0.75, hits: int = 3, suite_sha: str = "d" * 64,
) -> dict:
    return {
        "schema_version": 1,
        "kind": "analyzer_comparison",
        "primary_metric": "top_k_hit_rate",
        "top_k": 1,
        "tolerance": 0.0,
        "splits": [split],
        "summary": {
            "baseline": {
                "case_count": 7,
                "available_cases": 4,
                "unavailable_cases": 3,
                "top_k": 1,
                "top_k_hits": 2,
                "top_k_hit_rate": 0.5,
                "empty_available_count": 0,
                "unexpected_unavailable_count": 0,
                "unavailable_preserved_count": 3,
                "unavailable_preservation_rate": 1.0,
                "exact_replay_consistent": True,
                "safety_gates_passed": True,
            },
            "candidate": {
                "case_count": 7,
                "available_cases": 4,
                "unavailable_cases": 3,
                "top_k": 1,
                "top_k_hits": hits,
                "top_k_hit_rate": hit_rate,
                "empty_available_count": 0,
                "unexpected_unavailable_count": 0,
                "unavailable_preserved_count": 3,
                "unavailable_preservation_rate": 1.0,
                "exact_replay_consistent": True,
                "safety_gates_passed": True,
            },
        },
        "delta": {
            "top_k_hit_rate": hit_rate - 0.5,
            "top_k_hits": hits - 2,
            "empty_available_count": 0,
            "unexpected_unavailable_count": 0,
            "unavailable_preservation_rate": 0.0,
        },
        "case_changes": {
            "improved": ["dev02-confirmed-regression"] if status == "improved" else [],
            "regressed": [],
            "unchanged": ["dev01-dominant-stage"],
        },
        "conclusion": {
            "status": status,
            "reason": "test",
            "is_formal_pass": False,
            "claim_scope": "offline_cpu_paired_profile_comparison_only",
            "note": "Offline CPU only.",
        },
        "metadata": {
            "suite_sha256": suite_sha,
            "baseline_policy": {"config_sha256": H0_RECEIPT["config_sha256"]},
            "candidate_policy": {"config_sha256": "e" * 64},
        },
    }


def _proposal_for(cid: str, reg_val: float, ev_id: str, ev_sha: str) -> dict:
    return {
        "parent_rule_id": H0_RECEIPT["id"],
        "parent_config_sha256": H0_RECEIPT["config_sha256"],
        "candidate_id": cid,
        "weight_overrides": {"paired_confirmed_regression": reg_val},
        "hypothesis": f"Raise confirmed regression weight to {reg_val}.",
        "cited_evidence": [{"evidence_id": ev_id, "sha256": ev_sha}],
        "applicability": "Offline CPU development paired profiles.",
    }


def test_harness_analyzer_evolution_has_no_benchmark_knowledge_or_apps_imports():
    source = (
        REPO_ROOT / "src/inferrsi/harness/manager/search/analyzer_evolution.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = ("inferrsi.benchmark", "inferrsi.knowledge", "inferrsi.apps")

    def _is_forbidden(name: str) -> bool:
        return any(name == prefix or name.startswith(f"{prefix}.") for prefix in forbidden)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not _is_forbidden(alias.name), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not _is_forbidden(mod), mod


def test_delivery_boundary_omitted_evidence_and_heldout_leakage_refusal(tmp_path):
    p1 = {"case": "dev01", "note": "a" * 80}
    p2 = {"case": "dev02", "note": "b" * 400}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    ev2 = {
        "evidence_id": "ev2",
        "split": "development",
        "payload": p2,
        "expected_sha256": _sha256_payload(p2),
    }

    # Held-out evidence can never enter the Evolver context.
    with pytest.raises(ValueError, match="cannot enter the development Evolver context"):
        pack_analyzer_evolver_context(
            [{**ev1, "split": "heldout"}],
            parent_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            context_bytes=16384,
        )

    one_ctx, _ = pack_analyzer_evolver_context(
        [ev1],
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=16384,
    )
    tight_budget = len(one_ctx.encode("utf-8")) + 10
    ctx, receipt = pack_analyzer_evolver_context(
        [ev1, ev2],
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=tight_budget,
    )
    assert hashlib.sha256(ctx.encode("utf-8")).hexdigest() == receipt["context_sha256"]
    assert [item["evidence_id"] for item in receipt["delivered_evidence"]] == ["ev1"]
    assert [item["evidence_id"] for item in receipt["omitted_evidence"]] == ["ev2"]

    # Controller rejects a proposal citing ev2 with zero dev evaluations.
    ctrl = AnalyzerEvolutionController(tmp_path / "evo")
    cfg = validate_evolution_config({
        "max_rounds": 2,
        "total_budget_units": 5.0,
        "call_reservation_units": 1.0,
        "context_bytes": tight_budget,
    })
    ctrl.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    dev_calls = 0

    def _eval_dev(_cand):
        nonlocal dev_calls
        dev_calls += 1
        return _fake_report("development", "improved")

    res = ctrl.run_round(
        evidence_items=[ev1, ev2],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=_eval_dev,
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=lambda _jid, _p, _dr, _r: {
            "session_id": "sid-1",
            "proposal": _proposal_for("cand-bad", 1.0, "ev2", ev2["expected_sha256"]),
        },
    )
    assert res["outcome"] == "proposal_rejected"
    assert "omitted at the delivery boundary" in res["reason"]
    assert dev_calls == 0


def test_interrupted_provider_reservation_recovery_and_single_use_holdout(tmp_path):
    p1 = {"case": "dev02", "miss": True}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    ctrl = AnalyzerEvolutionController(tmp_path / "evo-interrupt")
    cfg = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 3.0,
        "call_reservation_units": 1.5,
        "context_bytes": 16384,
    })
    ctrl.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
        heldout_suite_sha256="h" * 64,
    )

    # Provider fails before creation -> reservation refunded cleanly.
    not_created = ctrl.run_round(
        evidence_items=[ev1],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report("development", "improved"),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=lambda *_a: (_ for _ in ()).throw(ProviderNotCreatedError("missing key")),
    )
    assert not_created["outcome"] == "provider_not_created"
    view = ctrl.status()
    assert view["budget"]["spent_units"] == 0.0
    assert view["budget"]["reserved_units"] == 0.0
    assert view["budget"]["evolver_calls_not_created"] == 1

    # Stand-in provider drops response AFTER dispatch -> reservation stays held!
    interrupted = ctrl.run_round(
        evidence_items=[ev1],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report("development", "improved"),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=lambda *_a: (_ for _ in ()).throw(ConnectionResetError("dropped mid-reply")),
    )
    assert interrupted["outcome"] == "provider_call_interrupted"
    assert interrupted["reservation_held"] is True
    view = ctrl.status()
    assert view["budget"]["reserved_units"] == 1.5
    assert view["budget"]["effective_remaining_units"] == 1.5
    assert len(view["budget"]["uncertain_calls"]) == 1

    # Starting a new round while interrupted call is pending is forbidden.
    with pytest.raises(ValueError, match="pending reconciliation"):
        ctrl.run_round(
            evidence_items=[ev1],
            validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
                p, parent_receipt=pr, delivery_receipt=dr
            ),
            build_candidate=lambda v: SPACE.apply(
                v["candidate_id"], v["weight_overrides"]
            ).receipt(),
            weight_key_for=_wkey,
            evaluate_development=lambda _c: _fake_report("development", "improved"),
            select_development=select_development_candidate,
            check_rerun=check_rerun_agreement,
            provider=lambda *_a: {"proposal": {}},
        )

    # Reconcile interrupted call with recovered proposal -> settles budget & freezes winner!
    recovered = ctrl.reconcile_provider_call(
        outcome="reconciled",
        charged_units=1.0,
        usage={"input_tokens": 500, "output_tokens": 120},
        proposal=_proposal_for("cand-recovered", 1.0, "ev1", ev1["expected_sha256"]),
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report("development", "improved"),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
    )
    assert recovered["outcome"] == "frozen_for_holdout"
    view = ctrl.status()
    assert view["status"] == "ready_for_holdout"
    assert view["budget"]["reserved_units"] == 0.0
    assert view["budget"]["spent_units"] == 1.0
    assert view["budget"]["total_input_tokens"] == 500
    assert view["budget"]["total_output_tokens"] == 120

    # Single-use held-out gate accepts H1 once and refuses any second evaluation.
    hold_res = ctrl.evaluate_holdout(
        evaluate_heldout=lambda _c: _fake_report("heldout", "improved", hit_rate=1.0, hits=2),
        evaluate_gate=evaluate_holdout_gate,
    )
    assert hold_res["gate"]["decision"] == "accept_h1"
    assert ctrl.status()["status"] == "accepted_h1"
    assert ctrl.status()["holdout_claimed"] is True

    with pytest.raises(ValueError, match="already been claimed"):
        ctrl.evaluate_holdout(
            evaluate_heldout=lambda _c: _fake_report("heldout", "improved"),
            evaluate_gate=evaluate_holdout_gate,
        )

    # Holdout evaluation error still permanently locks holdout and retains H0.
    ctrl_err = AnalyzerEvolutionController(tmp_path / "evo-holdout-err")
    ctrl_err.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
        heldout_suite_sha256="h" * 64,
    )
    ctrl_err.run_round(
        evidence_items=[ev1],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report("development", "improved"),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=lambda *_a: {
            "session_id": "sid-err",
            "proposal": _proposal_for("cand-err", 1.0, "ev1", ev1["expected_sha256"]),
        },
    )
    err_res = ctrl_err.evaluate_holdout(
        evaluate_heldout=lambda _c: (_ for _ in ()).throw(RuntimeError("boom")),
        evaluate_gate=evaluate_holdout_gate,
    )
    assert err_res["gate"]["decision"] == "retain_h0"
    assert err_res["gate"]["reason"] == "holdout_evaluation_error"
    assert ctrl_err.status()["holdout_claimed"] is True
    assert ctrl_err.status()["selected_rule"] == H0_RECEIPT
    with pytest.raises(ValueError, match="already been claimed"):
        ctrl_err.evaluate_holdout(
            evaluate_heldout=lambda _c: _fake_report("heldout", "improved"),
            evaluate_gate=evaluate_holdout_gate,
        )


def test_mandatory_rerun_mismatch_retains_h0_and_never_freezes(tmp_path):
    p1 = {"case": "dev02"}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    ctrl = AnalyzerEvolutionController(tmp_path / "evo-rerun-drift")
    cfg = validate_evolution_config({
        "max_rounds": 1,
        "total_budget_units": 2.0,
        "call_reservation_units": 1.0,
        "context_bytes": 16384,
    })
    ctrl.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    calls = {"n": 0}

    def _flaky_dev(_cand):
        calls["n"] += 1
        if calls["n"] == 1:
            return _fake_report("development", "improved", hit_rate=0.75, hits=3)
        return _fake_report("development", "improved", hit_rate=0.50, hits=2)

    rec = ctrl.run_round(
        evidence_items=[ev1],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=_flaky_dev,
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=lambda *_a: {
            "session_id": "sid-flaky",
            "proposal": _proposal_for("cand-flaky", 1.0, "ev1", ev1["expected_sha256"]),
        },
    )
    assert calls["n"] == 2
    assert rec["outcome"] == "rerun_retained_h0"
    assert rec["reason"] == "rerun_metric_mismatch:top_k_hit_rate"
    assert ctrl.status()["status"] == "completed_h0_retained"
    assert ctrl.status()["frozen_candidate"] is None


def test_end_to_end_cpu_deterministic_provider_and_cli_on_shipped_fixtures(tmp_path, capsys):
    before = {p: p.read_bytes() for p in FIXTURES_DIR.rglob("*") if p.is_file()}
    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document()), encoding="utf-8")

    # 1. CLI deterministic control run with single-use held-out gate on shipped CPU fixtures.
    out_det = tmp_path / "det-run"
    rc = cli_main([
        "benchmarks",
        "analyzer-evolve",
        "--dev-suite",
        str(DEV_SUITE),
        "--heldout-suite",
        str(HELDOUT_SUITE),
        "--space-file",
        str(space_path),
        "--mode",
        "deterministic",
        "--max-rounds",
        "6",
        "--h0-control-repeats",
        "2",
        "--evaluate-holdout",
        "--output",
        str(out_det),
    ])
    assert rc == 0
    det_report = json.loads(capsys.readouterr().out)
    assert det_report["kind"] == "analyzer_evolution_report"
    assert det_report["status"] == "accepted_h1"
    assert det_report["is_formal_pass"] is False
    assert det_report["holdout_claimed"] is True
    assert det_report["holdout_decision"]["decision"] == "accept_h1"
    assert det_report["h0_control"]["repeats_completed"] == 2
    assert det_report["h0_control"]["all_consistent"] is True
    assert det_report["selected_rule"]["weights"]["paired_confirmed_regression"] > 0.0

    # Re-evaluating heldout via --resume --evaluate-holdout is unconditionally refused.
    with pytest.raises(ValueError, match="already been claimed"):
        run_analyzer_evolution(
            output_dir=out_det,
            dev_suite_path=DEV_SUITE,
            heldout_suite_path=HELDOUT_SUITE,
            space_file=space_path,
            mode="deterministic",
            evaluate_holdout=True,
            resume=True,
        )

    # 2. Online provider mode via injected stand-in provider on shipped CPU fixtures.
    out_prov = tmp_path / "prov-run"

    def _standin_provider(_jid, _prompt, delivery_receipt, round_index):
        ev = delivery_receipt["delivered_evidence"][0]
        return {
            "session_id": f"standin-r{round_index}",
            "usage": {"input_tokens": 300, "output_tokens": 90},
            "charged_units": 1.0,
            "proposal": {
                "parent_rule_id": H0_RECEIPT["id"],
                "parent_config_sha256": H0_RECEIPT["config_sha256"],
                "candidate_id": f"llm-r{round_index}-reg-1",
                "weight_overrides": {"paired_confirmed_regression": 1.0},
                "hypothesis": (
                    "Boost confirmed regressions to lift dev02 without regressing others."
                ),
                "cited_evidence": [{"evidence_id": ev["evidence_id"], "sha256": ev["sha256"]}],
                "applicability": "Synthetic CPU paired-Profile contract fixtures.",
            },
        }

    prov_report = run_analyzer_evolution(
        output_dir=out_prov,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        mode="provider",
        max_rounds=2,
        evaluate_holdout=True,
        provider=_standin_provider,
    )
    assert prov_report["status"] == "accepted_h1"
    assert prov_report["rounds_attempted"] == 1
    assert prov_report["budget"]["total_input_tokens"] == 300
    assert prov_report["budget"]["total_output_tokens"] == 90
    assert prov_report["selected_rule"]["id"] == "llm-r1-reg-1"

    # 3. Overlapping dev/heldout suites rejected before creating output dir.
    bad_root = tmp_path / "overlap"
    shutil.copytree(FIXTURES_DIR, bad_root)
    bad_hold = json.loads((bad_root / "heldout.json").read_text(encoding="utf-8"))
    dev_doc = json.loads((bad_root / "development.json").read_text(encoding="utf-8"))
    bad_hold["cases"][0]["id"] = dev_doc["cases"][0]["id"]
    bad_hold_path = bad_root / "bad-heldout.json"
    bad_hold_path.write_text(json.dumps(bad_hold), encoding="utf-8")
    out_overlap = tmp_path / "should-not-exist"
    with pytest.raises(ValueError, match="overlaps development case ID"):
        run_analyzer_evolution(
            output_dir=out_overlap,
            dev_suite_path=bad_root / "development.json",
            heldout_suite_path=bad_hold_path,
            space_file=space_path,
        )
    assert not out_overlap.exists()

    # 4. OpenAI provider URL/credential boundary checks.
    with pytest.raises(ValueError, match="must use https://"):
        make_analyzer_openai_provider(base_url="http://example.com/v1", model="m")
    with pytest.raises(ValueError, match="cannot send Bearer credentials"):
        make_analyzer_openai_provider(
            base_url="http://127.0.0.1:8000/v1", model="m", api_key_env="OPENAI_API_KEY"
        )
    with pytest.raises(ValueError, match="credentials in userinfo"):
        make_analyzer_openai_provider(base_url="https://user:pass@example.com/v1", model="m")

    # Strictly read-only over all fixture files.
    after = {p: p.read_bytes() for p in FIXTURES_DIR.rglob("*") if p.is_file()}
    assert before == after


def test_settlement_enforces_reservation_upper_bound_and_prior_round_feedback(tmp_path):
    p1 = {"case": "dev02"}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    cfg = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 2.0,
        "call_reservation_units": 1.0,
        "context_bytes": 16384,
    })

    # 1. Provider reporting charged_units > call_reservation_units is rejected; reservation stays
    #    held and spent_units cannot exceed total_budget_units.
    ctrl = AnalyzerEvolutionController(tmp_path / "evo-overcharge")
    ctrl.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    with pytest.raises(ValueError, match="call_reservation_units upper bound"):
        ctrl.run_round(
            evidence_items=[ev1],
            validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
                p, parent_receipt=pr, delivery_receipt=dr
            ),
            build_candidate=lambda v: SPACE.apply(
                v["candidate_id"], v["weight_overrides"]
            ).receipt(),
            weight_key_for=_wkey,
            evaluate_development=lambda _c: _fake_report("development", "no_change", hit_rate=0.5),
            select_development=select_development_candidate,
            check_rerun=check_rerun_agreement,
            provider=lambda *_a: {
                "session_id": "sid-over",
                "charged_units": 2.5,
                "proposal": _proposal_for("cand-over", 0.5, "ev1", ev1["expected_sha256"]),
            },
        )
    st = ctrl.status()
    assert st["budget"]["spent_units"] == 0.0
    assert st["budget"]["reserved_units"] == 1.0
    assert st["pending_provider_job"] is not None

    # 2. Manual reconcile_provider_call above call_reservation_units is also rejected.
    with pytest.raises(ValueError, match="call_reservation_units upper bound"):
        ctrl.reconcile_provider_call(outcome="reconciled", charged_units=1.5)
    assert ctrl.status()["budget"]["spent_units"] == 0.0

    # Reconciling within the reservation succeeds and records dev metrics for the next round.
    rec1 = ctrl.reconcile_provider_call(
        outcome="reconciled",
        charged_units=0.8,
        proposal=_proposal_for("cand-r1", 0.5, "ev1", ev1["expected_sha256"]),
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report(
            "development", "no_change", hit_rate=0.5, hits=2
        ),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
    )
    assert rec1["dev_top_k_hit_rate"] == 0.5
    assert rec1["dev_delta_top_k_hit_rate"] == 0.0
    assert ctrl.status()["budget"]["spent_units"] == pytest.approx(0.8)

    # 3. Round 2 Evolver context includes prior_rounds metric feedback (dev_top_k_hit_rate & delta).
    seen_prompts: list[str] = []

    def _capture_provider(_jid, prompt_text, _dr, _ridx):
        seen_prompts.append(prompt_text)
        return {
            "session_id": "sid-r2",
            "charged_units": 0.5,
            "proposal": _proposal_for("cand-r2", 1.0, "ev1", ev1["expected_sha256"]),
        }

    ctrl.run_round(
        evidence_items=[ev1],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report("development", "improved"),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=_capture_provider,
    )
    assert seen_prompts
    header_line = seen_prompts[0].splitlines()[1]
    header_doc = json.loads(header_line)
    assert header_doc["prior_rounds"][0]["dev_conclusion"] == "no_change"
    assert header_doc["prior_rounds"][0]["dev_top_k_hit_rate"] == 0.5
    assert header_doc["prior_rounds"][0]["dev_delta_top_k_hit_rate"] == 0.0


def test_malformed_holdout_result_raises_value_error(tmp_path):
    ctrl = AnalyzerEvolutionController(tmp_path / "evo-bad-holdout")
    cfg = validate_evolution_config({
        "max_rounds": 1,
        "total_budget_units": 1.0,
        "call_reservation_units": 1.0,
        "context_bytes": 16384,
    })
    ctrl.initialize(
        evolver_mode="deterministic",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    state = json.loads((tmp_path / "evo-bad-holdout" / "state.json").read_text(encoding="utf-8"))
    (tmp_path / "evo-bad-holdout" / "holdout_claim.json").write_text(
        json.dumps({"plan_digest": state["plan_digest"]}), encoding="utf-8"
    )
    (tmp_path / "evo-bad-holdout" / "holdout_result.json").write_text(
        json.dumps({"gate": None}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing a valid gate object"):
        ctrl.status()
