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
    assert view["budget"]["usage_tokens_known"] is True
    assert view["budget"]["total_input_tokens"] == 500
    assert view["budget"]["total_output_tokens"] == 120

    # Equal-budget repeated H0 control must complete before held-out acceptance.
    with pytest.raises(ValueError, match="Equal-budget repeated H0 control"):
        ctrl.evaluate_holdout(
            evaluate_heldout=lambda _c: _fake_report(
                "heldout", "improved", hit_rate=1.0, hits=2, suite_sha="h" * 64
            ),
            evaluate_gate=evaluate_holdout_gate,
        )
    ctrl.run_h0_control(
        evaluate_h0_control=lambda _i: _fake_report(
            "development", "no_change", hit_rate=0.5, hits=2, suite_sha="d" * 64
        )
    )

    # Single-use held-out gate accepts H1 once and refuses any second evaluation.
    hold_res = ctrl.evaluate_holdout(
        evaluate_heldout=lambda _c: _fake_report(
            "heldout", "improved", hit_rate=1.0, hits=2, suite_sha="h" * 64
        ),
        evaluate_gate=evaluate_holdout_gate,
    )
    assert hold_res["gate"]["decision"] == "accept_h1"
    assert ctrl.status()["status"] == "accepted_h1"
    assert ctrl.status()["holdout_claimed"] is True

    with pytest.raises(ValueError, match="already been claimed"):
        ctrl.evaluate_holdout(
            evaluate_heldout=lambda _c: _fake_report("heldout", "improved", suite_sha="h" * 64),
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
    ctrl_err.run_h0_control(
        evaluate_h0_control=lambda _i: _fake_report(
            "development", "no_change", hit_rate=0.5, hits=2, suite_sha="d" * 64
        )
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
    # Provider returned usage=None -> usage_tokens_known must be False.
    assert ctrl_err.status()["budget"]["usage_tokens_known"] is False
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
            evaluate_heldout=lambda _c: _fake_report("heldout", "improved", suite_sha="h" * 64),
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
    assert prov_report["budget"]["usage_tokens_known"] is True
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


def test_mid_run_heldout_suite_mutation_and_zero_h0_control_are_rejected(tmp_path):
    suite_copy = tmp_path / "fixtures"
    shutil.copytree(FIXTURES_DIR, suite_copy)
    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document()), encoding="utf-8")

    # 1. Zero H0 control repeats is rejected rather than allowing multi-candidate accepted_h1.
    with pytest.raises(ValueError, match="h0_control_repeats must be a positive integer"):
        run_analyzer_evolution(
            output_dir=tmp_path / "zero-h0-ctrl",
            dev_suite_path=suite_copy / "development.json",
            heldout_suite_path=suite_copy / "heldout.json",
            space_file=space_path,
            mode="deterministic",
            max_rounds=4,
            h0_control_repeats=0,
            evaluate_holdout=True,
        )

    # Multi-candidate deterministic run with h0_control_repeats=1 tops up equal-budget H0 control.
    topup_report = run_analyzer_evolution(
        output_dir=tmp_path / "topup-h0-ctrl",
        dev_suite_path=suite_copy / "development.json",
        heldout_suite_path=suite_copy / "heldout.json",
        space_file=space_path,
        mode="deterministic",
        max_rounds=6,
        h0_control_repeats=1,
        evaluate_holdout=True,
    )
    assert topup_report["status"] == "accepted_h1"
    dev_eval_count = sum(1 for r in topup_report["rounds"] if r.get("dev_evaluated"))
    assert dev_eval_count >= 2
    assert topup_report["h0_control"]["repeats_completed"] >= dev_eval_count
    assert topup_report["h0_control"]["all_consistent"] is True

    # 2. Mutating heldout.json after init while provider runs must NEVER yield accepted_h1.
    hold_path = suite_copy / "heldout.json"

    def _mutating_provider(_jid, _prompt, delivery_receipt, round_index):
        hold_doc = json.loads(hold_path.read_text(encoding="utf-8"))
        hold_doc["cases"][0]["id"] = "tampered-heldout-case-id"
        hold_path.write_text(json.dumps(hold_doc, indent=2), encoding="utf-8")
        ev = delivery_receipt["delivered_evidence"][0]
        return {
            "session_id": f"mut-r{round_index}",
            "usage": {"input_tokens": 100, "output_tokens": 50},
            "charged_units": 1.0,
            "proposal": {
                "parent_rule_id": H0_RECEIPT["id"],
                "parent_config_sha256": H0_RECEIPT["config_sha256"],
                "candidate_id": f"mut-cand-{round_index}",
                "weight_overrides": {"paired_confirmed_regression": 1.0},
                "hypothesis": "Boost regression weight.",
                "cited_evidence": [{"evidence_id": ev["evidence_id"], "sha256": ev["sha256"]}],
                "applicability": "Offline CPU fixtures.",
            },
        }

    tamper_report = run_analyzer_evolution(
        output_dir=tmp_path / "evo-tampered-holdout",
        dev_suite_path=suite_copy / "development.json",
        heldout_suite_path=hold_path,
        space_file=space_path,
        mode="provider",
        max_rounds=2,
        evaluate_holdout=True,
        provider=_mutating_provider,
    )
    assert tamper_report["status"] == "completed_h0_retained"
    assert tamper_report["holdout_decision"]["decision"] == "retain_h0"
    assert tamper_report["holdout_decision"]["reason"] == "holdout_evaluation_error"
    assert "SHA-256" in tamper_report["holdout_decision"]["error"]
    assert tamper_report["selected_rule"] == H0_RECEIPT


def test_crash_between_dispatch_and_state_save_and_orphaned_holdout_claim_recovery(
    tmp_path, monkeypatch
):
    import inferrsi.apps.workflows.analyzer_evolution as evo_wf
    import inferrsi.harness.manager.search.analyzer_evolution as ctrl_mod

    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document()), encoding="utf-8")

    # 1. Simulate interruption right after dispatch_agent_session BEFORE state.json saves.
    out_dispatch = tmp_path / "evo-dispatch-crash"
    orig_dispatch = ctrl_mod.dispatch_agent_session
    orig_save = AnalyzerEvolutionController._save_state
    pre_dispatch_state = {}

    def _crash_after_dispatch(job_dir):
        orig_dispatch(job_dir)
        # Roll state.json back to pre-reservation state to reproduce an unpersisted dispatch.
        (out_dispatch / "state.json").write_text(pre_dispatch_state["raw"], encoding="utf-8")
        raise RuntimeError("simulated crash right after dispatch_agent_session")

    def _capture_first_save(self, state):
        if "raw" not in pre_dispatch_state and state.get("pending_provider_job") is None:
            pre_dispatch_state["raw"] = json.dumps(state, indent=2)
        orig_save(self, state)

    monkeypatch.setattr(ctrl_mod, "dispatch_agent_session", _crash_after_dispatch)
    monkeypatch.setattr(AnalyzerEvolutionController, "_save_state", _capture_first_save)

    provider_calls = {"n": 0}

    def _counting_provider(*_args):
        provider_calls["n"] += 1
        return {"session_id": "should-not-run", "proposal": {}}

    with pytest.raises(RuntimeError, match="simulated crash right after dispatch"):
        run_analyzer_evolution(
            output_dir=out_dispatch,
            dev_suite_path=DEV_SUITE,
            heldout_suite_path=HELDOUT_SUITE,
            space_file=space_path,
            mode="provider",
            max_rounds=2,
            total_budget_units=2.0,
            call_reservation_units=1.0,
            provider=_counting_provider,
        )
    monkeypatch.undo()
    assert provider_calls["n"] == 0

    # Restarting/resuming reconstructs the dispatched job + reservation without FileExistsError
    # and WITHOUT issuing another provider call.
    resumed = run_analyzer_evolution(
        output_dir=out_dispatch,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        mode="provider",
        resume=True,
        provider=_counting_provider,
    )
    assert provider_calls["n"] == 0
    assert resumed["pending_provider_job"] is not None
    assert resumed["budget"]["reserved_units"] == 1.0
    assert resumed["budget"]["usage_tokens_known"] is False

    # 2. Simulate interruption right after writing holdout_claim.json (no holdout_result.json).
    out_orphan = tmp_path / "evo-orphan-claim"
    run_analyzer_evolution(
        output_dir=out_orphan,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        mode="deterministic",
        max_rounds=6,
        h0_control_repeats=2,
        evaluate_holdout=False,
    )
    st_orphan = json.loads((out_orphan / "state.json").read_text(encoding="utf-8"))
    assert st_orphan["status"] == "ready_for_holdout"
    (out_orphan / "holdout_claim.json").write_text(
        json.dumps({
            "schema_version": 1,
            "plan_digest": st_orphan["plan_digest"],
            "claimed_at": 1.0,
            "candidate_receipt": st_orphan["frozen_candidate"]["candidate_receipt"],
        }),
        encoding="utf-8",
    )

    holdout_eval_calls = {"n": 0}
    orig_compare = evo_wf.compare_analyzer_policies

    def _spy_compare(suite_path, *args, **kwargs):
        if Path(suite_path).resolve() == HELDOUT_SUITE.resolve():
            holdout_eval_calls["n"] += 1
        return orig_compare(suite_path, *args, **kwargs)

    monkeypatch.setattr(evo_wf, "compare_analyzer_policies", _spy_compare)
    recovered_hold = run_analyzer_evolution(
        output_dir=out_orphan,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        mode="deterministic",
        evaluate_holdout=True,
        resume=True,
    )
    assert holdout_eval_calls["n"] == 0
    assert recovered_hold["status"] == "completed_h0_retained"
    assert recovered_hold["stop_reason"] == "holdout_interrupted_after_claim"
    assert recovered_hold["holdout_decision"]["decision"] == "retain_h0"
    assert recovered_hold["holdout_claimed"] is True
    assert recovered_hold["selected_rule"] == H0_RECEIPT
    assert (out_orphan / "holdout_result.json").is_file()

    # Second resume with --evaluate-holdout still enforces single-use refusal.
    with pytest.raises(ValueError, match="already been claimed"):
        run_analyzer_evolution(
            output_dir=out_orphan,
            dev_suite_path=DEV_SUITE,
            heldout_suite_path=HELDOUT_SUITE,
            space_file=space_path,
            mode="deterministic",
            evaluate_holdout=True,
            resume=True,
        )


def test_resumed_http_provider_uses_frozen_model_and_reservation(tmp_path, monkeypatch):
    import io

    import inferrsi.apps.workflows.analyzer_evolution as evo_wf

    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document()), encoding="utf-8")
    out_dir = tmp_path / "evo-frozen-provider"

    seen_models: list[str] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_open(request, *, timeout=60.0, direct_only=False):
        payload = json.loads(request.data.decode("utf-8"))
        seen_models.append(payload["model"])
        # Extract delivered evidence sha from prompt context JSON header/blocks.
        prompt_text = payload["messages"][1]["content"]
        # First round fails before creating a valid proposal (returns no-op improvement),
        # or we can stop at round 1 via a neutral weight and resume for round 2!
        round_num = len(seen_models)
        reg = 0.0 if round_num == 1 else 1.0
        min_s = 0.1 if round_num == 1 else 0.0
        # Grab evidence sha256 from "--- EVIDENCE h0-dev-baseline sha256=<64hex> ---"
        marker = "h0-dev-baseline sha256="
        idx = prompt_text.index(marker) + len(marker)
        ev_sha = prompt_text[idx:idx + 64]
        proposal = {
            "parent_rule_id": H0_RECEIPT["id"],
            "parent_config_sha256": H0_RECEIPT["config_sha256"],
            "candidate_id": f"http-cand-r{round_num}",
            "weight_overrides": (
                {"min_share": min_s} if round_num == 1 else {"paired_confirmed_regression": reg}
            ),
            "hypothesis": f"Round {round_num} hypothesis.",
            "cited_evidence": [{"evidence_id": "h0-dev-baseline", "sha256": ev_sha}],
            "applicability": "Offline CPU fixtures.",
        }
        body = json.dumps({
            "id": f"chatcmpl-r{round_num}",
            "choices": [{"message": {"content": json.dumps(proposal)}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40},
        }).encode("utf-8")
        return _FakeResp(body)

    monkeypatch.setattr(evo_wf, "_open_provider_request", _fake_open)

    # Initialize and run with model-A and call_reservation_units=0.5, interrupting round 1
    # by injecting a single round budget or pausing via max_rounds=2 after round 1 fails.
    def _first_open(request, *, timeout=60.0, direct_only=False):
        if not seen_models:
            seen_models.append(json.loads(request.data.decode("utf-8"))["model"])
            raise ConnectionResetError("dropped round 1")
        return _fake_open(request, timeout=timeout, direct_only=direct_only)

    monkeypatch.setattr(evo_wf, "_open_provider_request", _first_open)
    r1 = run_analyzer_evolution(
        output_dir=out_dir,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        mode="provider",
        max_rounds=2,
        total_budget_units=1.5,
        call_reservation_units=0.5,
        provider_base_url="http://127.0.0.1:8000/v1",
        provider_model="model-a",
    )
    assert r1["pending_provider_job"] is not None
    assert seen_models == ["model-a"]

    # Reconcile round 1 as not_created so round 2 can run on resume.
    AnalyzerEvolutionController(out_dir).reconcile_provider_call(outcome="not_created")

    # Resuming with a conflicting model-b must fail fast.
    with pytest.raises(ValueError, match="disagrees with frozen plan model"):
        run_analyzer_evolution(
            output_dir=out_dir,
            dev_suite_path=DEV_SUITE,
            heldout_suite_path=HELDOUT_SUITE,
            space_file=space_path,
            mode="provider",
            resume=True,
            provider_base_url="http://127.0.0.1:8000/v1",
            provider_model="model-b",
        )

    # Resuming with omitted provider args (and default call_reservation_units=1.0) must build
    # the callback using frozen model-a and frozen 0.5-unit reservation charge!
    monkeypatch.setattr(evo_wf, "_open_provider_request", _fake_open)
    seen_models.clear()
    # Make _fake_open pick reg=1.0 on the first resumed call by pre-populating or checking round.
    r2 = run_analyzer_evolution(
        output_dir=out_dir,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        mode="provider",
        resume=True,
        call_reservation_units=1.0,  # caller default > frozen 0.5; frozen 0.5 must be used!
    )
    assert seen_models == ["model-a"]
    assert r2["budget"]["spent_units"] == pytest.approx(0.5)
    assert r2["budget"]["usage_tokens_known"] is True
    assert r2["budget"]["total_input_tokens"] == 120
    assert r2["budget"]["total_output_tokens"] == 40


def test_crash_after_settlement_before_round_state_recovers_idempotently_and_advances(
    tmp_path, monkeypatch
):
    import inferrsi.harness.manager.search.analyzer_evolution as ctrl_mod

    p1 = {"case": "dev02"}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    cfg = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 3.0,
        "call_reservation_units": 1.0,
        "context_bytes": 16384,
    })

    # Case A: not_created call crashes right after durable settlement.json, before round state save.
    ctrl_nc = AnalyzerEvolutionController(tmp_path / "evo-crash-after-not-created-settlement")
    ctrl_nc.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    orig_durable = ctrl_mod.durable_write_json

    def _crash_after_settlement(path, value, *, exclusive=False):
        orig_durable(path, value, exclusive=exclusive)
        if Path(path).name == "settlement.json":
            raise RuntimeError("simulated crash after settlement.json write")

    monkeypatch.setattr(ctrl_mod, "durable_write_json", _crash_after_settlement)
    with pytest.raises(RuntimeError, match="simulated crash after settlement.json"):
        ctrl_nc.run_round(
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
            provider=lambda *_a: (_ for _ in ()).throw(ProviderNotCreatedError("missing key")),
        )
    monkeypatch.undo()

    # Two consecutive recoveries settle exactly once, record round 1, and advance current_round=1.
    v1 = ctrl_nc.status()
    v2 = ctrl_nc.status()
    assert v1 == v2
    assert v1["current_round"] == 1
    assert v1["pending_provider_job"] is None
    assert v1["budget"]["spent_units"] == 0.0
    assert v1["budget"]["reserved_units"] == 0.0
    assert v1["budget"]["evolver_calls_not_created"] == 1
    assert len(v1["rounds"]) == 1
    assert v1["rounds"][0]["round"] == 1
    assert v1["rounds"][0]["outcome"] == "provider_not_created"

    # Next run_round cleanly advances to round-0002 without touching round-0001/agent_job.
    rec2 = ctrl_nc.run_round(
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
            "session_id": "sid-r2-ok",
            "charged_units": 0.5,
            "usage": {"input_tokens": 200, "output_tokens": 50},
            "proposal": _proposal_for("cand-r2-ok", 1.0, "ev1", ev1["expected_sha256"]),
        },
    )
    assert rec2["round"] == 2
    assert rec2["outcome"] == "frozen_for_holdout"
    final_nc = ctrl_nc.status()
    assert final_nc["current_round"] == 2
    assert final_nc["budget"]["spent_units"] == pytest.approx(0.5)
    assert final_nc["budget"]["evolver_calls_not_created"] == 1
    assert final_nc["budget"]["evolver_calls_reconciled"] == 1

    # Case B: reconciled call crashes right after durable settlement.json, before round state save.
    ctrl_rec = AnalyzerEvolutionController(tmp_path / "evo-crash-after-reconciled-settlement")
    ctrl_rec.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    monkeypatch.setattr(ctrl_mod, "durable_write_json", _crash_after_settlement)
    with pytest.raises(RuntimeError, match="simulated crash after settlement.json"):
        ctrl_rec.run_round(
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
            provider=lambda *_a: {
                "session_id": "sid-r1-paid",
                "charged_units": 0.75,
                "usage": {"input_tokens": 100, "output_tokens": 40},
                "proposal": _proposal_for("cand-r1-paid", 0.5, "ev1", ev1["expected_sha256"]),
            },
        )
    monkeypatch.undo()

    rv1 = ctrl_rec.status()
    rv2 = ctrl_rec.status()
    assert rv1 == rv2
    assert rv1["current_round"] == 1
    assert rv1["pending_provider_job"] is None
    assert rv1["budget"]["spent_units"] == pytest.approx(0.75)
    assert rv1["budget"]["reserved_units"] == 0.0
    assert rv1["budget"]["evolver_calls_reconciled"] == 1
    assert rv1["rounds"][0]["outcome"] == "recovered_after_settlement"

    # Round 2 proceeds cleanly and total spent reflects round 1 + round 2 with zero double billing.
    rec_next = ctrl_rec.run_round(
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
            "session_id": "sid-r2-paid",
            "charged_units": 0.25,
            "usage": {"input_tokens": 150, "output_tokens": 30},
            "proposal": _proposal_for("cand-r2-paid", 1.0, "ev1", ev1["expected_sha256"]),
        },
    )
    assert rec_next["round"] == 2
    assert rec_next["outcome"] == "frozen_for_holdout"
    final_rec = ctrl_rec.status()
    assert final_rec["budget"]["spent_units"] == pytest.approx(1.0)
    assert final_rec["budget"]["total_input_tokens"] == 250
    assert final_rec["budget"]["total_output_tokens"] == 70


def test_crash_after_dev_report_before_round_state_preserves_h0_control_budget(
    tmp_path, monkeypatch
):
    import inferrsi.harness.manager.search.analyzer_evolution as ctrl_mod

    p1 = {"case": "dev02"}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    cfg = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 3.0,
        "call_reservation_units": 1.0,
        "context_bytes": 16384,
        "h0_control_repeats": 1,
    })
    ctrl = AnalyzerEvolutionController(tmp_path / "evo-crash-after-dev-report")
    ctrl.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
        heldout_suite_sha256="h" * 64,
    )

    # Crash immediately after dev_report.json is persisted in round 1, before round state saves.
    orig_atomic = ctrl_mod.atomic_write_json

    def _crash_after_dev_report(path, value):
        orig_atomic(path, value)
        if Path(path).name == "dev_report.json":
            raise RuntimeError("simulated crash after dev_report.json")

    monkeypatch.setattr(ctrl_mod, "atomic_write_json", _crash_after_dev_report)
    with pytest.raises(RuntimeError, match="simulated crash after dev_report.json"):
        ctrl.run_round(
            evidence_items=[ev1],
            validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
                p, parent_receipt=pr, delivery_receipt=dr
            ),
            build_candidate=lambda v: SPACE.apply(
                v["candidate_id"], v["weight_overrides"]
            ).receipt(),
            weight_key_for=_wkey,
            evaluate_development=lambda _c: _fake_report(
                "development", "no_change", hit_rate=0.5, hits=2, suite_sha="d" * 64
            ),
            select_development=select_development_candidate,
            check_rerun=check_rerun_agreement,
            provider=lambda *_a: {
                "session_id": "sid-r1-dev",
                "charged_units": 0.5,
                "usage": {"input_tokens": 100, "output_tokens": 20},
                "proposal": _proposal_for("cand-r1-dev", 0.5, "ev1", ev1["expected_sha256"]),
            },
        )
    monkeypatch.undo()

    # Recovery must count round 1 as dev_evaluated=True and settle exactly once across retries.
    s1 = ctrl.status()
    s2 = ctrl.status()
    assert s1 == s2
    assert s1["current_round"] == 1
    assert s1["rounds"][0]["outcome"] == "recovered_after_dev_evaluation"
    assert s1["rounds"][0]["dev_evaluated"] is True
    assert s1["budget"]["spent_units"] == pytest.approx(0.5)

    # Round 2 runs a second development evaluation and freezes for holdout.
    rec2 = ctrl.run_round(
        evidence_items=[ev1],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report(
            "development", "improved", hit_rate=0.75, hits=3, suite_sha="d" * 64
        ),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=lambda *_a: {
            "session_id": "sid-r2-dev",
            "charged_units": 0.5,
            "usage": {"input_tokens": 120, "output_tokens": 30},
            "proposal": _proposal_for("cand-r2-dev", 1.0, "ev1", ev1["expected_sha256"]),
        },
    )
    assert rec2["round"] == 2
    assert rec2["outcome"] == "frozen_for_holdout"
    assert ctrl.required_h0_control_repeats() == 2

    # Only 1 H0 control repeat must NOT satisfy equal-budget gate (2 dev evals ran).
    ctrl.run_h0_control(
        evaluate_h0_control=lambda _i: _fake_report(
            "development", "no_change", hit_rate=0.5, hits=2, suite_sha="d" * 64
        ),
        min_repeats=1,
    )
    with pytest.raises(ValueError, match="at least 2 consistent H0 repeat"):
        ctrl.evaluate_holdout(
            evaluate_heldout=lambda _c: _fake_report(
                "heldout", "improved", hit_rate=1.0, hits=2, suite_sha="h" * 64
            ),
            evaluate_gate=evaluate_holdout_gate,
        )

    # Topping up to 2 consistent H0 repeats satisfies equal-budget control and passes holdout.
    ctrl.run_h0_control(
        evaluate_h0_control=lambda _i: _fake_report(
            "development", "no_change", hit_rate=0.5, hits=2, suite_sha="d" * 64
        ),
        min_repeats=2,
    )
    hold_res = ctrl.evaluate_holdout(
        evaluate_heldout=lambda _c: _fake_report(
            "heldout", "improved", hit_rate=1.0, hits=2, suite_sha="h" * 64
        ),
        evaluate_gate=evaluate_holdout_gate,
    )
    assert hold_res["gate"]["decision"] == "accept_h1"

    # Negative cases: empty object, wrong kind, or missing metadata.suite_sha256 on disk must
    # raise ValueError rather than counting as a frozen development evaluation.
    for label, bad_payload, match in (
        ("empty-obj", {}, "must be an analyzer_comparison report"),
        ("wrong-kind", {"kind": "indexer_comparison", "metadata": {"suite_sha256": "d" * 64}},
         "must be an analyzer_comparison report"),
        ("missing-suite-sha", {"kind": "analyzer_comparison", "metadata": {}},
         "requires metadata.suite_sha256 matching frozen plan"),
    ):
        bad_ctrl = AnalyzerEvolutionController(tmp_path / f"evo-bad-dev-report-{label}")
        bad_ctrl.initialize(
            evolver_mode="provider",
            config=cfg,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
            h0_receipt=H0_RECEIPT,
            dev_suite_sha256="d" * 64,
        )
        r1_dir = tmp_path / f"evo-bad-dev-report-{label}" / "rounds" / "round-0001"
        r1_dir.mkdir(parents=True, exist_ok=True)
        (r1_dir / "dev_report.json").write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            bad_ctrl.required_h0_control_repeats()

    # Write-side symmetry: evaluate_development returning a report missing metadata.suite_sha256
    # is rejected BEFORE persisting dev_report.json so unreachable corrupt state cannot be written.
    write_ctrl = AnalyzerEvolutionController(tmp_path / "evo-bad-write-dev-report")
    write_ctrl.initialize(
        evolver_mode="provider",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    missing_sha_report = _fake_report("development", "improved")
    missing_sha_report["metadata"].pop("suite_sha256")
    with pytest.raises(ValueError, match="requires metadata.suite_sha256 matching frozen plan"):
        write_ctrl.run_round(
            evidence_items=[ev1],
            validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
                p, parent_receipt=pr, delivery_receipt=dr
            ),
            build_candidate=lambda v: SPACE.apply(
                v["candidate_id"], v["weight_overrides"]
            ).receipt(),
            weight_key_for=_wkey,
            evaluate_development=lambda _c: missing_sha_report,
            select_development=select_development_candidate,
            check_rerun=check_rerun_agreement,
            provider=lambda *_a: {
                "session_id": "sid-missing-sha",
                "charged_units": 0.5,
                "usage": {"input_tokens": 50, "output_tokens": 10},
                "proposal": _proposal_for("cand-bad-write", 1.0, "ev1", ev1["expected_sha256"]),
            },
        )
    assert not (
        tmp_path / "evo-bad-write-dev-report" / "rounds" / "round-0001" / "dev_report.json"
    ).exists()


def test_deterministic_freeze_crash_recovers_round_and_budget_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crash after frozen_candidate.json before state.json restores round + charge once."""
    p1 = {"case": "dev-01", "summary": "latency regression on paired dev case"}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    out_dir = tmp_path / "evo-det-freeze-crash"
    cfg = {
        "max_rounds": 2,
        "total_budget_units": 3.0,
        "call_reservation_units": 1.0,
        "context_bytes": 4096,
        "development_split": "development",
        "heldout_split": "heldout",
        "h0_control_repeats": 1,
        "require_zero_regressions": True,
        "tolerance": 1e-6,
    }
    ctrl = AnalyzerEvolutionController(out_dir)
    ctrl.initialize(
        evolver_mode="deterministic",
        config=cfg,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
        heldout_suite_sha256="h" * 64,
    )

    # Simulate an abrupt crash immediately after durable_write_json(frozen_candidate.json)
    # and before _save_state(state) persists the round ledger and deterministic budget spend.
    def _crash_on_save(_state: dict) -> None:
        assert (out_dir / "frozen_candidate.json").is_file()
        raise RuntimeError("simulated crash after frozen_candidate.json before state save")

    monkeypatch.setattr(ctrl, "_save_state", _crash_on_save)
    with pytest.raises(RuntimeError, match="simulated crash after frozen_candidate.json"):
        ctrl.run_round(
            evidence_items=[ev1],
            validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
                p, parent_receipt=pr, delivery_receipt=dr
            ),
            build_candidate=lambda v: SPACE.apply(
                v["candidate_id"], v["weight_overrides"]
            ).receipt(),
            weight_key_for=_wkey,
            evaluate_development=lambda _c: _fake_report(
                "development", "improved", hit_rate=0.75, hits=3, suite_sha="d" * 64
            ),
            select_development=select_development_candidate,
            check_rerun=check_rerun_agreement,
            propose_deterministic=lambda *_a: _proposal_for(
                "cand-det-freeze", 1.0, "ev1", ev1["expected_sha256"]
            ),
        )

    # Confirm pre-recovery state.json on disk still lacks the round, spend, and frozen_candidate.
    raw_before = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
    assert raw_before["status"] == "running"
    assert raw_before["current_round"] == 0
    assert raw_before["rounds"] == []
    assert raw_before["frozen_candidate"] is None
    assert raw_before["budget"]["spent_units"] == 0.0
    assert raw_before["budget"]["evolver_calls_submitted"] == 0
    assert raw_before["budget"]["evolver_calls_reconciled"] == 0

    # Resume #1: reconstructs frozen_candidate, round ledger, weight_key, and deterministic charge.
    resumed_1 = AnalyzerEvolutionController(out_dir)
    st1 = resumed_1.status()
    assert st1["status"] == "ready_for_holdout"
    assert st1["current_round"] == 1
    assert len(st1["rounds"]) == 1
    assert st1["rounds"][0]["round"] == 1
    assert st1["rounds"][0]["outcome"] == "frozen_for_holdout"
    assert st1["rounds"][0]["dev_evaluated"] is True
    assert st1["rounds"][0]["reconciled_from_frozen_candidate"] is True
    assert st1["budget"]["evolver_calls_submitted"] == 1
    assert st1["budget"]["evolver_calls_reconciled"] == 1
    assert st1["budget"]["spent_units"] == pytest.approx(1.0)
    assert st1["budget"]["effective_remaining_units"] == pytest.approx(2.0)
    assert resumed_1.required_h0_control_repeats() == 1

    # Resume #2 (twice-resumed idempotency): fresh controller must NOT double-charge or duplicate.
    resumed_2 = AnalyzerEvolutionController(out_dir)
    st2 = resumed_2.status()
    assert st2["status"] == "ready_for_holdout"
    assert st2["current_round"] == 1
    assert len(st2["rounds"]) == 1
    assert st2["budget"]["evolver_calls_submitted"] == 1
    assert st2["budget"]["evolver_calls_reconciled"] == 1
    assert st2["budget"]["spent_units"] == pytest.approx(1.0)
    assert st2["budget"]["settled_job_ids"] == ["deterministic-r0001"]

    # Completing H0 control and single-use holdout yields accepted_h1 with round & spend intact.
    resumed_2.run_h0_control(
        evaluate_h0_control=lambda _i: _fake_report(
            "development", "no_change", hit_rate=0.5, hits=2, suite_sha="d" * 64
        ),
        min_repeats=resumed_2.required_h0_control_repeats(),
    )
    hold_res = resumed_2.evaluate_holdout(
        evaluate_heldout=lambda _c: _fake_report(
            "heldout", "improved", hit_rate=1.0, hits=2, suite_sha="h" * 64
        ),
        evaluate_gate=evaluate_holdout_gate,
    )
    assert hold_res["gate"]["decision"] == "accept_h1"
    final_view = AnalyzerEvolutionController(out_dir).status()
    assert final_view["status"] == "accepted_h1"
    assert final_view["current_round"] == 1
    assert len(final_view["rounds"]) == 1
    assert final_view["budget"]["evolver_calls_submitted"] == 1
    assert final_view["budget"]["evolver_calls_reconciled"] == 1
    assert final_view["budget"]["spent_units"] == pytest.approx(1.0)


def test_deterministic_freeze_crash_end_to_end_report_and_unreconcilable_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end resume produces intact report.json; missing ledger/charge refuses holdout."""
    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document(), indent=2), encoding="utf-8")

    # 1. End-to-end deterministic workflow interrupted after frozen_candidate.json before save.
    e2e_dir = tmp_path / "evo-e2e-det-freeze-crash"
    orig_save = AnalyzerEvolutionController._save_state

    def _crash_once_after_freeze(self: AnalyzerEvolutionController, state: dict) -> None:
        if (
            self.root == e2e_dir
            and state.get("status") == "ready_for_holdout"
            and (e2e_dir / "frozen_candidate.json").is_file()
        ):
            raise RuntimeError("crash before saving frozen round state")
        orig_save(self, state)

    monkeypatch.setattr(AnalyzerEvolutionController, "_save_state", _crash_once_after_freeze)
    with pytest.raises(RuntimeError, match="crash before saving frozen round state"):
        run_analyzer_evolution(
            output_dir=e2e_dir,
            dev_suite_path=DEV_SUITE,
            heldout_suite_path=HELDOUT_SUITE,
            space_file=space_path,
            mode="deterministic",
            max_rounds=6,
            total_budget_units=6.0,
            call_reservation_units=1.0,
            evaluate_holdout=True,
        )

    monkeypatch.setattr(AnalyzerEvolutionController, "_save_state", orig_save)
    frozen_on_disk = json.loads((e2e_dir / "frozen_candidate.json").read_text(encoding="utf-8"))
    frozen_round = int(frozen_on_disk["round"])
    raw_before = json.loads((e2e_dir / "state.json").read_text(encoding="utf-8"))
    assert raw_before["current_round"] == frozen_round - 1
    assert raw_before["frozen_candidate"] is None

    # First resume via status(), second resume via full run_analyzer_evolution(resume=True).
    st_mid = AnalyzerEvolutionController(e2e_dir).status()
    assert st_mid["status"] == "ready_for_holdout"
    assert st_mid["current_round"] == frozen_round
    assert len(st_mid["rounds"]) == frozen_round
    assert st_mid["budget"]["evolver_calls_submitted"] == frozen_round
    assert st_mid["budget"]["evolver_calls_reconciled"] == frozen_round
    assert st_mid["budget"]["spent_units"] == pytest.approx(float(frozen_round))

    final_report = run_analyzer_evolution(
        output_dir=e2e_dir,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        mode="deterministic",
        max_rounds=6,
        total_budget_units=6.0,
        call_reservation_units=1.0,
        evaluate_holdout=True,
        resume=True,
    )
    assert final_report["status"] == "accepted_h1"
    assert final_report["rounds_attempted"] == frozen_round
    assert len(final_report["rounds"]) == frozen_round
    assert final_report["rounds"][-1]["outcome"] == "frozen_for_holdout"
    assert final_report["budget"]["evolver_calls_submitted"] == frozen_round
    assert final_report["budget"]["evolver_calls_reconciled"] == frozen_round
    assert final_report["budget"]["spent_units"] == pytest.approx(float(frozen_round))
    persisted = json.loads((e2e_dir / "report.json").read_text(encoding="utf-8"))
    assert persisted["rounds_attempted"] == frozen_round
    assert persisted["budget"]["spent_units"] == pytest.approx(float(frozen_round))

    # 2. Fail-closed refusal: durable frozen_candidate.json missing round_record or
    # deterministic_charge must refuse holdout instead of advancing with zero ledger/spend.
    base_frozen = json.loads(json.dumps(frozen_on_disk))
    base_frozen["round"] = 1
    base_frozen["round_record"]["round"] = 1
    base_frozen["deterministic_charge"]["round"] = 1
    base_frozen["deterministic_charge"]["job_id"] = "deterministic-r0001"
    cfg = {
        "max_rounds": 2,
        "total_budget_units": 3.0,
        "call_reservation_units": 1.0,
        "context_bytes": 4096,
        "development_split": "development",
        "heldout_split": "heldout",
        "h0_control_repeats": 1,
        "require_zero_regressions": True,
        "tolerance": 1e-6,
    }
    for label, mutator, expected_msg in (
        (
            "missing-round-record",
            lambda d: d.pop("round_record", None),
            "missing a valid round_record",
        ),
        (
            "missing-deterministic-charge",
            lambda d: d.pop("deterministic_charge", None),
            "missing valid deterministic_charge",
        ),
        (
            "wrong-charge-units",
            lambda d: d["deterministic_charge"].update({"charged_units": 0.25}),
            "missing valid deterministic_charge",
        ),
        (
            "skipped-round-gap",
            lambda d: (d.update({"round": 2}), d["round_record"].update({"round": 2})),
            "cannot be reconciled against current_round",
        ),
    ):
        bad_dir = tmp_path / f"evo-refuse-{label}"
        bad_ctrl = AnalyzerEvolutionController(bad_dir)
        bad_ctrl.initialize(
            evolver_mode="deterministic",
            config=cfg,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
            h0_receipt=H0_RECEIPT,
            dev_suite_sha256="d" * 64,
            heldout_suite_sha256="h" * 64,
        )
        raw_plan_digest = json.loads((bad_dir / "state.json").read_text(encoding="utf-8"))[
            "plan_digest"
        ]
        mutated = json.loads(json.dumps(base_frozen))
        mutated["plan_digest"] = raw_plan_digest
        mutator(mutated)
        (bad_dir / "frozen_candidate.json").write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(ValueError, match=expected_msg):
            bad_ctrl.evaluate_holdout(
                evaluate_heldout=lambda _c: _fake_report(
                    "heldout", "improved", hit_rate=1.0, hits=2, suite_sha="h" * 64
                ),
                evaluate_gate=evaluate_holdout_gate,
            )


def test_provider_exceptions_and_malformed_credentials_never_leak_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Malformed credentials and provider errors persist only controlled codes, never secrets."""
    import urllib.error

    import inferrsi.apps.workflows.analyzer_evolution as evo_wf

    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document()), encoding="utf-8")

    def _assert_secret_absent(root: Path, secret: str, *extra_texts: str) -> None:
        for text in extra_texts:
            assert secret not in text
        for artifact in root.rglob("*"):
            if artifact.is_file():
                assert secret.encode("utf-8") not in artifact.read_bytes(), str(artifact)

    # 1. Built-in HTTPS provider with trailing newline in API key (network disabled):
    #    must fail pre-send as provider_not_created with 0 spend and zero secret leakage.
    bad_secret = "mock-secret-newline-token"
    monkeypatch.setenv("TEST_EVO_BAD_KEY", f"{bad_secret}\n")

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("Network opener must not be called for malformed credential")

    monkeypatch.setattr(evo_wf, "_open_provider_request", _forbid_network)
    out_cli = tmp_path / "evo-bad-key-cli"
    rc = cli_main([
        "benchmarks",
        "analyzer-evolve",
        "--dev-suite",
        str(DEV_SUITE),
        "--space-file",
        str(space_path),
        "--mode",
        "provider",
        "--provider-base-url",
        "https://api.example.invalid/v1",
        "--model",
        "mock-model",
        "--api-key-env",
        "TEST_EVO_BAD_KEY",
        "--max-rounds",
        "1",
        "--output",
        str(out_cli),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    cli_report = json.loads(captured.out)
    assert cli_report["rounds"][0]["outcome"] == "provider_not_created"
    assert cli_report["rounds"][0]["reason"] == "invalid_api_key_format"
    assert cli_report["rounds"][0]["error_code"] == "invalid_api_key_format"
    assert cli_report["rounds"][0]["error_type"] == "ProviderNotCreatedError"
    assert cli_report["budget"]["spent_units"] == 0.0
    assert cli_report["budget"]["reserved_units"] == 0.0
    assert cli_report["budget"]["evolver_calls_not_created"] == 1
    _assert_secret_absent(out_cli, bad_secret, captured.out, captured.err)

    # Direct provider invocation also rejects whitespace, control chars, and non-ASCII pre-send.
    direct_provider = make_analyzer_openai_provider(
        base_url="https://api.example.invalid/v1",
        model="mock-model",
        api_key_env="TEST_EVO_BAD_KEY",
    )
    for malformed in (" lead-secret", "mid\r\nsecret", "ctrl\x1fsecret", "nonascii-é-secret"):
        monkeypatch.setenv("TEST_EVO_BAD_KEY", malformed)
        with pytest.raises(ProviderNotCreatedError) as exc_info:
            direct_provider("job-123", "prompt", {}, 1)
        assert exc_info.value.code == "invalid_api_key_format"
        assert malformed.strip() not in str(exc_info.value)

    # 2. Defense in depth: post-dispatch provider exceptions embedding raw secrets
    #    must hold the reservation and persist ONLY controlled error_code/error_type/http_status.
    live_secret = "mock-live-bearer-secret-999"
    monkeypatch.setenv("TEST_EVO_LIVE_KEY", live_secret)

    def _raise_invalid_header(*_args, **_kwargs):
        raise ValueError(f"Invalid header value b'Bearer {live_secret}\\n'")

    monkeypatch.setattr(evo_wf, "_open_provider_request", _raise_invalid_header)
    out_hdr = tmp_path / "evo-post-dispatch-hdr"
    hdr_report = run_analyzer_evolution(
        output_dir=out_hdr,
        dev_suite_path=DEV_SUITE,
        space_file=space_path,
        mode="provider",
        max_rounds=1,
        provider_base_url="https://api.example.invalid/v1",
        provider_model="mock-model",
        api_key_env="TEST_EVO_LIVE_KEY",
    )
    assert hdr_report["pending_provider_job"] is not None
    assert hdr_report["budget"]["reserved_units"] == pytest.approx(1.0)
    uncertain = hdr_report["budget"]["uncertain_calls"][0]
    assert uncertain["error_code"] == "provider_call_error"
    assert uncertain["error_type"] == "ValueError"
    _assert_secret_absent(out_hdr, live_secret, json.dumps(hdr_report))

    def _raise_http_401(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "https://api.example.invalid/v1/chat/completions",
            401,
            f"Unauthorized Bearer {live_secret}",
            {},
            None,
        )

    monkeypatch.setattr(evo_wf, "_open_provider_request", _raise_http_401)
    out_http = tmp_path / "evo-post-dispatch-http"
    http_report = run_analyzer_evolution(
        output_dir=out_http,
        dev_suite_path=DEV_SUITE,
        space_file=space_path,
        mode="provider",
        max_rounds=1,
        provider_base_url="https://api.example.invalid/v1",
        provider_model="mock-model",
        api_key_env="TEST_EVO_LIVE_KEY",
    )
    assert http_report["pending_provider_job"] is not None
    http_unc = http_report["budget"]["uncertain_calls"][0]
    assert http_unc["error_code"] == "provider_http_error"
    assert http_unc["error_type"] == "HTTPError"
    assert http_unc["http_status"] == 401
    _assert_secret_absent(out_http, live_secret, json.dumps(http_report))

    # 3. Direct ProviderNotCreatedError with raw secret in message/code falls back safely.
    p1 = {"case": "dev01"}
    ev1 = {
        "evidence_id": "ev1",
        "split": "development",
        "payload": p1,
        "expected_sha256": _sha256_payload(p1),
    }
    out_pnc = tmp_path / "evo-pnc-secret"
    ctrl = AnalyzerEvolutionController(out_pnc)
    ctrl.initialize(
        evolver_mode="provider",
        config=validate_evolution_config({
            "max_rounds": 1,
            "total_budget_units": 2.0,
            "call_reservation_units": 1.0,
            "context_bytes": 16384,
        }),
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        h0_receipt=H0_RECEIPT,
        dev_suite_sha256="d" * 64,
    )
    pnc_secret = "mock-pnc-raw-secret"
    pnc_rec = ctrl.run_round(
        evidence_items=[ev1],
        validate_proposal=lambda p, pr, dr: validate_proposal_envelope(
            p, parent_receipt=pr, delivery_receipt=dr
        ),
        build_candidate=lambda v: SPACE.apply(v["candidate_id"], v["weight_overrides"]).receipt(),
        weight_key_for=_wkey,
        evaluate_development=lambda _c: _fake_report("development", "improved"),
        select_development=select_development_candidate,
        check_rerun=check_rerun_agreement,
        provider=lambda *_a: (_ for _ in ()).throw(
            ProviderNotCreatedError(f"Bearer {pnc_secret}", code=f"Bearer {pnc_secret}")
        ),
    )
    assert pnc_rec["outcome"] == "provider_not_created"
    assert pnc_rec["error_code"] == "provider_not_created"
    assert pnc_rec["reason"] == "provider_not_created"
    _assert_secret_absent(out_pnc, pnc_secret, json.dumps(pnc_rec))


def test_custom_baseline_file_preserves_h0_weights_across_rounds_without_duplicate_exhaustion(
    tmp_path: Path,
) -> None:
    """Partial overrides derive from custom --baseline-file H0, not space.base."""
    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document(), indent=2), encoding="utf-8")

    custom_h0 = SPACE.apply("custom-h0-reg05", {"paired_confirmed_regression": 0.5})
    baseline_path = tmp_path / "custom-h0.json"
    baseline_path.write_text(json.dumps(custom_h0.configuration(), indent=2), encoding="utf-8")

    out_det = tmp_path / "evo-custom-h0-det"
    det_report = run_analyzer_evolution(
        output_dir=out_det,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=space_path,
        baseline=baseline_path,
        mode="deterministic",
        max_rounds=4,
        total_budget_units=6.0,
        evaluate_holdout=False,
    )
    assert det_report["h0_receipt"]["weights"]["paired_confirmed_regression"] == 0.5
    assert det_report["h0_receipt"]["weights"]["min_share"] == 0.0
    assert len(det_report["rounds"]) == 4
    assert all(r["outcome"] != "duplicate_skipped" for r in det_report["rounds"])
    assert all(r["dev_evaluated"] is True for r in det_report["rounds"])

    # Round 1 overrides only min_share=0.1 and MUST keep paired_confirmed_regression=0.5!
    assert det_report["rounds"][0]["weight_overrides"] == {"min_share": 0.1}
    r1_dev = json.loads((out_det / "rounds" / "round-0001" / "dev_report.json").read_text("utf-8"))
    r1_cand_weights = r1_dev["metadata"]["candidate_policy"]["weights"]
    assert r1_cand_weights["paired_confirmed_regression"] == 0.5
    assert r1_cand_weights["min_share"] == 0.1

    # All 4 rounds explore distinct weight vectors around custom H0.
    seen_vectors: set[tuple[float, float]] = set()
    for idx in range(1, 5):
        dev_doc = json.loads(
            (out_det / "rounds" / f"round-{idx:04d}" / "dev_report.json").read_text("utf-8")
        )
        w = dev_doc["metadata"]["candidate_policy"]["weights"]
        seen_vectors.add((w["paired_confirmed_regression"], w["min_share"]))
    assert seen_vectors == {(0.5, 0.1), (1.0, 0.0), (0.0, 0.0), (0.5, 0.2)}

    # Provider mode with custom H0 also preserves H0 weights and still rejects fixed-field edits.
    out_prov = tmp_path / "evo-custom-h0-prov"
    h0_rec = custom_h0.receipt()

    def _custom_provider(_jid, _prompt, delivery_receipt, round_index):
        ev = delivery_receipt["delivered_evidence"][0]
        overrides = (
            {"paired_candidate_share": 0.5} if round_index == 1 else {"min_share": 0.2}
        )
        return {
            "session_id": f"prov-r{round_index}",
            "charged_units": 1.0,
            "proposal": {
                "parent_rule_id": h0_rec["id"],
                "parent_config_sha256": h0_rec["config_sha256"],
                "candidate_id": f"prov-cand-r{round_index}",
                "weight_overrides": overrides,
                "hypothesis": f"Round {round_index} override test.",
                "cited_evidence": [{"evidence_id": ev["evidence_id"], "sha256": ev["sha256"]}],
                "applicability": "Offline CPU fixtures.",
            },
        }

    prov_report = run_analyzer_evolution(
        output_dir=out_prov,
        dev_suite_path=DEV_SUITE,
        space_file=space_path,
        baseline=baseline_path,
        mode="provider",
        max_rounds=2,
        total_budget_units=4.0,
        evaluate_holdout=False,
        provider=_custom_provider,
    )
    assert prov_report["rounds"][0]["outcome"] == "proposal_rejected"
    assert "fixed" in prov_report["rounds"][0]["reason"]
    assert prov_report["rounds"][1]["dev_evaluated"] is True
    r2_dev = json.loads((out_prov / "rounds" / "round-0002" / "dev_report.json").read_text("utf-8"))
    assert r2_dev["metadata"]["candidate_policy"]["weights"]["paired_confirmed_regression"] == 0.5
    assert r2_dev["metadata"]["candidate_policy"]["weights"]["min_share"] == 0.2


def test_equal_budget_h0_control_completes_on_h0_retained_and_non_holdout_paths(
    tmp_path: Path,
) -> None:
    """Equal-budget repeated H0 control matches dev_evaluated rounds on all terminal paths."""
    min_share_space = AnalysisSpace(
        bounds={"min_share": (0.0, 0.2, 0.1)},
        base=DEFAULT_ANALYSIS_POLICY,
    )
    min_share_path = tmp_path / "min-share-space.json"
    min_share_path.write_text(json.dumps(min_share_space.document()), encoding="utf-8")

    full_space_path = tmp_path / "full-space.json"
    full_space_path.write_text(json.dumps(SPACE.document()), encoding="utf-8")

    # 1. H0 retained (max_rounds_exhausted) with evaluate_holdout=True.
    out_retained_hold = tmp_path / "evo-h0-retained-with-holdout-flag"
    rep1 = run_analyzer_evolution(
        output_dir=out_retained_hold,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=min_share_path,
        mode="deterministic",
        max_rounds=2,
        h0_control_repeats=1,
        evaluate_holdout=True,
    )
    assert rep1["status"] == "completed_h0_retained"
    assert rep1["stop_reason"] == "max_rounds_exhausted"
    assert rep1["holdout_claimed"] is False
    dev_evals_1 = sum(1 for r in rep1["rounds"] if r.get("dev_evaluated"))
    assert dev_evals_1 == 2
    assert rep1["h0_control"]["repeats_completed"] == 2
    assert rep1["h0_control"]["all_consistent"] is True
    assert AnalyzerEvolutionController(out_retained_hold).required_h0_control_repeats() == 2
    assert (out_retained_hold / "h0_control" / "repeat-0002.json").is_file()

    # 2. H0 retained with evaluate_holdout=False.
    out_retained_no_hold = tmp_path / "evo-h0-retained-no-holdout"
    rep2 = run_analyzer_evolution(
        output_dir=out_retained_no_hold,
        dev_suite_path=DEV_SUITE,
        space_file=min_share_path,
        mode="deterministic",
        max_rounds=2,
        h0_control_repeats=1,
        evaluate_holdout=False,
    )
    assert rep2["status"] == "completed_h0_retained"
    assert rep2["h0_control"]["repeats_completed"] == 2
    assert rep2["h0_control"]["all_consistent"] is True
    assert AnalyzerEvolutionController(out_retained_no_hold).required_h0_control_repeats() == 2

    # 3. Candidate ready_for_holdout with evaluate_holdout=False still tops up H0 control.
    out_ready_no_hold = tmp_path / "evo-ready-no-holdout"
    rep3 = run_analyzer_evolution(
        output_dir=out_ready_no_hold,
        dev_suite_path=DEV_SUITE,
        heldout_suite_path=HELDOUT_SUITE,
        space_file=full_space_path,
        mode="deterministic",
        max_rounds=6,
        h0_control_repeats=1,
        evaluate_holdout=False,
    )
    assert rep3["status"] == "ready_for_holdout"
    assert rep3["holdout_claimed"] is False
    dev_evals_3 = sum(1 for r in rep3["rounds"] if r.get("dev_evaluated"))
    assert dev_evals_3 >= 2
    assert rep3["h0_control"]["repeats_completed"] == dev_evals_3
    assert rep3["h0_control"]["all_consistent"] is True
    assert (
        AnalyzerEvolutionController(out_ready_no_hold).required_h0_control_repeats() == dev_evals_3
    )


def test_atomic_write_context_preserves_lf_bytes_and_matches_delivery_receipt(
    tmp_path: Path,
) -> None:
    """Persisted context.txt bytes and SHA-256 match delivery_receipt without CRLF translation."""
    import inferrsi.harness.manager.search.analyzer_evolution as ctrl_mod

    # Direct check on _atomic_write_text: LF newlines are written verbatim in binary mode.
    sample_path = tmp_path / "sample.txt"
    sample_text = "line-1\nline-2\nunicode-αβγ\n"
    ctrl_mod._atomic_write_text(sample_path, sample_text)
    sample_raw = sample_path.read_bytes()
    assert b"\r\n" not in sample_raw
    assert sample_raw == sample_text.encode("utf-8")

    # End-to-end round context.txt matches delivery_receipt byte length and SHA-256 exactly.
    space_path = tmp_path / "space.json"
    space_path.write_text(json.dumps(SPACE.document()), encoding="utf-8")
    out_dir = tmp_path / "evo-context-bytes"
    run_analyzer_evolution(
        output_dir=out_dir,
        dev_suite_path=DEV_SUITE,
        space_file=space_path,
        mode="deterministic",
        max_rounds=1,
        evaluate_holdout=False,
    )
    round_dir = out_dir / "rounds" / "round-0001"
    raw_ctx = (round_dir / "context.txt").read_bytes()
    receipt = json.loads((round_dir / "delivery_receipt.json").read_text(encoding="utf-8"))
    assert b"\r\n" not in raw_ctx
    assert len(raw_ctx) == receipt["context_bytes_used"]
    assert hashlib.sha256(raw_ctx).hexdigest() == receipt["context_sha256"]
