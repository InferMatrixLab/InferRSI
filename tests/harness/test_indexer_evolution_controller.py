"""Harness controller and #460 §4.5 / §4.6 negative-case tests (P1-S2)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from inferrsi.benchmark.indexer_evolution import (
    check_rerun_agreement,
    evaluate_holdout_gate,
    select_development_candidate,
    validate_evolution_config,
    validate_proposal_envelope,
)
from inferrsi.harness.manager._agent_sessions import dispatch_agent_session
from inferrsi.harness.manager.search.indexer_evolution import (
    IndexerEvolutionController,
    collect_session_trace_evidence,
    pack_evolver_context,
    validate_dev_session_dirs,
)
from inferrsi.harness.records.artifact_primitives import digest as _record_digest
from inferrsi.harness.records.knowledge_capture import (
    capture_bytes,
    prepare_capture,
    verify_capture,
)
from inferrsi.harness.records.service_io import ATTEMPT_PLAN_SCHEMA
from inferrsi.knowledge.ranking_policy import DEFAULT_RANKING_POLICY, RankingSpace

SPACE = RankingSpace(bounds={"applicability": (0.0, 8.0, 1.0)}, base=DEFAULT_RANKING_POLICY)
H0_RECEIPT = DEFAULT_RANKING_POLICY.receipt()


def _write_verified_capture(path: Path, context_id: str, text: str) -> tuple[Path, str]:
    body = text.encode("utf-8")
    doc = prepare_capture(
        campaign_id="dev-campaign-1",
        context_id=context_id,
        request={"query": "p2p kv transfer"},
        selection={"method": "find"},
        items=[],
        omissions=[],
        context_omissions=[],
        context_budget={"max_bytes": 4096},
        context_bytes_used=len(body),
        contexts=[{
            "ref": f"package:skill.{context_id}",
            "revision": "sha256:" + ("0" * 64),
            "content_bytes": len(body),
            "resources": [{
                "path": f"skills/{context_id}/SKILL.md",
                "role": "body",
                "sha256": hashlib.sha256(body).hexdigest(),
                "content": text,
            }],
            "omissions": [],
            "sources": [],
        }],
        assembled_text=text,
    )
    raw = capture_bytes(doc)
    assert verify_capture(raw)[1] == "verified"
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _make_report(split: str, kind: str, *, mrr: float = 1.0, regressed=()):
    return {
        "schema_version": 1,
        "kind": "indexer_comparison",
        "splits": [split],
        "summary": {
            "baseline": {
                "case_count": 2, "delivery_rate": 1.0, "hit_at_1": 0.5,
                "hit_at_k": 1.0, "mrr_at_k": 0.75,
            },
            "candidate": {
                "case_count": 2, "delivery_rate": 1.0, "hit_at_1": 1.0,
                "hit_at_k": 1.0, "mrr_at_k": mrr,
            },
        },
        "delta": {"forbidden_hit_cases": 0, "forbidden_delivered_cases": 0},
        "case_changes": {
            "improved": ["c1"] if kind == "improved" else [],
            "regressed": list(regressed),
            "tradeoff": [],
            "unchanged": ["c2"],
        },
        "conclusion": {
            "kind": kind,
            "inference": "descriptive_only",
            "scope": "cpu_retrieval_only",
            "limitation": "CPU retrieval only.",
        },
    }


def _proposal_for(candidate_id: str, applicability: float, evidence_id: str, sha: str) -> dict:
    return {
        "parent_rule_id": H0_RECEIPT["id"],
        "parent_config_sha256": H0_RECEIPT["config_sha256"],
        "candidate_id": candidate_id,
        "weight_overrides": {"applicability": applicability},
        "hypothesis": f"Set applicability to {applicability} based on verified dev capture.",
        "cited_evidence": [{"evidence_id": evidence_id, "sha256": sha}],
        "applicability": "Ascend dev queries.",
    }


def _validate_prop(proposal, parent, delivery):
    return validate_proposal_envelope(proposal, parent_receipt=parent, delivery_receipt=delivery)


def _build_cand(validated):
    return SPACE.apply(validated["candidate_id"], validated["weight_overrides"]).receipt()


def test_david_delivery_boundary_fixture_rejects_omitted_but_verified_capture(tmp_path):
    """#460 §4.6: two verified captures; 2nd dropped at context limit cannot be cited."""
    cap1_path, cap1_sha = _write_verified_capture(
        tmp_path / "cap1.json", "cap1", "first-" + "a" * 80,
    )
    cap2_path, cap2_sha = _write_verified_capture(
        tmp_path / "cap2.json", "cap2", "second-" + "b" * 400,
    )
    evidence = [
        {"evidence_id": "cap1", "split": "development", "kind": "knowledge_capture",
         "path": cap1_path, "expected_sha256": cap1_sha},
        {"evidence_id": "cap2", "split": "development", "kind": "knowledge_capture",
         "path": cap2_path, "expected_sha256": cap2_sha},
    ]
    # Pick a context limit that holds header + cap1, but drops cap2.
    one_item_ctx, _ = pack_evolver_context(
        [evidence[0]],
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=16384,
    )
    tight_budget = len(one_item_ctx.encode("utf-8")) + 10

    ctx_text, receipt = pack_evolver_context(
        evidence,
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=tight_budget,
    )
    assert hashlib.sha256(ctx_text.encode("utf-8")).hexdigest() == receipt["context_sha256"]
    assert [e["evidence_id"] for e in receipt["delivered_evidence"]] == ["cap1"]
    assert [e["evidence_id"] for e in receipt["omitted_evidence"]] == ["cap2"]
    assert receipt["omitted_evidence"][0]["state"] == "verified"
    assert receipt["omitted_evidence"][0]["reason"] == "context_limit"
    # cap2's file on disk STILL verifies independently.
    assert verify_capture(cap2_path.read_bytes())[1] == "verified"

    # Controller rejects a proposal citing cap2 with zero dev evaluations.
    config = validate_evolution_config({
        "max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 2,
        "context_bytes": tight_budget,
    })
    controller = IndexerEvolutionController.prepare(
        tmp_path / "run",
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    dev_calls = []

    def provider_citing_omitted(job_id, handoff, delivery_receipt):
        return {
            "job_id": job_id,
            "session_id": "sess-1",
            "state": "completed",
            "budget_units_used": 1.0,
            "usage": {"input_tokens": 100, "output_tokens": 50},
            "proposal": _proposal_for("cand-cite-omitted", 6.0, "cap2", cap2_sha),
        }

    step = controller.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: (
            dev_calls.append(stage) or _make_report("development", "improved")
        ),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=provider_citing_omitted,
    )
    assert step["outcome"] == "rejected_proposal"
    assert "omitted at the delivery boundary" in step["reason"]
    assert dev_calls == []
    assert controller.status()["selected_rule"] == H0_RECEIPT


def test_tampered_redacted_and_heldout_evidence_refusals(tmp_path):
    """#460 §4.6: tampered capture, redacted evidence and held-out leakage are refused."""
    good_path, good_sha = _write_verified_capture(tmp_path / "good.json", "good", "verified body")
    tampered_path, _ = _write_verified_capture(tmp_path / "tampered.json", "tampered", "original")
    # Tamper resource content after writing so verify_capture reports resource_hash_mismatch.
    raw_doc = json.loads(tampered_path.read_text(encoding="utf-8"))
    raw_doc["contexts"][0]["resources"][0]["content"] = "tampered!"
    tampered_path.write_text(json.dumps(raw_doc), encoding="utf-8")
    tampered_sha = hashlib.sha256(tampered_path.read_bytes()).hexdigest()

    _, receipt = pack_evolver_context(
        [
            {"evidence_id": "good", "split": "development", "path": good_path},
            {"evidence_id": "tampered", "split": "development", "path": tampered_path},
            {
                "evidence_id": "redacted", "split": "development",
                "path": good_path, "redacted": True,
            },
            {"evidence_id": "missing", "split": "development", "path": tmp_path / "nope.json"},
        ],
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=65536,
    )
    assert [e["evidence_id"] for e in receipt["delivered_evidence"]] == ["good"]
    omitted_by_id = {e["evidence_id"]: e["reason"] for e in receipt["omitted_evidence"]}
    assert omitted_by_id == {
        "tampered": "resource_hash_mismatch",
        "redacted": "redacted",
        "missing": "missing",
    }
    with pytest.raises(ValueError, match="omitted at the delivery boundary"):
        _validate_prop(_proposal_for("cand-t", 4.0, "tampered", tampered_sha), H0_RECEIPT, receipt)

    # Held-out split evidence raises immediately before delivery.
    with pytest.raises(ValueError, match="Held-out or non-development evidence"):
        pack_evolver_context(
            [{"evidence_id": "leak", "split": "heldout", "path": good_path}],
            parent_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            context_bytes=65536,
        )


def test_interrupted_call_budget_reservation_and_recovery_without_resend(tmp_path):
    """#460 §4.5: dropped response, restart recovery, no resend, and 10/6/5 budget reservation."""
    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]

    # Amy's v2.1 reservation scenario: total=10, reserve=6, drop receipt, request 5 -> decline.
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })
    run_dir = tmp_path / "evolver_run"
    controller = IndexerEvolutionController.prepare(
        run_dir,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )

    class StandInProvider:
        def __init__(self):
            self.submit_calls = []
            self.server_records = {}

        def submit_drop_first(self, job_id, handoff, delivery_receipt):
            self.submit_calls.append(job_id)
            if len(self.submit_calls) == 1:
                # Server actually received and completed it, but response dropped in transit.
                self.server_records[job_id] = {
                    "job_id": job_id,
                    "session_id": "provider-sess-001",
                    "state": "completed",
                    "budget_units_used": 2.0,
                    "usage": {"input_tokens": 300, "output_tokens": 120},
                    "proposal": _proposal_for("cand-r1", 6.0, "cap1", cap_sha),
                }
                return None
            return {
                "job_id": job_id,
                "session_id": f"provider-sess-{len(self.submit_calls):03d}",
                "state": "completed",
                "budget_units_used": 2.0,
                "usage": {"input_tokens": 250, "output_tokens": 100},
                "proposal": _proposal_for("cand-r2", 5.0, "cap1", cap_sha),
            }

        def lookup(self, job_id):
            return self.server_records.get(job_id)

    provider = StandInProvider()
    step1 = controller.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=provider.submit_drop_first,
    )
    assert step1["outcome"] == "interrupted_uncertain"
    assert step1["reason"] == "provider_response_lost"
    lost_job_id = step1["job_id"]
    assert len(provider.submit_calls) == 1

    # Simulate process restart: fresh controller instance on the same directory.
    restarted = IndexerEvolutionController(run_dir)
    st = restarted.status()
    assert st["status"] == "blocked"
    assert st["budget"]["reserved_units"] == pytest.approx(6.0)
    assert st["budget"]["effective_remaining_units"] == pytest.approx(4.0)
    assert st["budget"]["usage_tokens_known"] is False
    assert st["budget"]["uncertain_calls"][0]["usage"] is None
    assert st["selected_rule"] == H0_RECEIPT

    # Underlying _agent_sessions job refuses a second dispatch (may_create=False).
    job_session_dir = Path(st["budget"]["active_reservations"][lost_job_id]["job_dir"])
    assert dispatch_agent_session(job_session_dir)["may_create"] is False

    # Requesting 5 units while 6 are reserved out of 10 (leaving 4) MUST be declined.
    declined = restarted.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=provider.submit_drop_first,
        call_reservation_units=5.0,
    )
    assert declined["outcome"] == "declined"
    assert declined["reason"] == "budget_reservation_held"
    assert len(provider.submit_calls) == 1  # ZERO resends!

    # Unbounded call reservation is also refused.
    unbounded = restarted.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=provider.submit_drop_first,
        call_reservation_units=math.inf,
    )
    assert unbounded["outcome"] == "declined"
    assert unbounded["reason"] == "unbounded_call_reservation"

    # Reconcile by original verifiable job_id without creating a second call!
    rec = restarted.reconcile_uncertain_calls(reconcile_fn=provider.lookup)
    assert len(provider.submit_calls) == 1
    assert rec["reconciled"][0]["status"] == "reconciled"
    assert rec["state"]["budget"]["reserved_units"] == pytest.approx(0.0)
    assert rec["state"]["budget"]["spent_units"] == pytest.approx(2.0)
    assert rec["state"]["budget"]["effective_remaining_units"] == pytest.approx(8.0)

    # Now 8.0 >= 5.0, so a 5-unit round succeeds cleanly.
    step2 = restarted.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=provider.submit_drop_first,
        call_reservation_units=5.0,
    )
    assert step2["outcome"] == "frozen_for_holdout"
    assert len(provider.submit_calls) == 2


def test_out_of_range_inconclusive_rerun_failure_and_single_use_holdout(tmp_path):
    """#460 §4.3 / §4.5 / §4.6: out-of-range, rerun mismatch, single-use holdout & isolation."""
    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 4,
        "total_budget_units": 10.0,
        "call_reservation_units": 1.0,
        "context_bytes": 65536,
    })
    run_dir = tmp_path / "lifecycle_run"
    controller = IndexerEvolutionController.prepare(
        run_dir,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )

    def _reply(proposal):
        counter = {"n": 0}
        def _submit(job_id, handoff, delivery_receipt):
            counter["n"] += 1
            return {
                "job_id": job_id,
                "session_id": f"s-{job_id[:8]}",
                "state": "completed",
                "budget_units_used": 1.0,
                "usage": {"input_tokens": 50, "output_tokens": 20},
                "proposal": proposal,
            }
        return _submit

    # Round 1: out-of-range edit (applicability=99.0 outside [0, 8]) -> rejected, H0 retained.
    r1 = controller.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=_reply(_proposal_for("cand-oob", 99.0, "cap1", cap_sha)),
    )
    assert r1["outcome"] == "rejected_proposal"
    assert "must lie on" in r1["reason"]

    # Round 2: dev inconclusive -> ends round immediately with 0 reruns, H0 retained.
    r2 = controller.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "no_change"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=_reply(_proposal_for("cand-flat", 3.0, "cap1", cap_sha)),
    )
    assert r2["outcome"] == "retained_h0"
    assert controller.status()["budget"]["reruns"] == 0

    # Round 3: dev improves, mandatory rerun disagrees -> ends round, H0 retained.
    r3 = controller.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: (
            _make_report("development", "improved", mrr=1.0)
            if stage == "development"
            else _make_report("development", "improved", mrr=0.8)
        ),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=_reply(_proposal_for("cand-flaky", 5.0, "cap1", cap_sha)),
    )
    assert r3["outcome"] == "retained_h0"
    assert "rerun_metric_mismatch" in r3["reason"]
    assert controller.status()["frozen_candidate"] is None

    # Round 4: dev + rerun both confirm -> candidate frozen for single-use holdout.
    r4 = controller.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved", mrr=1.0),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=_reply(_proposal_for("cand-win", 6.0, "cap1", cap_sha)),
    )
    assert r4["outcome"] == "frozen_for_holdout"
    assert (run_dir / "frozen_candidate.json").is_file()

    # Single-use held-out gate executes ONCE; recovery/restart cannot reset it.
    holdout_calls = []
    gate = controller.run_holdout_gate(
        evaluate_holdout_fn=lambda cand: holdout_calls.append(cand["id"])
        or _make_report("heldout", "no_change"),
        gate_holdout_fn=evaluate_holdout_gate,
    )
    assert gate["decision"] == "retain_h0"
    assert holdout_calls == ["cand-win"]
    assert (run_dir / "holdout_claim.json").is_file()
    assert controller.status()["selected_rule"] == H0_RECEIPT

    reloaded = IndexerEvolutionController(run_dir)
    with pytest.raises(ValueError, match="single-use and has already been claimed"):
        reloaded.run_holdout_gate(
            evaluate_holdout_fn=lambda cand: holdout_calls.append("SHOULD_NOT_RUN")
            or _make_report("heldout", "improved"),
            gate_holdout_fn=evaluate_holdout_gate,
        )
    assert holdout_calls == ["cand-win"]

    # Proposer isolation: no further rounds allowed after held-out is claimed.
    with pytest.raises(ValueError, match="no further evolution rounds allowed"):
        reloaded.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=_reply(_proposal_for("cand-after", 4.0, "cap1", cap_sha)),
        )


def test_not_created_failure_releases_reservation_cleanly(tmp_path):
    """#460 §4.5: definite not_created failure on an unbound job releases its reservation."""
    cap_path, _ = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 2, "total_budget_units": 6.0, "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })
    controller = IndexerEvolutionController.prepare(
        tmp_path / "not_created_run",
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )

    def submit_not_created(job_id, handoff, delivery_receipt):
        return {
            "job_id": job_id,
            "creation_outcome": "not_created",
            "host": "standin",
            "native_receipt": {"job_id": job_id, "error": "rate_limited_before_create"},
        }

    step = controller.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=submit_not_created,
    )
    assert step["outcome"] == "retained_h0"
    assert step["reason"] == "provider_not_created"
    st = controller.status()
    assert st["budget"]["reserved_units"] == 0.0
    assert st["budget"]["spent_units"] == 0.0
    assert st["budget"]["evolver_calls_not_created"] == 1
    assert st["budget"]["effective_remaining_units"] == 6.0


def test_budget_exhaustion_and_unreconcilable_loss_retain_h0(tmp_path):
    """#460 §4.5 / §4.6: budget exhaustion and unreconcilable lost call stop cleanly."""
    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]

    # 1. Clean budget exhaustion (total=5, spent=4 -> requesting 2 fails with budget_exhausted).
    cfg_exhaust = validate_evolution_config({
        "max_rounds": 4, "total_budget_units": 5.0, "call_reservation_units": 2.0,
        "context_bytes": 65536,
    })
    c1 = IndexerEvolutionController.prepare(
        tmp_path / "exhaust_run",
        config=cfg_exhaust,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )

    def submit_costly(job_id, handoff, delivery_receipt):
        return {
            "job_id": job_id,
            "session_id": f"s-{job_id[:8]}",
            "state": "completed",
            "budget_units_used": 4.0,
            "usage": {"input_tokens": 200, "output_tokens": 80},
            "proposal": _proposal_for("cand-flat", 3.0, "cap1", cap_sha),
        }

    r1 = c1.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "no_change"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=submit_costly,
    )
    assert r1["outcome"] == "retained_h0"
    r2 = c1.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=submit_costly,
    )
    assert r2["outcome"] == "declined"
    assert r2["reason"] == "budget_exhausted"
    assert c1.status()["status"] == "completed_h0_retained"
    assert c1.status()["selected_rule"] == H0_RECEIPT

    # 2. Unreconcilable lost receipt keeps reservation and unknown usage, zero resends.
    cfg_lost = validate_evolution_config({
        "max_rounds": 2, "total_budget_units": 6.0, "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })
    c2 = IndexerEvolutionController.prepare(
        tmp_path / "lost_run",
        config=cfg_lost,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    submits = []
    c2.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=lambda job_id, h, d: submits.append(job_id) or None,
    )
    rec = c2.reconcile_uncertain_calls(reconcile_fn=lambda job_id: None)
    assert rec["reconciled"] == []
    assert rec["state"]["budget"]["reserved_units"] == 6.0
    assert rec["state"]["budget"]["usage_tokens_known"] is False
    assert rec["state"]["selected_rule"] == H0_RECEIPT
    assert len(submits) == 1


def test_session_trace_collector_ingests_verified_trace_and_blocks_tamper_or_holdout(tmp_path):
    """#460 §4.3 step 2: ingest real session trace + captures; refuse tampered or held-out."""
    session_dir = tmp_path / "dev_session"
    (session_dir / "knowledge").mkdir(parents=True)
    cap_path, cap_sha = _write_verified_capture(
        session_dir / "knowledge" / "search-001.json",
        "search-001",
        "Ascend 910B BF16 diffusion eager launch overhead card",
    )
    plan = {
        "schema_version": 1,
        "task": "qwen21-denoise-npu",
        "evaluation_mode": "abba",
        "ranking_policy": H0_RECEIPT,
        "split": "development",
    }
    state = {
        "schema_version": 1,
        "plan_digest": _record_digest(plan),
        "state": "completed",
        "stop_reason": "round_limit_reached",
        "best": {"kind": "candidate", "candidate_id": "cand-01", "score": 1.18},
        "contexts": [{"kind": "knowledge_search", "path": "knowledge/search-001.json",
                      "sha256": cap_sha}],
        "rounds": [{
            "candidate_id": "cand-01",
            "diagnosis_id": "diag-01",
            "hypothesis": "Enable ACLGraph capture after inspecting /private/host/path log",
            "knowledge_refs": ["knowledge/search-001.json"],
            "contexts": [{"path": "knowledge/search-001.json", "sha256": cap_sha}],
            "elapsed_seconds": 42.5,
            "assessment": {"verdict": "PASS", "status": "completed", "speedup": 1.18},
            "best_after": {"candidate_id": "cand-01", "score": 1.18},
        }],
        "final": {"assessment": {"verdict": "PASS", "status": "completed", "speedup": 1.17}},
    }
    (session_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (session_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (session_dir / "campaign.json").write_text(
        json.dumps({"campaign_id": "dev-campaign-1"}), encoding="utf-8",
    )
    (session_dir / "experiment-timing.json").write_text(
        json.dumps({"total_wall_seconds": 55.0}), encoding="utf-8",
    )

    evidence = collect_session_trace_evidence(
        [session_dir], output_dir=tmp_path / "trace_out",
    )
    assert [e["evidence_id"] for e in evidence] == [
        "session_01:trace", "session_01:capture:search-001",
    ]
    trace_json = json.loads(evidence[0]["path"].read_text(encoding="utf-8"))
    assert trace_json["task"] == "qwen21-denoise-npu"
    assert trace_json["rounds"][0]["speedup"] == 1.18
    assert "/private/host/path" not in trace_json["rounds"][0]["hypothesis"]
    assert trace_json["knowledge_queries"][0]["context_id"] == "search-001"
    assert trace_json["timing"]["total_wall_seconds"] == 55.0

    # Evolver context packs and verifies BOTH trace summary and raw knowledge capture.
    _, receipt = pack_evolver_context(
        evidence,
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=65536,
    )
    assert [e["evidence_id"] for e in receipt["delivered_evidence"]] == [
        "session_01:trace", "session_01:capture:search-001",
    ]

    # Tampered plan_digest is refused.
    tampered_dir = tmp_path / "tampered_session"
    tampered_dir.mkdir()
    (tampered_dir / "plan.json").write_text(
        json.dumps({**plan, "task": "mutated"}), encoding="utf-8",
    )
    (tampered_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="plan_digest mismatch"):
        validate_dev_session_dirs([tampered_dir])

    # Held-out tagged session is refused.
    heldout_dir = tmp_path / "heldout_session"
    heldout_dir.mkdir()
    h_plan = {**plan, "split": "heldout"}
    h_state = {**state, "plan_digest": _record_digest(h_plan)}
    (heldout_dir / "plan.json").write_text(json.dumps(h_plan), encoding="utf-8")
    (heldout_dir / "state.json").write_text(json.dumps(h_state), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out session"):
        validate_dev_session_dirs([heldout_dir])


def test_service_reuse_session_trace_and_captures_ingested_and_tamper_rejected(tmp_path):
    """Service-reuse sessions (plan v3 / state v2 / service_knowledge_context) ingest cleanly."""
    session_dir = tmp_path / "svc_session"
    (session_dir / "knowledge").mkdir(parents=True)
    read_text = "Speculative verification budget analysis: compare marginal accepted tokens."
    read_bytes = len(read_text.encode("utf-8"))
    find_cap = {
        "kind": "service_knowledge_context",
        "context_id": "find-001",
        "captured_by": "inferrsi find 0.0.0",
        "prepared_not_consumed": True,
        "request": {
            "query": "vllm speculative decoding draft length decode TPOT",
            "relevance": "vllm speculative decoding draft length decode TPOT",
            "backend": "cuda",
            "scenario": None,
            "limit": 5,
        },
        "selection": {"method": "find-lexical-v1", "ranking_policy": H0_RECEIPT},
        "items": [
            {
                "id": "deepinfer.common.llm.speculative_verification_budget",
                "material_ref": "package:deepinfer.common.llm.speculative_verification_budget",
                "kind": "record",
                "score": 120.5,
                "title": "Speculative verification budget",
            },
        ],
        "omissions": [],
        "context_omissions": [],
        "context_budget": None,
        "context_bytes_used": 0,
        "contexts": [],
        "retrieval": {
            "schema_version": 1,
            "entrypoint": "find",
            "display": {"matched": 42},
        },
    }
    read_cap = {
        "kind": "service_knowledge_context",
        "context_id": "read-001",
        "captured_by": "inferrsi read 0.0.0",
        "prepared_not_consumed": True,
        "request": {"relevance": "speculative verification", "backend": "cuda", "limit": 1},
        "selection": {"method": "explicit_ids", "ranking_policy": H0_RECEIPT},
        "items": [{"ref": "package:deepinfer.common.llm.speculative_verification_budget"}],
        "omissions": [],
        "context_omissions": [],
        "context_budget": None,
        "context_bytes_used": read_bytes,
        "contexts": [{
            "ref": "package:deepinfer.common.llm.speculative_verification_budget",
            "revision": "abc123",
            "content_bytes": read_bytes,
            "resources": [{"path": "record.json", "role": "core", "content": read_text}],
        }],
        "retrieval": {"schema_version": 1, "entrypoint": "read", "display": {}},
    }
    (session_dir / "knowledge" / "find-001.json").write_text(
        json.dumps(find_cap), encoding="utf-8",
    )
    (session_dir / "knowledge" / "read-001.json").write_text(
        json.dumps(read_cap), encoding="utf-8",
    )
    plan = {
        "schema_version": 3,
        "evaluation_mode": "service_reuse",
        "task": "project:example-engine",
        "diagnosis_required": True,
        "ranking_policy": H0_RECEIPT,
        "evaluation_settings": {"protocol_id": "example-service-protocol"},
    }
    campaign = {
        "campaign_id": "svc-camp-01",
        "evaluation_mode": "service_reuse",
        "protocol_id": "example-service-protocol",
        "diagnosis_required": True,
        "ranking_policy": H0_RECEIPT,
    }
    state = {
        "schema_version": 2,
        "protocol_id": "example-service-protocol",
        "state": "completed",
        "stop_reason": None,
        "rounds": [
            {"number": 1, "terminal": True, "attempt_ids": ["att-r1"]},
            {"number": 2, "terminal": True, "attempt_ids": ["att-r2"]},
        ],
        "accepted_attempt_ids": ["att-r2"],
        "contexts": [
            {"path": "knowledge/find-001.json", "kind": "knowledge_search", "round": 1},
            {"path": "knowledge/read-001.json", "kind": "delivered_context", "round": 1},
        ],
        "diagnoses": [{
            "id": "diag-01",
            "bottleneck": "Unfused norm kernels observed in /private/host/log",
            "measurement_summary": "Baseline P50 TPOT 6.6 ms/token",
        }],
        "attempts": [
            {
                "kind": "baseline",
                "attempt_id": "att-base",
                "candidate_id": "baseline",
                "hypothesis": "Initial baseline",
                "contexts": [],
                "execution": {
                    "elapsed_seconds": 100.0,
                    "measurements": {"values": {"tpot": 6.6}},
                    "quality_score": 29,
                },
                "assessment": {
                    "status": "completed",
                    "verdict": "PASS",
                    "reason": "fixed_checks_satisfied",
                    "quality_passed": True,
                    "performance": {"passed": True, "metrics": {}},
                },
            },
            {
                "kind": "round",
                "round_number": 1,
                "attempt_id": "att-r1",
                "candidate_id": "candidate-001",
                "hypothesis": "Widen draft length based on /private/host/path trace",
                "contexts": [{"path": "knowledge/read-001.json"}],
                "execution": {
                    "elapsed_seconds": 60.0,
                    "measurements": {"values": {"tpot": 5.5}},
                    "quality_score": None,
                },
                "assessment": {
                    "status": "completed",
                    "verdict": "FAIL",
                    "reason": "performance_gate_not_met",
                    "performance": {
                        "passed": False,
                        "metrics": {
                            "tpot": {
                                "value": 5.5,
                                "unit": "ms/token",
                                "parent_change": 16.6,
                                "initial_change": 16.6,
                                "gain_passed": False,
                            },
                        },
                    },
                },
            },
            {
                "kind": "round",
                "round_number": 2,
                "attempt_id": "att-r2",
                "candidate_id": "candidate-002",
                "hypothesis": "Combine fused ops with wider draft length",
                "contexts": [
                    {"path": "knowledge/find-001.json"},
                    {"path": "knowledge/read-001.json"},
                ],
                "execution": {
                    "elapsed_seconds": 120.0,
                    "measurements": {"values": {"tpot": 4.5}},
                    "quality_score": 29,
                },
                "assessment": {
                    "status": "completed",
                    "verdict": "PASS",
                    "reason": "fixed_checks_satisfied",
                    "quality_passed": True,
                    "performance": {
                        "passed": True,
                        "metrics": {
                            "tpot": {
                                "value": 4.5,
                                "unit": "ms/token",
                                "parent_change": 31.8,
                                "initial_change": 31.8,
                                "gain_passed": True,
                            },
                        },
                    },
                },
            },
        ],
        "best": {
            "kind": "candidate",
            "attempt_id": "att-r2",
            "candidate_id": "candidate-002",
            "measurements": {"values": {"tpot": 4.5}},
            "quality_score": 29,
        },
        "final": {
            "kind": "final",
            "attempt_id": "att-final",
            "candidate_id": "candidate-002",
            "hypothesis": "Independent final replay",
            "contexts": [],
            "execution": {
                "elapsed_seconds": 115.0,
                "measurements": {"values": {"tpot": 4.4}},
                "quality_score": 29,
            },
            "assessment": {
                "status": "completed",
                "verdict": "PASS",
                "reason": "fixed_checks_satisfied",
                "quality_passed": True,
                "performance": {
                    "passed": True,
                    "metrics": {
                        "tpot": {
                            "value": 4.4,
                            "unit": "ms/token",
                            "parent_change": 33.3,
                            "initial_change": 33.3,
                            "gain_passed": True,
                        },
                    },
                },
            },
        },
    }
    (session_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (session_dir / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")
    (session_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    validate_dev_session_dirs([session_dir])
    evidence = collect_session_trace_evidence([session_dir], output_dir=tmp_path / "svc_trace")
    assert [e["evidence_id"] for e in evidence] == [
        "session_01:trace",
        "session_01:capture:find-001",
        "session_01:capture:read-001",
    ]
    trace = json.loads(evidence[0]["path"].read_text(encoding="utf-8"))
    assert trace["evaluation_mode"] == "service_reuse"
    assert trace["protocol_id"] == "example-service-protocol"
    assert trace["baseline"]["measurements"]["tpot"] == 6.6
    assert len(trace["rounds"]) == 2
    assert trace["rounds"][0]["verdict"] == "FAIL"
    assert trace["rounds"][0]["adopted"] is False
    assert "/private/host/path" not in trace["rounds"][0]["hypothesis"]
    assert trace["rounds"][1]["verdict"] == "PASS"
    assert trace["rounds"][1]["adopted"] is True
    assert trace["rounds"][1]["performance_metrics"]["tpot"]["initial_change"] == 31.8
    assert trace["final"]["verdict"] == "PASS"
    assert trace["final"]["measurements"]["tpot"] == 4.4
    assert len(trace["knowledge_queries"]) == 2
    assert "/private/host/log" not in trace["diagnoses"][0]["bottleneck"]

    text, receipt = pack_evolver_context(
        evidence,
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=65536,
    )
    assert [e["evidence_id"] for e in receipt["delivered_evidence"]] == [
        "session_01:trace",
        "session_01:capture:find-001",
        "session_01:capture:read-001",
    ]
    assert receipt["omitted_evidence"] == []
    assert "Speculative verification budget analysis" in text

    # Tampered service_knowledge_context (mutated content vs content_bytes) is omitted.
    tampered_read = tmp_path / "tampered_read.json"
    bad_cap = {**read_cap, "contexts": [{
        **read_cap["contexts"][0],
        "resources": [{"path": "record.json", "role": "core", "content": "TAMPERED"}],
    }]}
    tampered_read.write_text(json.dumps(bad_cap), encoding="utf-8")
    _, tamper_receipt = pack_evolver_context(
        [{"evidence_id": "bad_svc_cap", "split": "development", "path": tampered_read}],
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=65536,
    )
    assert tamper_receipt["delivered_evidence"] == []
    assert tamper_receipt["omitted_evidence"][0]["reason"] == "invalid_format"

    # Mismatched protocol_id or ranking_policy or heldout split is rejected before output writes.
    bad_proto = tmp_path / "svc_bad_proto"
    bad_proto.mkdir()
    (bad_proto / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (bad_proto / "campaign.json").write_text(
        json.dumps({**campaign, "protocol_id": "other-protocol"}), encoding="utf-8",
    )
    (bad_proto / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible service_reuse"):
        validate_dev_session_dirs([bad_proto])

    bad_policy = tmp_path / "svc_bad_policy"
    bad_policy.mkdir()
    (bad_policy / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (bad_policy / "campaign.json").write_text(
        json.dumps({**campaign, "ranking_policy": {"id": "other", "version": 1, "weights": {}}}),
        encoding="utf-8",
    )
    (bad_policy / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen ranking policy differs"):
        validate_dev_session_dirs([bad_policy])

    heldout_svc = tmp_path / "svc_heldout"
    heldout_svc.mkdir()
    (heldout_svc / "plan.json").write_text(
        json.dumps({**plan, "split": "heldout"}), encoding="utf-8",
    )
    (heldout_svc / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")
    (heldout_svc / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out session"):
        validate_dev_session_dirs([heldout_svc])


@pytest.mark.parametrize(("damage", "error"), [
    ("missing-weight", "Frozen ranking policy"),
    ("unknown-weight", "Frozen ranking policy"),
    ("unsupported-version", "Frozen ranking policy"),
    ("invalid-id", "Frozen ranking policy"),
    ("rounded-weight", "Frozen ranking policy"),
    ("missing-guard", "Incompatible frozen service execution policy"),
    ("boolean-guard", "max_rounds_without_refresh must be a positive integer"),
    ("boolean-frozen-guard", "max_rounds_without_refresh must be a positive integer"),
])
def test_attempt_session_rejects_conflicting_frozen_policy_before_trace(tmp_path, damage, error):
    ranking = DEFAULT_RANKING_POLICY.configuration()
    guard = {"max_rounds_without_refresh": 1}
    comparison = {"protocol": "reference_then_candidate", "reference_guard": guard}
    if damage == "missing-weight":
        del ranking["weights"]["title"]
    elif damage == "unknown-weight":
        ranking["weights"]["unknown"] = 1.0
    elif damage == "unsupported-version":
        ranking["version"] += 1
    elif damage == "invalid-id":
        ranking["id"] = "invalid id"
    elif damage == "rounded-weight":
        ranking["weights"]["title"] = 2**53 + 1
    elif damage == "missing-guard":
        del comparison["reference_guard"]
    elif damage == "boolean-guard":
        comparison["reference_guard"] = {"max_rounds_without_refresh": True}
    elif damage == "boolean-frozen-guard":
        guard["max_rounds_without_refresh"] = True

    header = {
        "comparison": comparison,
        "service_lifetime": {"scope": "attempt"},
        "ranking_policy": ranking,
    }
    plan = {
        **header, "schema_version": ATTEMPT_PLAN_SCHEMA,
        "evaluation_settings": {"protocol_id": "dev-proto", "reference_guard": guard},
    }
    campaign = {**header, "managed_optimization": True, "protocol_id": "dev-proto"}
    state = {"schema_version": 2, "protocol_id": "dev-proto", "state": "active"}
    root = tmp_path / "attempt"
    root.mkdir()
    for name, record in (("plan", plan), ("campaign", campaign), ("state", state)):
        (root / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")

    output = tmp_path / "traces"
    with pytest.raises(ValueError, match=error):
        validate_dev_session_dirs([root])
    with pytest.raises(ValueError, match=error):
        collect_session_trace_evidence([root], output_dir=output)
    assert not output.exists()


def test_session_collector_prioritizes_traces_and_finds_ahead_of_large_reads(tmp_path):
    """Under tight context_bytes, trace summaries and find captures precede bulky read captures."""
    s1 = tmp_path / "svc_s1"
    s2 = tmp_path / "svc_s2"
    (s1 / "knowledge").mkdir(parents=True)
    (s2 / "knowledge").mkdir(parents=True)

    big_text = "x" * 12000
    big_bytes = len(big_text.encode("utf-8"))
    read_cap = {
        "kind": "service_knowledge_context",
        "context_id": "read-001",
        "request": {"query": "big read", "backend": "cuda", "limit": 1},
        "selection": {"method": "explicit_ids", "ranking_policy": H0_RECEIPT},
        "items": [{"ref": "package:example.doc"}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": big_bytes,
        "contexts": [{
            "ref": "package:example.doc",
            "revision": "rev1",
            "content_bytes": big_bytes,
            "resources": [{"path": "record.json", "role": "core", "content": big_text}],
        }],
        "retrieval": {"schema_version": 1, "entrypoint": "read", "display": {}},
    }
    find_cap = {
        "kind": "service_knowledge_context",
        "context_id": "find-002",
        "request": {"query": "compact find query", "backend": "cuda", "limit": 5},
        "selection": {"method": "find-lexical-v1", "ranking_policy": H0_RECEIPT},
        "items": [{"id": "example.doc", "score": 42.0, "title": "Example"}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": 0,
        "contexts": [],
        "retrieval": {"schema_version": 1, "entrypoint": "find", "display": {"matched": 1}},
    }
    (s1 / "knowledge" / "read-001.json").write_text(json.dumps(read_cap), encoding="utf-8")
    (s1 / "knowledge" / "find-002.json").write_text(json.dumps(find_cap), encoding="utf-8")

    plan = {
        "schema_version": 3,
        "evaluation_mode": "service_reuse",
        "task": "project:example-engine",
        "diagnosis_required": False,
        "ranking_policy": H0_RECEIPT,
        "evaluation_settings": {"protocol_id": "example-proto"},
    }
    campaign = {
        "campaign_id": "camp",
        "evaluation_mode": "service_reuse",
        "protocol_id": "example-proto",
        "diagnosis_required": False,
        "ranking_policy": H0_RECEIPT,
    }
    state_s1 = {
        "schema_version": 2,
        "protocol_id": "example-proto",
        "state": "completed",
        "rounds": [],
        "attempts": [],
        # Deliberately put bulky read before compact find in state.contexts.
        "contexts": [
            {"path": "knowledge/read-001.json", "kind": "delivered_context", "round": 1},
            {"path": "knowledge/find-002.json", "kind": "knowledge_search", "round": 2},
        ],
    }
    state_s2 = {**state_s1, "contexts": []}
    for sdir, st, cid in ((s1, state_s1, "camp-1"), (s2, state_s2, "camp-2")):
        (sdir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        (sdir / "campaign.json").write_text(
            json.dumps({**campaign, "campaign_id": cid}), encoding="utf-8",
        )
        (sdir / "state.json").write_text(json.dumps(st), encoding="utf-8")

    evidence = collect_session_trace_evidence([s1, s2], output_dir=tmp_path / "traces")
    assert [e["evidence_id"] for e in evidence] == [
        "session_01:trace",
        "session_02:trace",
        "session_01:capture:find-002",
        "session_01:capture:read-001",
    ]
    _, receipt = pack_evolver_context(
        evidence,
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=6000,
    )
    assert [e["evidence_id"] for e in receipt["delivered_evidence"]] == [
        "session_01:trace",
        "session_02:trace",
        "session_01:capture:find-002",
    ]
    assert [e["evidence_id"] for e in receipt["omitted_evidence"]] == [
        "session_01:capture:read-001",
    ]
    assert receipt["omitted_evidence"][0]["reason"] == "context_limit"


def test_holdout_durable_result_crash_window_reconciles_without_reevaluating(
    tmp_path, monkeypatch,
):
    """Crash after durable holdout_result.json before _save_state reconciles cleanly."""
    from inferrsi.harness.manager.search import indexer_evolution as mod

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 2, "total_budget_units": 6.0, "call_reservation_units": 1.0,
        "context_bytes": 65536,
    })

    def _prepare_and_crash_after_holdout_result(run_dir: Path) -> tuple[list[str], dict]:
        controller = IndexerEvolutionController.prepare(
            run_dir,
            config=config,
            h0_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
        )

        def _submit(job_id, handoff, delivery_receipt):
            return {
                "job_id": job_id,
                "session_id": f"s-{job_id[:8]}",
                "state": "completed",
                "budget_units_used": 1.0,
                "usage": {"input_tokens": 50, "output_tokens": 20},
                "proposal": _proposal_for("cand-win", 4.0, "cap1", cap_sha),
            }

        frozen_step = controller.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=_submit,
        )
        assert frozen_step["outcome"] == "frozen_for_holdout"
        cand_receipt = frozen_step["round"]["candidate_receipt"]

        eval_calls: list[str] = []
        orig_durable = mod.durable_write_json

        def _crash_on_selected_policy(path, payload, *, exclusive=False):
            if Path(path).name == "selected_policy.json":
                raise RuntimeError("simulated crash between holdout_result.json and _save_state")
            return orig_durable(path, payload, exclusive=exclusive)

        monkeypatch.setattr(mod, "durable_write_json", _crash_on_selected_policy)
        with pytest.raises(RuntimeError, match="simulated crash"):
            controller.run_holdout_gate(
                evaluate_holdout_fn=lambda cand: eval_calls.append(cand["id"])
                or _make_report("heldout", "improved"),
                gate_holdout_fn=evaluate_holdout_gate,
            )
        monkeypatch.setattr(mod, "durable_write_json", orig_durable)
        # Verify the exact pre-recovery on-disk boundary: holdout_result.json exists,
        # selected_policy.json does not, and raw state.json still says holdout_claimed.
        assert (run_dir / "holdout_claim.json").is_file()
        assert (run_dir / "holdout_result.json").is_file()
        assert not (run_dir / "selected_policy.json").exists()
        raw_state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        assert raw_state["status"] == "holdout_claimed"
        assert raw_state["holdout_decision"] is None
        return eval_calls, cand_receipt

    # 1. Recovery via run_holdout_gate reconciles into accepted_h1 without re-running evaluator.
    run_gate = tmp_path / "crash_recover_gate"
    eval_calls, cand_receipt = _prepare_and_crash_after_holdout_result(run_gate)
    reloaded = IndexerEvolutionController(run_gate)
    recovered = reloaded.run_holdout_gate(
        evaluate_holdout_fn=lambda cand: eval_calls.append("SHOULD_NOT_RUN")
        or _make_report("heldout", "regressed"),
        gate_holdout_fn=evaluate_holdout_gate,
    )
    assert recovered["decision"] == "accept_h1"
    assert recovered["reconciled"] is True
    assert recovered["selected_rule"] == cand_receipt
    assert eval_calls == ["cand-win"]
    assert (run_gate / "selected_policy.json").is_file()
    assert reloaded.status()["status"] == "accepted_h1"
    assert reloaded.status()["selected_rule"] == cand_receipt
    # Once reconciled into terminal state, any subsequent holdout call is still refused.
    with pytest.raises(ValueError, match="single-use and has already been claimed"):
        reloaded.run_holdout_gate(
            evaluate_holdout_fn=lambda cand: eval_calls.append("SHOULD_NOT_RUN_2")
            or _make_report("heldout", "improved"),
            gate_holdout_fn=evaluate_holdout_gate,
        )
    assert eval_calls == ["cand-win"]

    # 2. Recovery via status() alone also reconciles durable holdout_result.json into state.json.
    run_status = tmp_path / "crash_recover_status"
    _, cand_receipt_2 = _prepare_and_crash_after_holdout_result(run_status)
    reloaded_2 = IndexerEvolutionController(run_status)
    st2 = reloaded_2.status()
    assert st2["status"] == "accepted_h1"
    assert st2["holdout_decision"]["decision"] == "accept_h1"
    assert st2["selected_rule"] == cand_receipt_2
    assert (run_status / "selected_policy.json").is_file()

    # 3. Tampered holdout_result.json is rejected during recovery.
    run_tampered = tmp_path / "crash_tampered"
    _prepare_and_crash_after_holdout_result(run_tampered)
    res_path = run_tampered / "holdout_result.json"
    tampered = json.loads(res_path.read_text(encoding="utf-8"))
    tampered["selected_rule"] = H0_RECEIPT
    res_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="selected_rule disagrees"):
        IndexerEvolutionController(run_tampered).status()


def test_provider_settlement_crash_boundary_is_idempotent_and_never_free(
    tmp_path, monkeypatch,
):
    """Completed provider call interrupted before state save charges exactly once on restart."""
    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })

    def _reply_2_units(job_id, handoff, delivery_receipt):
        return {
            "job_id": job_id,
            "session_id": f"sess-{job_id[:8]}",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-paid", 4.0, "cap1", cap_sha),
        }

    # 1. Crash inside evaluate_dev_fn after provider reply & native terminal state.
    run_eval_crash = tmp_path / "eval_crash"
    c1 = IndexerEvolutionController.prepare(
        run_eval_crash,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    with pytest.raises(RuntimeError, match="eval interrupted"):
        c1.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: (_ for _ in ()).throw(
                RuntimeError("eval interrupted")
            ),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=_reply_2_units,
        )
    r1 = IndexerEvolutionController(run_eval_crash)
    for _ in range(2):
        rec = r1.reconcile_uncertain_calls(reconcile_fn=lambda jid: None)
        b = rec["state"]["budget"]
        assert b["spent_units"] == pytest.approx(2.0)
        assert b["reserved_units"] == pytest.approx(0.0)
        assert b["effective_remaining_units"] == pytest.approx(8.0)
        assert b["total_input_tokens"] == 300
        assert b["total_output_tokens"] == 120
        assert b["evolver_calls_reconciled"] == 1

    # 2. Exact write-boundary crash: fail the _save_state right AFTER record_agent_session
    # so state.json on disk still has reserved=6, spent=0 while native job is completed.
    run_save_crash = tmp_path / "save_crash"
    c2 = IndexerEvolutionController.prepare(
        run_save_crash,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    orig_save = c2._save_state
    save_calls = {"n": 0}

    def _crash_on_settlement_save(state):
        save_calls["n"] += 1
        # Save #1 reserves budget, #2 records submission, #3 persists post-reply settlement.
        if save_calls["n"] == 3:
            raise RuntimeError("simulated crash before settlement _save_state")
        return orig_save(state)

    monkeypatch.setattr(c2, "_save_state", _crash_on_settlement_save)
    with pytest.raises(RuntimeError, match="before settlement _save_state"):
        c2.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=_reply_2_units,
        )
    raw_pre = json.loads((run_save_crash / "state.json").read_text(encoding="utf-8"))
    assert raw_pre["budget"]["spent_units"] == 0.0
    assert len(raw_pre["budget"]["active_reservations"]) == 1

    r2 = IndexerEvolutionController(run_save_crash)
    first_rec = r2.reconcile_uncertain_calls(reconcile_fn=lambda jid: None)
    assert first_rec["reconciled"][0]["outcome"] == "settled_from_receipt"
    second_rec = r2.reconcile_uncertain_calls(reconcile_fn=lambda jid: None)
    assert second_rec["reconciled"] == []
    b2 = second_rec["state"]["budget"]
    assert b2["spent_units"] == pytest.approx(2.0)
    assert b2["reserved_units"] == pytest.approx(0.0)
    assert b2["effective_remaining_units"] == pytest.approx(8.0)
    assert b2["total_input_tokens"] == 300
    assert b2["total_output_tokens"] == 120
    assert b2["evolver_calls_reconciled"] == 1

    # 3. Fail closed: terminal native job missing settlement.json retains its reservation.
    run_missing = tmp_path / "missing_settlement"
    c3 = IndexerEvolutionController.prepare(
        run_missing,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    orig_save_3 = c3._save_state
    save_calls_3 = {"n": 0}

    def _crash_on_settlement_save_3(state):
        save_calls_3["n"] += 1
        if save_calls_3["n"] == 3:
            raise RuntimeError("crash")
        return orig_save_3(state)

    monkeypatch.setattr(c3, "_save_state", _crash_on_settlement_save_3)
    with pytest.raises(RuntimeError, match="crash"):
        c3.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=_reply_2_units,
        )
    (run_missing / "evolver_jobs" / "round_001" / "settlement.json").unlink()
    r3 = IndexerEvolutionController(run_missing)
    held = r3.reconcile_uncertain_calls(reconcile_fn=lambda jid: None)
    assert held["reconciled"][0]["outcome"] == "terminal_missing_settlement_reservation_held"
    assert held["state"]["budget"]["reserved_units"] == pytest.approx(6.0)
    assert held["state"]["budget"]["effective_remaining_units"] == pytest.approx(4.0)
    assert held["state"]["budget"]["usage_tokens_known"] is False


def test_settlement_receipt_recovers_dispatching_and_running_native_jobs_without_callback(
    tmp_path, monkeypatch,
):
    """Crash after durable settlement.json before bind or record recovers without provider query."""
    from inferrsi.harness.manager._agent_sessions import agent_session_status
    from inferrsi.harness.manager.search import indexer_evolution as mod

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })

    def _reply_2_units(job_id, handoff, delivery_receipt):
        return {
            "job_id": job_id,
            "session_id": f"sess-{job_id[:8]}",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-paid", 4.0, "cap1", cap_sha),
        }

    # 1. Crash after settlement.json is durable and BEFORE bind_agent_session (state=dispatching).
    run_before_bind = tmp_path / "crash_before_bind"
    c1 = IndexerEvolutionController.prepare(
        run_before_bind,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    orig_bind = mod.bind_agent_session
    monkeypatch.setattr(
        mod, "bind_agent_session",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("crash before bind")),
    )
    with pytest.raises(RuntimeError, match="crash before bind"):
        c1.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=_reply_2_units,
        )
    monkeypatch.setattr(mod, "bind_agent_session", orig_bind)
    job_dir_1 = run_before_bind / "evolver_jobs" / "round_001" / "session"
    assert agent_session_status(job_dir_1)["state"] == "dispatching"
    assert (run_before_bind / "evolver_jobs" / "round_001" / "settlement.json").is_file()

    # Reopen and reconcile WITHOUT any provider lookup (None callback or returning None).
    r1 = IndexerEvolutionController(run_before_bind)
    rec1 = r1.reconcile_uncertain_calls(reconcile_fn=None)
    assert rec1["reconciled"][0]["outcome"] == "settled_from_receipt"
    assert agent_session_status(job_dir_1)["state"] == "completed"
    rec1_again = r1.reconcile_uncertain_calls(reconcile_fn=lambda jid: None)
    assert rec1_again["reconciled"] == []
    b1 = rec1_again["state"]["budget"]
    assert b1["spent_units"] == pytest.approx(2.0)
    assert b1["reserved_units"] == pytest.approx(0.0)
    assert b1["effective_remaining_units"] == pytest.approx(8.0)
    assert b1["total_input_tokens"] == 300
    assert b1["total_output_tokens"] == 120

    # 2. Crash after bind_agent_session and BEFORE record_agent_session (state=running).
    run_before_record = tmp_path / "crash_before_record"
    c2 = IndexerEvolutionController.prepare(
        run_before_record,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    orig_record = mod.record_agent_session
    monkeypatch.setattr(
        mod, "record_agent_session",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("crash before record")),
    )
    with pytest.raises(RuntimeError, match="crash before record"):
        c2.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=_reply_2_units,
        )
    monkeypatch.setattr(mod, "record_agent_session", orig_record)
    job_dir_2 = run_before_record / "evolver_jobs" / "round_001" / "session"
    assert agent_session_status(job_dir_2)["state"] == "running"

    r2 = IndexerEvolutionController(run_before_record)
    rec2 = r2.reconcile_uncertain_calls(reconcile_fn=None)
    assert rec2["reconciled"][0]["outcome"] == "settled_from_receipt"
    assert agent_session_status(job_dir_2)["state"] == "completed"
    b2 = r2.status()["budget"]
    assert b2["spent_units"] == pytest.approx(2.0)
    assert b2["reserved_units"] == pytest.approx(0.0)
    assert b2["effective_remaining_units"] == pytest.approx(8.0)
    assert b2["total_input_tokens"] == 300
    assert b2["total_output_tokens"] == 120


def test_durable_frozen_candidate_recovers_on_last_round_before_max_rounds_check(
    tmp_path, monkeypatch,
):
    """Crash after frozen_candidate.json on the last round still recovers ready_for_holdout."""
    from inferrsi.harness.manager.search import indexer_evolution as mod

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 1,
        "total_budget_units": 6.0,
        "call_reservation_units": 1.0,
        "context_bytes": 65536,
    })

    def _crash_after_frozen_write(run_dir: Path) -> None:
        ctrl = IndexerEvolutionController.prepare(
            run_dir,
            config=config,
            h0_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
        )
        orig_durable = mod.durable_write_json

        def _fail_candidate_policy(path, payload, *, exclusive=False):
            if Path(path).name == "candidate_policy.json":
                raise RuntimeError("crash after frozen_candidate.json")
            return orig_durable(path, payload, exclusive=exclusive)

        monkeypatch.setattr(mod, "durable_write_json", _fail_candidate_policy)
        with pytest.raises(RuntimeError, match="crash after frozen_candidate.json"):
            ctrl.run_round(
                evidence_inputs=evidence,
                validate_proposal_fn=_validate_prop,
                build_candidate_fn=_build_cand,
                evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
                select_dev_fn=select_development_candidate,
                check_rerun_fn=check_rerun_agreement,
                provider_submit_fn=lambda jid, h, d: {
                    "job_id": jid,
                    "session_id": f"s-{jid[:8]}",
                    "state": "completed",
                    "budget_units_used": 1.0,
                    "usage": {"input_tokens": 50, "output_tokens": 20},
                    "proposal": _proposal_for("cand-last-round", 4.0, "cap1", cap_sha),
                },
            )
        monkeypatch.setattr(mod, "durable_write_json", orig_durable)
        assert (run_dir / "frozen_candidate.json").is_file()
        assert not (run_dir / "candidate_policy.json").exists()
        raw_state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        assert raw_state["frozen_candidate"] is None
        assert raw_state["current_round"] == 1

    # 1. Reopen and call run_round -> must recognize frozen candidate instead of max_rounds H0.
    run1 = tmp_path / "frozen_last_round_1"
    _crash_after_frozen_write(run1)
    reopened1 = IndexerEvolutionController(run1)
    with pytest.raises(ValueError, match="Candidate is already frozen"):
        reopened1.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=lambda jid, h, d: None,
        )
    assert (run1 / "candidate_policy.json").is_file()
    st1 = reopened1.status()
    assert st1["status"] == "ready_for_holdout"
    assert st1["frozen_candidate"]["candidate_receipt"]["id"] == "cand-last-round"

    # Holdout gate proceeds cleanly on the recovered frozen candidate.
    gate = reopened1.run_holdout_gate(
        evaluate_holdout_fn=lambda cand: _make_report("heldout", "improved"),
        gate_holdout_fn=evaluate_holdout_gate,
    )
    assert gate["decision"] == "accept_h1"
    assert reopened1.status()["status"] == "accepted_h1"

    # 2. Reopen and call status() directly -> also restores candidate_policy.json & state.
    run2 = tmp_path / "frozen_last_round_2"
    _crash_after_frozen_write(run2)
    reopened2 = IndexerEvolutionController(run2)
    st2 = reopened2.status()
    assert st2["status"] == "ready_for_holdout"
    assert (run2 / "candidate_policy.json").is_file()


def test_trace_summary_ignores_capture_whose_bytes_disagree_with_expected_sha(tmp_path):
    """A capture file replaced after recording its sha256 must not leak into session_01:trace."""
    sdir = tmp_path / "dev_sess_tampered_cap"
    (sdir / "knowledge").mkdir(parents=True)
    cap_path = sdir / "knowledge" / "cap-001.json"

    first_path, first_sha = _write_verified_capture(
        cap_path, "cap-001", "first legitimate content",
    )
    assert first_path == cap_path
    # Overwrite with a second valid capture referencing package:skill.second.
    second_cap = {
        "kind": "service_knowledge_context",
        "context_id": "cap-001",
        "request": {"query": "second query", "backend": "cuda", "limit": 5},
        "selection": {"method": "find-lexical-v1", "ranking_policy": H0_RECEIPT},
        "items": [{"id": "package:skill.second", "score": 42.0}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": 0,
        "contexts": [],
        "retrieval": {"schema_version": 1, "entrypoint": "find", "display": {"matched": 1}},
    }
    cap_path.write_text(json.dumps(second_cap), encoding="utf-8")

    plan = {
        "schema_version": 1,
        "campaign_id": "camp-sha-check",
        "split": "development",
    }
    state = {
        "schema_version": 1,
        "plan_digest": _record_digest(plan),
        "state": "completed",
        "stop_reason": "round_limit_reached",
        "best": {"kind": "candidate", "candidate_id": "c1", "score": 1.1},
        "rounds": [],
        "contexts": [
            {
                "path": "knowledge/cap-001.json",
                "kind": "knowledge_search",
                "round": 1,
                "sha256": first_sha,
            },
        ],
    }
    (sdir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (sdir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    evidence = collect_session_trace_evidence([sdir], output_dir=tmp_path / "traces")
    serialized, receipt = pack_evolver_context(
        evidence,
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=65536,
    )
    assert "package:skill.second" not in serialized
    trace_doc = json.loads((tmp_path / "traces" / "session_01_trace.json").read_text("utf-8"))
    assert trace_doc["knowledge_queries"] == []
    assert any(
        om["evidence_id"] == "session_01:capture:cap-001" and om["reason"] == "hash_mismatch"
        for om in receipt["omitted_evidence"]
    )


@pytest.mark.parametrize("mode", ["provider", "deterministic"])
def test_frozen_candidate_crash_recovery_restores_exact_budget_idempotently(
    tmp_path, monkeypatch, mode,
):
    """Crashing after frozen_candidate.json restores identical budget with zero double-charge."""
    from inferrsi.harness.manager.search import indexer_evolution as mod

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 1,
        "total_budget_units": 6.0,
        "call_reservation_units": 1.0,
        "context_bytes": 65536,
    })

    def _run_once(run_dir: Path, *, crash: bool) -> IndexerEvolutionController:
        ctrl = IndexerEvolutionController.prepare(
            run_dir,
            config=config,
            h0_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
            evolver_mode=mode,
        )
        orig_durable = mod.durable_write_json

        def _fail_cand(path, payload, *, exclusive=False):
            if Path(path).name == "candidate_policy.json":
                raise RuntimeError("crash after frozen_candidate.json")
            return orig_durable(path, payload, exclusive=exclusive)

        kwargs = {
            "evidence_inputs": evidence,
            "validate_proposal_fn": _validate_prop,
            "build_candidate_fn": _build_cand,
            "evaluate_dev_fn": lambda cand, stage: _make_report("development", "improved"),
            "select_dev_fn": select_development_candidate,
            "check_rerun_fn": check_rerun_agreement,
        }
        if mode == "provider":
            kwargs["provider_submit_fn"] = lambda jid, h, d: {
                "job_id": jid,
                "session_id": f"s-{jid[:8]}",
                "state": "completed",
                "budget_units_used": 1.0,
                "usage": {"input_tokens": 50, "output_tokens": 20},
                "proposal": _proposal_for("cand-budget-rec", 4.0, "cap1", cap_sha),
            }
        else:
            kwargs["deterministic_propose_fn"] = (
                lambda ridx, deliv, parent: _proposal_for("cand-budget-rec", 4.0, "cap1", cap_sha)
            )

        if crash:
            monkeypatch.setattr(mod, "durable_write_json", _fail_cand)
            with pytest.raises(RuntimeError, match="crash after frozen_candidate.json"):
                ctrl.run_round(**kwargs)
            monkeypatch.setattr(mod, "durable_write_json", orig_durable)
        else:
            ctrl.run_round(**kwargs)
        return ctrl

    normal_ctrl = _run_once(tmp_path / f"normal_{mode}", crash=False)
    normal_budget = normal_ctrl.status()["budget"]

    crashed_dir = tmp_path / f"crashed_{mode}"
    _run_once(crashed_dir, crash=True)
    reopened = IndexerEvolutionController(crashed_dir)
    rec_1 = reopened.status()
    rec_2 = reopened.status()

    assert rec_1["status"] == "ready_for_holdout"
    assert rec_1["budget"]["dev_evaluations"] == 1
    assert rec_1["budget"]["reruns"] == 1
    assert rec_1["budget"]["spent_units"] == pytest.approx(1.0)
    # Compare every deterministic budget field against normal completion (ignore random job_id).
    for key in (
        "total_units",
        "spent_units",
        "reserved_units",
        "effective_remaining_units",
        "evolver_calls_submitted",
        "evolver_calls_reconciled",
        "evolver_calls_not_created",
        "dev_evaluations",
        "reruns",
        "holdout_evaluations",
        "usage_tokens_known",
        "total_input_tokens",
        "total_output_tokens",
        "active_reservations",
        "uncertain_calls",
    ):
        assert rec_1["budget"][key] == normal_budget[key], f"mismatch on {key}"
    # Repeated status() calls must be strictly idempotent (zero double-charging).
    assert rec_2["budget"] == rec_1["budget"]


def test_holdout_evaluator_error_terminalizes_h0_and_keeps_claim_consumed(tmp_path):
    """If holdout evaluation raises after claim, state terminalizes cleanly to H0 retained."""
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    cap, cap_sha = _write_verified_capture(ev_dir / "cap1.json", "cap1", "dev evidence")
    config = validate_evolution_config({
        "max_rounds": 2,
        "total_budget_units": 5.0,
        "call_reservation_units": 1.0,
        "context_bytes": 65536,
    })
    ctrl = IndexerEvolutionController.prepare(
        tmp_path / "evo_holdout_err",
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        evolver_mode="deterministic",
    )
    ctrl.run_round(
        evidence_inputs=[{
            "evidence_id": "cap1", "split": "development", "kind": "knowledge_capture",
            "path": cap, "expected_sha256": cap_sha,
        }],
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=lambda rep: select_development_candidate(rep),
        check_rerun_fn=lambda d, r: check_rerun_agreement(d, r),
        deterministic_propose_fn=(
            lambda ridx, deliv, parent: _proposal_for("cand-holdout-err", 4.0, "cap1", cap_sha)
        ),
    )
    assert ctrl.status()["status"] == "ready_for_holdout"

    with pytest.raises(RuntimeError, match="simulated evaluator I/O failure"):
        ctrl.run_holdout_gate(
            evaluate_holdout_fn=lambda _cand: (_ for _ in ()).throw(
                RuntimeError("simulated evaluator I/O failure")
            ),
            gate_holdout_fn=lambda rep: evaluate_holdout_gate(rep),
        )

    # Reopened controller reconciles cleanly to terminal H0 retained; claim stays consumed.
    reopened = IndexerEvolutionController(tmp_path / "evo_holdout_err")
    st = reopened.status()
    assert st["holdout_claimed"] is True
    assert st["status"] == "completed_h0_retained"
    assert st["stop_reason"] == "holdout_evaluation_error"
    assert st["selected_rule"] == H0_RECEIPT
    assert st["holdout_decision"]["decision"] == "retain_h0"
    assert st["holdout_decision"]["reason"] == "holdout_evaluation_error"
    assert (tmp_path / "evo_holdout_err" / "holdout_result.json").is_file()
    assert json.loads(
        (tmp_path / "evo_holdout_err" / "selected_policy.json").read_text(encoding="utf-8")
    ) == H0_RECEIPT

    # Single-use gate still refuses re-running after claim consumption.
    with pytest.raises(ValueError, match="single-use and has already been claimed"):
        reopened.run_holdout_gate(
            evaluate_holdout_fn=lambda _cand: _make_report("heldout", "improved"),
            gate_holdout_fn=lambda rep: evaluate_holdout_gate(rep),
        )


def test_provider_preflight_failure_leaves_zero_dispatches_and_zero_reservations(tmp_path):
    """A provider adapter whose preflight fails never reserves budget or increments dispatches."""
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()
    cap, cap_sha = _write_verified_capture(ev_dir / "cap1.json", "cap1", "dev evidence")
    config = validate_evolution_config({
        "max_rounds": 2,
        "total_budget_units": 5.0,
        "call_reservation_units": 1.0,
        "context_bytes": 65536,
    })
    ctrl = IndexerEvolutionController.prepare(
        tmp_path / "evo_preflight",
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
        evolver_mode="provider",
    )

    def _never_called(job_id, handoff, delivery):
        raise AssertionError("submit should never run when preflight fails")

    def _bad_preflight():
        raise ValueError("Missing required environment variable for Evolver API: TEST_MISSING_KEY")

    _never_called.preflight = _bad_preflight  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="TEST_MISSING_KEY"):
        ctrl.run_round(
            evidence_inputs=[{
                "evidence_id": "cap1", "split": "development", "kind": "knowledge_capture",
                "path": cap, "expected_sha256": cap_sha,
            }],
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=lambda rep: select_development_candidate(rep),
            check_rerun_fn=lambda d, r: check_rerun_agreement(d, r),
            provider_submit_fn=_never_called,
        )
    st = ctrl.status()
    assert st["budget"]["evolver_calls_submitted"] == 0
    assert st["budget"]["reserved_units"] == pytest.approx(0.0)
    assert st["budget"]["active_reservations"] == {}


def test_session_collector_ignores_unreferenced_knowledge_files_and_unbound_standard_refs(tmp_path):
    """Unreferenced knowledge/*.json files and SHA-less standard refs never reach summaries."""
    std = tmp_path / "std_session"
    (std / "knowledge").mkdir(parents=True)
    bound_path, bound_sha = _write_verified_capture(
        std / "knowledge" / "bound.json", "bound", "legitimate bound context",
    )
    _write_verified_capture(
        std / "knowledge" / "unreferenced.json", "unreferenced", "dropped unreferenced context",
    )
    _write_verified_capture(
        std / "knowledge" / "unbound_ref.json", "unbound_ref", "ref missing sha256",
    )
    plan = {
        "schema_version": 1,
        "campaign_id": "std-bound-test",
        "split": "development",
    }
    state = {
        "schema_version": 1,
        "plan_digest": _record_digest(plan),
        "state": "completed",
        "stop_reason": "round_limit_reached",
        "best": {"kind": "candidate", "candidate_id": "c1", "score": 1.1},
        "contexts": [
            {"kind": "knowledge_search", "path": "knowledge/bound.json", "sha256": bound_sha},
            {"kind": "knowledge_search", "path": "knowledge/unbound_ref.json"},
        ],
        "rounds": [],
    }
    (std / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (std / "state.json").write_text(json.dumps(state), encoding="utf-8")

    entries = collect_session_trace_evidence([std], output_dir=tmp_path / "out_std")
    evidence_ids = [e["evidence_id"] for e in entries]
    assert evidence_ids == ["session_01:trace", "session_01:capture:bound"]
    trace_doc = json.loads(entries[0]["path"].read_text(encoding="utf-8"))
    assert [q["evidence_id"] for q in trace_doc["knowledge_queries"]] == [
        "session_01:capture:bound",
    ]

    # Also verify unreferenced knowledge/*.json is ignored in service_reuse sessions.
    svc = tmp_path / "svc_unreferenced"
    (svc / "knowledge").mkdir(parents=True)
    find_cap = {
        "kind": "service_knowledge_context",
        "context_id": "find-001",
        "request": {"query": "legit find", "backend": "cuda", "limit": 5},
        "selection": {"method": "find-lexical-v1", "ranking_policy": H0_RECEIPT},
        "items": [{"id": "example.doc", "score": 10.0}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": 0,
        "contexts": [],
        "retrieval": {"schema_version": 1, "entrypoint": "find", "display": {"matched": 1}},
    }
    rogue_cap = {**find_cap, "context_id": "rogue-999", "request": {"query": "rogue injected"}}
    (svc / "knowledge" / "find-001.json").write_text(json.dumps(find_cap), encoding="utf-8")
    (svc / "knowledge" / "rogue-999.json").write_text(json.dumps(rogue_cap), encoding="utf-8")
    svc_plan = {
        "schema_version": 3,
        "evaluation_mode": "service_reuse",
        "task": "project:example-engine",
        "diagnosis_required": False,
        "ranking_policy": H0_RECEIPT,
        "evaluation_settings": {"protocol_id": "example-proto"},
    }
    svc_campaign = {
        "campaign_id": "svc-bound-test",
        "evaluation_mode": "service_reuse",
        "protocol_id": "example-proto",
        "diagnosis_required": False,
        "ranking_policy": H0_RECEIPT,
    }
    svc_state = {
        "schema_version": 2,
        "protocol_id": "example-proto",
        "state": "completed",
        "rounds": [],
        "attempts": [],
        "contexts": [{"path": "knowledge/find-001.json", "kind": "knowledge_search", "round": 1}],
    }
    (svc / "plan.json").write_text(json.dumps(svc_plan), encoding="utf-8")
    (svc / "campaign.json").write_text(json.dumps(svc_campaign), encoding="utf-8")
    (svc / "state.json").write_text(json.dumps(svc_state), encoding="utf-8")

    svc_entries = collect_session_trace_evidence([svc], output_dir=tmp_path / "out_svc")
    assert [e["evidence_id"] for e in svc_entries] == [
        "session_01:trace", "session_01:capture:find-001",
    ]
    svc_trace = json.loads(svc_entries[0]["path"].read_text(encoding="utf-8"))
    assert [q["evidence_id"] for q in svc_trace["knowledge_queries"]] == [
        "session_01:capture:find-001",
    ]


def test_service_reuse_mismatched_context_id_and_wrong_kind_are_omitted_not_delivered(tmp_path):
    """A service_reuse capture failing identity or kind binding is omitted and never delivered."""
    svc = tmp_path / "svc_mismatch"
    (svc / "knowledge").mkdir(parents=True)
    good_find = {
        "kind": "service_knowledge_context",
        "context_id": "find-001",
        "request": {"query": "legit find", "backend": "cuda", "limit": 5},
        "selection": {"method": "find-lexical-v1", "ranking_policy": H0_RECEIPT},
        "items": [{"id": "example.doc", "score": 10.0}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": 0,
        "contexts": [],
        "retrieval": {"schema_version": 1, "entrypoint": "find", "display": {"matched": 1}},
    }
    wrong_marker = "WRONG_CONTEXT_ID_SHOULD_NEVER_BE_DELIVERED"
    wrong_bytes = len(wrong_marker.encode("utf-8"))
    wrong_id_cap = {
        "kind": "service_knowledge_context",
        "context_id": "different-context-999",
        "request": {"query": "wrong id query", "backend": "cuda", "limit": 1},
        "selection": {"method": "explicit_ids", "ranking_policy": H0_RECEIPT},
        "items": [{"ref": "package:example.wrong"}],
        "omissions": [],
        "context_omissions": [],
        "context_bytes_used": wrong_bytes,
        "contexts": [{
            "ref": "package:example.wrong",
            "revision": "rev1",
            "content_bytes": wrong_bytes,
            "resources": [{"path": "record.json", "role": "core", "content": wrong_marker}],
        }],
        "retrieval": {"schema_version": 1, "entrypoint": "read", "display": {}},
    }
    (svc / "knowledge" / "find-001.json").write_text(json.dumps(good_find), encoding="utf-8")
    (svc / "knowledge" / "read-001.json").write_text(json.dumps(wrong_id_cap), encoding="utf-8")
    _write_verified_capture(
        svc / "knowledge" / "wrong-kind.json",
        "wrong-kind",
        "WRONG_KIND_CAPTURE_SHOULD_NEVER_BE_DELIVERED",
    )
    svc_plan = {
        "schema_version": 3,
        "evaluation_mode": "service_reuse",
        "task": "project:example-engine",
        "diagnosis_required": False,
        "ranking_policy": H0_RECEIPT,
        "evaluation_settings": {"protocol_id": "example-proto"},
    }
    svc_campaign = {
        "campaign_id": "svc-mismatch-test",
        "evaluation_mode": "service_reuse",
        "protocol_id": "example-proto",
        "diagnosis_required": False,
        "ranking_policy": H0_RECEIPT,
    }
    svc_state = {
        "schema_version": 2,
        "protocol_id": "example-proto",
        "state": "completed",
        "rounds": [],
        "attempts": [],
        "contexts": [
            {"path": "knowledge/find-001.json", "kind": "knowledge_search", "round": 1},
            {"path": "knowledge/read-001.json", "kind": "delivered_context", "round": 1},
            {"path": "knowledge/wrong-kind.json", "kind": "delivered_context", "round": 1},
        ],
    }
    (svc / "plan.json").write_text(json.dumps(svc_plan), encoding="utf-8")
    (svc / "campaign.json").write_text(json.dumps(svc_campaign), encoding="utf-8")
    (svc / "state.json").write_text(json.dumps(svc_state), encoding="utf-8")

    entries = collect_session_trace_evidence([svc], output_dir=tmp_path / "out_mismatch")
    trace_doc = json.loads(entries[0]["path"].read_text(encoding="utf-8"))
    assert [q["evidence_id"] for q in trace_doc["knowledge_queries"]] == [
        "session_01:capture:find-001",
    ]

    prompt_text, receipt = pack_evolver_context(
        entries,
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=65536,
    )
    assert [e["evidence_id"] for e in receipt["delivered_evidence"]] == [
        "session_01:trace",
        "session_01:capture:find-001",
    ]
    assert wrong_marker not in prompt_text
    assert "WRONG_KIND_CAPTURE_SHOULD_NEVER_BE_DELIVERED" not in prompt_text
    omitted = {item["evidence_id"]: item for item in receipt["omitted_evidence"]}
    assert omitted["session_01:capture:read-001"]["reason"] == "context_id_mismatch"
    assert omitted["session_01:capture:read-001"]["expected_context_id"] == "read-001"
    assert omitted["session_01:capture:read-001"]["actual_context_id"] == "different-context-999"
    assert omitted["session_01:capture:wrong-kind"]["reason"] == "capture_kind_mismatch"
    assert omitted["session_01:capture:wrong-kind"]["expected_capture_kind"] == (
        "service_knowledge_context"
    )
    assert omitted["session_01:capture:wrong-kind"]["actual_capture_kind"] == "knowledge_context"

    # A service_reuse state["contexts"] row carrying a sha256 fingerprint is rejected at
    # ingestion before any summary or delivery is produced (matching service_io.no_fingerprints).
    wrong_id_sha = hashlib.sha256(
        (svc / "knowledge" / "read-001.json").read_bytes()
    ).hexdigest()
    svc_fp = tmp_path / "svc_with_sha_ref"
    (svc_fp / "knowledge").mkdir(parents=True)
    (svc_fp / "knowledge" / "read-001.json").write_text(
        json.dumps(wrong_id_cap), encoding="utf-8",
    )
    (svc_fp / "plan.json").write_text(json.dumps(svc_plan), encoding="utf-8")
    (svc_fp / "campaign.json").write_text(json.dumps(svc_campaign), encoding="utf-8")
    (svc_fp / "state.json").write_text(
        json.dumps({
            **svc_state,
            "contexts": [{
                "path": "knowledge/read-001.json",
                "kind": "delivered_context",
                "round": 1,
                "sha256": wrong_id_sha,
            }],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="File fingerprints are not part of the service-reuse"):
        validate_dev_session_dirs([svc_fp])
    out_fp = tmp_path / "out_svc_fp"
    with pytest.raises(ValueError, match="File fingerprints are not part of the service-reuse"):
        collect_session_trace_evidence([svc_fp], output_dir=out_fp)
    assert not out_fp.exists()

    # Standard sessions enforce kind + context_id even when sha256 matches the bytes on disk.
    std_mis = tmp_path / "std_mismatch"
    (std_mis / "knowledge").mkdir(parents=True)
    _, std_wrong_id_sha = _write_verified_capture(
        std_mis / "knowledge" / "cap-expected.json",
        "cap-other-id",
        "STD_WRONG_ID_MARKER",
    )
    (std_mis / "knowledge" / "svc-in-std.json").write_text(
        json.dumps(good_find), encoding="utf-8",
    )
    svc_in_std_sha = hashlib.sha256(
        (std_mis / "knowledge" / "svc-in-std.json").read_bytes()
    ).hexdigest()
    std_plan = {"schema_version": 1, "campaign_id": "std-mis", "split": "development"}
    std_state = {
        "schema_version": 1,
        "plan_digest": _record_digest(std_plan),
        "state": "completed",
        "rounds": [],
        "contexts": [
            {"path": "knowledge/cap-expected.json", "sha256": std_wrong_id_sha},
            {"path": "knowledge/svc-in-std.json", "sha256": svc_in_std_sha},
        ],
    }
    (std_mis / "plan.json").write_text(json.dumps(std_plan), encoding="utf-8")
    (std_mis / "state.json").write_text(json.dumps(std_state), encoding="utf-8")
    std_entries = collect_session_trace_evidence([std_mis], output_dir=tmp_path / "out_std_mis")
    std_trace = json.loads(std_entries[0]["path"].read_text(encoding="utf-8"))
    assert std_trace["knowledge_queries"] == []
    std_prompt, std_receipt = pack_evolver_context(
        std_entries,
        parent_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        context_bytes=65536,
    )
    assert [e["evidence_id"] for e in std_receipt["delivered_evidence"]] == ["session_01:trace"]
    assert "STD_WRONG_ID_MARKER" not in std_prompt
    std_omitted = {item["evidence_id"]: item for item in std_receipt["omitted_evidence"]}
    assert std_omitted["session_01:capture:cap-expected"]["reason"] == "context_id_mismatch"
    assert std_omitted["session_01:capture:svc-in-std"]["reason"] == "capture_kind_mismatch"


def test_nonterminal_provider_states_hold_reservation_until_terminal_settlement(tmp_path):
    from inferrsi.harness.manager._agent_sessions import agent_session_status

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })

    run_reconcile = tmp_path / "reconcile_nonterminal"
    ctrl = IndexerEvolutionController.prepare(
        run_reconcile,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    step = ctrl.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=lambda jid, handoff, receipt: None,
    )
    assert step["outcome"] == "interrupted_uncertain"
    job_id = step["job_id"]
    job_dir = run_reconcile / "evolver_jobs" / "round_001" / "session"
    settlement_path = run_reconcile / "evolver_jobs" / "round_001" / "settlement.json"

    for inflight_state in ("running", "needs_attention"):
        rec_wait = ctrl.reconcile_uncertain_calls(
            reconcile_fn=lambda jid, s=inflight_state: {
                "job_id": jid,
                "session_id": "sess-inflight",
                "state": s,
                "budget_units_used": 0.0,
            },
        )
        assert rec_wait["reconciled"] == [{
            "job_id": job_id,
            "outcome": "still_running_reservation_held",
            "state": inflight_state,
        }]
        st = rec_wait["state"]
        assert st["status"] == "blocked"
        assert st["budget"]["reserved_units"] == pytest.approx(6.0)
        assert st["budget"]["spent_units"] == pytest.approx(0.0)
        assert st["budget"]["effective_remaining_units"] == pytest.approx(4.0)
        assert st["budget"]["evolver_calls_reconciled"] == 0
        assert len(st["budget"]["uncertain_calls"]) == 1
        assert not settlement_path.exists()
        assert agent_session_status(job_dir)["state"] == "dispatching"

    rec_done = ctrl.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {
            "job_id": jid,
            "session_id": "sess-inflight",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-final", 5.0, "cap1", cap_sha),
        },
    )
    assert rec_done["reconciled"][0]["status"] == "reconciled"
    assert rec_done["reconciled"][0]["terminal_state"] == "completed"
    st_done = rec_done["state"]
    assert st_done["status"] == "running"
    assert st_done["stop_reason"] is None
    assert st_done["budget"]["reserved_units"] == pytest.approx(0.0)
    assert st_done["budget"]["spent_units"] == pytest.approx(2.0)
    assert st_done["budget"]["effective_remaining_units"] == pytest.approx(8.0)
    assert st_done["budget"]["uncertain_calls"] == []
    assert st_done["budget"]["total_input_tokens"] == 300
    assert st_done["budget"]["total_output_tokens"] == 120
    assert settlement_path.is_file()
    assert agent_session_status(job_dir)["state"] == "completed"

    for direct_state in ("running", "needs_attention"):
        run_direct = tmp_path / f"direct_{direct_state}"
        c_dir = IndexerEvolutionController.prepare(
            run_direct,
            config=config,
            h0_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
        )
        direct_step = c_dir.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=lambda jid, handoff, receipt, s=direct_state: {
                "job_id": jid,
                "session_id": "sess-direct",
                "state": s,
                "budget_units_used": 0.0,
            },
        )
        direct_settlement = run_direct / "evolver_jobs" / "round_001" / "settlement.json"
        direct_job_dir = run_direct / "evolver_jobs" / "round_001" / "session"
        assert direct_step["outcome"] == "interrupted_uncertain"
        assert direct_step["reason"] == f"provider_{direct_state}"
        st_d = direct_step["state"]
        assert st_d["status"] == "blocked"
        assert st_d["stop_reason"] == f"provider_{direct_state}"
        assert st_d["budget"]["reserved_units"] == pytest.approx(6.0)
        assert st_d["budget"]["spent_units"] == pytest.approx(0.0)
        assert st_d["budget"]["effective_remaining_units"] == pytest.approx(4.0)
        assert st_d["budget"]["usage_tokens_known"] is False
        assert len(st_d["budget"]["uncertain_calls"]) == 1
        assert st_d["budget"]["uncertain_calls"][0]["usage"] is None
        assert not direct_settlement.exists()
        assert agent_session_status(direct_job_dir)["state"] == "dispatching"

        recovered = c_dir.reconcile_uncertain_calls(
            reconcile_fn=lambda jid: {
                "job_id": jid,
                "session_id": "sess-direct",
                "state": "completed",
                "budget_units_used": 2.5,
                "usage": None,
                "proposal": _proposal_for("cand-direct-ok", 4.0, "cap1", cap_sha),
            },
        )
        st_rec = recovered["state"]
        assert st_rec["status"] == "running"
        assert st_rec["stop_reason"] is None
        assert st_rec["budget"]["reserved_units"] == pytest.approx(0.0)
        assert st_rec["budget"]["spent_units"] == pytest.approx(2.5)
        assert st_rec["budget"]["effective_remaining_units"] == pytest.approx(7.5)
        assert st_rec["budget"]["usage_tokens_known"] is False
        assert direct_settlement.is_file()
        assert agent_session_status(direct_job_dir)["state"] == "completed"


def test_invalid_provider_reply_fails_before_settlement_and_preserves_recovery(tmp_path):
    from inferrsi.harness.manager._agent_sessions import (
        agent_session_status,
        bind_agent_session,
        record_agent_session,
    )
    from inferrsi.harness.records.atomic_json import atomic_write_json

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })

    run_dir = tmp_path / "invalid_replies"
    ctrl = IndexerEvolutionController.prepare(
        run_dir,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    with pytest.raises(ValueError, match="Usage must be a valid session_total"):
        ctrl.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=lambda jid, handoff, receipt: {
                "job_id": jid,
                "session_id": "sess-bad-usage",
                "state": "completed",
                "budget_units_used": 2.0,
                "usage": {"input_tokens": 300},
                "proposal": _proposal_for("cand-u", 5.0, "cap1", cap_sha),
            },
        )

    job_dir = run_dir / "evolver_jobs" / "round_001" / "session"
    settlement_path = run_dir / "evolver_jobs" / "round_001" / "settlement.json"
    assert not settlement_path.exists()
    assert agent_session_status(job_dir)["state"] == "dispatching"
    assert agent_session_status(job_dir)["native_session"] is None
    st_after_submit = ctrl.status()
    assert st_after_submit["budget"]["reserved_units"] == pytest.approx(6.0)
    assert st_after_submit["budget"]["spent_units"] == pytest.approx(0.0)

    deep_nested: object = 1
    for _ in range(200):
        deep_nested = [deep_nested]

    invalid_reconcile_replies = [
        {"session_id": "sess-1", "state": "completed", "usage": {"input_tokens": 300}},
        {"session_id": "sess-1", "state": "completed", "usage": {}},
        {
            "session_id": "sess-1",
            "state": "completed",
            "usage": {"input_tokens": -1, "output_tokens": 10},
        },
        {
            "session_id": "sess-1",
            "state": "completed",
            "usage": {"input_tokens": True, "output_tokens": 10},
        },
        {
            "session_id": "sess-1",
            "state": "completed",
            "usage": {"input_tokens": 100, "output_tokens": 10, "cached_input_tokens": 101},
        },
        {"session_id": "sess-1", "state": "completed", "usage": "invalid-usage"},
        {"session_id": "sess-1", "budget_units_used": 1.0},
        {"session_id": "sess-1", "state": "bogus"},
        {"session_id": "sess-1", "state": ["completed"]},
        {"session_id": "sess-1", "state": "completed", "host": ""},
        {"creation_outcome": "not_created", "host": ""},
        {"creation_outcome": "not_created", "state": "completed"},
        {"creation_outcome": "not_created", "native_receipt": "not-a-dict"},
        {"session_id": "   ", "state": "completed"},
        {"session_id": "sess-1", "state": "completed", "host_id": ""},
        {"session_id": "sess-1", "state": "completed", "native_receipt": {}},
        {"session_id": "sess-1", "state": "completed", "native_receipt": None},
        {"session_id": "sess-1", "state": "completed", "native_receipt": {"a": deep_nested}},
        {"session_id": "sess-1", "state": "completed", "creation_receipt": {}},
        {"session_id": "sess-1", "state": "completed", "proposal": {"bad": math.nan}},
    ]
    for bad in invalid_reconcile_replies:
        with pytest.raises(ValueError):
            ctrl.reconcile_uncertain_calls(
                reconcile_fn=lambda jid, payload=bad: {"job_id": jid, **payload},
            )
        assert not settlement_path.exists()
        assert agent_session_status(job_dir)["state"] == "dispatching"
        assert agent_session_status(job_dir)["native_session"] is None
        st = ctrl.status()
        assert st["budget"]["reserved_units"] == pytest.approx(6.0)
        assert st["budget"]["spent_units"] == pytest.approx(0.0)

    recovered = ctrl.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {
            "job_id": jid,
            "host": "  evolver_provider  ",
            "session_id": "  sess-trim  ",
            "host_id": "  host-1  ",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120, "cached_input_tokens": 50},
            "proposal": _proposal_for("cand-ok", 5.0, "cap1", cap_sha),
        },
    )
    assert recovered["reconciled"][0]["status"] == "reconciled"
    assert settlement_path.is_file()
    native_done = agent_session_status(job_dir)
    assert native_done["state"] == "completed"
    assert native_done["native_session"] == {
        "host": "evolver_provider",
        "session_id": "sess-trim",
        "host_id": "host-1",
    }
    b = recovered["state"]["budget"]
    assert b["spent_units"] == pytest.approx(2.0)
    assert b["reserved_units"] == pytest.approx(0.0)
    assert b["total_input_tokens"] == 300
    assert b["total_output_tokens"] == 120

    run_missing_state = tmp_path / "missing_state_submit"
    c_missing = IndexerEvolutionController.prepare(
        run_missing_state,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    with pytest.raises(ValueError, match="terminal provider state"):
        c_missing.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=lambda jid, handoff, receipt: {
                "job_id": jid,
                "session_id": "sess-no-state",
                "budget_units_used": 1.0,
            },
        )
    ms_job_dir = run_missing_state / "evolver_jobs" / "round_001" / "session"
    ms_settlement = run_missing_state / "evolver_jobs" / "round_001" / "settlement.json"
    assert not ms_settlement.exists()
    assert agent_session_status(ms_job_dir)["state"] == "dispatching"
    assert c_missing.status()["budget"]["reserved_units"] == pytest.approx(6.0)
    assert c_missing.status()["budget"]["spent_units"] == pytest.approx(0.0)
    ms_rec = c_missing.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {"job_id": jid, "creation_outcome": "not_created"},
    )
    assert ms_rec["reconciled"][0]["status"] == "not_created"
    assert ms_rec["state"]["budget"]["reserved_units"] == pytest.approx(0.0)
    assert ms_rec["state"]["budget"]["spent_units"] == pytest.approx(0.0)
    assert ms_rec["state"]["budget"]["evolver_calls_not_created"] == 1

    run_bound = tmp_path / "bound_session_checks"
    c_bound = IndexerEvolutionController.prepare(
        run_bound,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    dropped = c_bound.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=lambda jid, handoff, receipt: None,
    )
    bound_job_dir = run_bound / "evolver_jobs" / "round_001" / "session"
    bound_ws = run_bound / "evolver_jobs" / "round_001" / "workspace"
    bound_settlement = run_bound / "evolver_jobs" / "round_001" / "settlement.json"
    cr_path = bound_ws / "pre_creation.json"
    atomic_write_json(cr_path, {"job_id": dropped["job_id"], "session_id": "sess-bound"})
    bind_agent_session(
        bound_job_dir,
        host="evolver_provider",
        session_id="sess-bound",
        receipt=cr_path,
    )
    obs_path = bound_ws / "pre_running.json"
    atomic_write_json(obs_path, {
        "state": "running",
        "host": "evolver_provider",
        "session_id": "sess-bound",
        "host_id": None,
        "native_receipt": {"job_id": dropped["job_id"], "status": "running"},
        "usage_scope": "session_total",
        "usage": {"input_tokens": 200, "output_tokens": 80},
    })
    record_agent_session(bound_job_dir, observation=obs_path)

    for bad_bound in (
        {"session_id": "sess-other", "state": "completed", "budget_units_used": 2.0},
        {"creation_outcome": "not_created"},
        {
            "session_id": "sess-bound",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 100, "output_tokens": 80},
        },
    ):
        with pytest.raises(ValueError):
            c_bound.reconcile_uncertain_calls(
                reconcile_fn=lambda jid, payload=bad_bound: {"job_id": jid, **payload},
            )
        assert not bound_settlement.exists()
        assert agent_session_status(bound_job_dir)["state"] == "running"

    bound_ok = c_bound.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {
            "job_id": jid,
            "session_id": "sess-bound",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 250, "output_tokens": 100},
            "proposal": _proposal_for("cand-bound", 5.0, "cap1", cap_sha),
        },
    )
    assert bound_ok["reconciled"][0]["status"] == "reconciled"
    assert bound_settlement.is_file()
    assert agent_session_status(bound_job_dir)["state"] == "completed"
    assert bound_ok["state"]["budget"]["spent_units"] == pytest.approx(2.0)
    assert bound_ok["state"]["budget"]["reserved_units"] == pytest.approx(0.0)

    run_corrupt = tmp_path / "corrupt_receipt"
    c_corrupt = IndexerEvolutionController.prepare(
        run_corrupt,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    dropped_c = c_corrupt.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=lambda jid, handoff, receipt: None,
    )
    corrupt_settlement = run_corrupt / "evolver_jobs" / "round_001" / "settlement.json"
    for corrupt_doc in (
        {
            "schema_version": 1,
            "job_id": dropped_c["job_id"],
            "status": "reconciled",
            "terminal_state": "running",
            "charged_units": 0.0,
            "usage": None,
        },
        {
            "schema_version": 1,
            "job_id": dropped_c["job_id"],
            "status": "not_created",
            "terminal_state": "failed",
            "charged_units": 5.0,
            "usage": None,
        },
    ):
        atomic_write_json(corrupt_settlement, corrupt_doc)
        with pytest.raises(ValueError, match="Corrupt or mismatched durable settlement receipt"):
            c_corrupt.reconcile_uncertain_calls(reconcile_fn=None)


def test_concurrent_native_terminal_state_conflicts_with_settlement(tmp_path, monkeypatch):
    import threading

    from inferrsi.harness.manager._agent_sessions import (
        agent_session_status,
        bind_agent_session,
        record_agent_session,
    )
    from inferrsi.harness.manager.search import indexer_evolution as mod
    from inferrsi.harness.records.atomic_json import atomic_write_json

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })

    def _drop_round(run_dir: Path):
        ctrl = IndexerEvolutionController.prepare(
            run_dir,
            config=config,
            h0_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
        )
        dropped = ctrl.run_round(
            evidence_inputs=evidence,
            validate_proposal_fn=_validate_prop,
            build_candidate_fn=_build_cand,
            evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
            select_dev_fn=select_development_candidate,
            check_rerun_fn=check_rerun_agreement,
            provider_submit_fn=lambda jid, handoff, receipt: None,
        )
        job_root = run_dir / "evolver_jobs" / "round_001"
        return ctrl, dropped["job_id"], job_root / "session", job_root / "workspace", (
            job_root / "settlement.json"
        )

    def _record_native_terminal(job_dir: Path, ws: Path, jid: str, sid: str, state: str) -> None:
        cr_path = ws / f"race_cr_{state}.json"
        atomic_write_json(cr_path, {"job_id": jid, "session_id": sid})
        bind_agent_session(job_dir, host="evolver_provider", session_id=sid, receipt=cr_path)
        obs_path = ws / f"race_obs_{state}.json"
        atomic_write_json(obs_path, {
            "state": state,
            "host": "evolver_provider",
            "session_id": sid,
            "host_id": None,
            "native_receipt": {"job_id": jid, "session_id": sid, "state": state},
        })
        record_agent_session(job_dir, observation=obs_path)

    ctrl1, jid1, job1, ws1, settle1 = _drop_round(tmp_path / "race_before_lock")
    start1 = threading.Barrier(2)
    done1 = threading.Event()
    errors1: list[BaseException] = []

    def _writer_before_lock():
        try:
            start1.wait(timeout=5.0)
            _record_native_terminal(job1, ws1, jid1, "sess-race-1", "failed")
        except BaseException as exc:
            errors1.append(exc)
        finally:
            done1.set()

    t1 = threading.Thread(target=_writer_before_lock)
    t1.start()

    def _reconcile_after_barrier(jid: str):
        start1.wait(timeout=5.0)
        assert done1.wait(timeout=5.0)
        return {
            "job_id": jid,
            "session_id": "sess-race-1",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-r1", 5.0, "cap1", cap_sha),
        }

    with pytest.raises(ValueError, match="conflicts with"):
        ctrl1.reconcile_uncertain_calls(reconcile_fn=_reconcile_after_barrier)
    t1.join(timeout=5.0)
    assert not t1.is_alive()
    assert errors1 == []
    assert not settle1.exists()
    assert agent_session_status(job1)["state"] == "failed"
    st1 = ctrl1.status()
    assert st1["status"] == "blocked"
    assert st1["budget"]["reserved_units"] == pytest.approx(6.0)
    assert st1["budget"]["spent_units"] == pytest.approx(0.0)

    win1 = ctrl1.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {
            "job_id": jid,
            "session_id": "sess-race-1",
            "state": "failed",
            "budget_units_used": 1.5,
            "usage": {"input_tokens": 120, "output_tokens": 30},
        },
    )
    assert win1["reconciled"][0]["status"] == "reconciled"
    assert win1["reconciled"][0]["terminal_state"] == "failed"
    assert win1["state"]["status"] == "running"
    assert win1["state"]["budget"]["spent_units"] == pytest.approx(1.5)
    assert win1["state"]["budget"]["reserved_units"] == pytest.approx(0.0)
    assert win1["state"]["budget"]["uncertain_calls"] == []
    assert win1["state"]["budget"]["evolver_calls_reconciled"] == 1
    assert json.loads(settle1.read_text(encoding="utf-8"))["native_committed"] is True
    assert ctrl1.reconcile_uncertain_calls(reconcile_fn=None)["reconciled"] == []

    ctrl2, jid2, job2, ws2, settle2 = _drop_round(tmp_path / "race_locked_across_native_commit")
    start2 = threading.Barrier(2)
    done2 = threading.Event()
    lock_errors2: list[OSError] = []
    unexpected2: list[BaseException] = []

    def _contend_after_publish():
        try:
            start2.wait(timeout=5.0)
            _record_native_terminal(job2, ws2, jid2, "sess-race-2", "failed")
        except OSError as exc:
            lock_errors2.append(exc)
        except BaseException as exc:
            unexpected2.append(exc)
        finally:
            done2.set()

    orig_complete = ctrl2._complete_native_session_from_settlement

    def _gated_complete(job_dir, job_id, settlement_doc):
        start2.wait(timeout=5.0)
        assert done2.wait(timeout=5.0)
        return orig_complete(job_dir, job_id, settlement_doc)

    monkeypatch.setattr(ctrl2, "_complete_native_session_from_settlement", _gated_complete)
    t2 = threading.Thread(target=_contend_after_publish)
    t2.start()
    rec2 = ctrl2.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {
            "job_id": jid,
            "session_id": "sess-race-2",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-r2", 5.0, "cap1", cap_sha),
        },
    )
    t2.join(timeout=5.0)
    assert not t2.is_alive()
    assert unexpected2 == []
    assert len(lock_errors2) == 1
    assert rec2["reconciled"][0]["status"] == "reconciled"
    assert agent_session_status(job2)["state"] == "completed"
    assert rec2["state"]["budget"]["spent_units"] == pytest.approx(2.0)
    assert rec2["state"]["budget"]["reserved_units"] == pytest.approx(0.0)
    assert json.loads(settle2.read_text(encoding="utf-8"))["native_committed"] is True

    ctrl3, jid3, job3, ws3, settle3 = _drop_round(tmp_path / "post_crash_native_winner")
    monkeypatch.setattr(
        ctrl3,
        "_complete_native_session_from_settlement",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("crash before native commit")),
    )
    with pytest.raises(RuntimeError, match="crash before native commit"):
        ctrl3.reconcile_uncertain_calls(
            reconcile_fn=lambda jid: {
                "job_id": jid,
                "session_id": "sess-race-3",
                "state": "completed",
                "budget_units_used": 2.0,
                "usage": {"input_tokens": 300, "output_tokens": 120},
                "proposal": _proposal_for("cand-r3", 5.0, "cap1", cap_sha),
            },
        )
    assert settle3.is_file()
    assert json.loads(settle3.read_text(encoding="utf-8"))["native_committed"] is False
    _record_native_terminal(job3, ws3, jid3, "sess-race-3", "failed")
    assert agent_session_status(job3)["state"] == "failed"

    reopened3 = IndexerEvolutionController(tmp_path / "post_crash_native_winner")
    with pytest.raises(ValueError, match="conflicts with"):
        reopened3.reconcile_uncertain_calls(reconcile_fn=None)
    with pytest.raises(ValueError, match="conflicts with"):
        reopened3.reconcile_uncertain_calls(
            reconcile_fn=lambda jid: {
                "job_id": jid,
                "session_id": "sess-race-3",
                "state": "completed",
                "budget_units_used": 2.0,
            },
        )
    st3_before = reopened3.status()
    assert st3_before["budget"]["reserved_units"] == pytest.approx(6.0)
    assert st3_before["budget"]["spent_units"] == pytest.approx(0.0)
    assert st3_before["budget"]["evolver_calls_reconciled"] == 0

    settled3 = reopened3.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {
            "job_id": jid,
            "session_id": "sess-race-3",
            "state": "failed",
            "budget_units_used": 1.25,
            "usage": {"input_tokens": 150, "output_tokens": 40},
        },
    )
    assert settled3["reconciled"][0]["status"] == "reconciled"
    assert settled3["reconciled"][0]["terminal_state"] == "failed"
    assert settled3["state"]["status"] == "running"
    assert settled3["state"]["budget"]["spent_units"] == pytest.approx(1.25)
    assert settled3["state"]["budget"]["reserved_units"] == pytest.approx(0.0)
    assert settled3["state"]["budget"]["uncertain_calls"] == []
    assert settled3["state"]["budget"]["evolver_calls_reconciled"] == 1
    doc3 = json.loads(settle3.read_text(encoding="utf-8"))
    assert doc3["native_committed"] is True
    assert doc3["terminal_state"] == "failed"
    assert "supersedes_uncommitted_settlement_sha256" in doc3
    assert reopened3.reconcile_uncertain_calls(reconcile_fn=None)["reconciled"] == []

    ctrl4, jid4, job4, ws4, settle4 = _drop_round(tmp_path / "race_during_publish_lock")
    start4 = threading.Barrier(2)
    done4 = threading.Event()
    lock_errors4: list[OSError] = []
    unexpected4: list[BaseException] = []

    def _contend_during_publish():
        try:
            start4.wait(timeout=5.0)
            cr_path = ws4 / "contend_cr.json"
            atomic_write_json(cr_path, {"job_id": jid4, "session_id": "sess-other"})
            bind_agent_session(
                job4, host="evolver_provider", session_id="sess-other", receipt=cr_path,
            )
        except OSError as exc:
            lock_errors4.append(exc)
        except BaseException as exc:
            unexpected4.append(exc)
        finally:
            done4.set()

    orig_durable = mod.durable_write_json

    def _gated_durable(path, value, *, exclusive=False):
        if exclusive and Path(path).resolve() == settle4.resolve():
            start4.wait(timeout=5.0)
            assert done4.wait(timeout=5.0)
        return orig_durable(path, value, exclusive=exclusive)

    monkeypatch.setattr(mod, "durable_write_json", _gated_durable)
    t4 = threading.Thread(target=_contend_during_publish)
    t4.start()
    rec4 = ctrl4.reconcile_uncertain_calls(
        reconcile_fn=lambda jid: {
            "job_id": jid,
            "session_id": "sess-race-4",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-r4", 5.0, "cap1", cap_sha),
        },
    )
    t4.join(timeout=5.0)
    assert not t4.is_alive()
    assert unexpected4 == []
    assert len(lock_errors4) == 1
    assert rec4["reconciled"][0]["status"] == "reconciled"
    assert agent_session_status(job4)["state"] == "completed"
    assert rec4["state"]["budget"]["spent_units"] == pytest.approx(2.0)
    assert rec4["state"]["budget"]["reserved_units"] == pytest.approx(0.0)

    ctrl5, jid5, job5, ws5, settle5 = _drop_round(tmp_path / "committed_conflict_stays_immutable")
    _record_native_terminal(job5, ws5, jid5, "sess-race-5", "failed")
    atomic_write_json(settle5, {
        "schema_version": 1,
        "job_id": jid5,
        "status": "reconciled",
        "terminal_state": "completed",
        "charged_units": 2.0,
        "usage": None,
        "host": "evolver_provider",
        "session_id": "sess-race-5",
        "host_id": None,
        "native_committed": True,
    })
    with pytest.raises(ValueError, match="conflicts with"):
        ctrl5.reconcile_uncertain_calls(
            reconcile_fn=lambda jid: {
                "job_id": jid,
                "session_id": "sess-race-5",
                "state": "failed",
                "budget_units_used": 1.0,
            },
        )


def test_same_terminal_state_replay_settles_once(tmp_path):
    from inferrsi.harness.manager._agent_sessions import (
        agent_session_status,
        bind_agent_session,
        record_agent_session,
    )
    from inferrsi.harness.records.atomic_json import atomic_write_json

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })

    run_ok = tmp_path / "replay_completed"
    ctrl = IndexerEvolutionController.prepare(
        run_ok,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    dropped = ctrl.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=lambda jid, handoff, receipt: None,
    )
    jid = dropped["job_id"]
    job_dir = run_ok / "evolver_jobs" / "round_001" / "session"
    ws = run_ok / "evolver_jobs" / "round_001" / "workspace"
    cr_path = ws / "native_cr.json"
    atomic_write_json(cr_path, {"job_id": jid, "session_id": "sess-same"})
    bind_agent_session(job_dir, host="evolver_provider", session_id="sess-same", receipt=cr_path)
    obs_path = ws / "native_done.json"
    atomic_write_json(obs_path, {
        "state": "completed",
        "host": "evolver_provider",
        "session_id": "sess-same",
        "host_id": None,
        "native_receipt": {"job_id": jid, "session_id": "sess-same"},
        "usage_scope": "session_total",
        "usage": {"input_tokens": 300, "output_tokens": 120},
    })
    record_agent_session(job_dir, observation=obs_path)

    with pytest.raises(ValueError, match="conflicts with"):
        ctrl.reconcile_uncertain_calls(
            reconcile_fn=lambda j: {"job_id": j, "creation_outcome": "not_created"},
        )
    assert not (run_ok / "evolver_jobs" / "round_001" / "settlement.json").exists()

    first = ctrl.reconcile_uncertain_calls(
        reconcile_fn=lambda j: {
            "job_id": j,
            "session_id": "sess-same",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-same", 5.0, "cap1", cap_sha),
        },
    )
    assert first["reconciled"][0]["status"] == "reconciled"
    assert first["state"]["status"] == "running"
    assert first["state"]["budget"]["spent_units"] == pytest.approx(2.0)
    assert first["state"]["budget"]["reserved_units"] == pytest.approx(0.0)
    assert first["state"]["budget"]["evolver_calls_reconciled"] == 1
    assert first["state"]["budget"]["total_input_tokens"] == 300
    assert first["state"]["budget"]["total_output_tokens"] == 120

    reopened = IndexerEvolutionController(run_ok)
    second = reopened.reconcile_uncertain_calls(reconcile_fn=lambda j: None)
    assert second["reconciled"] == []
    assert second["state"]["budget"]["spent_units"] == pytest.approx(2.0)
    assert second["state"]["budget"]["evolver_calls_reconciled"] == 1
    assert agent_session_status(job_dir)["state"] == "completed"

    run_nc = tmp_path / "replay_not_created"
    c_nc = IndexerEvolutionController.prepare(
        run_nc,
        config=config,
        h0_receipt=H0_RECEIPT,
        space_document=SPACE.document(),
        space_sha256=SPACE.digest(),
    )
    dropped_nc = c_nc.run_round(
        evidence_inputs=evidence,
        validate_proposal_fn=_validate_prop,
        build_candidate_fn=_build_cand,
        evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
        select_dev_fn=select_development_candidate,
        check_rerun_fn=check_rerun_agreement,
        provider_submit_fn=lambda jid, handoff, receipt: None,
    )
    nc_job = run_nc / "evolver_jobs" / "round_001" / "session"
    nc_ws = run_nc / "evolver_jobs" / "round_001" / "workspace"
    nc_obs = nc_ws / "native_nc.json"
    atomic_write_json(nc_obs, {
        "state": "failed",
        "creation_outcome": "not_created",
        "host": "evolver_provider",
        "session_id": None,
        "native_receipt": {"job_id": dropped_nc["job_id"], "error": "rejected"},
    })
    record_agent_session(nc_job, observation=nc_obs)
    nc_rec = c_nc.reconcile_uncertain_calls(
        reconcile_fn=lambda j: {"job_id": j, "creation_outcome": "not_created"},
    )
    assert nc_rec["reconciled"][0]["status"] == "not_created"
    assert nc_rec["state"]["budget"]["evolver_calls_not_created"] == 1
    assert nc_rec["state"]["budget"]["spent_units"] == pytest.approx(0.0)
    assert nc_rec["state"]["budget"]["reserved_units"] == pytest.approx(0.0)


def test_settlement_crash_recovery_between_receipt_and_budget_update_is_idempotent(
    tmp_path, monkeypatch,
):
    from inferrsi.harness.manager._agent_sessions import agent_session_status

    cap_path, cap_sha = _write_verified_capture(tmp_path / "cap.json", "cap1", "dev evidence")
    evidence = [{"evidence_id": "cap1", "split": "development", "path": cap_path}]
    config = validate_evolution_config({
        "max_rounds": 3,
        "total_budget_units": 10.0,
        "call_reservation_units": 6.0,
        "context_bytes": 65536,
    })

    def _valid_reply(job_id, handoff=None, delivery_receipt=None):
        return {
            "job_id": job_id,
            "session_id": f"sess-{job_id[:8]}",
            "state": "completed",
            "budget_units_used": 2.0,
            "usage": {"input_tokens": 300, "output_tokens": 120},
            "proposal": _proposal_for("cand-crash", 5.0, "cap1", cap_sha),
        }

    for label, hook_name, expected_pre_state in (
        ("crash_before_native", "_complete_native_session_from_settlement", "dispatching"),
        ("crash_before_budget", "_apply_settlement_to_budget", "completed"),
    ):
        run_dir = tmp_path / label
        ctrl = IndexerEvolutionController.prepare(
            run_dir,
            config=config,
            h0_receipt=H0_RECEIPT,
            space_document=SPACE.document(),
            space_sha256=SPACE.digest(),
        )
        monkeypatch.setattr(
            ctrl,
            hook_name,
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(label)),
        )
        with pytest.raises(RuntimeError, match=label):
            ctrl.run_round(
                evidence_inputs=evidence,
                validate_proposal_fn=_validate_prop,
                build_candidate_fn=_build_cand,
                evaluate_dev_fn=lambda cand, stage: _make_report("development", "improved"),
                select_dev_fn=select_development_candidate,
                check_rerun_fn=check_rerun_agreement,
                provider_submit_fn=_valid_reply,
            )
        job_dir = run_dir / "evolver_jobs" / "round_001" / "session"
        settlement_path = run_dir / "evolver_jobs" / "round_001" / "settlement.json"
        assert settlement_path.is_file()
        assert agent_session_status(job_dir)["state"] == expected_pre_state
        raw_state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        assert raw_state["budget"]["spent_units"] == 0.0
        assert len(raw_state["budget"]["active_reservations"]) == 1

        reopened = IndexerEvolutionController(run_dir)
        first = reopened.reconcile_uncertain_calls(reconcile_fn=None)
        assert first["reconciled"][0]["outcome"] == "settled_from_receipt"
        assert agent_session_status(job_dir)["state"] == "completed"
        b1 = first["state"]["budget"]
        assert b1["spent_units"] == pytest.approx(2.0)
        assert b1["reserved_units"] == pytest.approx(0.0)
        assert b1["effective_remaining_units"] == pytest.approx(8.0)
        assert b1["evolver_calls_reconciled"] == 1
        assert b1["total_input_tokens"] == 300
        assert b1["total_output_tokens"] == 120
        assert first["state"]["status"] == "running"

        second = reopened.reconcile_uncertain_calls(reconcile_fn=None)
        assert second["reconciled"] == []
        b2 = second["state"]["budget"]
        assert b2["spent_units"] == pytest.approx(2.0)
        assert b2["reserved_units"] == pytest.approx(0.0)
        assert b2["evolver_calls_reconciled"] == 1
        assert b2["total_input_tokens"] == 300
        assert b2["total_output_tokens"] == 120
