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
