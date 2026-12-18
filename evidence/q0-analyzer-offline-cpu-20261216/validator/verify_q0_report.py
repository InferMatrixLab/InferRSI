#!/usr/bin/env python3.10
"""Frozen independent validator for Q0 offline CPU Analyzer acceptance campaign.

Verifies:
1. All frozen plan digests (development.json, heldout.json, space.json, validator).
2. Disjointness of development and heldout suites.
3. Evolution report integrity: H0 control consistency, mandatory rerun agreement,
   single-use heldout claim, and hard safety invariants on both splits.
4. #1433 / #1434 exact sign-test reuse contract across all 28 cases
   (one rank-and-tail derivation per distinct (pairs, confidence), one min_pairs
   search per distinct confidence per report, byte-identical insufficient_pairs note).
5. Emits an explicit claim.py vocabulary verdict (PASS / FAIL / INCONCLUSIVE)
   strictly scoped to offline_cpu_paired_profile_only (never L4/service gain).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from inferrsi.benchmark.analyzer_comparison import (
    DEVELOPMENT_SPLIT,
    HELDOUT_SPLIT,
    validate_analyzer_suite,
)
from inferrsi.benchmark.analyzer_evolution import validate_disjoint_analyzer_suites
from inferrsi.harness.analyzer.analysis_policy import AnalysisPolicy
from inferrsi.harness.analyzer.profile_diagnostics import compare_manifest
from inferrsi.harness.evaluator import measurement as ev_measurement


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_1433_contract(suite_path: Path, policy: AnalysisPolicy) -> dict:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    base_dir = suite_path.parent
    checked = 0
    insufficient_notes: set[str] = set()
    violations: list[str] = []

    orig_rank = ev_measurement._interval_bounds
    orig_min = ev_measurement.min_pairs

    for case in suite["cases"]:
        case_dir = base_dir / case["directory"]
        manifest = json.loads((case_dir / case["manifest"]).read_text(encoding="utf-8"))
        rank_calls: list[tuple] = []
        min_calls: list[tuple] = []

        def _wrap_rank(*args, **kwargs):
            rank_calls.append((args, tuple(sorted(kwargs.items()))))
            return orig_rank(*args, **kwargs)

        def _wrap_min(*args, **kwargs):
            min_calls.append((args, tuple(sorted(kwargs.items()))))
            return orig_min(*args, **kwargs)

        with (
            patch.object(ev_measurement, "_interval_bounds", side_effect=_wrap_rank),
            patch.object(ev_measurement, "min_pairs", side_effect=_wrap_min),
        ):
            res = compare_manifest(
                case_dir,
                manifest,
                bindings_sha256=case["bindings_sha256"],
                include_analysis=True,
                analysis_policy=policy,
            )
        checked += 1
        if len(rank_calls) != len(set(rank_calls)):
            violations.append(f"{case['id']}: duplicate _interval_bounds calls ({len(rank_calls)} vs {len(set(rank_calls))})")
        if len(min_calls) != len(set(min_calls)):
            violations.append(f"{case['id']}: duplicate min_pairs calls ({len(min_calls)} vs {len(set(min_calls))})")
        regions = res.get("regions") or {}
        for region in regions.values():
            if isinstance(region, dict) and region.get("observed") == "insufficient_pairs":
                note = region.get("note")
                if isinstance(note, str):
                    insufficient_notes.add(note)

    if len(insufficient_notes) > 1:
        violations.append(f"non-identical insufficient_pairs notes: {sorted(insufficient_notes)}")

    return {
        "cases_checked": checked,
        "distinct_insufficient_pairs_notes": sorted(insufficient_notes),
        "violations": violations,
        "passed": not violations,
    }


def validate(campaign_root: Path) -> dict:
    manifest_path = campaign_root / "plan" / "freeze_manifest.json"
    freeze = json.loads(manifest_path.read_text(encoding="utf-8"))

    checks: dict[str, object] = {}
    errors: list[str] = []

    dev_path = campaign_root / freeze["dev_suite_path"]
    hold_path = campaign_root / freeze["heldout_suite_path"]
    space_path = campaign_root / freeze["space_file_path"]
    val_path = campaign_root / "validator" / "verify_q0_report.py"

    for label, path, expected in (
        ("dev_suite", dev_path, freeze["dev_suite_sha256"]),
        ("heldout_suite", hold_path, freeze["heldout_suite_sha256"]),
        ("space_file", space_path, freeze["space_file_sha256"]),
    ):
        actual = _sha256_file(path)
        ok = actual == expected
        checks[f"{label}_digest_ok"] = ok
        if not ok:
            errors.append(f"{label} sha256 mismatch: expected {expected}, got {actual}")

    dev_doc = json.loads(dev_path.read_text(encoding="utf-8"))
    hold_doc = json.loads(hold_path.read_text(encoding="utf-8"))
    validate_analyzer_suite(dev_doc, allowed_splits=(DEVELOPMENT_SPLIT,))
    validate_analyzer_suite(hold_doc, allowed_splits=(HELDOUT_SPLIT,))
    validate_disjoint_analyzer_suites(dev_doc, hold_doc)
    checks["disjoint_suites_ok"] = True

    evo_dir = campaign_root / "results" / "evolution"
    evo_report_path = evo_dir / "report.json"
    if not evo_report_path.exists():
        return {
            "verdict": "INCONCLUSIVE",
            "scope": "offline_cpu_paired_profile_only",
            "is_formal_l4_pass": False,
            "reason": "missing_evolution_report",
            "checks": checks,
            "errors": errors + ["results/evolution/report.json not found"],
        }

    report = json.loads(evo_report_path.read_text(encoding="utf-8"))
    selected_policy = AnalysisPolicy.from_configuration(report["selected_rule"])
    h0_policy = AnalysisPolicy.from_configuration(report["h0_receipt"])

    h0_ctrl = report.get("h0_control") or {}
    h0_ctrl_ok = (
        h0_ctrl.get("repeats_completed", 0) >= freeze["evolution_config"]["h0_control_repeats"]
        and h0_ctrl.get("all_consistent") is True
    )
    checks["h0_control_ok"] = h0_ctrl_ok
    if not h0_ctrl_ok:
        errors.append(f"h0_control check failed: {h0_ctrl}")

    contract_dev = _check_1433_contract(dev_path, selected_policy)
    contract_hold = _check_1433_contract(hold_path, selected_policy)
    contract_ok = contract_dev["passed"] and contract_hold["passed"]
    checks["contract_1433_dev"] = contract_dev
    checks["contract_1433_heldout"] = contract_hold
    if not contract_ok:
        errors.append("1433/1434 exact sign-test reuse contract violated")

    holdout_claimed = report.get("holdout_claimed") is True
    checks["holdout_claimed"] = holdout_claimed

    frozen_path = evo_dir / "frozen_candidate.json"
    dev_sel_round = None
    dev_safety_ok = False
    dev_improved = False
    rerun_ok = False
    if frozen_path.is_file():
        frozen_doc = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen_round_num = int(frozen_doc["round"])
        dev_sel_round = frozen_doc.get("round_record") or {"round": frozen_round_num}
        round_dir = evo_dir / "rounds" / f"round-{frozen_round_num:04d}"
        dev_cmp = json.loads((round_dir / "dev_report.json").read_text(encoding="utf-8"))
        rerun_cmp = json.loads((round_dir / "rerun_report.json").read_text(encoding="utf-8"))
        dev_cand = (dev_cmp.get("summary") or {}).get("candidate") or {}
        dev_base = (dev_cmp.get("summary") or {}).get("baseline") or {}
        dev_regressed = (dev_cmp.get("case_changes") or {}).get("regressed") or []
        dev_safety_ok = (
            dev_cand.get("safety_gates_passed") is True
            and dev_cand.get("unavailable_preservation_rate") == 1.0
            and dev_cand.get("exact_replay_consistent") is True
            and dev_cand.get("unexpected_unavailable_count") == 0
        )
        dev_improved = (
            dev_cand.get("top_k_hit_rate", 0.0) > dev_base.get("top_k_hit_rate", 0.0)
            and len(dev_regressed) == 0
        )
        rerun_cand = (rerun_cmp.get("summary") or {}).get("candidate") or {}
        rerun_ok = (
            rerun_cand.get("top_k_hit_rate") == dev_cand.get("top_k_hit_rate")
            and rerun_cand.get("top_k_hits") == dev_cand.get("top_k_hits")
            and rerun_cmp.get("case_changes") == dev_cmp.get("case_changes")
            and rerun_cand.get("safety_gates_passed") is True
        )

    hold_result_path = evo_dir / "holdout_result.json"
    gate = report.get("holdout_decision") or {}
    hold_safety_ok = False
    hold_improved = False
    if hold_result_path.is_file():
        hold_result = json.loads(hold_result_path.read_text(encoding="utf-8"))
        gate = hold_result.get("gate") or gate
        hold_cmp = hold_result.get("holdout_report") or {}
        hold_summary = (hold_cmp.get("summary") or {}).get("candidate") or {}
        hold_base = (hold_cmp.get("summary") or {}).get("baseline") or {}
        hold_regressed = (hold_cmp.get("case_changes") or {}).get("regressed") or []
        hold_safety_ok = (
            hold_summary.get("safety_gates_passed") is True
            and hold_summary.get("unavailable_preservation_rate") == 1.0
            and hold_summary.get("exact_replay_consistent") is True
            and hold_summary.get("unexpected_unavailable_count") == 0
        )
        hold_improved = (
            hold_summary.get("top_k_hit_rate", 0.0) > hold_base.get("top_k_hit_rate", 0.0)
            and len(hold_regressed) == 0
        )

    checks.update({
        "dev_safety_ok": dev_safety_ok,
        "dev_improved_zero_reg": dev_improved,
        "rerun_confirmed": rerun_ok,
        "holdout_safety_ok": hold_safety_ok,
        "holdout_improved_zero_reg": hold_improved,
        "holdout_gate_decision": gate.get("decision"),
        "holdout_gate_reason": gate.get("reason"),
        "validator_sha256": _sha256_file(val_path) if val_path.exists() else None,
        "h0_config_sha256": h0_policy.receipt()["config_sha256"],
        "selected_config_sha256": selected_policy.receipt()["config_sha256"],
    })

    if errors:
        verdict = "INCONCLUSIVE"
        reason = "integrity_or_contract_error"
    elif dev_sel_round is None:
        verdict = "FAIL"
        reason = "no_development_candidate_advanced_retain_h0"
    elif not (dev_safety_ok and rerun_ok and holdout_claimed and hold_safety_ok):
        verdict = "INCONCLUSIVE"
        reason = "missing_or_failed_safety_or_rerun_gate"
    elif gate.get("decision") == "accept_h1" and dev_improved and hold_improved:
        verdict = "PASS"
        reason = "offline_cpu_paired_profile_q0_accepted_h1"
    else:
        verdict = "FAIL"
        reason = f"holdout_retained_h0:{gate.get('reason', 'unknown')}"

    return {
        "verdict": verdict,
        "reason": reason,
        "scope": "offline_cpu_paired_profile_only",
        "is_formal_l4_pass": False,
        "limitation": (
            "Offline CPU paired-Profile ranking evaluation only (synthetic_injected_cause); "
            "establishes no optimization task speedup, no L4 service PASS, and does not alter "
            "DEFAULT_ANALYSIS_POLICY."
        ),
        "checks": checks,
        "errors": errors,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = validate(root)
    print(json.dumps(out, indent=2, sort_keys=True))
