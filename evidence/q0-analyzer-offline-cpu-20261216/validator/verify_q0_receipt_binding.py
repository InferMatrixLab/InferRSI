#!/usr/bin/env python3
"""Read-only receipt-binding audit for q0-analyzer-offline-cpu-20261216.

Supplements the untouched frozen validator ``verify_q0_report.py`` without
re-running the consumed single-use held-out gate. Verifies that the standalone
``holdout_claim.json``, embedded ``holdout_result.json["claim"]``,
``frozen_candidate.json``, ``plan.json``, ``state.json``, ``report.json``,
``selected_policy.json``, round comparison reports, and ``results/summary.json``
all exist and cryptographically bind to the same frozen plan, suites, search
space, baseline H0 policy, and frozen candidate policy.

Returns ``verdict: "INCONCLUSIVE"`` (exit 1) whenever any required receipt is
missing, malformed, or disagrees on plan, candidate, suite, or gate identity.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _canonical_digest(value: Any) -> str:
    """Match inferrsi.harness.records.artifact_primitives.digest."""
    raw = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _policy_config_sha256(receipt: dict[str, Any]) -> str:
    """Match inferrsi.harness.analyzer.analysis_policy.AnalysisPolicy.receipt."""
    configuration = {
        "id": receipt["id"],
        "version": receipt["version"],
        "weights": receipt["weights"],
    }
    raw = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_policy_receipt(
    label: str,
    receipt: Any,
    errors: list[str],
) -> dict[str, Any] | None:
    if not isinstance(receipt, dict):
        errors.append(f"{label} must be a JSON object")
        return None
    required_keys = {"id", "version", "weights", "config_sha256"}
    if set(receipt.keys()) != required_keys:
        errors.append(
            f"{label} keys mismatch: got {sorted(receipt.keys())}, "
            f"expected {sorted(required_keys)}"
        )
        return None
    if not isinstance(receipt["id"], str) or not receipt["id"]:
        errors.append(f"{label}.id must be a non-empty string")
        return None
    if type(receipt["version"]) is not int:
        errors.append(f"{label}.version must be an integer")
        return None
    if not isinstance(receipt["weights"], dict) or not receipt["weights"]:
        errors.append(f"{label}.weights must be a non-empty object")
        return None
    if not isinstance(receipt["config_sha256"], str) or len(receipt["config_sha256"]) != 64:
        errors.append(f"{label}.config_sha256 must be a 64-char hex digest")
        return None
    try:
        expected_digest = _policy_config_sha256(receipt)
    except (TypeError, ValueError) as exc:
        errors.append(f"{label} cannot be canonically hashed: {exc}")
        return None
    if receipt["config_sha256"] != expected_digest:
        errors.append(
            f"{label}.config_sha256 mismatch: recorded {receipt['config_sha256']}, "
            f"recomputed {expected_digest}"
        )
        return None
    return receipt


def _load_json_dict(path: Path, label: str, errors: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        errors.append(f"missing required receipt: {label} ({path.name})")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid JSON in {label}: {exc}")
        return None
    if not isinstance(data, dict):
        errors.append(f"{label} must be a JSON object")
        return None
    return data


def _safe_child_path(base: Path, relative: Any, label: str, errors: list[str]) -> Path | None:
    if not isinstance(relative, str) or not relative:
        errors.append(f"{label} must be a non-empty relative path string")
        return None
    rel_path = Path(relative)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        errors.append(f"{label} escapes evolution directory: {relative!r}")
        return None
    resolved_base = base.resolve()
    resolved_target = (base / rel_path).resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError:
        errors.append(f"{label} resolves outside evolution directory: {relative!r}")
        return None
    return resolved_target


def verify_receipt_binding(root: Path) -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, Any] = {}

    freeze_path = root / "plan" / "freeze_record.json"
    if not freeze_path.is_file():
        alt = root / "plan" / "freeze_manifest.json"
        if alt.is_file():
            freeze_path = alt
    freeze_rec = _load_json_dict(freeze_path, "plan/freeze_record.json", errors)

    dev_path = root / "plan" / "suite" / "development.json"
    heldout_path = root / "plan" / "suite" / "heldout.json"
    space_path = root / "plan" / "space.json"
    frozen_validator_path = root / "validator" / "verify_q0_report.py"

    actual_dev_sha = _sha256_file(dev_path) if dev_path.is_file() else None
    actual_heldout_sha = _sha256_file(heldout_path) if heldout_path.is_file() else None
    actual_space_file_sha = _sha256_file(space_path) if space_path.is_file() else None
    actual_validator_sha = (
        _sha256_file(frozen_validator_path) if frozen_validator_path.is_file() else None
    )
    space_doc = _load_json_dict(space_path, "plan/space.json", errors)
    actual_space_canonical = _canonical_digest(space_doc) if space_doc is not None else None

    if actual_dev_sha is None:
        errors.append("missing required frozen file: plan/suite/development.json")
    if actual_heldout_sha is None:
        errors.append("missing required frozen file: plan/suite/heldout.json")
    if actual_space_file_sha is None:
        errors.append("missing required frozen file: plan/space.json")
    if actual_validator_sha is None:
        errors.append("missing required frozen validator: validator/verify_q0_report.py")

    if freeze_rec is not None:
        for field, actual, label in [
            ("dev_suite_sha256", actual_dev_sha, "plan/suite/development.json"),
            ("heldout_suite_sha256", actual_heldout_sha, "plan/suite/heldout.json"),
            ("space_file_sha256", actual_space_file_sha, "plan/space.json"),
            ("space_canonical_digest", actual_space_canonical, "plan/space.json canonical digest"),
            ("validator_sha256", actual_validator_sha, "validator/verify_q0_report.py"),
        ]:
            expected = freeze_rec.get(field)
            if not isinstance(expected, str) or actual != expected:
                errors.append(
                    f"frozen anchor mismatch for {label}: expected {expected!r}, got {actual!r}"
                )

    evo_dir = root / "results" / "evolution"
    plan = _load_json_dict(evo_dir / "plan.json", "results/evolution/plan.json", errors)
    state = _load_json_dict(evo_dir / "state.json", "results/evolution/state.json", errors)
    frozen = _load_json_dict(
        evo_dir / "frozen_candidate.json", "results/evolution/frozen_candidate.json", errors
    )
    holdout_claim = _load_json_dict(
        evo_dir / "holdout_claim.json", "results/evolution/holdout_claim.json", errors
    )
    holdout_result = _load_json_dict(
        evo_dir / "holdout_result.json", "results/evolution/holdout_result.json", errors
    )
    report = _load_json_dict(evo_dir / "report.json", "results/evolution/report.json", errors)
    selected_policy = _load_json_dict(
        evo_dir / "selected_policy.json", "results/evolution/selected_policy.json", errors
    )
    summary = _load_json_dict(root / "results" / "summary.json", "results/summary.json", errors)

    computed_plan_digest: str | None = None
    h0_receipt: dict[str, Any] | None = None
    if plan is not None:
        try:
            computed_plan_digest = _canonical_digest(plan)
        except (TypeError, ValueError) as exc:
            errors.append(f"plan.json cannot be canonically hashed: {exc}")

        if actual_dev_sha is not None and plan.get("dev_suite_sha256") != actual_dev_sha:
            errors.append("plan.json dev_suite_sha256 disagrees with frozen development.json")
        if (
            actual_heldout_sha is not None
            and plan.get("heldout_suite_sha256") != actual_heldout_sha
        ):
            errors.append("plan.json heldout_suite_sha256 disagrees with frozen heldout.json")
        if (
            actual_space_canonical is not None
            and plan.get("space_sha256") != actual_space_canonical
        ):
            errors.append("plan.json space_sha256 disagrees with frozen space.json canonical digest")
        if space_doc is not None and plan.get("space_document") != space_doc:
            errors.append("plan.json space_document disagrees with frozen plan/space.json")

        h0_receipt = _validate_policy_receipt("plan.json.h0_receipt", plan.get("h0_receipt"), errors)

    # 1. Plan digest identity across state, frozen_candidate, standalone claim, and embedded claim.
    plan_digest_bindings: dict[str, bool] = {}
    if computed_plan_digest is not None:
        for label, doc in [
            ("state.json", state),
            ("frozen_candidate.json", frozen),
            ("holdout_claim.json", holdout_claim),
            (
                "holdout_result.json.claim",
                holdout_result.get("claim") if isinstance(holdout_result, dict) else None,
            ),
        ]:
            matched = isinstance(doc, dict) and doc.get("plan_digest") == computed_plan_digest
            plan_digest_bindings[label] = matched
            if not matched:
                observed = doc.get("plan_digest") if isinstance(doc, dict) else None
                errors.append(
                    f"plan_digest mismatch in {label}: expected {computed_plan_digest}, "
                    f"got {observed!r}"
                )
    checks["computed_plan_digest"] = computed_plan_digest
    checks["plan_digest_bindings"] = plan_digest_bindings

    # 2. Standalone holdout_claim.json validity and exact match with embedded holdout_result.claim.
    standalone_claim_valid = False
    embedded_claim_matches = False
    if holdout_claim is not None:
        claimed_at = holdout_claim.get("claimed_at")
        claimed_at_ok = (
            type(claimed_at) in (int, float)
            and math.isfinite(float(claimed_at))
            and float(claimed_at) > 0.0
        )
        schema_val = holdout_claim.get("schema_version")
        schema_ok = type(schema_val) is int and schema_val == 1
        claim_cand = _validate_policy_receipt(
            "holdout_claim.json.candidate_receipt",
            holdout_claim.get("candidate_receipt"),
            errors,
        )
        if not schema_ok:
            errors.append(
                f"holdout_claim.json schema_version must be integer 1, got {schema_val!r}"
            )
        if not claimed_at_ok:
            errors.append(f"holdout_claim.json claimed_at must be a positive finite number, got {claimed_at!r}")
        standalone_claim_valid = schema_ok and claimed_at_ok and claim_cand is not None

        if holdout_result is not None:
            embedded_claim = holdout_result.get("claim")
            if not isinstance(embedded_claim, dict):
                errors.append("holdout_result.json is missing embedded claim object")
            elif embedded_claim != holdout_claim:
                errors.append(
                    "holdout_result.json embedded claim disagrees with standalone holdout_claim.json"
                )
            else:
                embedded_claim_matches = True

    checks["standalone_holdout_claim_valid"] = standalone_claim_valid
    checks["embedded_claim_matches_standalone"] = embedded_claim_matches

    if state is not None and state.get("holdout_claimed") is not True:
        errors.append("state.json holdout_claimed is not True")
    if report is not None and report.get("holdout_claimed") is not True:
        errors.append("report.json holdout_claimed is not True")

    # 3. Candidate identity binding across frozen_candidate, holdout_claim, holdout_result,
    #    dev/rerun round reports, report, state, selected_policy, and summary.
    frozen_candidate_receipt: dict[str, Any] | None = None
    if frozen is not None:
        frozen_candidate_receipt = _validate_policy_receipt(
            "frozen_candidate.json.candidate_receipt",
            frozen.get("candidate_receipt"),
            errors,
        )
        if report is not None and report.get("frozen_candidate") != frozen:
            errors.append("report.json frozen_candidate disagrees with frozen_candidate.json")
        if state is not None and state.get("frozen_candidate") != frozen:
            errors.append("state.json frozen_candidate disagrees with frozen_candidate.json")

        frozen_round = frozen.get("round")
        if type(frozen_round) is not int or frozen_round < 1:
            errors.append(f"frozen_candidate.json round must be a positive integer, got {frozen_round!r}")
        else:
            expected_dev_rel = f"rounds/round-{frozen_round:04d}/dev_report.json"
            expected_rerun_rel = f"rounds/round-{frozen_round:04d}/rerun_report.json"
            if frozen.get("dev_report_path") != expected_dev_rel:
                errors.append(
                    f"frozen_candidate.json dev_report_path disagrees with round {frozen_round}: "
                    f"got {frozen.get('dev_report_path')!r}"
                )
            if frozen.get("rerun_report_path") != expected_rerun_rel:
                errors.append(
                    f"frozen_candidate.json rerun_report_path disagrees with round {frozen_round}: "
                    f"got {frozen.get('rerun_report_path')!r}"
                )

        dev_report_path = _safe_child_path(
            evo_dir, frozen.get("dev_report_path"), "frozen_candidate.dev_report_path", errors
        )
        rerun_report_path = _safe_child_path(
            evo_dir, frozen.get("rerun_report_path"), "frozen_candidate.rerun_report_path", errors
        )
        dev_report = (
            _load_json_dict(dev_report_path, "frozen round dev_report.json", errors)
            if dev_report_path is not None
            else None
        )
        rerun_report = (
            _load_json_dict(rerun_report_path, "frozen round rerun_report.json", errors)
            if rerun_report_path is not None
            else None
        )
    else:
        dev_report = None
        rerun_report = None

    holdout_report = (
        holdout_result.get("holdout_report")
        if isinstance(holdout_result, dict) and isinstance(holdout_result.get("holdout_report"), dict)
        else None
    )
    if holdout_result is not None and holdout_report is None:
        errors.append("holdout_result.json is missing holdout_report object")

    candidate_bindings: dict[str, bool] = {}
    if frozen_candidate_receipt is not None:
        for label, observed in [
            (
                "holdout_claim.json.candidate_receipt",
                holdout_claim.get("candidate_receipt") if isinstance(holdout_claim, dict) else None,
            ),
            (
                "holdout_result.json.claim.candidate_receipt",
                (holdout_result.get("claim") or {}).get("candidate_receipt")
                if isinstance(holdout_result, dict) and isinstance(holdout_result.get("claim"), dict)
                else None,
            ),
            (
                "holdout_result.json.holdout_report.metadata.candidate_policy",
                (holdout_report.get("metadata") or {}).get("candidate_policy")
                if isinstance(holdout_report, dict)
                and isinstance(holdout_report.get("metadata"), dict)
                else None,
            ),
            (
                "dev_report.json.metadata.candidate_policy",
                (dev_report.get("metadata") or {}).get("candidate_policy")
                if isinstance(dev_report, dict) and isinstance(dev_report.get("metadata"), dict)
                else None,
            ),
            (
                "rerun_report.json.metadata.candidate_policy",
                (rerun_report.get("metadata") or {}).get("candidate_policy")
                if isinstance(rerun_report, dict) and isinstance(rerun_report.get("metadata"), dict)
                else None,
            ),
        ]:
            matched = observed == frozen_candidate_receipt
            candidate_bindings[label] = matched
            if not matched:
                errors.append(
                    f"candidate_receipt mismatch in {label}: does not match frozen_candidate.json"
                )
    checks["candidate_identity_bindings"] = candidate_bindings

    # 4. Baseline H0 and suite/space binding across dev, rerun, heldout, and top-level report.
    if h0_receipt is not None:
        for label, observed in [
            ("report.json.h0_receipt", report.get("h0_receipt") if isinstance(report, dict) else None),
            (
                "dev_report.json.metadata.baseline_policy",
                (dev_report.get("metadata") or {}).get("baseline_policy")
                if isinstance(dev_report, dict) and isinstance(dev_report.get("metadata"), dict)
                else None,
            ),
            (
                "rerun_report.json.metadata.baseline_policy",
                (rerun_report.get("metadata") or {}).get("baseline_policy")
                if isinstance(rerun_report, dict) and isinstance(rerun_report.get("metadata"), dict)
                else None,
            ),
            (
                "holdout_result.json.holdout_report.metadata.baseline_policy",
                (holdout_report.get("metadata") or {}).get("baseline_policy")
                if isinstance(holdout_report, dict)
                and isinstance(holdout_report.get("metadata"), dict)
                else None,
            ),
            (
                "results/summary.json.h0_receipt",
                summary.get("h0_receipt") if isinstance(summary, dict) else None,
            ),
        ]:
            if observed != h0_receipt:
                errors.append(f"baseline H0 receipt mismatch in {label}")

    if plan is not None:
        if isinstance(dev_report, dict):
            dev_meta = dev_report.get("metadata") or {}
            if dev_meta.get("suite_sha256") != plan.get("dev_suite_sha256"):
                errors.append("dev_report.json suite_sha256 disagrees with plan.json dev_suite_sha256")
        if isinstance(rerun_report, dict):
            rerun_meta = rerun_report.get("metadata") or {}
            if rerun_meta.get("suite_sha256") != plan.get("dev_suite_sha256"):
                errors.append("rerun_report.json suite_sha256 disagrees with plan.json dev_suite_sha256")
        if isinstance(holdout_report, dict):
            hold_meta = holdout_report.get("metadata") or {}
            if hold_meta.get("read_only_replay") is not True:
                errors.append("holdout_result.json holdout_report metadata.read_only_replay is not True")
            if hold_meta.get("suite_sha256") != plan.get("heldout_suite_sha256"):
                errors.append(
                    "holdout_result.json holdout_report suite_sha256 disagrees with plan.json heldout_suite_sha256"
                )
            hold_space = hold_meta.get("analysis_space") or {}
            if hold_space.get("space_sha256") != plan.get("space_sha256"):
                errors.append(
                    "holdout_result.json holdout_report analysis_space.space_sha256 disagrees with plan.json"
                )
            if (
                actual_space_file_sha is not None
                and hold_space.get("space_file_sha256") != actual_space_file_sha
            ):
                errors.append(
                    "holdout_result.json holdout_report analysis_space.space_file_sha256 disagrees with plan/space.json"
                )
        if isinstance(report, dict):
            rep_meta = report.get("metadata") or {}
            if rep_meta.get("read_only_suites") is not True:
                errors.append("report.json metadata.read_only_suites is not True")
            if rep_meta.get("dev_suite_sha256") != plan.get("dev_suite_sha256"):
                errors.append("report.json metadata.dev_suite_sha256 disagrees with plan.json")
            if rep_meta.get("heldout_suite_sha256") != plan.get("heldout_suite_sha256"):
                errors.append("report.json metadata.heldout_suite_sha256 disagrees with plan.json")
            if rep_meta.get("space_sha256") != plan.get("space_sha256"):
                errors.append("report.json metadata.space_sha256 disagrees with plan.json")

    # 5. Gate decision, selected rule, and published summary consistency.
    gate = holdout_result.get("gate") if isinstance(holdout_result, dict) else None
    if not isinstance(gate, dict):
        errors.append("holdout_result.json is missing gate object")
    else:
        decision = gate.get("decision")
        if decision not in ("accept_h1", "retain_h0"):
            errors.append(f"unexpected holdout_result.json gate decision: {decision!r}")
        if gate.get("is_formal_pass") is not False:
            errors.append("holdout_result.json gate.is_formal_pass must be False")
        if report is not None:
            if report.get("holdout_decision") != gate:
                errors.append("report.json holdout_decision disagrees with holdout_result.json gate")
            if report.get("holdout_gate_result") != gate:
                errors.append("report.json holdout_gate_result disagrees with holdout_result.json gate")
        if state is not None and state.get("holdout_decision") != gate:
            errors.append("state.json holdout_decision disagrees with holdout_result.json gate")

        expected_selected = frozen_candidate_receipt if decision == "accept_h1" else h0_receipt
        if expected_selected is not None:
            for label, observed in [
                ("report.json.selected_rule", report.get("selected_rule") if isinstance(report, dict) else None),
                ("state.json.selected_rule", state.get("selected_rule") if isinstance(state, dict) else None),
                ("selected_policy.json", selected_policy),
                ("results/summary.json.selected_rule", summary.get("selected_rule") if isinstance(summary, dict) else None),
            ]:
                if observed != expected_selected:
                    errors.append(
                        f"selected_rule mismatch in {label}: disagrees with gate decision {decision!r}"
                    )

        if summary is not None and isinstance(holdout_report, dict):
            if summary.get("is_formal_l4_pass") is not False:
                errors.append("results/summary.json is_formal_l4_pass must be False")
            sum_held = summary.get("heldout")
            if not isinstance(sum_held, dict):
                errors.append("results/summary.json is missing heldout section")
            else:
                if sum_held.get("holdout_claimed") is not True:
                    errors.append("results/summary.json heldout.holdout_claimed is not True")
                if sum_held.get("gate") != gate:
                    errors.append("results/summary.json heldout.gate disagrees with holdout_result.json gate")
                hr_summary = holdout_report.get("summary") or {}
                if sum_held.get("baseline") != hr_summary.get("baseline"):
                    errors.append(
                        "results/summary.json heldout.baseline disagrees with holdout_result.json"
                    )
                if sum_held.get("candidate") != hr_summary.get("candidate"):
                    errors.append(
                        "results/summary.json heldout.candidate disagrees with holdout_result.json"
                    )
                if sum_held.get("delta") != holdout_report.get("delta"):
                    errors.append(
                        "results/summary.json heldout.delta disagrees with holdout_result.json"
                    )
                if sum_held.get("case_changes") != holdout_report.get("case_changes"):
                    errors.append(
                        "results/summary.json heldout.case_changes disagrees with holdout_result.json"
                    )

    checks["frozen_validator_sha256"] = actual_validator_sha
    checks["frozen_candidate_config_sha256"] = (
        frozen_candidate_receipt["config_sha256"] if frozen_candidate_receipt is not None else None
    )
    checks["holdout_gate_decision"] = gate.get("decision") if isinstance(gate, dict) else None

    if errors:
        verdict = "INCONCLUSIVE"
        reason = "missing_receipt_or_identity_mismatch"
    else:
        verdict = "PASS"
        reason = "receipt_binding_verified"

    return {
        "verdict": verdict,
        "reason": reason,
        "scope": "offline_cpu_paired_profile_only",
        "is_formal_l4_pass": False,
        "checks": checks,
        "errors": errors,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(
            "Usage: verify_q0_receipt_binding.py <evidence_campaign_dir>",
            file=sys.stderr,
        )
        return 2
    root = Path(argv[1])
    result = verify_receipt_binding(root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
