#!/usr/bin/env python3
"""Read-only receipt-binding, H0-floor, and optional #1433 contract audit for Q0."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

EXPECTED_INSUFFICIENT_NOTE = "At least 6 pairs are needed at this confidence"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _policy_config_sha256(receipt: dict[str, Any]) -> str:
    cfg = {
        "id": receipt["id"],
        "version": receipt["version"],
        "weights": receipt["weights"],
    }
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _as_dict(parent: Any, key: str, label: str, errors: list[str]) -> dict[str, Any] | None:
    if not isinstance(parent, dict):
        return None
    val = parent.get(key)
    if not isinstance(val, dict):
        errors.append(f"{label} must be a JSON object")
        return None
    return val


def _as_list(parent: Any, key: str, label: str, errors: list[str]) -> list[Any] | None:
    if not isinstance(parent, dict):
        return None
    val = parent.get(key)
    if not isinstance(val, list):
        errors.append(f"{label} must be a JSON array")
        return None
    return val


def _validate_policy_receipt(
    label: str,
    receipt: Any,
    errors: list[str],
) -> dict[str, Any] | None:
    if not isinstance(receipt, dict):
        errors.append(f"{label} must be a JSON object")
        return None
    required = {"id", "version", "weights", "config_sha256"}
    if set(receipt.keys()) != required:
        errors.append(f"{label} keys mismatch: {sorted(receipt.keys())}")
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
    digest = receipt["config_sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        errors.append(f"{label}.config_sha256 must be a 64-char hex digest")
        return None
    try:
        expected = _policy_config_sha256(receipt)
    except (TypeError, ValueError) as exc:
        errors.append(f"{label} cannot be hashed: {exc}")
        return None
    if digest != expected:
        errors.append(f"{label}.config_sha256 mismatch: {digest} != {expected}")
        return None
    return receipt


def _load_json_dict(path: Path, label: str, errors: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        errors.append(f"missing required receipt: {label}")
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
    actual_space_canonical: str | None = None
    if space_doc is not None:
        try:
            actual_space_canonical = _canonical_digest(space_doc)
        except (TypeError, ValueError) as exc:
            errors.append(f"plan/space.json cannot be hashed: {exc}")

    for actual, label in [
        (actual_dev_sha, "plan/suite/development.json"),
        (actual_heldout_sha, "plan/suite/heldout.json"),
        (actual_space_file_sha, "plan/space.json"),
        (actual_validator_sha, "validator/verify_q0_report.py"),
    ]:
        if actual is None:
            errors.append(f"missing required frozen file: {label}")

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
                errors.append(f"frozen anchor mismatch for {label}: {actual!r} != {expected!r}")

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
    plan_config: dict[str, Any] | None = None
    if plan is not None:
        try:
            computed_plan_digest = _canonical_digest(plan)
        except (TypeError, ValueError) as exc:
            errors.append(f"plan.json cannot be hashed: {exc}")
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
        plan_config = _as_dict(plan, "config", "plan.json.config", errors)

    embedded_claim = _as_dict(holdout_result, "claim", "holdout_result.json.claim", errors)
    holdout_report = _as_dict(
        holdout_result, "holdout_report", "holdout_result.json.holdout_report", errors
    )
    gate = _as_dict(holdout_result, "gate", "holdout_result.json.gate", errors)

    plan_digest_bindings: dict[str, bool] = {}
    if computed_plan_digest is not None:
        for label, doc in [
            ("state.json", state),
            ("frozen_candidate.json", frozen),
            ("holdout_claim.json", holdout_claim),
            ("holdout_result.json.claim", embedded_claim),
        ]:
            matched = isinstance(doc, dict) and doc.get("plan_digest") == computed_plan_digest
            plan_digest_bindings[label] = matched
            if not matched:
                errors.append(f"plan_digest mismatch in {label}")
    checks["computed_plan_digest"] = computed_plan_digest
    checks["plan_digest_bindings"] = plan_digest_bindings

    standalone_claim_valid = False
    embedded_claim_matches = False
    if holdout_claim is not None:
        schema_val = holdout_claim.get("schema_version")
        schema_ok = type(schema_val) is int and schema_val == 1
        claimed_at = holdout_claim.get("claimed_at")
        claimed_at_ok = False
        if type(claimed_at) in (int, float):
            try:
                claimed_at_float = float(claimed_at)
            except OverflowError:
                claimed_at_float = float("nan")
            claimed_at_ok = math.isfinite(claimed_at_float) and claimed_at_float > 0.0
        claim_cand = _validate_policy_receipt(
            "holdout_claim.json.candidate_receipt",
            holdout_claim.get("candidate_receipt"),
            errors,
        )
        if not schema_ok:
            errors.append(f"holdout_claim.json schema_version must be 1, got {schema_val!r}")
        if not claimed_at_ok:
            errors.append("holdout_claim.json claimed_at must be a finite positive timestamp")
        standalone_claim_valid = schema_ok and claimed_at_ok and claim_cand is not None
        if embedded_claim is not None:
            if embedded_claim != holdout_claim:
                errors.append("holdout_result.json.claim disagrees with holdout_claim.json")
            else:
                embedded_claim_matches = True

    checks["standalone_holdout_claim_valid"] = standalone_claim_valid
    checks["embedded_claim_matches_standalone"] = embedded_claim_matches

    if state is not None and state.get("holdout_claimed") is not True:
        errors.append("state.json holdout_claimed is not True")
    if report is not None and report.get("holdout_claimed") is not True:
        errors.append("report.json holdout_claimed is not True")

    frozen_candidate_receipt: dict[str, Any] | None = None
    dev_report: dict[str, Any] | None = None
    rerun_report: dict[str, Any] | None = None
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
            errors.append(f"frozen_candidate.json round invalid: {frozen_round!r}")
        else:
            exp_dev = f"rounds/round-{frozen_round:04d}/dev_report.json"
            exp_rerun = f"rounds/round-{frozen_round:04d}/rerun_report.json"
            if frozen.get("dev_report_path") != exp_dev:
                errors.append("frozen_candidate.json dev_report_path disagrees with round")
            if frozen.get("rerun_report_path") != exp_rerun:
                errors.append("frozen_candidate.json rerun_report_path disagrees with round")
        dev_report_path = _safe_child_path(
            evo_dir, frozen.get("dev_report_path"), "frozen_candidate.dev_report_path", errors
        )
        rerun_report_path = _safe_child_path(
            evo_dir, frozen.get("rerun_report_path"), "frozen_candidate.rerun_report_path", errors
        )
        if dev_report_path is not None:
            dev_report = _load_json_dict(dev_report_path, "round dev_report.json", errors)
        if rerun_report_path is not None:
            rerun_report = _load_json_dict(rerun_report_path, "round rerun_report.json", errors)

    dev_meta = _as_dict(dev_report, "metadata", "dev_report.json.metadata", errors)
    rerun_meta = _as_dict(rerun_report, "metadata", "rerun_report.json.metadata", errors)
    hold_meta = _as_dict(
        holdout_report, "metadata", "holdout_result.json.holdout_report.metadata", errors
    )
    rep_meta = _as_dict(report, "metadata", "report.json.metadata", errors)

    candidate_bindings: dict[str, bool] = {}
    if frozen_candidate_receipt is not None:
        for label, observed in [
            (
                "holdout_claim.json.candidate_receipt",
                holdout_claim.get("candidate_receipt") if holdout_claim is not None else None,
            ),
            (
                "holdout_result.json.claim.candidate_receipt",
                embedded_claim.get("candidate_receipt") if embedded_claim is not None else None,
            ),
            (
                "holdout_result.json.holdout_report.metadata.candidate_policy",
                hold_meta.get("candidate_policy") if hold_meta is not None else None,
            ),
            (
                "dev_report.json.metadata.candidate_policy",
                dev_meta.get("candidate_policy") if dev_meta is not None else None,
            ),
            (
                "rerun_report.json.metadata.candidate_policy",
                rerun_meta.get("candidate_policy") if rerun_meta is not None else None,
            ),
        ]:
            matched = observed == frozen_candidate_receipt
            candidate_bindings[label] = matched
            if not matched:
                errors.append(f"candidate_receipt mismatch in {label}")
    checks["candidate_identity_bindings"] = candidate_bindings

    if h0_receipt is not None:
        for label, observed in [
            ("report.json.h0_receipt", report.get("h0_receipt") if report is not None else None),
            (
                "dev_report.json.metadata.baseline_policy",
                dev_meta.get("baseline_policy") if dev_meta is not None else None,
            ),
            (
                "rerun_report.json.metadata.baseline_policy",
                rerun_meta.get("baseline_policy") if rerun_meta is not None else None,
            ),
            (
                "holdout_result.json.holdout_report.metadata.baseline_policy",
                hold_meta.get("baseline_policy") if hold_meta is not None else None,
            ),
            (
                "results/summary.json.h0_receipt",
                summary.get("h0_receipt") if summary is not None else None,
            ),
        ]:
            if observed != h0_receipt:
                errors.append(f"baseline H0 receipt mismatch in {label}")

    if plan is not None:
        if dev_meta is not None and dev_meta.get("suite_sha256") != plan.get("dev_suite_sha256"):
            errors.append("dev_report.json suite_sha256 disagrees with plan.json")
        if rerun_meta is not None and rerun_meta.get("suite_sha256") != plan.get("dev_suite_sha256"):
            errors.append("rerun_report.json suite_sha256 disagrees with plan.json")
        if hold_meta is not None:
            if hold_meta.get("read_only_replay") is not True:
                errors.append("holdout_report metadata.read_only_replay is not True")
            if hold_meta.get("suite_sha256") != plan.get("heldout_suite_sha256"):
                errors.append("holdout_report suite_sha256 disagrees with plan.json")
            hold_space = _as_dict(
                hold_meta,
                "analysis_space",
                "holdout_result.json.holdout_report.metadata.analysis_space",
                errors,
            )
            if hold_space is not None:
                if hold_space.get("space_sha256") != plan.get("space_sha256"):
                    errors.append("holdout_report analysis_space.space_sha256 disagrees with plan")
                if (
                    actual_space_file_sha is not None
                    and hold_space.get("space_file_sha256") != actual_space_file_sha
                ):
                    errors.append("holdout_report analysis_space.space_file_sha256 disagrees")
        if rep_meta is not None:
            if rep_meta.get("read_only_suites") is not True:
                errors.append("report.json metadata.read_only_suites is not True")
            if rep_meta.get("dev_suite_sha256") != plan.get("dev_suite_sha256"):
                errors.append("report.json metadata.dev_suite_sha256 disagrees with plan.json")
            if rep_meta.get("heldout_suite_sha256") != plan.get("heldout_suite_sha256"):
                errors.append("report.json metadata.heldout_suite_sha256 disagrees with plan.json")
            if rep_meta.get("space_sha256") != plan.get("space_sha256"):
                errors.append("report.json metadata.space_sha256 disagrees with plan.json")

    h0_control = _as_dict(report, "h0_control", "report.json.h0_control", errors)
    rounds_list = _as_list(report, "rounds", "report.json.rounds", errors)
    if h0_control is not None and rounds_list is not None and plan_config is not None:
        if not all(isinstance(item, dict) for item in rounds_list):
            errors.append("report.json.rounds entries must be JSON objects")
        else:
            evaluated_dev_rounds = sum(1 for item in rounds_list if item.get("dev_evaluated") is True)
            frozen_h0_repeats = plan_config.get("h0_control_repeats")
            completed = h0_control.get("repeats_completed")
            repeat_records = _as_list(
                h0_control, "repeat_records", "report.json.h0_control.repeat_records", errors
            )
            if type(frozen_h0_repeats) is not int or frozen_h0_repeats < 1:
                errors.append("plan.json.config.h0_control_repeats must be a positive integer")
            elif type(completed) is not int:
                errors.append("report.json.h0_control.repeats_completed must be an integer")
            else:
                code_floor = max(1, evaluated_dev_rounds)
                effective_floor = max(frozen_h0_repeats, evaluated_dev_rounds)
                checks["h0_control_floors"] = {
                    "evaluated_dev_rounds": evaluated_dev_rounds,
                    "code_gate_floor": code_floor,
                    "frozen_config_repeats": frozen_h0_repeats,
                    "effective_floor": effective_floor,
                    "repeats_completed": completed,
                }
                if h0_control.get("all_consistent") is not True:
                    errors.append("report.json.h0_control.all_consistent is not True")
                if completed < code_floor or completed < effective_floor:
                    errors.append(
                        f"h0_control repeats_completed {completed} < effective floor {effective_floor}"
                    )
                if repeat_records is not None and len(repeat_records) != completed:
                    errors.append("h0_control repeat_records length disagrees with repeats_completed")

    if gate is not None:
        decision = gate.get("decision")
        if decision not in ("accept_h1", "retain_h0"):
            errors.append(f"unexpected holdout_result.json gate decision: {decision!r}")
        if gate.get("is_formal_pass") is not False:
            errors.append("holdout_result.json gate.is_formal_pass must be False")
        if report is not None:
            if report.get("holdout_decision") != gate:
                errors.append("report.json holdout_decision disagrees with holdout_result.json gate")
            if report.get("holdout_gate_result") != gate:
                errors.append(
                    "report.json holdout_gate_result disagrees with holdout_result.json gate"
                )
        if state is not None and state.get("holdout_decision") != gate:
            errors.append("state.json holdout_decision disagrees with holdout_result.json gate")

        if holdout_result is not None:
            hr_schema = holdout_result.get("schema_version")
            if type(hr_schema) is not int or hr_schema != 1:
                errors.append(f"holdout_result.json schema_version must be 1, got {hr_schema!r}")

        expected_selected = frozen_candidate_receipt if decision == "accept_h1" else h0_receipt
        if expected_selected is not None:
            for label, observed in [
                (
                    "holdout_result.json.selected_rule",
                    holdout_result.get("selected_rule") if holdout_result is not None else None,
                ),
                (
                    "report.json.selected_rule",
                    report.get("selected_rule") if report is not None else None,
                ),
                (
                    "state.json.selected_rule",
                    state.get("selected_rule") if state is not None else None,
                ),
                ("selected_policy.json", selected_policy),
                (
                    "results/summary.json.selected_rule",
                    summary.get("selected_rule") if summary is not None else None,
                ),
            ]:
                if observed != expected_selected:
                    errors.append(f"selected_rule mismatch in {label}")

        if summary is not None and holdout_report is not None:
            if summary.get("is_formal_l4_pass") is not False:
                errors.append("results/summary.json is_formal_l4_pass must be False")
            sum_held = _as_dict(summary, "heldout", "results/summary.json.heldout", errors)
            hr_summary = _as_dict(
                holdout_report, "summary", "holdout_result.json.holdout_report.summary", errors
            )
            if sum_held is not None and hr_summary is not None:
                if sum_held.get("holdout_claimed") is not True:
                    errors.append("results/summary.json heldout.holdout_claimed is not True")
                if sum_held.get("gate") != gate:
                    errors.append("results/summary.json heldout.gate disagrees with gate")
                if sum_held.get("baseline") != hr_summary.get("baseline"):
                    errors.append("results/summary.json heldout.baseline disagrees")
                if sum_held.get("candidate") != hr_summary.get("candidate"):
                    errors.append("results/summary.json heldout.candidate disagrees")
                if sum_held.get("delta") != holdout_report.get("delta"):
                    errors.append("results/summary.json heldout.delta disagrees")
                if sum_held.get("case_changes") != holdout_report.get("case_changes"):
                    errors.append("results/summary.json heldout.case_changes disagrees")

    checks["frozen_validator_sha256"] = actual_validator_sha
    checks["frozen_candidate_config_sha256"] = (
        frozen_candidate_receipt["config_sha256"] if frozen_candidate_receipt is not None else None
    )
    checks["holdout_gate_decision"] = gate.get("decision") if gate is not None else None

    verdict = "INCONCLUSIVE" if errors else "PASS"
    reason = "missing_receipt_or_identity_mismatch" if errors else "receipt_binding_verified"
    return {
        "verdict": verdict,
        "reason": reason,
        "scope": "offline_cpu_paired_profile_only",
        "is_formal_l4_pass": False,
        "checks": checks,
        "errors": errors,
    }


def verify_1433_contract(root: Path) -> dict[str, Any]:
    from inferrsi.harness.analyzer.analysis_policy import AnalysisPolicy
    from inferrsi.harness.analyzer.profile_diagnostics import compare_manifest
    from inferrsi.harness.evaluator import measurement as ev_measurement

    errors: list[str] = []
    sel_doc = _load_json_dict(
        root / "results" / "evolution" / "selected_policy.json",
        "results/evolution/selected_policy.json",
        errors,
    )
    if sel_doc is None or errors:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": "missing_selected_policy",
            "scope": "offline_cpu_paired_profile_only",
            "is_formal_l4_pass": False,
            "splits": {},
            "errors": errors,
        }

    policy = AnalysisPolicy.from_configuration(sel_doc)
    orig_bounds = ev_measurement._interval_bounds
    orig_min_pairs = ev_measurement.min_pairs
    splits_out: dict[str, Any] = {}

    for split_name, suite_path in [
        ("development", root / "plan" / "suite" / "development.json"),
        ("heldout", root / "plan" / "suite" / "heldout.json"),
    ]:
        suite = _load_json_dict(suite_path, f"plan/suite/{split_name}.json", errors)
        cases = _as_list(suite, "cases", f"plan/suite/{split_name}.json.cases", errors)
        if suite is None or cases is None:
            continue
        base_dir = suite_path.parent
        case_records: list[dict[str, Any]] = []
        distinct_notes: set[str] = set()
        insufficient_case_ids: list[str] = []

        for case in cases:
            if not isinstance(case, dict):
                errors.append(f"{split_name}: case entry must be a JSON object")
                continue
            case_id = case.get("id")
            case_dir_rel = case.get("directory")
            case_manifest_rel = case.get("manifest")
            bindings_sha = case.get("bindings_sha256")
            if (
                not isinstance(case_id, str)
                or not case_id
                or not isinstance(case_dir_rel, str)
                or not case_dir_rel
                or not isinstance(case_manifest_rel, str)
                or not case_manifest_rel
                or (bindings_sha is not None and not isinstance(bindings_sha, str))
            ):
                errors.append(f"{split_name}: malformed case entry fields for {case_id!r}")
                continue
            case_dir = base_dir / case_dir_rel
            manifest_path = case_dir / case_manifest_rel
            manifest = _load_json_dict(manifest_path, f"{split_name}/{case_id}/manifest", errors)
            if manifest is None:
                continue
            bounds_calls = 0
            min_calls = 0

            def _wrap_bounds(*args: Any, **kwargs: Any) -> Any:
                nonlocal bounds_calls
                bounds_calls += 1
                return orig_bounds(*args, **kwargs)

            def _wrap_min(*args: Any, **kwargs: Any) -> Any:
                nonlocal min_calls
                min_calls += 1
                return orig_min_pairs(*args, **kwargs)

            with (
                mock.patch.object(ev_measurement, "_interval_bounds", side_effect=_wrap_bounds),
                mock.patch.object(ev_measurement, "min_pairs", side_effect=_wrap_min),
            ):
                res = compare_manifest(
                    case_dir,
                    manifest,
                    bindings_sha256=bindings_sha,
                    include_analysis=True,
                    analysis_policy=policy,
                )

            evidence = res.get("evidence") if isinstance(res, dict) else None
            ev_status = evidence.get("status") if isinstance(evidence, dict) else None
            pairs = evidence.get("pairs") if isinstance(evidence, dict) else None
            pairs_needed = evidence.get("pairs_needed") if isinstance(evidence, dict) else None
            regions = evidence.get("regions") if isinstance(evidence, dict) else None
            case_notes: list[str] = []

            if ev_status == "available":
                if min_calls != 1:
                    errors.append(
                        f"{split_name}/{case_id}: expected min_pairs_calls=1, got {min_calls}"
                    )
                expected_bounds = (
                    1
                    if isinstance(pairs, int)
                    and isinstance(pairs_needed, int)
                    and pairs >= pairs_needed
                    else 0
                )
                if bounds_calls != expected_bounds:
                    errors.append(
                        f"{split_name}/{case_id}: expected interval_bounds_calls="
                        f"{expected_bounds}, got {bounds_calls}"
                    )
                if isinstance(regions, dict):
                    for region in regions.values():
                        raw = region.get("raw") if isinstance(region, dict) else None
                        if isinstance(raw, dict) and raw.get("observed") == "insufficient_pairs":
                            note = raw.get("note")
                            if not isinstance(note, str) or not note:
                                errors.append(
                                    f"{split_name}/{case_id}: missing raw.note on insufficient_pairs"
                                )
                            else:
                                distinct_notes.add(note)
                                if note not in case_notes:
                                    case_notes.append(note)
                if case_notes:
                    insufficient_case_ids.append(case_id)
            else:
                if min_calls > 1 or bounds_calls > 1:
                    errors.append(
                        f"{split_name}/{case_id}: duplicate sign-test calls on unavailable case"
                    )

            case_records.append(
                {
                    "id": case_id,
                    "evidence_status": ev_status,
                    "pairs": pairs,
                    "pairs_needed": pairs_needed,
                    "min_pairs_calls": min_calls,
                    "interval_bounds_calls": bounds_calls,
                    "insufficient_notes": case_notes,
                }
            )

        if not insufficient_case_ids:
            errors.append(f"{split_name}: zero insufficient_pairs cases observed")
        if sorted(distinct_notes) != [EXPECTED_INSUFFICIENT_NOTE]:
            errors.append(
                f"{split_name}: distinct_insufficient_notes {sorted(distinct_notes)!r} != "
                f"[{EXPECTED_INSUFFICIENT_NOTE!r}]"
            )
        splits_out[split_name] = {
            "case_count": len(case_records),
            "insufficient_case_ids": insufficient_case_ids,
            "distinct_insufficient_notes": sorted(distinct_notes),
            "cases": case_records,
        }

    verdict = "INCONCLUSIVE" if errors else "PASS"
    reason = "contract_1433_violation" if errors else "contract_1433_verified"
    return {
        "verdict": verdict,
        "reason": reason,
        "scope": "offline_cpu_paired_profile_only",
        "is_formal_l4_pass": False,
        "splits": splits_out,
        "errors": errors,
    }


def run_self_test(root: Path) -> dict[str, Any]:
    def _mutate_json(path: Path, fn: Any) -> None:
        doc = json.loads(path.read_text(encoding="utf-8"))
        fn(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")

    mutations: list[tuple[str, Any]] = [
        (
            "missing_holdout_claim",
            lambda d: (d / "results/evolution/holdout_claim.json").unlink(),
        ),
        (
            "claim_plan_digest_mismatch",
            lambda d: _mutate_json(
                d / "results/evolution/holdout_claim.json",
                lambda o: o.__setitem__("plan_digest", "0" * 64),
            ),
        ),
        (
            "embedded_vs_standalone_claim_drift",
            lambda d: _mutate_json(
                d / "results/evolution/holdout_result.json",
                lambda o: o["claim"].__setitem__("claimed_at", o["claim"]["claimed_at"] + 1.0),
            ),
        ),
        (
            "malformed_dev_report_metadata_list",
            lambda d: _mutate_json(
                d / "results/evolution/rounds/round-0004/dev_report.json",
                lambda o: o.__setitem__("metadata", ["not-an-object"]),
            ),
        ),
        (
            "malformed_holdout_report_metadata_int",
            lambda d: _mutate_json(
                d / "results/evolution/holdout_result.json",
                lambda o: o["holdout_report"].__setitem__("metadata", 42),
            ),
        ),
        (
            "malformed_embedded_claim_string",
            lambda d: _mutate_json(
                d / "results/evolution/holdout_result.json",
                lambda o: o.__setitem__("claim", "not-an-object"),
            ),
        ),
        (
            "frozen_candidate_weight_tamper",
            lambda d: _mutate_json(
                d / "results/evolution/frozen_candidate.json",
                lambda o: o["candidate_receipt"]["weights"].__setitem__(
                    "paired_confirmed_regression", 1.0
                ),
            ),
        ),
        (
            "h0_control_below_effective_floor",
            lambda d: _mutate_json(
                d / "results/evolution/report.json",
                lambda o: o["h0_control"].__setitem__("repeats_completed", 3),
            ),
        ),
        (
            "summary_heldout_mismatch",
            lambda d: _mutate_json(
                d / "results/summary.json",
                lambda o: o["heldout"]["candidate"].__setitem__("top_k_hits", 9),
            ),
        ),
        (
            "holdout_result_selected_rule_h0_mismatch",
            lambda d: _mutate_json(
                d / "results/evolution/holdout_result.json",
                lambda o: o.__setitem__(
                    "selected_rule",
                    json.loads((d / "results/evolution/plan.json").read_text(encoding="utf-8"))[
                        "h0_receipt"
                    ],
                ),
            ),
        ),
        (
            "overflow_claimed_at_int",
            lambda d: (
                _mutate_json(
                    d / "results/evolution/holdout_claim.json",
                    lambda o: o.__setitem__("claimed_at", 10**400),
                ),
                _mutate_json(
                    d / "results/evolution/holdout_result.json",
                    lambda o: o["claim"].__setitem__("claimed_at", 10**400),
                ),
            ),
        ),
        (
            "frozen_validator_tamper",
            lambda d: (d / "validator/verify_q0_report.py").write_text(
                (d / "validator/verify_q0_report.py").read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            ),
        ),
    ]

    results: dict[str, Any] = {}
    failures: list[str] = []
    for name, mutate in mutations:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "bundle"
            shutil.copytree(root, dst)
            mutate(dst)
            out = verify_receipt_binding(dst)
            ok = out["verdict"] == "INCONCLUSIVE" and bool(out["errors"])
            results[name] = {
                "passed": ok,
                "verdict": out["verdict"],
                "first_error": out["errors"][0] if out["errors"] else None,
            }
            if not ok:
                failures.append(name)

    return {
        "verdict": "INCONCLUSIVE" if failures else "PASS",
        "reason": "self_test_failed" if failures else "all_negative_regressions_inconclusive",
        "cases": results,
        "failures": failures,
    }


def main(argv: list[str]) -> int:
    args = argv[1:]
    mode = "binding"
    if args and args[0] in ("--verify-1433", "--self-test"):
        mode = args[0]
        args = args[1:]
    if len(args) != 1:
        print(
            "Usage: verify_q0_receipt_binding.py [--self-test | --verify-1433] <evidence_campaign_dir>",
            file=sys.stderr,
        )
        return 2
    root = Path(args[0])
    if mode == "--self-test":
        out = run_self_test(root)
    elif mode == "--verify-1433":
        binding = verify_receipt_binding(root)
        c1433 = verify_1433_contract(root)
        out = {
            "verdict": "PASS"
            if binding["verdict"] == "PASS" and c1433["verdict"] == "PASS"
            else "INCONCLUSIVE",
            "receipt_binding": binding,
            "contract_1433": c1433,
        }
    else:
        out = verify_receipt_binding(root)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
