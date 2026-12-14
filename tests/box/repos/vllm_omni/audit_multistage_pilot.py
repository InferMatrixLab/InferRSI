"""Offline auditor for the #1140 PR-3 multi-stage Ascend 910B1 qualification bundle.

Verifies the arms produced by ``run_omni_multistage_pilot.py`` against the PR-3
device acceptance of InferMatrixLab/InferRSI#1140:

- install and uninstall on **each** enrolled stage role, with the target witness
  bound to that request's final video artefact;
- the unmodified stage's compared residency values (PID, model-instance identity,
  weight-storage identity) identical before install, after install and after
  uninstall, read from that stage's own live objects;
- a wrong-stage patch refused, and a delayed cross-generation connector chunk
  refused against the real inter-stage connector;
- independent cold-launch output parity (the visible candidate matches an
  independent cold candidate and differs from the cold parents, and the
  rolled-back arm restores the cold-parent output);
- cleanup proof for every arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tests.box.vllm_omni.media_parity import (
    DecodedMedia,
    compare_decoded_media,
    decode_mp4_with_pyav,
    derive_parity_rule,
    evaluate_parity,
)

REQUIRED_ARMS = ("cold-parent-1", "cold-parent-2", "cold-candidate", "hot")
_COLD_PARENT_PREFIX = "cold-parent-"
_COLD_PARENT_ARM = re.compile(r"cold-parent-([1-9][0-9]*)")
_RESIDENCY_KEYS = ("pid", "model_instance_id", "weight_storage_id")
# The refusal ``MultiStageProfile.stage_by_address`` raises for a participant the
# frozen enrolment does not declare.
_WRONG_STAGE_REFUSAL = re.compile(r"unknown multi-stage participant \((\d+), '([^']*)'\)")


def _cold_parent_arms(root: Path) -> tuple[str, ...]:
    found: list[tuple[int, str]] = []
    if root.is_dir():
        for path in root.iterdir():
            match = _COLD_PARENT_ARM.fullmatch(path.name)
            if match and (path / "evidence.json").is_file():
                found.append((int(match.group(1)), path.name))
    return tuple(name for _, name in sorted(found))


def _bundle_arms(root: Path) -> tuple[str, ...]:
    required_cold = tuple(arm for arm in REQUIRED_ARMS if arm.startswith(_COLD_PARENT_PREFIX))
    extra = [arm for arm in _cold_parent_arms(root) if arm not in REQUIRED_ARMS]
    rest = tuple(arm for arm in REQUIRED_ARMS if not arm.startswith(_COLD_PARENT_PREFIX))
    return (*required_cold, *extra, *rest)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _enrolment_signature(doc: dict[str, Any]) -> tuple:
    enrolment = doc.get("enrolment") or {}
    return (
        enrolment.get("pipeline"),
        enrolment.get("connector_kind"),
        tuple(
            (stage.get("stage_id"), stage.get("model_role"), stage.get("num_ranks"))
            for stage in enrolment.get("stages") or ()
        ),
    )


def _media_path(root: Path, arm: str, entry: dict[str, Any], fallback: str) -> Path:
    resolved = root / arm / fallback
    if not resolved.is_file() and entry.get("mp4_path"):
        resolved = Path(entry["mp4_path"])
    return resolved


def _witnessed(snapshot: Any, field: str) -> bool:
    """Whether that stage's own live object reported this residency field.

    Two snapshots that both omit a field compare equal under ``.get()``, so an
    export that dropped a witness would otherwise read as unchanged residency.
    """
    if not isinstance(snapshot, dict):
        return False
    value = snapshot.get(field)
    if field == "pid":
        return type(value) is int and value > 0
    return isinstance(value, str) and bool(value.strip())


def _residency_issues(
    label: str,
    baseline: dict[str, Any],
    after_install: Any,
    after_uninstall: Any,
    *,
    untouched: tuple[str, ...],
) -> list[str]:
    issues: list[str] = []
    for key in untouched:
        if key not in baseline:
            issues.append(f"{label}: residency baseline does not cover untouched stage {key}")
            continue
        before = baseline[key]
        if not isinstance(before, dict):
            # A malformed entry must be reported, not raised: an exception here loses
            # every refusal the audit had already collected.
            issues.append(
                f"{label}: residency baseline entry for untouched stage {key} is not a record "
                f"({before!r})"
            )
            continue
        for field in _RESIDENCY_KEYS:
            if not _witnessed(before, field):
                issues.append(f"{label}: residency baseline carries no {field} witness for {key}")
        for phase, snapshot in (
            ("after install", after_install),
            ("after uninstall", after_uninstall),
        ):
            if not isinstance(snapshot, dict):
                issues.append(f"{label}: {phase} residency record is missing")
                continue
            current = snapshot.get(key)
            if current is None:
                issues.append(f"{label}: {phase} residency lost untouched stage {key}")
                continue
            if not isinstance(current, dict):
                issues.append(
                    f"{label}: {phase} residency entry for untouched stage {key} is not a record "
                    f"({current!r})"
                )
                continue
            for field in _RESIDENCY_KEYS:
                if not _witnessed(current, field):
                    issues.append(
                        f"{label}: untouched stage {key} carries no {field} witness {phase}"
                    )
                    continue
                if before.get(field) != current.get(field):
                    issues.append(
                        f"{label}: untouched stage {key} {field} drifted {phase}: "
                        f"{before.get(field)!r} -> {current.get(field)!r}"
                    )
    return issues


def audit_multistage_bundle(
    root_dir: Path,
    *,
    decoder: Callable[[str | Path], DecodedMedia] = decode_mp4_with_pyav,
    min_cold_parents: int = 2,
) -> dict[str, Any]:
    root = Path(root_dir)
    arm_names = _bundle_arms(root)
    missing = [arm for arm in REQUIRED_ARMS if not (root / arm / "evidence.json").is_file()]
    if missing:
        return {
            "verified": False,
            "missing_arms": missing,
            "checks": {},
            "arm_checks": {arm: {} for arm in arm_names},
            "arm_failures": {arm: [f"missing evidence.json for {arm}"] for arm in arm_names},
            "failures": [f"missing evidence.json for arms: {missing}"],
            "parity_rule": {},
            "comparisons": {},
        }

    arms = {arm: _load_json(root / arm / "evidence.json") for arm in arm_names}
    cold_parents = tuple(arm for arm in arm_names if arm.startswith(_COLD_PARENT_PREFIX))
    failures: list[str] = []
    checks: dict[str, Any] = {}
    arm_failures: dict[str, list[str]] = {arm: [] for arm in arm_names}
    arm_checks: dict[str, dict[str, Any]] = {arm: {} for arm in arm_names}

    def fail(arm: str | None, message: str) -> None:
        failures.append(message)
        if arm is not None:
            arm_failures[arm].append(message)

    if len(cold_parents) < min_cold_parents:
        message = (
            f"bundle carries {len(cold_parents)} cold-parent arm(s) {list(cold_parents)} but "
            f"at least {min_cold_parents} are required"
        )
        return {
            "verified": False,
            "checks": {"cold_parent_minimum": False},
            "arm_checks": {arm: {"cold_parent_minimum": False} for arm in arm_names},
            "arm_failures": {arm: [message] for arm in arm_names},
            "failures": [message],
            "parity_rule": {},
            "comparisons": {},
        }

    # 1. Every arm was launched on one frozen enrolment.
    signatures = {arm: _enrolment_signature(doc) for arm, doc in arms.items()}
    reference = signatures[cold_parents[0]]
    mismatched = [arm for arm, sig in signatures.items() if sig != reference]
    checks["one_frozen_enrolment"] = not mismatched
    for arm in mismatched:
        fail(arm, f"{arm}: enrolment {signatures[arm]} differs from {reference}")
    if reference[0] != "minimax_h3_disaggregated" or len(reference[2]) < 2:
        checks["frozen_pipeline_profile"] = False
        fail(None, f"bundle enrolment {reference} is not the frozen two-stage pipeline")
    else:
        checks["frozen_pipeline_profile"] = True

    # 2. Independent cold parents.
    instance_ids = [
        (arms[arm].get("startup") or {}).get("worker", {}).get("identity", {}).get("instance_id")
        for arm in cold_parents
    ]
    if len(set(instance_ids)) != len(instance_ids) or None in instance_ids:
        checks["cold_parent_independent"] = False
        fail(None, f"cold parents are not independent launches: {instance_ids}")
    else:
        checks["cold_parent_independent"] = True

    request_fields = {
        arm: json.dumps(arms[arm].get("request_fields"), sort_keys=True)
        for arm in cold_parents
    }
    if len(set(request_fields.values())) != 1:
        checks["cold_parent_one_request"] = False
        fail(None, "cold parents were not generated from one request")
    else:
        checks["cold_parent_one_request"] = True

    # 3. Media digest binding.
    media: dict[str, DecodedMedia] = {}
    media_issues: list[str] = []
    bindings: dict[str, tuple[str, str, str, str]] = {}
    for arm in cold_parents:
        entry = arms[arm]["check"]
        bindings[arm] = (arm, f"{arm}.mp4", entry["mp4_path"], entry["mp4_sha256"])
    bindings["cold-candidate"] = (
        "cold-candidate",
        "cold-candidate.mp4",
        arms["cold-candidate"]["check"]["mp4_path"],
        arms["cold-candidate"]["check"]["mp4_sha256"],
    )
    hot = arms["hot"]
    bindings["hot.base"] = (
        "hot",
        "hot_parent.mp4",
        hot["base"]["mp4_path"],
        hot["base"]["mp4_sha256"],
    )
    for key, stage in hot["per_stage"].items():
        role = stage["model_role"]
        bindings[f"hot.{key}.visible"] = (
            "hot",
            f"hot_{role}.mp4",
            stage["video"]["mp4_path"],
            stage["video"]["mp4_sha256"],
        )
        bindings[f"hot.{key}.restored"] = (
            "hot",
            f"hot_{role}_restored.mp4",
            stage["restored"]["mp4_path"],
            stage["restored"]["mp4_sha256"],
        )
    for label, (arm_dir, fallback, recorded, expected_sha) in bindings.items():
        path = _media_path(root, arm_dir, {"mp4_path": recorded}, fallback)
        if not path.is_file():
            media_issues.append(f"{label}: media file not found at {path}")
            continue
        if _sha256_file(path) != expected_sha:
            media_issues.append(f"{label}: sha256 does not match the recorded digest")
            continue
        media[label] = decoder(path)
    checks["media_digest_binding"] = not media_issues
    for issue in media_issues:
        fail(None, issue)
    if media_issues:
        return {
            "verified": False,
            "checks": checks,
            "arm_checks": arm_checks,
            "arm_failures": arm_failures,
            "failures": failures,
            "parity_rule": {},
            "comparisons": {},
        }

    # 4. Frozen parity rule from the independent cold parents.
    rule = derive_parity_rule([media[arm] for arm in cold_parents])
    checks["parity_rule_derived"] = True

    comparisons: dict[str, Any] = {}
    parity_issues: list[str] = []

    def compare(
        label: str, reference_label: str, candidate_label: str, *, expect_equal: bool
    ) -> None:
        metrics = compare_decoded_media(media[reference_label], media[candidate_label])
        passed, reasons = evaluate_parity(metrics, rule)
        comparisons[label] = {
            "reference": reference_label,
            "candidate": candidate_label,
            "passed": passed,
            "reasons": reasons,
        }
        if passed is not expect_equal:
            parity_issues.append(
                f"{label}: expected {'parity' if expect_equal else 'a difference'} against "
                f"{reference_label}, got passed={passed} ({reasons})"
            )

    parent = cold_parents[0]
    compare("hot.base", parent, "hot.base", expect_equal=True)
    compare("cold-candidate", parent, "cold-candidate", expect_equal=False)
    for key in hot["per_stage"]:
        compare(f"hot.{key}.visible", parent, f"hot.{key}.visible", expect_equal=False)
        compare(f"hot.{key}.restored", parent, f"hot.{key}.restored", expect_equal=True)
    checks["cold_launch_output_parity"] = not parity_issues
    for issue in parity_issues:
        fail(None, issue)

    # 5. Install/uninstall on each enrolled stage role, witness bound to the final artefact.
    enrolled = {(stage[0], stage[1]) for stage in reference[2]}
    stage_issues: list[str] = []
    for key, stage in hot["per_stage"].items():
        address = (stage["stage_id"], stage["model_role"])
        if address not in enrolled:
            stage_issues.append(f"{key}: stage is not part of the frozen enrolment")
        if stage["install"].get("code") != "ok":
            stage_issues.append(f"{key}: install receipt code {stage['install'].get('code')!r}")
        if stage["uninstall"].get("code") != "ok":
            stage_issues.append(f"{key}: uninstall receipt code {stage['uninstall'].get('code')!r}")
        if stage["install"].get("details", {}).get("stages") != [list(address)]:
            stage_issues.append(
                f"{key}: install did not address exactly {list(address)}: "
                f"{stage['install'].get('details', {}).get('stages')!r}"
            )
        witness_issues = _witness_binding_issues(key, stage)
        stage_issues.extend(witness_issues)
    covered = {(stage["stage_id"], stage["model_role"]) for stage in hot["per_stage"].values()}
    if covered != enrolled:
        stage_issues.append(
            f"hot arm covers {sorted(covered)} but the enrolment is {sorted(enrolled)}"
        )
    checks["install_uninstall_each_stage_role"] = not stage_issues
    for issue in stage_issues:
        fail("hot", issue)

    # 6. Unmodified-stage residency at device level.
    # The ranks that must stay resident come from the frozen enrolment, never from
    # the snapshot under audit: an export that drops an unmodified rank would
    # otherwise remove it from the comparison and still report a pass.
    residency_issues: list[str] = []
    expected_ranks: list[tuple[int, str, int]] = []
    for stage_id, model_role, num_ranks in reference[2]:
        if type(num_ranks) is not int or num_ranks < 1:
            residency_issues.append(
                f"enrolment stage {stage_id}:{model_role} declares num_ranks {num_ranks!r}, "
                "so the ranks that must stay resident cannot be enumerated"
            )
            continue
        expected_ranks.extend((stage_id, model_role, rank) for rank in range(num_ranks))
    baseline = hot.get("residency_before")
    if not isinstance(baseline, dict) or not baseline:
        residency_issues.append("hot arm carries no residency_before record")
    elif not residency_issues:
        for stage_id, model_role, rank in expected_ranks:
            key = f"stage{stage_id}:{model_role}:rank{rank}"
            if key not in baseline:
                residency_issues.append(f"residency baseline does not cover enrolled rank {key}")
        for key, stage in hot["per_stage"].items():
            untouched = tuple(
                f"stage{sid}:{role}:rank{rank}"
                for (sid, role, rank) in expected_ranks
                if (sid, role) != (stage["stage_id"], stage["model_role"])
            )
            residency_issues.extend(
                _residency_issues(
                    key,
                    baseline,
                    stage.get("residency_after_install"),
                    stage.get("residency_after_uninstall"),
                    untouched=untouched,
                )
            )
    checks["unmodified_stage_residency"] = not residency_issues
    for issue in residency_issues:
        fail("hot", issue)

    # 7. Negative controls.
    wrong_stage = hot.get("wrong_stage_refusal")
    wrong_stage_issues: list[str] = []
    if not isinstance(wrong_stage, dict) or not wrong_stage:
        wrong_stage_issues.append("hot arm carries no wrong-stage refusal credential")
    elif wrong_stage.get("code") == "ok":
        wrong_stage_issues.append("wrong-stage patch was accepted")
    elif wrong_stage.get("code") != "invalid_request":
        wrong_stage_issues.append(
            f"wrong-stage patch was not refused with invalid_request: {wrong_stage.get('code')!r}"
        )
    else:
        details = wrong_stage.get("details")
        reason = details.get("reason") if isinstance(details, dict) else None
        match = _WRONG_STAGE_REFUSAL.fullmatch(reason) if isinstance(reason, str) else None
        if match is None:
            wrong_stage_issues.append(
                f"wrong-stage refusal does not name an unknown participant: {reason!r}"
            )
        elif (int(match.group(1)), match.group(2)) in enrolled:
            wrong_stage_issues.append(
                f"wrong-stage refusal names enrolled participant {match.group(0)!r}"
            )
    checks["wrong_stage_refused"] = not wrong_stage_issues
    for issue in wrong_stage_issues:
        fail("hot", issue)

    stale = hot.get("stale_chunk_control") or {}
    refusal = stale.get("refusal") or {}
    stale_ok = (
        refusal.get("code") == "in_doubt"
        and "stale_generation" in str(refusal.get("reason", ""))
        and isinstance(stale.get("chunk_generation"), int)
        and isinstance(stale.get("active_generation"), int)
        and stale["chunk_generation"] < stale["active_generation"]
    )
    checks["stale_chunk_refused"] = stale_ok
    if not stale_ok:
        fail("hot", f"delayed cross-generation chunk control is not proven: {stale!r}")

    # 8. Cleanup proof.
    cleanup_issues = []
    for arm, doc in arms.items():
        proof = doc.get("cleanup_proof") or {}
        if doc.get("cleanup_ok") is not True or proof.get("domain_empty") is not True:
            cleanup_issues.append(f"{arm}: cleanup was not proven empty")
    checks["cleanup_proof"] = not cleanup_issues
    for issue in cleanup_issues:
        fail(None, issue)

    for arm in arm_names:
        arm_checks[arm] = {
            "one_frozen_enrolment": signatures[arm] == reference,
            "cleanup_proof": (arms[arm].get("cleanup_proof") or {}).get("domain_empty") is True,
        }

    return {
        "verified": not failures,
        "checks": checks,
        "arm_checks": arm_checks,
        "arm_failures": arm_failures,
        "failures": failures,
        "parity_rule": rule.to_dict(),
        "comparisons": comparisons,
    }


def _witness_binding_issues(key: str, stage: dict[str, Any]) -> list[str]:
    """The target witness must be bound to the same request's final video artefact."""
    issues: list[str] = []
    receipt = stage["video"]["receipt"]
    details = receipt.get("details") or {}
    output = details.get("output") or {}
    if output.get("sha256") != stage["video"]["mp4_sha256"]:
        issues.append(
            f"{key}: check output digest {output.get('sha256')!r} is not the recorded artefact "
            f"digest {stage['video']['mp4_sha256']!r}"
        )
    if not isinstance(output.get("request_id"), str) or not output["request_id"]:
        issues.append(f"{key}: check output does not name the request it produced")
    module = stage["module"]
    witnesses = details.get("witnesses") or {}
    qualified = [
        name
        for name in witnesses
        if name.endswith(f":{stage['target'].split(':', 1)[1]}")
        and f":worker:{module}:" in name
    ]
    if not qualified:
        issues.append(f"{key}: check receipt carries no witness for {stage['target']}")
    for name in qualified:
        witness = witnesses[name]
        if witness.get("calls", 0) <= 0 or witness.get("hit") is not True:
            issues.append(f"{key}: witness {name} did not observe the request")
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a multi-stage vLLM-Omni pilot bundle")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--min-cold-parents", type=int, default=2)
    args = parser.parse_args(argv)
    report = audit_multistage_bundle(Path(args.bundle), min_cold_parents=args.min_cold_parents)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
