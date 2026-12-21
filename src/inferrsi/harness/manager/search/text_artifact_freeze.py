"""Dedicated Q1 freeze & resume verification schema (format_version 2, controller_version 3).

Stdlib + Harness internals only (zero Benchmark, Knowledge, Apps, or tools imports).
Preserves #93 ``CONTROLLER_VERSION = 2`` freezes and keeps ``analyzer_evolution.py``
byte-identical (Q0 A7 immutability).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ...executor.text_artifact_materializer import (
    read_materialized_tree,
    read_materialized_tree_oids,
    validate_injected_relpath,
)
from ...records.artifact_primitives import digest, file_lock, sha256
from ...records.atomic_json import durable_write_json
from ...records.optimization_log import read_regular

FORMAT_VERSION = 2
CONTROLLER_VERSION = 3
SECTION_BOUNDARY_SCHEMA_VERSION = 1
_MAX_RECEIPT_BYTES = 2 * 1024 * 1024
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Explicit module-level self-including controller tuple (RFC #1472 §5.3).
# Covers Q1-S1 Benchmark & Harness modules plus every shared infrastructure primitive
# imported by the Q1 loop (excluding CLI-only _snapshot_git.py:main()).
Q1_CONTROLLERS: tuple[str, ...] = (
    "src/inferrsi/benchmark/improvement.py",
    "src/inferrsi/benchmark/text_artifact_slot.py",
    "src/inferrsi/harness/executor/_snapshot_git.py",
    "src/inferrsi/harness/executor/candidates.py",
    "src/inferrsi/harness/executor/confinement.py",
    "src/inferrsi/harness/executor/text_artifact_materializer.py",
    "src/inferrsi/harness/manager/_agent_sessions.py",
    "src/inferrsi/harness/manager/search/text_artifact_freeze.py",
    "src/inferrsi/harness/records/artifact_primitives.py",
    "src/inferrsi/harness/records/atomic_json.py",
    "src/inferrsi/harness/records/optimization_log.py",
    "src/inferrsi/harness/records/usage.py",
)

# Default multi-file verifier_manifest paths for Q1-S1 (re-verified before every evaluation).
Q1_DEFAULT_VERIFIER_PATHS: tuple[str, ...] = (
    "src/inferrsi/benchmark/improvement.py",
    "src/inferrsi/benchmark/text_artifact_slot.py",
    "src/inferrsi/contracts/claim.py",
)


class Q1ResumeError(ValueError):
    """Fail-closed resume verification error carrying INCONCLUSIVE verdict."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.verdict = "INCONCLUSIVE"
        self.reason = reason
        self.detail = detail


def _canonical_json_sha256(value: object) -> str:
    return digest(value)


def _artifact_tree_sha256(files: Mapping[str, bytes], allowed_paths: Sequence[str]) -> str:
    hasher = hashlib.sha256()
    for relpath in sorted(allowed_paths):
        if relpath not in files:
            raise ValueError(f"Missing allowlisted blob in materialized tree: {relpath!r}")
        data = files[relpath]
        path_utf8 = relpath.encode("utf-8")
        hasher.update(f"{len(path_utf8)}:".encode("ascii"))
        hasher.update(path_utf8)
        hasher.update(b"\0")
        hasher.update(f"{len(data)}:".encode("ascii"))
        hasher.update(data)
        hasher.update(b"\n")
    return hasher.hexdigest()


def _candidate_identity_sha256(
    *,
    baseline_sha: str,
    artifact_tree_sha256_digest: str,
    allowlist_version: str,
    section_boundary_schema_version: int,
    section_boundaries_sha256_digest: str,
    max_diff_bytes_per_proposal: int,
) -> str:
    return _canonical_json_sha256({
        "baseline_sha": baseline_sha,
        "artifact_tree_sha256": artifact_tree_sha256_digest,
        "allowlist_version": allowlist_version,
        "section_boundary_schema_version": section_boundary_schema_version,
        "section_boundaries_sha256": section_boundaries_sha256_digest,
        "max_diff_bytes_per_proposal": max_diff_bytes_per_proposal,
    })


def _normalize_section_boundaries(
    section_boundaries: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    normalized: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(section_boundaries.keys()):
        specs: list[dict[str, Any]] = []
        for spec in section_boundaries[path]:
            item: dict[str, Any] = {
                "section_id": spec["section_id"],
                "begin_marker": spec["begin_marker"],
                "end_marker": spec["end_marker"],
            }
            if "byte_range" in spec:
                item["byte_range"] = [int(spec["byte_range"][0]), int(spec["byte_range"][1])]
            if "line_range" in spec:
                item["line_range"] = [int(spec["line_range"][0]), int(spec["line_range"][1])]
            specs.append(item)
        normalized[path] = specs
    return normalized


def _hash_repo_files(repo_root: Path, paths: Sequence[str], *, label: str) -> dict[str, str]:
    repo_root = Path(repo_root)
    if not paths:
        raise ValueError(f"{label} path list must be non-empty")
    manifest: dict[str, str] = {}
    for raw_path in paths:
        relpath = validate_injected_relpath(raw_path)
        if relpath in manifest:
            raise ValueError(f"Duplicate {label} path: {relpath!r}")
        full_path = repo_root / relpath
        if full_path.is_symlink() or not full_path.is_file():
            raise ValueError(f"{label} file missing or symbolic: {relpath!r}")
        manifest[relpath] = sha256(full_path)
    return dict(sorted(manifest.items()))


def build_controller_manifest(
    repo_root: Path,
    controllers: Sequence[str] = Q1_CONTROLLERS,
) -> dict[str, Any]:
    """Hash the trusted controller module tuple for Q1 format_version 2 / controller_version 3."""
    return {
        "format_version": FORMAT_VERSION,
        "controller_version": CONTROLLER_VERSION,
        "controllers": _hash_repo_files(repo_root, controllers, label="controller"),
    }


def build_verifier_manifest(
    repo_root: Path,
    verifier_paths: Sequence[str] = Q1_DEFAULT_VERIFIER_PATHS,
) -> dict[str, str]:
    """Hash the multi-file Q1 verifier module set (path -> sha256)."""
    return _hash_repo_files(repo_root, verifier_paths, label="verifier")


def _read_regular_json(root: Path, relpath: str) -> dict[str, Any]:
    root = Path(root)
    clean_rel = validate_injected_relpath(relpath)
    target = root / clean_rel
    for parent in target.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError(f"Symlinked directory component rejected: {clean_rel}")
    raw = read_regular(target, _MAX_RECEIPT_BYTES)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {target.name}")
    return data


def _plan_body_for_digest(plan: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in plan.items() if k != "plan_digest"}


def _is_valid_oid(value: object, *, object_format: str) -> bool:
    if not isinstance(value, str):
        return False
    pattern = _HEX40_RE if object_format == "sha1" else _HEX64_RE
    return pattern.fullmatch(value) is not None


def _validate_baseline_pin_fields(
    record: Mapping[str, Any],
    *,
    object_format: str,
    root_tree_oid: str,
    skill_root_tree_oid: str,
    label: str,
) -> dict[str, Any]:
    pin_root = record.get("baseline_tree_oid")
    pin_root_verified = record.get("baseline_tree_oid_verified")
    if type(pin_root_verified) is not bool:
        raise ValueError(f"{label}: baseline_tree_oid_verified must be a boolean")
    if pin_root is None:
        if pin_root_verified is not False:
            raise ValueError(
                f"{label}: unpinned baseline_tree_oid cannot mark baseline_tree_oid_verified=True"
            )
    else:
        if not _is_valid_oid(pin_root, object_format=object_format):
            raise ValueError(f"{label}: invalid baseline_tree_oid for {object_format}")
        if pin_root_verified is not True:
            raise ValueError(
                f"{label}: pinned baseline_tree_oid requires baseline_tree_oid_verified=True"
            )
        if pin_root != root_tree_oid:
            raise ValueError(
                f"{label}: pinned baseline_tree_oid disagrees with H0 root_tree_oid"
            )

    pin_skill = record.get("baseline_skill_root_tree_oid")
    pin_skill_verified = record.get("baseline_skill_root_tree_oid_verified")
    if type(pin_skill_verified) is not bool:
        raise ValueError(f"{label}: baseline_skill_root_tree_oid_verified must be a boolean")
    if pin_skill is None:
        if pin_skill_verified is not False:
            raise ValueError(
                f"{label}: unpinned baseline_skill_root_tree_oid cannot mark verified=True"
            )
    else:
        if not _is_valid_oid(pin_skill, object_format=object_format):
            raise ValueError(
                f"{label}: invalid baseline_skill_root_tree_oid for {object_format}"
            )
        if pin_skill_verified is not True:
            raise ValueError(
                f"{label}: pinned baseline_skill_root_tree_oid requires verified=True"
            )
        if pin_skill != skill_root_tree_oid:
            raise ValueError(
                f"{label}: pinned baseline_skill_root_tree_oid disagrees with H0 "
                f"skill_root_tree_oid"
            )

    return {
        "baseline_tree_oid": pin_root,
        "baseline_tree_oid_verified": pin_root_verified,
        "baseline_skill_root_tree_oid": pin_skill,
        "baseline_skill_root_tree_oid_verified": pin_skill_verified,
    }


def write_q1_freeze_plan(
    run_root: Path,
    repo_root: Path,
    *,
    slot_config: Mapping[str, Any],
    baseline_receipt: Mapping[str, Any],
    baseline_receipt_relpath: str = "candidates/h0/candidate_receipt.json",
    verifier_paths: Sequence[str] = Q1_DEFAULT_VERIFIER_PATHS,
    controllers: Sequence[str] = Q1_CONTROLLERS,
) -> dict[str, Any]:
    """Persist durable Q1 ``plan.json`` and initial ``state.json`` before candidate search."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    receipt_rel = validate_injected_relpath(baseline_receipt_relpath)

    if (
        type(slot_config.get("format_version")) is not int
        or slot_config["format_version"] != FORMAT_VERSION
    ):
        raise ValueError(f"slot_config format_version must equal {FORMAT_VERSION}")
    if (
        type(slot_config.get("controller_version")) is not int
        or slot_config["controller_version"] != CONTROLLER_VERSION
    ):
        raise ValueError(f"slot_config controller_version must equal {CONTROLLER_VERSION}")
    if (
        type(slot_config.get("section_boundary_schema_version")) is not int
        or slot_config["section_boundary_schema_version"] != SECTION_BOUNDARY_SCHEMA_VERSION
    ):
        raise ValueError(
            f"slot_config section_boundary_schema_version must equal "
            f"{SECTION_BOUNDARY_SCHEMA_VERSION}"
        )

    controller_block = build_controller_manifest(repo_root, controllers)
    verifier_manifest = build_verifier_manifest(repo_root, verifier_paths)
    normalized_boundaries = _normalize_section_boundaries(slot_config["section_boundaries"])
    bounds_sha = _canonical_json_sha256(normalized_boundaries)

    if baseline_receipt.get("section_boundaries_sha256") != bounds_sha:
        raise ValueError("Baseline receipt section_boundaries_sha256 disagrees with slot_config")
    if baseline_receipt.get("allowlist_version") != slot_config["allowlist_version"]:
        raise ValueError("Baseline receipt allowlist_version disagrees with slot_config")
    if baseline_receipt.get("baseline_sha_provenance") != "caller_asserted":
        raise ValueError("Baseline receipt must declare baseline_sha_provenance='caller_asserted'")
    object_format = baseline_receipt.get("object_format")
    if object_format not in ("sha1", "sha256"):
        raise ValueError("Baseline receipt object_format must be 'sha1' or 'sha256'")
    baseline_root_tree_oid = baseline_receipt.get("root_tree_oid")
    baseline_skill_tree_oid = baseline_receipt.get("skill_root_tree_oid")
    if not _is_valid_oid(baseline_root_tree_oid, object_format=object_format):
        raise ValueError("Baseline receipt root_tree_oid is missing or invalid")
    if not _is_valid_oid(baseline_skill_tree_oid, object_format=object_format):
        raise ValueError("Baseline receipt skill_root_tree_oid is missing or invalid")
    assert isinstance(baseline_root_tree_oid, str) and isinstance(baseline_skill_tree_oid, str)
    pin_fields = _validate_baseline_pin_fields(
        baseline_receipt,
        object_format=object_format,
        root_tree_oid=baseline_root_tree_oid,
        skill_root_tree_oid=baseline_skill_tree_oid,
        label="baseline_receipt",
    )

    plan: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "controller_version": CONTROLLER_VERSION,
        "controllers": controller_block["controllers"],
        "verifier_manifest": verifier_manifest,
        "slot_config": dict(slot_config),
        "allowlist_version": slot_config["allowlist_version"],
        "section_boundary_schema_version": slot_config["section_boundary_schema_version"],
        "section_boundaries_sha256": bounds_sha,
        "baseline_sha": slot_config["baseline_sha"],
        "baseline_sha_provenance": "caller_asserted",
        "baseline_object_format": object_format,
        "baseline_root_tree_oid": baseline_root_tree_oid,
        "baseline_materialized_skill_root_tree_oid": baseline_skill_tree_oid,
        **pin_fields,
        "baseline_artifact_tree_sha256": baseline_receipt["artifact_tree_sha256"],
        "baseline_candidate_identity_sha256": baseline_receipt["candidate_identity_sha256"],
    }
    plan["plan_digest"] = _canonical_json_sha256(_plan_body_for_digest(plan))

    state: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "controller_version": CONTROLLER_VERSION,
        "plan_digest": plan["plan_digest"],
        "status": "frozen",
        "candidate_receipts": {"h0": receipt_rel},
    }

    with file_lock(run_root / ".q1.lock"):
        durable_write_json(run_root / "plan.json", plan)
        durable_write_json(run_root / "state.json", state)
    return {"plan": plan, "state": state}


def register_candidate_receipt(
    run_root: Path,
    *,
    candidate_name: str,
    receipt_relpath: str,
) -> dict[str, Any]:
    """Durably register a materialized candidate receipt inside ``state.json``."""
    run_root = Path(run_root)
    rel = validate_injected_relpath(receipt_relpath)
    with file_lock(run_root / ".q1.lock"):
        state = _read_regular_json(run_root, "state.json")
        receipts = dict(state.get("candidate_receipts") or {})
        receipts[candidate_name] = rel
        state["candidate_receipts"] = receipts
        durable_write_json(run_root / "state.json", state)
    return state


def verify_q1_resume(
    run_root: Path,
    repo_root: Path,
    *,
    private_repo_dir: Path,
    expected_verifier_paths: Sequence[str] = Q1_DEFAULT_VERIFIER_PATHS,
    expected_controllers: Sequence[str] = Q1_CONTROLLERS,
) -> dict[str, Any]:
    """Rebuild and verify plan, controllers, verifier_manifest, receipts, and repo bytes.

    Fails closed with ``{"ok": False, "verdict": "INCONCLUSIVE", ...}`` on any
    tampering, narrowing, missing/symlinked artifact, or byte drift.
    """
    run_root = Path(run_root)
    repo_root = Path(repo_root)
    private_repo_dir = Path(private_repo_dir)

    def fail(reason: str, detail: str) -> dict[str, Any]:
        return {"ok": False, "verdict": "INCONCLUSIVE", "reason": reason, "detail": detail}

    try:
        plan = _read_regular_json(run_root, "plan.json")
    except Exception as exc:
        return fail("plan_unreadable", str(exc))

    try:
        state = _read_regular_json(run_root, "state.json")
    except Exception as exc:
        return fail("state_unreadable", str(exc))

    if type(plan.get("format_version")) is not int or plan["format_version"] != FORMAT_VERSION:
        return fail("format_version_mismatch", f"Expected format_version {FORMAT_VERSION}")
    if (
        type(plan.get("controller_version")) is not int
        or plan["controller_version"] != CONTROLLER_VERSION
    ):
        return fail(
            "controller_version_mismatch", f"Expected controller_version {CONTROLLER_VERSION}"
        )
    if type(state.get("format_version")) is not int or state["format_version"] != FORMAT_VERSION:
        return fail("state_format_version_mismatch", f"Expected format_version {FORMAT_VERSION}")
    if (
        type(state.get("controller_version")) is not int
        or state["controller_version"] != CONTROLLER_VERSION
    ):
        return fail(
            "state_controller_version_mismatch",
            f"Expected controller_version {CONTROLLER_VERSION}",
        )

    recomputed_plan_digest = _canonical_json_sha256(_plan_body_for_digest(plan))
    if plan.get("plan_digest") != recomputed_plan_digest:
        return fail("plan_digest_mismatch", "plan.json digest does not match recomputed contents")
    if state.get("plan_digest") != recomputed_plan_digest:
        return fail("state_plan_digest_mismatch", "state.json plan_digest disagrees with plan.json")

    try:
        live_controllers = build_controller_manifest(repo_root, expected_controllers)["controllers"]
    except Exception as exc:
        return fail("controller_read_error", str(exc))
    frozen_controllers = plan.get("controllers")
    if not isinstance(frozen_controllers, dict) or set(frozen_controllers.keys()) != set(
        live_controllers.keys()
    ):
        return fail("controller_manifest_key_mismatch", "Frozen controller file set mismatch")
    for path, expected_sha in live_controllers.items():
        if frozen_controllers.get(path) != expected_sha:
            return fail("controller_drift", f"Controller changed after freeze: {path}")

    try:
        live_verifiers = build_verifier_manifest(repo_root, expected_verifier_paths)
    except Exception as exc:
        return fail("verifier_read_error", str(exc))
    frozen_verifiers = plan.get("verifier_manifest")
    if not isinstance(frozen_verifiers, dict) or set(frozen_verifiers.keys()) != set(
        live_verifiers.keys()
    ):
        return fail("verifier_manifest_key_mismatch", "Frozen verifier_manifest file set mismatch")
    for path, expected_sha in live_verifiers.items():
        if frozen_verifiers.get(path) != expected_sha:
            return fail("verifier_drift", f"Verifier changed after freeze: {path}")

    slot_config = plan.get("slot_config")
    if not isinstance(slot_config, dict):
        return fail("slot_config_invalid", "Missing or invalid slot_config in plan.json")
    try:
        recomputed_bounds_sha = _canonical_json_sha256(
            _normalize_section_boundaries(slot_config["section_boundaries"])
        )
    except Exception as exc:
        return fail("section_boundaries_invalid", str(exc))
    if plan.get("section_boundaries_sha256") != recomputed_bounds_sha:
        return fail(
            "section_boundaries_digest_mismatch",
            "plan.json section_boundaries_sha256 disagrees with slot_config",
        )
    if plan.get("allowlist_version") != slot_config.get("allowlist_version"):
        return fail("allowlist_version_mismatch", "allowlist_version drifted between plan/config")

    if plan.get("baseline_sha_provenance") != "caller_asserted":
        return fail("plan_provenance_mismatch", "Unexpected baseline_sha_provenance in plan.json")
    plan_object_format = plan.get("baseline_object_format")
    if plan_object_format not in ("sha1", "sha256"):
        return fail("plan_object_format_invalid", "Invalid baseline_object_format in plan.json")
    plan_root_tree_oid = plan.get("baseline_root_tree_oid")
    plan_skill_tree_oid = plan.get("baseline_materialized_skill_root_tree_oid")
    if not _is_valid_oid(plan_root_tree_oid, object_format=plan_object_format):
        return fail("plan_baseline_root_tree_oid_invalid", "Invalid baseline_root_tree_oid")
    if not _is_valid_oid(plan_skill_tree_oid, object_format=plan_object_format):
        return fail(
            "plan_baseline_skill_tree_oid_invalid",
            "Invalid baseline_materialized_skill_root_tree_oid",
        )
    assert isinstance(plan_root_tree_oid, str) and isinstance(plan_skill_tree_oid, str)
    try:
        plan_pins = _validate_baseline_pin_fields(
            plan,
            object_format=plan_object_format,
            root_tree_oid=plan_root_tree_oid,
            skill_root_tree_oid=plan_skill_tree_oid,
            label="plan.json",
        )
    except ValueError as exc:
        return fail("plan_baseline_pin_invalid", str(exc))

    receipt_map = state.get("candidate_receipts")
    if not isinstance(receipt_map, dict) or "h0" not in receipt_map:
        return fail("missing_candidate_receipts", "state.json must record at least h0 receipt")

    verified_candidates: list[str] = []
    allowed_paths = slot_config.get("allowed_paths")
    skill_root = slot_config.get("skill_root")
    if not isinstance(allowed_paths, list) or not isinstance(skill_root, str):
        return fail("slot_config_invalid", "Invalid allowed_paths or skill_root in slot_config")

    for cand_name, relpath in sorted(receipt_map.items()):
        try:
            receipt = _read_regular_json(run_root, relpath)
        except Exception as exc:
            return fail("candidate_receipt_unreadable", f"{cand_name}: {exc}")

        if type(receipt.get("format_version")) is not int or (
            receipt["format_version"] != FORMAT_VERSION
        ):
            return fail("candidate_format_version_mismatch", f"{cand_name}: format_version")
        if receipt.get("candidate_name") != cand_name:
            return fail("candidate_name_mismatch", f"Receipt name mismatch for {cand_name}")
        if receipt.get("skill_root") != skill_root:
            return fail("candidate_skill_root_mismatch", f"{cand_name}: skill_root mismatch")
        if receipt.get("baseline_sha_provenance") != "caller_asserted":
            return fail(
                "candidate_provenance_mismatch",
                f"{cand_name}: unexpected baseline_sha_provenance",
            )
        if receipt.get("object_format") != plan_object_format:
            return fail(
                "candidate_object_format_mismatch",
                f"{cand_name}: object_format disagrees with plan.json",
            )
        for pin_key, expected_val in plan_pins.items():
            actual_val = receipt.get(pin_key)
            if type(actual_val) is not type(expected_val) or actual_val != expected_val:
                return fail(
                    "candidate_baseline_pin_mismatch",
                    f"{cand_name}: {pin_key} disagrees with frozen plan.json",
                )
        if receipt.get("baseline_sha") != slot_config.get("baseline_sha"):
            return fail("candidate_baseline_sha_mismatch", f"{cand_name}: baseline_sha mismatch")
        if receipt.get("allowlist_version") != slot_config.get("allowlist_version"):
            return fail("candidate_allowlist_mismatch", f"{cand_name}: allowlist_version mismatch")
        if receipt.get("section_boundaries_sha256") != recomputed_bounds_sha:
            return fail(
                "candidate_boundaries_mismatch",
                f"{cand_name}: section_boundaries_sha256 mismatch",
            )
        if receipt.get("max_diff_bytes_per_proposal") != slot_config.get(
            "max_diff_bytes_per_proposal"
        ):
            return fail("candidate_diff_cap_mismatch", f"{cand_name}: max_diff_bytes mismatch")

        revision = receipt.get("private_repo_revision")
        if not isinstance(revision, str) or not revision:
            return fail("candidate_revision_missing", f"{cand_name}: missing private_repo_revision")

        try:
            tree_files = read_materialized_tree(private_repo_dir, revision, skill_root)
            tree_oids = read_materialized_tree_oids(private_repo_dir, revision, skill_root)
        except Exception as exc:
            return fail("materialized_tree_unreadable", f"{cand_name}: {exc}")

        if receipt.get("root_tree_oid") != tree_oids["root_tree_oid"]:
            return fail(
                "candidate_root_tree_oid_mismatch",
                f"{cand_name}: root_tree_oid disagrees with private bare repo",
            )
        if receipt.get("skill_root_tree_oid") != tree_oids["skill_root_tree_oid"]:
            return fail(
                "candidate_skill_root_tree_oid_mismatch",
                f"{cand_name}: skill_root_tree_oid disagrees with private bare repo",
            )

        # Verify every recorded file digest against live private bare-repo blobs.
        recorded_digests = receipt.get("file_digests")
        if not isinstance(recorded_digests, dict) or set(recorded_digests.keys()) != set(
            tree_files.keys()
        ):
            return fail(
                "candidate_file_set_drift",
                f"{cand_name}: materialized files disagree with receipt file_digests",
            )
        for path, payload in tree_files.items():
            entry = recorded_digests.get(path)
            if (
                not isinstance(entry, dict)
                or entry.get("sha256") != hashlib.sha256(payload).hexdigest()
                or entry.get("bytes") != len(payload)
                or entry.get("mode") != "100644"
            ):
                return fail(
                    "candidate_bytes_drift",
                    f"{cand_name}: file {path!r} bytes or mode drifted from receipt",
                )

        try:
            recomputed_tree_sha = _artifact_tree_sha256(tree_files, allowed_paths)
            recomputed_identity = _candidate_identity_sha256(
                baseline_sha=slot_config["baseline_sha"],
                artifact_tree_sha256_digest=recomputed_tree_sha,
                allowlist_version=slot_config["allowlist_version"],
                section_boundary_schema_version=slot_config["section_boundary_schema_version"],
                section_boundaries_sha256_digest=recomputed_bounds_sha,
                max_diff_bytes_per_proposal=slot_config["max_diff_bytes_per_proposal"],
            )
        except Exception as exc:
            return fail("candidate_identity_recompute_error", f"{cand_name}: {exc}")

        if receipt.get("artifact_tree_sha256") != recomputed_tree_sha:
            return fail(
                "artifact_tree_sha256_mismatch",
                f"{cand_name}: receipt artifact_tree_sha256 disagrees with materialized bytes",
            )
        if receipt.get("candidate_identity_sha256") != recomputed_identity:
            return fail(
                "candidate_identity_mismatch",
                f"{cand_name}: receipt candidate_identity_sha256 disagrees with recomputed digest",
            )
        if cand_name == "h0":
            if tree_oids["root_tree_oid"] != plan_root_tree_oid:
                return fail(
                    "baseline_root_tree_oid_mismatch",
                    "Live h0 root_tree_oid disagrees with frozen plan.json",
                )
            if tree_oids["skill_root_tree_oid"] != plan_skill_tree_oid:
                return fail(
                    "baseline_skill_root_tree_oid_mismatch",
                    "Live h0 skill_root_tree_oid disagrees with frozen plan.json",
                )
            if (
                plan_pins["baseline_tree_oid"] is not None
                and tree_oids["root_tree_oid"] != plan_pins["baseline_tree_oid"]
            ):
                return fail(
                    "baseline_pinned_root_tree_mismatch",
                    "Live h0 root_tree_oid disagrees with pinned baseline_tree_oid",
                )
            if (
                plan_pins["baseline_skill_root_tree_oid"] is not None
                and tree_oids["skill_root_tree_oid"] != plan_pins["baseline_skill_root_tree_oid"]
            ):
                return fail(
                    "baseline_pinned_skill_tree_mismatch",
                    "Live h0 skill_root_tree_oid disagrees with pinned "
                    "baseline_skill_root_tree_oid",
                )
            if recomputed_tree_sha != plan.get("baseline_artifact_tree_sha256"):
                return fail("baseline_tree_digest_mismatch", "h0 tree digest disagrees with plan")
            if recomputed_identity != plan.get("baseline_candidate_identity_sha256"):
                return fail(
                    "baseline_identity_mismatch", "h0 identity digest disagrees with plan"
                )
        verified_candidates.append(cand_name)

    return {
        "ok": True,
        "verdict": "PASS",
        "plan": plan,
        "state": state,
        "verified_candidates": verified_candidates,
    }


def require_q1_resume_valid(
    run_root: Path,
    repo_root: Path,
    *,
    private_repo_dir: Path,
    expected_verifier_paths: Sequence[str] = Q1_DEFAULT_VERIFIER_PATHS,
    expected_controllers: Sequence[str] = Q1_CONTROLLERS,
) -> dict[str, Any]:
    """Strict wrapper around ``verify_q1_resume`` raising ``Q1ResumeError`` on failure."""
    result = verify_q1_resume(
        run_root,
        repo_root,
        private_repo_dir=private_repo_dir,
        expected_verifier_paths=expected_verifier_paths,
        expected_controllers=expected_controllers,
    )
    if not result["ok"]:
        raise Q1ResumeError(result["reason"], result["detail"])
    return result
