"""Assemble read-only CPU Analyzer comparisons from Harness and Benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from inferrsi.benchmark.analyzer_comparison import (
    compare_arms,
    validate_analyzer_suite,
)
from inferrsi.harness.analyzer.analysis_policy import (
    DEFAULT_ANALYSIS_POLICY,
    AnalysisPolicy,
    AnalysisSpace,
    load_analysis_policy_file,
    managed_analysis_policy,
)
from inferrsi.harness.analyzer.profile_diagnostics import compare_manifest
from inferrsi.harness.records import load_profile_receipt
from inferrsi.harness.records.optimization_log import read_regular

MAX_POLICY_BYTES = 64 * 1024
MAX_SUITE_BYTES = 2 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
MAX_BINDINGS_BYTES = 1 << 20


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json_object(path: Path, *, limit: int, label: str) -> tuple[dict, str]:
    raw = read_regular(path, limit)
    if len(raw) > limit:
        raise ValueError(f"{label} exceeds {limit} bytes")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{label} must contain UTF-8 JSON") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return document, _sha256_bytes(raw)


def _write_json_exclusive(path: Path, value: object) -> None:
    """Publish a complete JSON report atomically without overwriting an existing path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    staged = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f"{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(staged.name)
    try:
        with staged as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise ValueError("Output path must not already exist") from exc
    finally:
        temporary.unlink(missing_ok=True)


def _resolve_policy(
    policy: AnalysisPolicy | Path | str | Mapping | None, *, default_to_h0: bool = False
) -> AnalysisPolicy:
    if policy is None:
        if default_to_h0:
            return DEFAULT_ANALYSIS_POLICY
        raise ValueError("Analysis policy is required")
    if isinstance(policy, AnalysisPolicy):
        return policy
    if isinstance(policy, Path):
        return load_analysis_policy_file(policy)
    return managed_analysis_policy(policy)


def _safe_child(base: Path, relpath: str, *, label: str) -> Path:
    base_resolved = base.resolve()
    target = base / Path(relpath)
    for parent in (target, *target.parents):
        if parent == base:
            break
        if parent.is_relative_to(base) and parent.is_symlink():
            raise ValueError(f"{label} must not traverse symbolic links")
    resolved = target.resolve()
    if not resolved.is_relative_to(base_resolved):
        raise ValueError(f"{label} escapes suite directory")
    return target


def _load_and_verify_case(suite_root: Path, case: Mapping) -> tuple[Path, dict]:
    cid = case["id"]
    case_dir = _safe_child(suite_root, case["directory"], label=f"case {cid} directory")
    if not case_dir.is_dir():
        raise ValueError(f"Case {cid!r} directory does not exist: {case['directory']}")

    manifest_path = _safe_child(case_dir, case["manifest"], label=f"case {cid} manifest")
    manifest_doc, manifest_digest = _read_json_object(
        manifest_path, limit=MAX_MANIFEST_BYTES, label=f"case {cid} manifest"
    )
    if manifest_digest != case["manifest_sha256"]:
        raise ValueError(
            f"Case {cid!r} manifest SHA-256 mismatch: expected {case['manifest_sha256']}, "
            f"got {manifest_digest}"
        )

    referenced_captures: set[str] = set()
    for arm in ("baseline", "candidate"):
        entries = manifest_doc.get(arm)
        if not isinstance(entries, list):
            raise ValueError(f"Case {cid!r} manifest arm {arm!r} must be a list")
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"Case {cid!r} manifest arm {arm!r} entry {index} must be a mapping"
                )
            capture_id = entry.get("capture_id")
            if not isinstance(capture_id, str) or not capture_id.strip():
                raise ValueError(
                    f"Case {cid!r} manifest arm {arm!r} entry {index} requires a nonempty "
                    "capture_id"
                )
            referenced_captures.add(capture_id)

    missing_pins = sorted(referenced_captures - set(case["raw_sha256"]))
    if missing_pins:
        raise ValueError(
            f"Case {cid!r} raw_sha256 is missing manifest capture pins: {missing_pins}"
        )

    expected_bindings = case["bindings_sha256"]
    if expected_bindings is not None:
        bindings_path = _safe_child(
            case_dir,
            "profile-evidence/diagnostic-bindings.json",
            label=f"case {cid} diagnostic bindings",
        )
        bindings_raw = read_regular(bindings_path, MAX_BINDINGS_BYTES)
        if len(bindings_raw) > MAX_BINDINGS_BYTES:
            raise ValueError(f"Case {cid!r} diagnostic bindings exceed size limit")
        bindings_digest = _sha256_bytes(bindings_raw)
        if bindings_digest != expected_bindings:
            raise ValueError(
                f"Case {cid!r} bindings SHA-256 mismatch: expected {expected_bindings}, "
                f"got {bindings_digest}"
            )

    for capture_id, expected_raw_sha in case["raw_sha256"].items():
        receipt = load_profile_receipt(case_dir, capture_id)
        if receipt.raw_sha256 != expected_raw_sha:
            raise ValueError(
                f"Case {cid!r} capture {capture_id!r} raw SHA-256 mismatch: "
                f"expected {expected_raw_sha}, got {receipt.raw_sha256}"
            )

    return case_dir, manifest_doc


def _replay_case_observation(
    case_dir: Path,
    manifest_doc: dict,
    *,
    bindings_sha256: str | None,
    policy: AnalysisPolicy,
) -> dict:
    primary = compare_manifest(
        case_dir,
        manifest_doc,
        bindings_sha256=bindings_sha256,
        include_analysis=True,
        analysis_policy=policy,
    )["analysis_report"]
    reversed_doc = {
        **manifest_doc,
        "baseline": list(reversed(manifest_doc["baseline"])),
        "candidate": list(reversed(manifest_doc["candidate"])),
    }
    replayed = compare_manifest(
        case_dir,
        reversed_doc,
        bindings_sha256=bindings_sha256,
        include_analysis=True,
        analysis_policy=policy,
    )["analysis_report"]
    # Full AnalysisReport equality covers hotspots, method, conditions,
    # retest_request and evidence_references under reversed manifest ordering.
    exact_replay = primary == replayed
    return {
        "status": primary["status"],
        "method": primary["method"],
        "hotspots": [row["scope"] for row in primary["hotspots"]],
        "retest_request": primary["retest_request"],
        "filtered_scope_count": primary["conditions"]["filtered_scope_count"],
        "exact_replay_consistent": exact_replay,
        "evidence_references": primary["evidence_references"],
    }


def compare_analyzer_policies(
    suite_path: Path,
    *,
    baseline: AnalysisPolicy | Path | str | Mapping | None = "default",
    candidate: AnalysisPolicy | Path | str | Mapping,
    space_file: Path | None = None,
    allowed_splits: Iterable[str] | None = None,
    tolerance: float = 0.0,
    output_path: Path | None = None,
) -> dict:
    """Compare two paired Analyzer ranking policies on CPU over a frozen fixture suite.

    Strictly read-only over all fixture and retained-profile directories; writes
    only when ``output_path`` is supplied (exclusive new file). Never alters
    formal verdicts, session ledgers or retest dispatch.
    """
    suite_file = Path(suite_path)
    suite_doc, suite_sha256 = _read_json_object(
        suite_file, limit=MAX_SUITE_BYTES, label="Analyzer suite"
    )
    validated = validate_analyzer_suite(suite_doc, allowed_splits=allowed_splits)

    base_policy = _resolve_policy(baseline, default_to_h0=True)
    cand_policy = _resolve_policy(candidate, default_to_h0=False)

    space_meta: dict | None = None
    if space_file is not None:
        space_doc, space_file_sha256 = _read_json_object(
            Path(space_file), limit=MAX_POLICY_BYTES, label="AnalysisSpace file"
        )
        space = AnalysisSpace.from_document(space_doc)
        space.check(cand_policy)
        space_meta = {
            "space_sha256": space.digest(),
            "space_file_sha256": space_file_sha256,
            "document": space.document(),
        }

    suite_root = suite_file.parent
    loaded_cases: list[tuple[dict, Path, dict]] = []
    for case in validated["cases"]:
        case_dir, manifest_doc = _load_and_verify_case(suite_root, case)
        loaded_cases.append((case, case_dir, manifest_doc))

    baseline_obs: dict[str, dict] = {}
    candidate_obs: dict[str, dict] = {}

    for case, case_dir, manifest_doc in loaded_cases:
        cid = case["id"]
        bindings_sha256 = case["bindings_sha256"]
        baseline_obs[cid] = _replay_case_observation(
            case_dir, manifest_doc, bindings_sha256=bindings_sha256, policy=base_policy
        )
        candidate_obs[cid] = _replay_case_observation(
            case_dir, manifest_doc, bindings_sha256=bindings_sha256, policy=cand_policy
        )

    metadata = {
        "suite_file": suite_file.name,
        "suite_sha256": suite_sha256,
        "label_scope": validated["label_scope"],
        "baseline_policy": base_policy.receipt(),
        "candidate_policy": cand_policy.receipt(),
        "read_only_replay": True,
    }
    if space_meta is not None:
        metadata["analysis_space"] = space_meta

    report = compare_arms(
        validated,
        baseline_obs,
        candidate_obs,
        tolerance=tolerance,
        allowed_splits=allowed_splits,
        metadata=metadata,
    )
    if output_path is not None:
        _write_json_exclusive(Path(output_path), report)
    return report


def analyzer_compare_command(args) -> dict:
    """CLI entry point for ``inferrsi benchmarks analyzer-compare``."""
    baseline = (
        args.baseline_file if getattr(args, "baseline_file", None) is not None else args.baseline
    )
    candidate = (
        args.candidate_file
        if getattr(args, "candidate_file", None) is not None
        else args.candidate
    )
    allowed_splits = tuple(args.allowed_split) if getattr(args, "allowed_split", None) else None
    return compare_analyzer_policies(
        args.suite,
        baseline=baseline,
        candidate=candidate,
        space_file=getattr(args, "space_file", None),
        allowed_splits=allowed_splits,
        tolerance=args.tolerance,
        output_path=getattr(args, "output", None),
    )


__all__ = [
    "analyzer_compare_command",
    "compare_analyzer_policies",
]
