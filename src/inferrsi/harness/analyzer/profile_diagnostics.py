"""Compare independently retained diagnostic repetitions outside the formal sample ledger."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

from ..evaluator.measurement import explain, profile_evidence, validate_mechanism
from ..profiler.summary import project_with_paths, select_trace
from ..records import load_profile_receipt, service_io
from ..records.optimization_log import read_regular
from ..records.profile_evidence import DecoderVersion
from .analysis_policy import (
    DEFAULT_ANALYSIS_POLICY,
    AnalysisPolicy,
    managed_analysis_policy,
)
from .attribution import bounded_json
from .profile import replay_profile


@dataclass(frozen=True)
class DiagnosticCapture:
    """One binding from the diagnostic workload manifest, independent of formal timings."""

    capture_id: str
    repetition: int
    comparison: str
    workload: str
    rank: str
    clock: str
    window: str
    member: str | None = None


class AnalysisReport(TypedDict):
    schema_version: Literal[1]
    source: Literal["retained_profile_replay"]
    formal_evidence: Literal[False]
    required_formal_evidence: list[str]
    status: Literal["available", "unavailable"]
    method: str
    conditions: dict
    evidence_references: list[dict]
    hotspots: list[dict]
    coverage_gaps: list[str]
    retest_request: dict | None


@dataclass
class _Comparison:
    evidence: dict
    references: list[dict] = field(default_factory=list)
    scopes: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    coverage_gap: str | None = None


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field or attempt ID in diagnostic manifest")
    return fields


def compare_diagnostics(
    root: Path,
    baseline: Sequence[DiagnosticCapture],
    candidate: Sequence[DiagnosticCapture],
    *,
    baseline_revision: str,
    candidate_revision: str,
    repetitions: Sequence[int],
    scopes: Sequence[str],
    manifest: Path | None = None,
    manifest_sha256: str | None = None,
    reference_regions: Sequence[str] = (),
    family_size: int = 1,
    scope_domain: str | None = None,
) -> dict:
    """Compare elapsed quantities on matching retained trace windows."""
    return _compare_profiles(
        root, baseline, candidate,
        baseline_revision=baseline_revision, candidate_revision=candidate_revision,
        repetitions=repetitions, scopes=scopes, manifest=manifest,
        manifest_sha256=manifest_sha256, reference_regions=reference_regions,
        family_size=family_size, scope_domain=scope_domain,
    ).evidence


def _unavailable(reason: str, *, coverage_gap: str | None = None) -> _Comparison:
    return _Comparison({"status": "unavailable", "reason": reason}, coverage_gap=coverage_gap)


def _matches_binding(
    binding: object, capture: DiagnosticCapture, revision: str, scope_domain: str | None
) -> bool:
    if not isinstance(binding, dict) or type(binding.get("repetition")) is not int:
        return False
    fields = {"member": None, **binding}
    # Leave an undeclared domain (even null) in fields so exact equality rejects it.
    if scope_domain is not None and fields.pop("scope_domain", None) != scope_domain:
        return False
    return fields == {**asdict(capture), "revision": revision}


def _compare_profiles(
    root: Path,
    baseline: Sequence[DiagnosticCapture],
    candidate: Sequence[DiagnosticCapture],
    *,
    baseline_revision: str,
    candidate_revision: str,
    repetitions: Sequence[int],
    scopes: Sequence[str],
    manifest: Path | None,
    manifest_sha256: str | None,
    reference_regions: Sequence[str] = (),
    family_size: int = 1,
    include_analysis: bool = False,
    scope_domain: str | None = None,
) -> _Comparison:
    if (
        not repetitions
        or any(type(rep) is not int or rep < 0 for rep in repetitions)
        or len(set(repetitions)) != len(repetitions)
    ):
        return _unavailable("Invalid planned diagnostic repetitions")
    expected = set(repetitions)
    if baseline_revision == candidate_revision:
        return _unavailable("Diagnostic revisions must be distinct")
    if set(reference_regions) - set(scopes):
        return _unavailable("A reference region is outside the projection")
    contract = scope_identity = None
    seen_captures, seen_attempts = set(), set()
    sides = []
    references = []
    try:
        if manifest is None or not manifest_sha256:
            raise ValueError("Missing frozen diagnostic manifest or SHA-256")
        limit = 1 << 20
        raw = read_regular(manifest, limit)
        if len(raw) > limit or hashlib.sha256(raw).hexdigest() != manifest_sha256:
            raise ValueError("Diagnostic manifest exceeds the size limit or differs from its pin")
        planned = json.loads(raw, object_pairs_hook=_unique_fields)
        if not isinstance(planned, dict):
            raise ValueError("Expected a diagnostic manifest keyed by attempt ID")
        for arm, captures, revision in (
            ("baseline", baseline, baseline_revision), ("candidate", candidate, candidate_revision)
        ):
            if any(type(c.repetition) is not int for c in captures):
                raise ValueError("Missing, duplicate or unexpected diagnostic repetition")
            by_rep = {c.repetition: c for c in captures}
            if set(by_rep) != expected or len(captures) != len(expected):
                observed = sorted(c.repetition for c in captures)
                return _unavailable(
                    "Missing, duplicate or unexpected diagnostic repetition",
                    coverage_gap=f"Expected {arm} repetitions {sorted(expected)}, found {observed}",
                )
            side = []
            for rep in sorted(expected):
                c = by_rep[rep]
                receipt = load_profile_receipt(root, c.capture_id)
                lineage = receipt.original_attempt_id or receipt.attempt_id
                if receipt.capture_id in seen_captures or lineage in seen_attempts:
                    raise ValueError("Diagnostic repetitions require independent captures")
                seen_captures.add(receipt.capture_id)
                seen_attempts.add(lineage)
                if (
                    receipt.revision != revision
                    or receipt.decoder_version in (
                        DecoderVersion.CHROME_JSON, DecoderVersion.CHROME_GZIP
                    )
                ):
                    raise ValueError("Unexpected diagnostic revision or decoder")
                identity = (
                    c.comparison,
                    c.workload,
                    c.rank,
                    c.clock,
                    c.window,
                    receipt.decoder_version,
                    receipt.metric,
                    receipt.unit,
                )
                if not all(isinstance(field, str) and field.strip() for field in identity):
                    raise ValueError("Diagnostic capture lacks its comparison identity")
                if contract is not None and identity != contract:
                    raise ValueError("Diagnostic workload, rank, clock, window or metric mismatch")
                contract = identity
                summary = replay_profile(root, receipt)
                member, summary = select_trace(summary, member=c.member, rank=c.rank)
                if c.clock != summary["coverage"]["clock"]:
                    raise ValueError("Diagnostic clock does not match the trace")
                binding = planned.get(receipt.attempt_id)
                if not _matches_binding(binding, c, receipt.revision, scope_domain):
                    return _unavailable(
                        "Capture does not match its frozen diagnostic binding",
                        coverage_gap=f"Frozen binding mismatch for {arm} repetition {rep}",
                    )
                projected, paths = project_with_paths(summary, scopes, scope_domain=scope_domain)
                if scope_identity is not None and paths != scope_identity:
                    raise ValueError("Diagnostic scope path or clock domain mismatch")
                scope_identity = paths
                side.append(projected)
                if include_analysis:
                    references.append({
                        "arm": arm,
                        "repetition": rep,
                        "capture_id": receipt.capture_id,
                        "attempt_id": receipt.attempt_id,
                        "revision": receipt.revision,
                        "decoder_version": receipt.decoder_version,
                        "raw_sha256": receipt.raw_sha256,
                        "member": member,
                    })
            sides.append(side)
        evidence = profile_evidence(
            *sides, reference_regions=reference_regions, family_size=family_size
        )
        return _Comparison(evidence, references, scope_identity or {})
    except (OSError, ValueError, RecursionError) as error:
        return _unavailable(str(error))


# All non-decisive observed values from evaluator.measurement._paired_change,
# including "undefined" when any baseline repetition is zero.
_UNCERTAIN_OBSERVATIONS = frozenset({
    "insufficient_pairs",
    "no_clear_change",
    "raw_normalized_conflict",
    "undefined",
})

DEFAULT_PAIRED_METHOD = "paired_scope_medians_ranked_by_candidate_duration"
POLICY_PAIRED_METHOD = "analysis_policy_v1_paired_hotspot_ranking"


def _resolve_policy(policy: AnalysisPolicy | Mapping | str | None) -> AnalysisPolicy:
    if policy is None:
        return DEFAULT_ANALYSIS_POLICY
    if isinstance(policy, AnalysisPolicy):
        return policy
    return managed_analysis_policy(policy)


def rank_paired_regions(
    regions: Mapping[str, Mapping],
    policy: AnalysisPolicy = DEFAULT_ANALYSIS_POLICY,
) -> tuple[list[str], dict[str, float]]:
    """Order paired ``profile_evidence`` regions under ``policy``.

    Computes ``paired_candidate_share`` strictly from one fixed denominator
    ``sum(max(0, candidate_median))`` across the projected regions (never from
    ``measurement.py``'s median of per-repetition shares), so default H0 is
    strictly order-equivalent to ``(-candidate_median, name)`` even when
    per-repetition totals vary. Returns ``(ranked_names, policy_scores)``,
    where ``policy_scores`` are the policy's own scores (not fields of
    ``profile_evidence``).
    """
    weights = policy.weights
    w_cand = weights["paired_candidate_share"]
    w_reg = weights["paired_confirmed_regression"]
    w_unc = weights["paired_uncertain_share"]
    min_share = weights["min_share"]

    total_cand = sum(
        max(0.0, float(regions[name]["candidate_median"])) for name in regions
    )
    scored: list[tuple[float, float, str]] = []
    policy_scores: dict[str, float] = {}
    for name in sorted(regions):
        entry = regions[name]
        base_med = float(entry["baseline_median"])
        cand_med = float(entry["candidate_median"])
        duration_share = cand_med / total_cand if total_cand > 0.0 and cand_med > 0.0 else 0.0
        if duration_share < min_share:
            continue
        observed = entry.get("observed")
        # observed == "increase" comes from paired per-repetition ratio intervals
        # (measurement.py:_paired_change), whereas cand_med and base_med are
        # separate arm medians. When they disagree (observed == "increase" yet
        # cand_med <= base_med), the median-duration delta is non-positive and
        # intentionally contributes 0.0 here via max(0.0, cand_med - base_med).
        reg_delta_share = (
            max(0.0, cand_med - base_med) / total_cand
            if observed == "increase" and total_cand > 0.0
            else 0.0
        )
        uncertain_share = duration_share if observed in _UNCERTAIN_OBSERVATIONS else 0.0
        score = w_cand * duration_share + w_reg * reg_delta_share + w_unc * uncertain_share
        policy_scores[name] = score
        scored.append((score, cand_med, name))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [item[2] for item in scored], policy_scores


def _analysis_report(
    comparison: _Comparison,
    baseline: list[DiagnosticCapture],
    options: dict,
    bindings_sha256: str | None,
    *,
    policy: AnalysisPolicy = DEFAULT_ANALYSIS_POLICY,
) -> AnalysisReport:
    evidence = comparison.evidence
    regions = evidence.get("regions", {})
    conditions = {
        "baseline_revision": options["baseline_revision"],
        "candidate_revision": options["candidate_revision"],
        "scopes": list(options["scopes"]),
        "repetitions": sorted(rep for rep in options["repetitions"] if type(rep) is int),
        "analysis_policy": policy.receipt(),
    }
    if comparison.references:
        capture = baseline[0]
        if "scope_domain" in options:
            conditions["scope_domain"] = options["scope_domain"]
        conditions.update({
            "bindings_sha256": bindings_sha256,
            "comparison": capture.comparison,
            "workload": capture.workload,
            "rank": capture.rank,
            "clock": capture.clock,
            "window": capture.window,
            "reference_regions": list(evidence.get("reference_regions", [])),
        })
    if evidence["status"] != "available":
        gap = comparison.coverage_gap or evidence["reason"]
    else:
        gap = None if regions else "No projected stage scopes in the retained pairs"
    hotspots = []
    filtered_scope_count = 0
    if gap is None:
        ranked, _ = rank_paired_regions(regions, policy)
        filtered_scope_count = len(regions) - len(ranked)
        for name in ranked:
            domain, path = comparison.scopes[name]
            hotspots.append({
                "scope": name,
                "path": list(path),
                "clock_domain": domain,
                "baseline_median_us": regions[name]["baseline_median"],
                "candidate_median_us": regions[name]["candidate_median"],
            })
    conditions["filtered_scope_count"] = filtered_scope_count
    method = (
        DEFAULT_PAIRED_METHOD if policy == DEFAULT_ANALYSIS_POLICY else POLICY_PAIRED_METHOD
    )
    return {
        "schema_version": 1,
        "source": "retained_profile_replay",
        "formal_evidence": False,
        "required_formal_evidence": ["executor_performance_samples", "executor_quality_samples"],
        "status": "available" if gap is None else "unavailable",
        "method": method,
        "conditions": conditions,
        "evidence_references": [dict(ref) for ref in comparison.references],
        "hotspots": hotspots,
        "coverage_gaps": [gap] if gap else [],
        "retest_request": {"action": "replay_with_matching_retained_profiles", "reason": gap}
        if gap else None,
    }


def _read_frozen_profiler(path) -> dict | None:
    try:
        plan_doc, _ = bounded_json(path, service_io.JSON_SIZE_LIMIT)
        if service_io.is_service_record(plan_doc):
            service_io.no_fingerprints(plan_doc)
    except RecursionError as error:
        raise ValueError("JSON nesting exceeds the supported depth: plan.json") from error
    spec = plan_doc.get("profiler")
    if spec is None:
        return None
    if (not isinstance(spec, dict) or "workload" not in spec
            or not isinstance(spec.get("scopes"), list)
            or not all(isinstance(scope, str) for scope in spec["scopes"])):
        raise ValueError("invalid frozen profiler settings")
    return spec


def _replay_manifest(root, doc, *, bindings_sha256, include_analysis):
    if not isinstance(doc, dict):
        raise ValueError("expected diagnostic comparison object")
    options = {key: doc[key] for key in ("baseline_revision", "candidate_revision", "repetitions",
                                        "scopes", "reference_regions", "family_size") if key in doc}
    required = {"baseline", "candidate", "baseline_revision", "candidate_revision",
                "scopes", "repetitions"}
    if not required <= doc.keys() or not all(isinstance(doc[side], list)
                                             for side in ("baseline", "candidate", "scopes",
                                                          "repetitions")):
        raise ValueError("invalid diagnostic comparison manifest")
    if not all(isinstance(c, dict) for c in [*doc["baseline"], *doc["candidate"]]):
        raise ValueError("invalid diagnostic capture entries")
    if not all(isinstance(scope, str) for scope in doc["scopes"]):
        raise ValueError("invalid diagnostic projection")
    try:
        base = [DiagnosticCapture(**c) for c in doc["baseline"]]
        candidate = [DiagnosticCapture(**c) for c in doc["candidate"]]
    except TypeError as error:
        raise ValueError("invalid diagnostic capture identity in manifest") from error
    mechanism = validate_mechanism(doc["mechanism"]) if "mechanism" in doc else None
    if mechanism and any(s["region"] not in options["scopes"]
                         for s in mechanism["expect"] if "region" in s):
        raise ValueError("mechanism cites a scope outside the projection")
    try:
        if "scope_domain" in doc:
            if doc["scope_domain"] not in ("host", "device"):
                raise ValueError("expected scope_domain to be host or device")
            options["scope_domain"] = doc["scope_domain"]
        frozen = root / "plan.json"
        if frozen.is_symlink() or frozen.exists():
            spec = _read_frozen_profiler(frozen)
            if spec is not None and (
                set(options.get("scopes", [])) - set(spec["scopes"])
                or any(c.get("workload") != spec["workload"]
                       for c in [*doc["baseline"], *doc["candidate"]])
            ):
                raise ValueError("comparison differs from the frozen workload or projected scopes")
        manifest = service_io.safe_path(root, "profile-evidence/diagnostic-bindings.json")
        comparison = _compare_profiles(
            root, base, candidate, manifest=manifest, manifest_sha256=bindings_sha256,
            include_analysis=include_analysis, **options,
        )
    except (OSError, ValueError) as error:
        comparison = _unavailable(str(error))
    return comparison, base, options, mechanism


def paired_analysis_reports(
    root: Path,
    doc: dict,
    *,
    bindings_sha256: str | None,
    baseline_policy: AnalysisPolicy,
    candidate_policy: AnalysisPolicy,
) -> tuple[AnalysisReport, AnalysisReport]:
    """Rank one verified manifest order twice. Replay other orders independently."""
    comparison, base, options, _ = _replay_manifest(
        root, doc, bindings_sha256=bindings_sha256, include_analysis=True
    )
    return (
        _analysis_report(comparison, base, options, bindings_sha256, policy=baseline_policy),
        _analysis_report(comparison, base, options, bindings_sha256, policy=candidate_policy),
    )


def compare_manifest(
    root,
    doc,
    *,
    bindings_sha256=None,
    include_analysis=False,
    analysis_policy: AnalysisPolicy | Mapping | str | None = None,
):
    """Replay frozen diagnostic bindings, optionally with a versioned Analyzer report."""
    resolved_policy = (
        _resolve_policy(analysis_policy)
        if (include_analysis or analysis_policy is not None)
        else None
    )
    comparison, base, options, mechanism = _replay_manifest(
        root, doc, bindings_sha256=bindings_sha256, include_analysis=include_analysis
    )
    result = {"evidence": comparison.evidence, "mechanism": explain(mechanism, comparison.evidence)}
    if include_analysis:
        result["analysis_report"] = _analysis_report(
            comparison, base, options, bindings_sha256, policy=resolved_policy
        )
    return result
