#!/usr/bin/env python3
"""Offline four-arm replay for Issue #2080.

The replay consumes frozen historical facts and the already merged Analyzer.
It does not run a device, service, model, or workload. Knowledge contributes
method constraints and a prerequisite gate. It never turns a source statement
into an observed fact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any


METHOD_FIELDS = {
    "loop_reuse": (
        "executed", "editable", "quality_compatible", "repeated_calls",
        "unchanged_inputs", "unchanged_parameters", "unchanged_mask",
        "same_branch", "no_alias_writes", "reset_per_invocation",
    ),
    "adjacent_batch": (
        "executed", "editable", "quality_compatible", "simultaneously_ready",
        "serial_backlog", "shared_limits", "per_item_options",
        "output_order_preserved", "sampling_contract_permits",
    ),
    "projection": (
        "executed", "editable", "quality_compatible", "already_packed",
        "covered", "shared_input", "compatible_weights",
    ),
}

CLAIM_FOR_METHOD = {
    "loop_reuse": "local-invariant",
    "adjacent_batch": "bounded-batch",
    "projection": "shared-projection",
}

CASES = (
    ("layout", "packed", "projection"),
    ("layout", "separate", "projection"),
    ("image", "loop", "loop_reuse"),
    ("image", "same_input_projection", "projection"),
    ("equal_counts", "decision_input", "projection"),
    ("queue", "before_manual_review", "adjacent_batch"),
    ("queue", "after_manual_review", "adjacent_batch"),
)

# The snapshot is part of the reviewable input.  A replay with a different
# Record must be made explicit instead of silently changing the evidence set.
EXPECTED_RECORD_SHA256 = (
    "a14ec7bb7e2af1cdf69d2b5c074dd09da1281ee470a4644a78f40912b1760329"
)


def _class(result: Any) -> str:
    if hasattr(result, "kind") and hasattr(result, "action"):
        return result.kind
    advice = getattr(result, "advice", None)
    if advice is not None:
        return advice.kind
    return result.reason


def _advice_dict(result: Any) -> dict[str, Any]:
    if hasattr(result, "kind") and hasattr(result, "action"):
        return {"advice": asdict(result)}
    data = {
        "reason": result.reason,
        "priority": list(result.priority),
        "upper_bound_seconds": result.upper_bound_seconds,
        "estimated_saving_seconds": result.estimated_saving_seconds,
        "priority_basis": result.priority_basis,
        "considered": [
            {
                "method": row.method,
                "reason": row.reason,
                "missing": list(row.missing),
                "on_critical_path": row.on_critical_path,
                "validation_seconds": row.validation_seconds,
                "check_seconds": row.check_seconds,
                "site": row.site,
                "preferred": row.preferred,
            }
            for row in result.considered
        ],
    }
    if result.advice is not None:
        data["advice"] = asdict(result.advice)
    return data


def _load_record(path: Path) -> tuple[str, dict[str, Any]]:
    raw = path.read_bytes()
    record = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return digest, record


def _candidate(Candidate, method: str, facts: dict[str, Any], site: str):
    allowed = set(METHOD_FIELDS[method])
    observed = {key: value for key, value in facts.items() if key in allowed}
    return Candidate(
        method=method,
        # Missing facts stay unknown. The replay must not turn a source record
        # or an absent field into a local observation.
        facts=observed,
        validation_seconds=15 if method == "adjacent_batch" else 10,
        check_seconds=1,
        on_critical_path=True,
        site=site,
    )


def _knowledge_gate(advise, verify_method, Observation, candidate, evidence,
                    remaining: float):
    """Use Knowledge as a gate, while preserving the Analyzer's incumbent."""
    analysis = advise(Observation((candidate,), remaining_seconds=remaining,
                                 knowledge=evidence))
    missing = tuple(key for key in METHOD_FIELDS[candidate.method]
                    if candidate.facts.get(key) is None)
    if not missing:
        return analysis, "knowledge_satisfied", missing
    if _class(analysis) != "trial":
        return analysis, "analysis_preserved", missing
    # The source Record names checks. It does not prove the local predicate.
    # Verify the method before editing and keep the Analyzer's result as the
    # incumbent reference for the displacement guard.
    checked = verify_method(evidence)
    return checked, "knowledge_gate", missing


def _item_sha256(item: dict[str, Any]) -> str:
    encoded = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _knowledge_binding(record: dict[str, Any], method: str, revision: str,
                       MethodEvidence, expected_content: dict[tuple[str, str], str]):
    """Bind an Analyzer method to the delivered Record claim and action."""
    claim_id = CLAIM_FOR_METHOD[method]
    recommendation_id = {
        "loop_reuse": "check-local-invariant",
        "adjacent_batch": "check-bounded-batch",
        "projection": "check-shared-projection",
    }[method]
    claim = next((row for row in record.get("claims", []) if row.get("id") == claim_id), None)
    recommendation = next(
        (row for row in record.get("recommendations", [])
         if row.get("id") == recommendation_id), None
    )
    ref = "package:" + record.get("id", "")
    edge_bound = bool(
        recommendation and any(
            edge.get("ref") == ref and edge.get("id") == claim_id
            for edge in recommendation.get("requires", [])
        )
    )
    source_ids = {
        source.get("id") for source in record.get("sources", [])
        if isinstance(source, dict)
    }
    def complete_item(item: Any, *, action: bool) -> bool:
        if not isinstance(item, dict):
            return False
        required = {"id", "when", "evidence_refs", "review"}
        if action:
            required |= {"text", "anchor", "acceptance", "unrestricted", "requires"}
        else:
            required |= {"kind", "use", "description"}
        if not required <= item.keys() or not isinstance(item.get("evidence_refs"), list):
            return False
        if not item["evidence_refs"] or not set(item["evidence_refs"]).issubset(source_ids):
            return False
        review = item.get("review")
        return isinstance(review, dict) and review.get("state") == "active"

    content_matches = (
        claim is not None
        and recommendation is not None
        and _item_sha256(claim) == expected_content.get(("claim", claim_id))
        and _item_sha256(recommendation)
        == expected_content.get(("recommendation", recommendation_id))
    )
    complete_record = (
        record.get("schema_version") == 2
        and isinstance(record.get("sources"), list) and bool(record["sources"])
        and isinstance(record.get("searchspace"), list) and bool(record["searchspace"])
        and isinstance(record.get("scope_review"), dict)
        and all(isinstance(source, dict) and source.get("content_sha256")
                and source.get("url") and source.get("locator")
                for source in record["sources"])
    )
    if not complete_record or not complete_item(claim, action=False) \
            or not complete_item(recommendation, action=True) or not edge_bound \
            or not content_matches:
        return None, {
            "status": "not_run",
            "claim": claim_id,
            "recommendation": recommendation_id,
            "edge_bound": edge_bound,
            "reason": ("record_content_mismatch" if complete_record and edge_bound
                        else "incomplete_record_content"),
        }
    declared = (
        f"claim:{claim_id}", f"recommendation:{recommendation_id}",
        *METHOD_FIELDS[method],
    )
    return MethodEvidence(revision, declared), {
        "status": "delivered",
        "claim": claim_id,
        "recommendation": recommendation_id,
        "edge_bound": True,
    }


def _case_record(observations: dict[str, Any], section: str, name: str,
                 method: str, Candidate, Observation, MethodEvidence,
                 advise, verify_method, revision: str, record: dict[str, Any],
                 expected_content: dict[tuple[str, str], str]) -> dict[str, Any]:
    facts = dict(observations[section][name]["facts"])
    site = f"historical.{section}.{name}"
    candidate = _candidate(Candidate, method, facts, site)
    evidence, binding = _knowledge_binding(
        record, method, revision, MethodEvidence, expected_content,
    )
    remaining = 30.0
    current = advise(Observation((), remaining_seconds=remaining))
    analyzer = advise(Observation((candidate,), remaining_seconds=remaining))
    missing = tuple(key for key in METHOD_FIELDS[method] if candidate.facts.get(key) is None)
    if evidence is None:
        knowledge = None
        both, gate = analyzer, "knowledge_not_delivered"
        knowledge_arm = {"class": "not_run", "status": "not_run",
                         "result": {"reason": "knowledge_not_delivered"}}
    else:
        knowledge = advise(Observation((), remaining_seconds=remaining,
                                       knowledge=evidence))
        both, gate, _ = _knowledge_gate(
            advise, verify_method, Observation, candidate, evidence, remaining,
        )
        knowledge_arm = {"class": _class(knowledge), "status": "delivered",
                         "result": _advice_dict(knowledge)}
    return {
        "case": site,
        "method": method,
        "facts": facts,
        "budget_seconds": remaining,
        "arms": {
            "current": {"class": _class(current), "result": _advice_dict(current)},
            "analyzer_only": {"class": _class(analyzer), "result": _advice_dict(analyzer)},
            "knowledge_only": knowledge_arm,
            "both": {"class": _class(both), "knowledge_status": binding["status"],
                     "result": _advice_dict(both)},
        },
        "knowledge_binding": binding,
        "knowledge_gate": gate,
        "knowledge_missing": missing,
        "quality_passed": None,
        "measurement": "not_run",
    }


def _top_sites(assessment: Any) -> list[str]:
    return [row.site for row in sorted(
        assessment.considered, key=lambda row: row.rank,
    )[:3]]


def _guard_case(Candidate, Observation, Settlement, advise) -> dict[str, Any]:
    """Reproduce displacement, then retain the third-ranked incumbent on failure."""
    all_true = {
        "executed": True, "editable": True, "quality_compatible": True,
    }
    third = _candidate(
        Candidate, "projection",
        {**all_true, "already_packed": False, "covered": True,
         "shared_input": True, "compatible_weights": True},
        "guard.third",
    )
    second = _candidate(
        Candidate, "adjacent_batch",
        {**all_true, "simultaneously_ready": True, "serial_backlog": True,
         "shared_limits": True, "per_item_options": True,
         "output_order_preserved": True, "sampling_contract_permits": True},
        "guard.second",
    )
    first = _candidate(
        Candidate, "adjacent_batch",
        {**all_true, "simultaneously_ready": True, "serial_backlog": True,
         "shared_limits": True, "per_item_options": True,
         "output_order_preserved": True, "sampling_contract_permits": True},
        "guard.first",
    )
    new = _candidate(
        Candidate, "loop_reuse",
        {**all_true, "repeated_calls": True, "unchanged_inputs": True,
         "unchanged_parameters": True, "unchanged_mask": True,
         "same_branch": True, "no_alias_writes": True,
         "reset_per_invocation": True},
        "guard.new",
    )
    # Make the intended order explicit without changing the production ranker.
    third = replace(third, validation_seconds=4)
    second = replace(second, validation_seconds=8)
    first = replace(first, validation_seconds=12)
    new = replace(new, validation_seconds=2)
    originals = (third, second, first)
    baseline = advise(Observation(originals, remaining_seconds=30))
    forced = advise(Observation((new, *originals), remaining_seconds=30))
    settled = advise(Observation(
        (new, *originals), remaining_seconds=30,
        settlement=Settlement(selected=True, quality_passed=False, measured=True,
                              fresh_profile=False),
    ))
    precheck = advise(Observation(
        (new, *originals), remaining_seconds=30,
        settlement=Settlement(selected=True, quality_passed=None, measured=False,
                              fresh_profile=False, precheck_failed=True),
    ))
    protected = advise(Observation(originals, remaining_seconds=30))
    assert baseline.advice and baseline.advice.site == "guard.third"
    assert forced.advice and forced.advice.site == "guard.new"
    assert settled.reason == "quality_failed"
    assert settled.advice and settled.advice.condition == "correctness"
    assert protected.advice and protected.advice.site == "guard.third"
    baseline_top3 = _top_sites(baseline)
    forced_top3 = _top_sites(forced)
    protected_top3 = _top_sites(protected)
    displaced_sites = [site for site in baseline_top3 if site not in forced_top3]
    baseline_third = baseline_top3[-1]
    assert displaced_sites == [baseline_third]
    assert baseline_third in protected_top3
    return {
        "incumbent_class": _class(baseline),
        "baseline_top3": baseline_top3,
        "forced_replacement_class": _class(forced),
        "forced_replacement_site": forced.advice.site,
        "forced_top3": forced_top3,
        "displaced_site": displaced_sites[0],
        "quality_failure_reason": settled.reason,
        "precheck_failure_reason": precheck.reason,
        "protected_class": _class(protected),
        "protected_top3": protected_top3,
        "retained_site": baseline_third,
        "displaced_viable_candidate": bool(displaced_sites),
        "retained_third_ranked_incumbent": baseline_third in protected_top3,
        "quality_passed": False,
        "reason": "A ready candidate displaced the baseline third-ranked incumbent, then quality failure restored that incumbent.",
    }


def run(checkout: Path, observations_path: Path, record_path: Path) -> dict[str, Any]:
    sys.path.insert(0, str(checkout / "src"))
    from inferrsi.optimization import Candidate, Observation, Settlement, advise
    from inferrsi.optimization.advice import MethodEvidence, verify_method

    observations = json.loads(observations_path.read_text())
    revision, record = _load_record(record_path)
    if revision != EXPECTED_RECORD_SHA256:
        raise ValueError(
            "knowledge Record snapshot hash mismatch: "
            f"expected {EXPECTED_RECORD_SHA256}, got {revision}"
        )
    expected_content = {
        (kind, item["id"]): _item_sha256(item)
        for kind, items in (("claim", record["claims"]),
                            ("recommendation", record["recommendations"]))
        for item in items
    }
    expected_claims = {claim["id"] for claim in record["claims"]}
    expected_recommendations = {item["id"] for item in record["recommendations"]}
    rows = [
        _case_record(observations, section, name, method, Candidate, Observation,
                     MethodEvidence, advise, verify_method, revision, record,
                     expected_content)
        for section, name, method in CASES
    ]
    empty_record = {"id": record.get("id", "empty"), "claims": [], "recommendations": []}
    ablation_rows = [
        _case_record(observations, section, name, method, Candidate, Observation,
                     MethodEvidence, advise, verify_method, revision, empty_record,
                     expected_content)
        for section, name, method in CASES
    ]
    id_only_record = {
        "id": record.get("id", "id-only"),
        "claims": [{"id": CLAIM_FOR_METHOD[method]} for _, _, method in CASES[:3]],
        "recommendations": [
            {"id": recommendation, "requires": [{
                "ref": "package:" + record.get("id", ""),
                "id": claim,
            }]}
            for claim, recommendation in (
                ("local-invariant", "check-local-invariant"),
                ("bounded-batch", "check-bounded-batch"),
                ("shared-projection", "check-shared-projection"),
            )
        ],
    }
    content_ablation_rows = [
        _case_record(observations, section, name, method, Candidate, Observation,
                     MethodEvidence, advise, verify_method, revision, id_only_record,
                     expected_content)
        for section, name, method in CASES
    ]
    classes = {}
    for arm in ("current", "analyzer_only", "knowledge_only", "both"):
        classes[arm] = {}
        for row in rows:
            key = row["arms"][arm]["class"]
            classes[arm][key] = classes[arm].get(key, 0) + 1
    first_choice_changes = {
        f"current_to_{arm}": sum(
            row["arms"]["current"]["class"] != row["arms"][arm]["class"]
            for row in rows
        )
        for arm in ("analyzer_only", "knowledge_only", "both")
    }
    return {
        "schema": "inferrsi.issue2080.offline_four_arm.v1",
        "scope": "Frozen historical facts only. No performance or quality claim.",
        "checkout": checkout.name,
        "knowledge_record": record_path.name,
        "knowledge_record_sha256": revision,
        "inputs": {
            "observations_sha256": hashlib.sha256(observations_path.read_bytes()).hexdigest(),
            "cases": [f"{section}.{name}" for section, name, _ in CASES],
        },
        "arms": {
            "current": "No Analyzer candidate and no Knowledge route.",
            "analyzer_only": "Existing Analyzer candidate from frozen facts.",
            "knowledge_only": "Source-backed MethodEvidence with no Analyzer candidate.",
            "both": "Analyzer candidate behind a Knowledge prerequisite gate.",
        },
        "record_contract": {
            "claims": sorted(expected_claims),
            "recommendations": sorted(expected_recommendations),
            "all_claims_present": expected_claims == set(CLAIM_FOR_METHOD.values()),
            "all_recommendations_present": expected_recommendations == {
                "check-local-invariant", "check-bounded-batch", "check-shared-projection"
            },
        },
        "rows": rows,
        "class_counts": classes,
        "first_choice_changes": first_choice_changes,
        "quality": {
            "known_labels": 0,
            "unknown_labels": len(rows) * 4,
            "performance_measurements": 0,
            "interpretation": "INCONCLUSIVE for quality or speed. This replay checks routing and guards only.",
        },
        "knowledge_ablation": {
            "record_items": 0,
            "knowledge_only_statuses": sorted({row["arms"]["knowledge_only"]["status"] for row in ablation_rows}),
            "combined_knowledge_statuses": sorted({row["arms"]["both"]["knowledge_status"] for row in ablation_rows}),
            "rows": [
                {
                    "case": row["case"],
                    "knowledge_only": row["arms"]["knowledge_only"],
                    "both_knowledge_status": row["arms"]["both"]["knowledge_status"],
                }
                for row in ablation_rows
            ],
            "reason": "An empty Record cannot bind a claim or recommendation, so no Knowledge arm is counted.",
        },
        "knowledge_content_ablation": {
            "record_items": 6,
            "knowledge_only_statuses": sorted({
                row["arms"]["knowledge_only"]["status"] for row in content_ablation_rows
            }),
            "combined_knowledge_statuses": sorted({
                row["arms"]["both"]["knowledge_status"] for row in content_ablation_rows
            }),
            "bindings": [row["knowledge_binding"] for row in content_ablation_rows],
            "reason": "ID-only claims and requires edges are rejected because source, scope and item content are absent.",
        },
        "displacement_guard": _guard_case(Candidate, Observation, Settlement, advise),
        "limitations": [
            "Historical traces provide preconditions, not an edit result or quality oracle.",
            "The Knowledge arm never fills an unknown fact and never authorizes an edit.",
            "No first-response, tail-latency, quality, or service throughput measurement was run.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--knowledge-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.checkout.resolve(), args.observations.resolve(), args.knowledge_record.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "rows": len(result["rows"]),
        "class_counts": result["class_counts"],
        "first_choice_changes": result["first_choice_changes"],
        "quality": result["quality"],
        "guard": result["displacement_guard"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
