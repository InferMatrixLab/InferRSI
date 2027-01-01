"""Convert manager-validated baseline receipts into optional diagnostics."""

from __future__ import annotations

from dataclasses import asdict

from ...harness.profiler import search
from ...harness.records.artifact_primitives import digest
from ...optimization import performance


def operator_focus(profile: dict) -> performance.OperatorFocus:
    """Harness already ordered the bounded summary by aggregate duration."""
    op = profile["operators"][0]
    return performance.OperatorFocus(
        profile["capture_id"], profile["coverage"], op["name"], op["calls"], op["total_us"]
    )


def _baseline(receipt: dict, plan: dict) -> performance.Baseline:
    best = receipt["best"]
    epoch = receipt.get("reference_epoch")
    selection = plan["selection"]
    source = best["sha256"]
    stale = source != plan["baseline_sha256"] or epoch != best.get("reference_epoch")
    focus = None
    profile = receipt.get("profiling")
    if profile and not stale:
        binding = search.binding(
            {"plan_digest": digest(plan), "best": best, "reference_epoch": epoch},
            before_round=receipt["completed_rounds"] + 1,
        )
        capture = digest(binding)
        stale = (digest(profile["binding"]) != capture or profile["capture_id"] != capture
                 or profile["trigger"] != "baseline" or profile["formal_evidence"] is not False)
        if not stale and profile["available"] is True:
            focus = operator_focus(profile)
    return performance.Baseline(source, epoch, selection["metric"], selection["direction"],
                                focus, stale)


def baseline_diagnostics(receipt: dict, plan: dict) -> dict | None:
    """Command projects and managed tasks share the retained-source search protocol."""
    if (plan.get("schema_version") not in {2, 4} or plan.get("condition") == "plain"
            or receipt.get("completed_rounds") != 0
            or (receipt.get("best") or {}).get("kind") != "baseline"):
        return None
    return asdict(performance.diagnose(_baseline(receipt, plan)))
