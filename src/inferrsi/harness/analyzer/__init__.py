"""Validate measured bottleneck evidence supplied to a managed session."""

from pathlib import Path

__all__ = [
    "ANALYSIS_VERSION",
    "DEFAULT_ANALYSIS_POLICY",
    "DEFAULT_ANALYSIS_WEIGHTS",
    "MANAGED_ANALYSIS_POLICIES",
    "AnalysisPolicy",
    "AnalysisSpace",
    "diagnosis_draft",
    "load_analysis_policy_file",
    "managed_analysis_policy",
    "measurement_fields",
    "replay_profile",
    "resolve_frozen_analysis_policy",
]

_EVIDENCE_FIELDS = (
    ("metric_and_scope", "Metric and scope (unit, endpoints, useful work, quality)"),
    ("limiting_dependency", "Observed limiting dependency and competing explanation"),
    ("evidence", "Evidence (artifact, IDs, clock, query, result and missing events)"),
    ("upper_bound", "Conditional upper bound and assumptions"),
    ("control", "One change, predicted local signal, target outcome and falsifier"),
    ("outcome", "Observed local/target/output/quality, attribution status and next action"),
)


_POLICY_EXPORTS = frozenset({
    "ANALYSIS_VERSION",
    "DEFAULT_ANALYSIS_POLICY",
    "DEFAULT_ANALYSIS_WEIGHTS",
    "MANAGED_ANALYSIS_POLICIES",
    "AnalysisPolicy",
    "AnalysisSpace",
    "load_analysis_policy_file",
    "managed_analysis_policy",
    "resolve_frozen_analysis_policy",
})


def __getattr__(name):
    if name == "replay_profile":
        from .profile import replay_profile

        return replay_profile
    if name in _POLICY_EXPORTS:
        from . import analysis_policy

        return getattr(analysis_policy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def measurement_fields(summary: str) -> dict | None:
    """Return the six evidence fields when each has one unambiguous value."""
    found: dict[str, str] = {}
    for line in summary.splitlines():
        head, sep, value = line.partition(":")
        value = value.strip()
        if not sep or not value:
            continue
        head = head.strip()
        for key, label in _EVIDENCE_FIELDS:
            if head == label or head == label.partition(" (")[0]:
                if key in found and found[key] != value:
                    return None
                found[key] = value
                break
    if len(found) == len(_EVIDENCE_FIELDS):
        return found
    return None


def diagnosis_draft(bottleneck: str, evidence: Path) -> dict:
    """Read the caller's measurement summary before Manager records a diagnosis."""
    bottleneck = bottleneck.strip()
    if not bottleneck or len(bottleneck) > 4096:
        raise ValueError("Bottleneck must be a nonempty description of at most 4096 characters")
    if evidence.is_symlink() or not evidence.is_file():
        raise ValueError("Diagnosis evidence must be a regular UTF-8 measurement summary")
    with evidence.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Diagnosis evidence exceeds 64 KiB; provide a measurement summary")
    summary = raw.decode("utf-8").strip()
    if not summary or "\x00" in summary:
        raise ValueError("Diagnosis evidence must contain a nonempty UTF-8 measurement summary")
    draft = {"source": "caller_supplied", "bottleneck": bottleneck, "measurement_summary": summary}
    fields = measurement_fields(summary)
    if fields is not None:
        draft["measurement_fields"] = fields
    return draft
