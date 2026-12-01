"""Validate measured bottleneck evidence supplied to a managed session.

The structured evidence summary follows the `diagnose-inference-bottleneck`
skill's seven-step template; when the caller supplies that template this module
also exposes the parsed per-step fields alongside the raw summary.
"""

from pathlib import Path

__all__ = ["diagnosis_draft", "measurement_fields", "replay_profile"]

# Canonical key and label prefix for each line of the skill's evidence template,
# in the order the skill prints them. The label is matched as a prefix so the
# parenthetical hints in the template do not have to be reproduced verbatim.
_EVIDENCE_FIELDS = (
    ("metric_and_scope", "Metric and scope"),
    ("limiting_dependency", "Observed limiting dependency and competing explanation"),
    ("evidence", "Evidence"),
    ("upper_bound", "Conditional upper bound and assumptions"),
    ("control", "One change, predicted local signal, target outcome and falsifier"),
    ("outcome", "Observed local/target/output/quality, attribution status and next action"),
)


def __getattr__(name):
    if name == "replay_profile":
        from .profile import replay_profile

        return replay_profile
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def measurement_fields(summary: str) -> dict | None:
    """Return the skill's seven-step evidence fields, or ``None`` if incomplete.

    Only a summary that carries every template line is treated as structured
    evidence, so free-form diagnoses from other tasks are left untouched.
    """
    found: dict[str, str] = {}
    for line in summary.splitlines():
        head, sep, value = line.partition(":")
        if not sep:
            continue
        head = head.strip()
        for key, label in _EVIDENCE_FIELDS:
            if key not in found and head.startswith(label):
                found[key] = value.strip()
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
    draft = {"bottleneck": bottleneck, "measurement_summary": summary}
    fields = measurement_fields(summary)
    if fields is not None:
        draft["measurement_fields"] = fields
    return draft
