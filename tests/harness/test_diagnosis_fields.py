import json
from pathlib import Path

import pytest

from inferrsi.harness.analyzer import diagnosis_draft, measurement_fields
from inferrsi.harness.analyzer.diagnosis_trace import diagnosis_trace
from tests.fixtures.diagnosis import diagnosis_steps

_TEMPLATE = (
    "Metric and scope (unit, endpoints, useful work, quality): decode TPOT ms, C8\n"
    "Observed limiting dependency and competing explanation: tail waits on input\n"
    "Evidence (artifact, IDs, clock, query, result and missing events): trace.json\n"
    "Conditional upper bound and assumptions: at most 2 ms if removed\n"
    "One change, predicted local signal, target outcome and falsifier: raise budget\n"
    "Observed local/target/output/quality, attribution status and next action: pending\n"
)


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "status", "blank", "utf8", "size"])
def test_invalid_step_results_are_rejected(tmp_path, invalid):
    steps = diagnosis_steps()
    if invalid == "missing":
        steps.pop()
    elif invalid == "duplicate":
        steps[-1] = steps[0]
    elif invalid == "status":
        steps[3]["status"] = "estimated"
    elif invalid == "blank":
        steps[3]["result"] = " "
    raw = json.dumps(steps).encode()
    if invalid == "utf8":
        raw = b"\xff"
    elif invalid == "size":
        raw += b" " * 65536
    path = tmp_path / "steps.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="--step-results"):
        diagnosis_trace(path, {"recorded_at": 1.0})


def test_measurement_fields_parses_full_template():
    fields = measurement_fields(_TEMPLATE)
    assert fields is not None
    assert set(fields) == {
        "metric_and_scope",
        "limiting_dependency",
        "evidence",
        "upper_bound",
        "control",
        "outcome",
    }
    assert fields["metric_and_scope"] == "decode TPOT ms, C8"
    assert fields["outcome"] == "pending"


def test_measurement_fields_none_for_free_form():
    assert measurement_fields("just a prose note about a slow kernel") is None
    assert measurement_fields("Metric and scope: x\nEvidence: y") is None


@pytest.mark.parametrize(
    "summary",
    [
        "\n".join(line.partition(":")[0] + ":" for line in _TEMPLATE.splitlines()),
        _TEMPLATE.replace("trace.json", " \t "),
        _TEMPLATE.replace(
            "Evidence (artifact, IDs, clock, query, result and missing events)",
            "Evidence unrelated",
        ),
        _TEMPLATE.replace("(unit, endpoints, useful work, quality)", "(other hint)"),
        _TEMPLATE + "Observed local/target/output/quality, attribution status and next action: "
        "measured 12 ms\n",
        _TEMPLATE + "Evidence: updated-trace.json\n",
    ],
    ids=["empty-template", "one-blank-value", "wrong-prefix", "undocumented-hint",
         "conflicting-outcome", "conflicting-bare-label"],
)
def test_unstructured_diagnosis_keeps_only_the_raw_summary(tmp_path: Path, summary: str):
    evidence = tmp_path / "summary.txt"
    evidence.write_text(summary, encoding="utf-8")
    assert diagnosis_draft("decode tail", evidence) == {
        "bottleneck": "decode tail",
        "measurement_summary": summary.strip(),
    }


def test_identical_evidence_values_are_accepted():
    fields = measurement_fields(_TEMPLATE + "Evidence: trace.json\n")
    assert fields is not None
    assert fields["evidence"] == "trace.json"


def test_bare_labels_accept_explicit_pending():
    summary = _TEMPLATE.replace(" (unit, endpoints, useful work, quality)", "").replace(
        "Evidence (artifact, IDs, clock, query, result and missing events): trace.json",
        "Evidence: pending",
    )
    fields = measurement_fields(summary)
    assert fields is not None
    assert fields["metric_and_scope"] == "decode TPOT ms, C8"
    assert fields["evidence"] == fields["outcome"] == "pending"


def test_diagnosis_draft_attaches_fields_only_when_structured(tmp_path: Path):
    structured = tmp_path / "structured.txt"
    structured.write_text(_TEMPLATE, encoding="utf-8")
    draft = diagnosis_draft("decode tail input-bound", structured)
    assert draft["measurement_fields"]["limiting_dependency"] == "tail waits on input"

    freeform = tmp_path / "freeform.txt"
    freeform.write_text("slow decode, see trace", encoding="utf-8")
    draft = diagnosis_draft("decode slow", freeform)
    assert "measurement_fields" not in draft
