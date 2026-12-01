from pathlib import Path

from inferrsi.harness.analyzer import diagnosis_draft, measurement_fields

_TEMPLATE = (
    "Metric and scope (unit, endpoints, useful work, quality): decode TPOT ms, C8\n"
    "Observed limiting dependency and competing explanation: tail waits on input\n"
    "Evidence (artifact, IDs, clock, query, result and missing events): trace.json\n"
    "Conditional upper bound and assumptions: at most 2 ms if removed\n"
    "One change, predicted local signal, target outcome and falsifier: raise budget\n"
    "Observed local/target/output/quality, attribution status and next action: pending\n"
)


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
    # A partial template is not treated as structured evidence.
    assert measurement_fields("Metric and scope: x\nEvidence: y") is None


def test_diagnosis_draft_attaches_fields_only_when_structured(tmp_path: Path):
    structured = tmp_path / "structured.txt"
    structured.write_text(_TEMPLATE, encoding="utf-8")
    draft = diagnosis_draft("decode tail input-bound", structured)
    assert draft["measurement_fields"]["limiting_dependency"] == "tail waits on input"

    freeform = tmp_path / "freeform.txt"
    freeform.write_text("slow decode, see trace", encoding="utf-8")
    draft = diagnosis_draft("decode slow", freeform)
    assert "measurement_fields" not in draft
