import json
from pathlib import Path

import pytest

from inferrsi.harness.analyzer import diagnosis_draft, measurement_fields
from inferrsi.harness.analyzer.diagnosis_trace import TRACE_PATH, campaign_trace, read_step_results
from inferrsi.harness.manager import _diagnosis_trace as publication
from inferrsi.harness.records.atomic_json import durable_write_json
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
        read_step_results(path)


def test_campaign_trace_preserves_v1_and_deduplicates_round_retries(tmp_path):
    archived = tmp_path / "diagnosis-traces" / "diagnosis-old.trace.json"
    archived.parent.mkdir()
    older = {"id": "diagnosis-old", "recorded_at": 10, "reference_epoch": 0,
             "trace_path": archived.relative_to(tmp_path).as_posix(), "bottleneck": "host"}
    current = {**older, "id": "diagnosis-new", "recorded_at": 20,
               "trace_path": TRACE_PATH, "step_results": diagnosis_steps()}
    data = {"schema_version": 1, "diagnosis_id": older["id"], "reference_epoch": 0,
            "bottleneck": "host", "traceEvents": [
                {"name": s["step"],
                 "args": {"step": i, "status": s["status"], "result": s["result"]}}
                for i, s in enumerate(diagnosis_steps(), 1)]}
    archived.write_text(json.dumps(data), encoding="utf-8")
    old_attempt = {"kind": "round", "round_number": 1, "diagnosis_id": older["id"]}
    retry = {**old_attempt, "diagnosis_id": current["id"]}
    state = {"diagnoses": [older, {"id": "summary-only"}, current], "rounds": [],
             "attempts": [old_attempt, retry], "pending": retry}
    trace = campaign_trace(tmp_path, state)
    assert [d["rounds"] for d in trace["diagnoses"]] == [[1], [1]]
    assert [e["pid"] for e in trace["traceEvents"]] == [1] * 7 + [2] * 7
    assert json.loads(archived.read_bytes()) == data


@pytest.mark.parametrize("state_committed", [False, True])
def test_interrupted_trace_publish_recovers_committed_state(tmp_path, monkeypatch, state_committed):
    diagnosis = {"id": "d1", "recorded_at": 10, "reference_epoch": None,
                 "trace_path": TRACE_PATH, "step_results": diagnosis_steps(), "bottleneck": "host"}
    state = {"rounds": [], "diagnoses": [diagnosis]}
    publication.save_state(tmp_path, state, durable_write_json)
    original = (tmp_path / TRACE_PATH).read_bytes()
    state["pending"] = {"kind": "round", "round_number": 1, "diagnosis_id": "d1"}
    with monkeypatch.context() as m:
        def interrupted(path, value):
            if path.name != "state.json" or state_committed:
                durable_write_json(path, value)
            if path.name == "state.json":
                raise OSError("interrupted")

        m.setattr(publication, "durable_write_json", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            publication.save_state(tmp_path, state, durable_write_json)
    assert (tmp_path / TRACE_PATH).read_bytes() == original
    publication.recover(tmp_path)
    trace = json.loads((tmp_path / TRACE_PATH).read_bytes())
    assert trace["diagnoses"][0]["rounds"] == ([1] if state_committed else [])
    assert len(trace["traceEvents"]) == 7
    assert not list(tmp_path.glob("*.pending"))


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
