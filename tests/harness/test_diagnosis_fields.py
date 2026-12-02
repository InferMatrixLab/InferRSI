import json
import multiprocessing
import os
from pathlib import Path

import pytest

from inferrsi.harness.analyzer import diagnosis_draft, measurement_fields
from inferrsi.harness.analyzer.diagnosis_trace import read_step_results
from inferrsi.harness.manager import _diagnosis_trace as publication
from inferrsi.harness.manager._state import _locked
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


def test_campaign_trace_groups_retry_diagnoses_without_duplicating_rounds(tmp_path):
    archived = tmp_path / "diagnosis-traces" / "diagnosis-old.trace.json"
    archived.parent.mkdir()
    older = {"id": "diagnosis-old", "recorded_at": 10, "reference_epoch": 0,
             "trace_path": archived.relative_to(tmp_path).as_posix(), "bottleneck": "host"}
    current = {**older, "id": "diagnosis-new", "recorded_at": 20,
               "trace_path": "diagnosis.trace.json", "step_results": diagnosis_steps()}
    data = {"schema_version": 1, "diagnosis_id": older["id"], "reference_epoch": 0,
            "bottleneck": "host", "traceEvents": [
                {"name": s["step"],
                 "args": {"step": i, "status": s["status"], "result": s["result"]}}
                for i, s in enumerate(diagnosis_steps(), 1)]}
    archived.write_text(json.dumps(data), encoding="utf-8")
    old_attempt = {"kind": "round", "round_number": 1, "diagnosis_id": older["id"]}
    retry = {**old_attempt, "diagnosis_id": current["id"]}
    state = {"diagnoses": [older, {"id": "summary-only"}, current], "rounds": [],
             "attempts": [old_attempt]}
    output = tmp_path / "diagnosis.trace.json"
    publication.save_state(tmp_path, state, durable_write_json)
    first, = json.loads(output.read_bytes())["traceEvents"]
    assert len(first["traceEvents"]) == 7
    state["pending"] = retry
    publication.save_state(tmp_path, state, durable_write_json)
    state["attempts"].append(retry)
    publication.save_state(tmp_path, state, durable_write_json)
    trace, = json.loads(output.read_bytes())["traceEvents"]
    assert trace["round"] == 1
    assert [d["diagnosis_id"] for d in trace["diagnoses"]] == [older["id"], current["id"]]
    assert [e["pid"] for e in trace["traceEvents"]] == [1] * 7 + [2] * 7
    assert all(e["args"]["round"] == 1 for e in trace["traceEvents"])
    expected = {"1": output.relative_to(tmp_path).as_posix()}
    assert older["trace_paths"] == current["trace_paths"] == expected
    assert json.loads(archived.read_bytes()) == data


def _exit_at_state_commit(root, number, state_committed):
    def interrupted(path, value):
        if path.name != "state.json" or state_committed:
            durable_write_json(path, value)
        if path.name == "state.json":
            os._exit(73)

    publication.durable_write_json = interrupted
    with _locked(root):
        state = json.loads((root / "state.json").read_bytes())
        state["pending"] = {"kind": "round", "round_number": number, "diagnosis_id": "d1"}
        publication.save_state(root, state, durable_write_json)


@pytest.mark.parametrize("state_committed", [False, True])
@pytest.mark.parametrize("prior_rounds", [0, 1])
def test_interrupted_trace_publish_recovers_committed_state(
    tmp_path, state_committed, prior_rounds,
):
    diagnosis = {"id": "d1", "recorded_at": 10, "reference_epoch": None,
                 "trace_paths": {}, "step_results": diagnosis_steps(), "bottleneck": "host"}
    state = {"rounds": [{"kind": "round", "round_number": n, "diagnosis_id": "d1"}
                        for n in range(1, prior_rounds + 1)], "diagnoses": [diagnosis]}
    publication.save_state(tmp_path, state, durable_write_json)
    output = tmp_path / "diagnosis.trace.json"
    original = output.read_bytes() if prior_rounds else None
    number = prior_rounds + 1
    child = multiprocessing.get_context("spawn").Process(
        target=_exit_at_state_commit, args=(tmp_path, number, state_committed))
    child.start()
    try:
        child.join(timeout=20)
        assert child.exitcode == 73
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    assert (output.read_bytes() if output.exists() else None) == original
    marker = tmp_path / ".diagnosis.trace.pending"
    assert marker.is_file()
    with _locked(tmp_path):
        assert not marker.exists()
    count = prior_rounds + int(state_committed)
    assert output.exists() == bool(count)
    groups = json.loads(output.read_bytes())["traceEvents"] if count else []
    assert [g["round"] for g in groups] == list(range(1, count + 1))
    assert all(len(g["traceEvents"]) == 7 for g in groups)
    if original:
        assert groups[0] == json.loads(original)["traceEvents"][0]


@pytest.mark.parametrize("recovery", [False, True])
def test_older_exports_backfill_only_committed_rounds_in_numeric_order(tmp_path, recovery):
    diagnosis = {"id": "d1", "bottleneck": "host", "recorded_at": 10, "reference_epoch": None,
                 "step_results": diagnosis_steps(), "trace_paths": {
                     "2": "diagnosis-traces/round-002.trace.json",
                     "10": "diagnosis-traces/round-010.trace.json",
                 }}
    state = {"rounds": [{"kind": "round", "round_number": n, "diagnosis_id": "d1"}
                        for n in (10, 2)], "diagnoses": [diagnosis]}
    durable_write_json(tmp_path / "state.json", state)
    if recovery:
        durable_write_json(tmp_path / ".diagnosis.trace.pending", {
            "schema_version": 2, "diagnoses": [{"diagnosis_id": "d1", "rounds": [2, 3, 10]}],
        })
        publication.recover(tmp_path)
    else:
        publication.save_state(tmp_path, state, durable_write_json)
    path = tmp_path / "diagnosis.trace.json"
    assert list(tmp_path.rglob("*.trace.json")) == [path]
    assert [g["round"] for g in json.loads(path.read_bytes())["traceEvents"]] == [2, 10]
    committed = json.loads((tmp_path / "state.json").read_bytes())
    assert committed["diagnoses"][0]["trace_paths"] == {"2": path.name, "10": path.name}
    assert not list(tmp_path.glob("*.pending"))


def test_campaign_includes_rounds_without_steps_before_and_after_a_structured_round(tmp_path):
    state = {"rounds": [{"kind": "round", "candidate_id": "candidate-001"}],
             "diagnoses": [{"id": "summary-only"}]}
    path = tmp_path / "diagnosis.trace.json"
    publication.save_state(tmp_path, state, durable_write_json)
    assert not path.exists()
    state["diagnoses"].append({"id": "d2", "bottleneck": "host", "recorded_at": 10,
                               "reference_epoch": None, "step_results": diagnosis_steps()})
    second = {"kind": "round", "candidate_id": "candidate-002", "diagnosis_id": "d2"}
    state["pending"] = second
    publication.save_state(tmp_path, state, durable_write_json)
    state["rounds"].append(second)
    state["pending"] = {"kind": "round", "candidate_id": "candidate-003",
                        "diagnosis_id": "summary-only"}
    publication.save_state(tmp_path, state, durable_write_json)
    groups = json.loads(path.read_bytes())["traceEvents"]
    assert [(g["round"], len(g["traceEvents"])) for g in groups] == [(1, 0), (2, 7), (3, 0)]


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
