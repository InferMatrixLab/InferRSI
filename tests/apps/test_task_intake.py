"""intake/v1: spec validation, question selection, answers, conflicts and the campaign gate."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.apps import cli
from inferrsi.apps.cli import campaign_intake, task_intake
from inferrsi.apps.cli import intake_contract as intake
from inferrsi.apps.cli.arguments import parser as cli_parser
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.records.artifact_primitives import file_lock
from tests.apps.test_project_optimization import project, start_arguments  # noqa: F401
from tests.apps.test_staged_evaluation import configure as configure_stages
from tests.fixtures.campaign_intake import approved_start, write_start_record
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.service_reuse import campaign  # noqa: F401
from tests.fixtures.service_reuse import settings as service_settings
from tests.fixtures.target_review import calibrated_start

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "intake"
PERFORMANCE = FIXTURES / "performance"
COMPLETE = json.loads((PERFORMANCE / "complete.json").read_text(encoding="utf-8"))
PARTIAL = json.loads((PERFORMANCE / "partial.json").read_text(encoding="utf-8"))
ALL_VALUES = {**COMPLETE["fields"]["values"], **COMPLETE["acceptance"]["values"]}


def spec_for(task: str = "task-performance") -> dict:
    return task_intake.load_spec(task)


def build(paths: set[str] | None = None, *, task: str = "task-performance") -> dict:
    """A record built from the complete fixture, optionally restricted to ``paths``."""
    spec = spec_for(task)
    record = intake.new_record(task, record_id="intake-test")
    if task == "task-performance":
        chosen = {path: value for path, value in ALL_VALUES.items()
                  if paths is None or path in paths}
        stated = {path: value for path, value in chosen.items()
                  if path in COMPLETE["fields"]["values"]}
        accepted = {path: value for path, value in chosen.items()
                    if path in COMPLETE["acceptance"]["values"]}
        if stated:
            record = intake.set_fields(record, spec, stated, source="prompt")
        if accepted:
            accepted[intake.REFERENCE] = ALL_VALUES[intake.REFERENCE]
            record = intake.set_fields(record, spec, accepted, source="issue")
    return record


def ask(record: dict, spec: dict, frozen: dict | None = None) -> tuple[dict, dict]:
    """Evaluate and persist the open questions, as the CLI does."""
    view = intake.evaluate(record, spec, frozen=frozen)
    record = json.loads(json.dumps(record))
    record["open_questions"] = view["questions"]
    return record, view


def card_id(record, field):
    return next(q["id"] for q in record["open_questions"] if q["field"] == field)


def batch_paths(spec: dict, batch: int) -> set[str]:
    return {field["path"] for field in spec["fields"] if field.get("batch", 1) == batch}


def test_packaged_specs_validate_and_declare_their_targets():
    for task in ("task-performance", "task-day-0"):
        spec = spec_for(task)
        assert spec["task"] == task
        assert intake.validate_spec(spec) == []
        assert all(field["maps_to"] in intake.MAP_TARGETS for field in spec["fields"])


def test_new_sequential_intake_requires_explicit_guard_and_execution_protocol():
    spec = spec_for()
    record = build(set(ALL_VALUES) - {intake.COMPARISON})
    with pytest.raises(intake.IntakeError, match="reference_then_candidate, abba"):
        intake.set_fields(record, spec, {intake.COMPARISON: "service_reuse"}, source="prompt")
    record = intake.set_fields(record, spec, {intake.COMPARISON: "reference_then_candidate"},
                               source="prompt")
    record, view = ask(record, spec)
    guard_card = card_id(record, intake.REFERENCE_GUARD)
    assert view["task_brief"] is None
    assert intake.EXECUTION_PROTOCOL in {q["field"] for q in view["questions"]}
    with pytest.raises(intake.IntakeError, match="reason"):
        intake.answer(record, spec, question_id=guard_card,
                      value='{"disabled":true,"reason":" "}')
    policy = {"disabled": True, "reason": "Isolated test environment"}
    record = intake.answer(record, spec, question_id=guard_card, value=json.dumps(policy))
    for lifetime in ("task_protocol", "attempt"):
        configured = intake.set_fields(record, spec, {intake.EXECUTION_PROTOCOL: lifetime},
                                       source="prompt")
        view = intake.evaluate(configured, spec)
        if lifetime == "attempt":
            assert view["task_brief"] is None
            assert intake.SERVICE_LIFECYCLE in {q["field"] for q in view["questions"]}
        else:
            assert view["task_brief"]["conditions"][intake.REFERENCE_GUARD] == policy
            assert not view["complete"]


def test_day0_fields_stay_out_of_task_input_v1():
    spec = spec_for("task-day-0")
    assert all(field["maps_to"] == "day0-spec" for field in spec["fields"])


@pytest.mark.parametrize("choice", ["yes", "no"])
def test_profiling_card_records_user_choice_in_final_brief(choice):
    spec = spec_for()
    field = "protocol.profiling"
    record = build(set(ALL_VALUES) - {field})
    record, view = ask(record, spec)
    question, = view["questions"]
    assert question["field"] == field
    assert [option["value"] for option in question["options"]] == ["yes", "no"]
    assert view["allowed_next"] == ["read_only_preparation"]
    record = intake.answer(record, spec, question_id=question["id"], value=choice)
    view = intake.evaluate(record, spec)
    assert view["brief_review"] == "awaiting_confirmation"
    assert view["task_brief"]["conditions"][field] == choice


def approved_record():
    record, view = ask(build(), spec_for())
    return intake.answer(record, spec_for(), question_id=view["task_brief"]["id"], value="approve")


def test_complete_fields_require_separate_review_before_search():
    spec = spec_for()
    record, view = ask(build(), spec)
    assert view["brief_review"] == "awaiting_confirmation"
    brief = view["task_brief"]
    assert brief["performance_target"] == "p95_ttft <= 180 ms"
    assert brief["quality_gate"] == "token mismatches <= 0 tokens"
    assert brief["benchmark"] == ALL_VALUES["protocol.quality_benchmark"]
    assert brief["conditions"] == ALL_VALUES
    assert [q["id"] for q in view["questions"]] == [brief["id"]]
    assert not view["complete"] and view["needs_user_input"]
    assert view["allowed_next"] == ["read_only_preparation"]
    approved = intake.evaluate(approved_record(), spec)
    assert approved["complete"] and not approved["questions"]
    assert approved["brief_review"] == "approved"
    assert approved["allowed_next"] == ["read_only_preparation", "baseline_measurement",
                                       "candidate_search"]
    assert approved["execution"] == "not started"


def test_empty_record_asks_only_the_first_batch():
    spec = spec_for()
    view = intake.evaluate(intake.new_record("task-performance", record_id="intake-empty"), spec)
    asked = {question["field"] for question in view["questions"]}
    expected = batch_paths(spec, 1) - {"acceptance.min_improvement_pct"}
    assert asked == expected
    assert all(question["batch"] == 1 for question in view["questions"])
    assert view["complete"] is False


def test_second_batch_appears_once_the_first_is_settled():
    spec = spec_for()
    record = build(batch_paths(spec, 1))
    view = intake.evaluate(record, spec)
    asked = {question["field"] for question in view["questions"]}
    assert asked == batch_paths(spec, 2)
    assert all(question["batch"] == 2 for question in view["questions"])


def test_unknown_answer_blocks_its_stage_and_is_not_asked_again():
    spec = spec_for()
    record, view = ask(intake.new_record("task-performance", record_id="intake-unknown"), spec)
    question = next(item for item in view["questions"]
                    if item["field"] == "protocol.timing_boundary")
    record = intake.answer(record, spec, question_id=question["id"], unknown=True)
    view = intake.evaluate(record, spec)
    assert question["id"] not in {item["id"] for item in view["questions"]}
    baseline = next(item for item in view["blockers"]
                    if item["stage"] == "baseline_measurement")
    assert "protocol.timing_boundary" in {item["field"] for item in baseline["blocked_by"]}
    assert view["allowed_next"] == ["read_only_preparation"]
    assert record["fields"]["protocol.timing_boundary"] == {
        "value": None, "source": f"answer:{question['id']}",
        "status": "unknown", "asked": True,
    }


def test_stale_answer_after_a_dependency_change_is_rejected():
    spec = spec_for()
    record = build({"acceptance.metric_key", intake.REFERENCE})
    record, view = ask(record, spec)
    question = next(item for item in view["questions"]
                    if item["field"] == "acceptance.min_improvement_pct")
    changed = intake.set_fields(record, spec, {"acceptance.metric_key": "p99_ttft",
                                             intake.REFERENCE: ALL_VALUES[intake.REFERENCE]},
                                source="issue")
    with pytest.raises(intake.IntakeError) as error:
        intake.answer(changed, spec, question_id=question["id"], value=5)
    assert error.value.code == "stale_answer"


def test_duplicate_answer_is_rejected_once():
    spec = spec_for()
    record, view = ask(intake.new_record("task-performance", record_id="intake-dup"), spec)
    question = next(item for item in view["questions"]
                    if item["field"] == "acceptance.metric_key")
    record = intake.answer(record, spec, question_id=question["id"], value="p95_ttft")
    with pytest.raises(intake.IntakeError) as error:
        intake.answer(record, spec, question_id=question["id"], value="p95_ttft")
    assert error.value.code == "already_answered"


def test_acceptance_answer_from_a_card_stays_a_proposal():
    spec = spec_for()
    record, view = ask(intake.new_record("task-performance", record_id="intake-card"), spec)
    question = next(item for item in view["questions"]
                    if item["field"] == "acceptance.metric_key")
    record = intake.answer(record, spec, question_id=question["id"], value="p95_ttft")
    assert record["fields"]["acceptance.metric_key"]["status"] == "proposed"
    view = intake.evaluate(record, spec)
    search = next(item for item in view["blockers"] if item["stage"] == "candidate_search")
    assert "acceptance.metric_key" in {item["field"] for item in search["blocked_by"]}
    assert "candidate_search" not in view["allowed_next"]
    summary = intake.summary(record, spec)
    assert summary["proposed"]["acceptance.metric_key"] == "p95_ttft"


def test_acceptance_issue_confirms_a_previously_proposed_value():
    spec = spec_for()
    record = intake.new_record("task-performance", record_id="intake-upgrade")
    record = intake.set_fields(record, spec, {"acceptance.metric_key": "p95_ttft"},
                               source="prompt")
    assert record["fields"]["acceptance.metric_key"]["status"] == "proposed"
    record = intake.set_fields(record, spec, {intake.REFERENCE: "accepted issue"}, source="prompt")
    record = intake.set_fields(record, spec, {"acceptance.metric_key": "p95_ttft",
                                            intake.REFERENCE: "accepted issue"}, source="issue")
    assert record["fields"]["acceptance.metric_key"]["status"] == "confirmed"


def test_two_stated_values_become_a_question_with_both_options():
    spec = spec_for()
    record = intake.new_record("task-performance", record_id="intake-conflict")
    record = intake.set_fields(record, spec, {"acceptance.metric_key": "p95_ttft"},
                               source="prompt")
    record = intake.set_fields(record, spec, {"acceptance.metric_key": "p99_ttft"},
                               source="prompt")
    assert record["fields"]["acceptance.metric_key"]["status"] == "conflicting"
    record, view = ask(record, spec)
    question = view["questions"][0]
    assert question["field"] == "acceptance.metric_key"
    values = {option["value"] for option in question["options"]}
    assert values == {"p95_ttft", "p99_ttft"}


@pytest.mark.parametrize("selected", ["p95_ttft", "p99_ttft"])
def test_metric_conflict_card_then_matching_issue_confirmation(tmp_path, capsys, selected):
    path = tmp_path / "intake.json"
    record = ["--record", str(path), "--json"]
    metric = "acceptance.metric_key"
    reference = "selected acceptance issue"

    def call(*args):
        assert cli.main(["task", "intake", *args, *record]) == 0
        return json.loads(capsys.readouterr().out)

    call("evaluate", "--task", "task-performance", "--set", f"{intake.REFERENCE}={reference}",
         "--set", f"{metric}=p95_ttft")
    view = call("evaluate", "--set", f"{metric}=p99_ttft")
    card = view["questions"][0]
    assert card["field"] == metric
    assert {opt["value"] for opt in card["options"]} == {"p95_ttft", "p99_ttft"}
    assert call("evaluate", "--set", f"{metric}={selected}")["revision"] == view["revision"]
    chosen = call("answer", "--question", card["id"], "--value", selected)
    assert chosen["fields"][metric] == {"value": selected, "source": "answer:" + card["id"],
                                        "status": "proposed"}
    assert not any(q["field"] == metric for q in chosen["questions"])
    issue = call("evaluate", "--source", "issue", "--set", f"{metric}={selected}",
                 "--set", f"{intake.REFERENCE}={reference}")
    assert issue["fields"][metric] == {"value": selected, "source": "issue", "status": "confirmed"}
    assert not issue["complete"]


def test_mismatching_issue_reopens_an_explicit_card_choice():
    spec = spec_for()
    record = build({intake.REFERENCE})
    record, _ = ask(record, spec)
    key = "acceptance.metric_key"
    record = intake.answer(record, spec, question_id=card_id(record, key), value="p95_ttft")
    record = intake.set_fields(record, spec, {key: "p99_ttft", intake.REFERENCE:
                               ALL_VALUES[intake.REFERENCE]}, source="issue")
    view = intake.evaluate(record, spec)
    assert view["fields"][key]["status"] == "conflicting"
    assert {x["value"] for x in view["questions"][0]["options"]} == {"p95_ttft", "p99_ttft"}


def test_frozen_gate_mismatch_blocks_candidate_search():
    spec = spec_for()
    frozen = {"acceptance.metric_key": "p99_ttft"}
    view = intake.evaluate(build(), spec, frozen=frozen)
    assert view["complete"] is False
    assert [item["field"] for item in view["conflicts"]] == ["acceptance.metric_key"]
    search = next(item for item in view["blockers"] if item["stage"] == "candidate_search")
    assert "acceptance.metric_key" in {item["field"] for item in search["blocked_by"]}
    assert "candidate_search" not in view["allowed_next"]


def test_unknown_paths_are_rejected_by_the_record_check():
    spec = spec_for()
    record = build()
    record["fields"]["bogus.path"] = {"value": 1, "source": "prompt", "status": "confirmed"}
    with pytest.raises(intake.IntakeError) as error:
        intake.evaluate(record, spec)
    assert error.value.code == "invalid_record"


def test_non_finite_numbers_are_rejected():
    spec = spec_for()
    record = intake.new_record("task-performance", record_id="intake-nan")
    with pytest.raises(intake.IntakeError) as error:
        intake.set_fields(record, spec, {"acceptance.min_improvement_pct": "nan"},
                          source="issue")
    assert error.value.code == "invalid_value"


def test_cli_evaluate_matches_the_python_view_and_writes_only_the_record(tmp_path, capsys):
    record_path = tmp_path / "record.json"
    code = cli.main([
        "task", "intake", "evaluate", "--task", "task-performance",
        "--record", str(record_path), "--json",
    ])
    assert code == 0
    result = json.loads(capsys.readouterr().out)
    stored = json.loads(record_path.read_text(encoding="utf-8"))
    expected = intake.evaluate(stored, spec_for())
    for key in ("questions", "blockers", "conflicts", "allowed_next", "complete",
                "execution", "revision"):
        assert result[key] == expected[key]
    assert {path.name for path in tmp_path.iterdir()} == {"record.json", "record.json.lock"}


def test_cli_answer_then_summary(tmp_path, capsys):
    record_path = tmp_path / "record.json"
    assert cli.main([
        "task", "intake", "evaluate", "--task", "task-performance",
        "--record", str(record_path), "--set", "acceptance.metric_key=p95_ttft", "--json",
    ]) == 0
    view = json.loads(capsys.readouterr().out)
    question = next(item for item in view["questions"]
                    if item["field"] == "acceptance.metric_unit")
    assert cli.main([
        "task", "intake", "answer", "--record", str(record_path),
        "--question", question["id"], "--value", "ms", "--json",
    ]) == 0
    capsys.readouterr()
    assert cli.main(["task", "intake", "summary", "--record", str(record_path),
                     "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["proposed"]["acceptance.metric_unit"] == "ms"
    assert summary["execution"] == "not started"


def test_cli_stale_answer_exits_two(tmp_path, capsys):
    record_path = tmp_path / "record.json"
    assert cli.main([
        "task", "intake", "evaluate", "--task", "task-performance",
        "--record", str(record_path), "--set", "acceptance.metric_key=p95_ttft", "--json",
    ]) == 0
    view = json.loads(capsys.readouterr().out)
    question = next(item for item in view["questions"]
                    if item["field"] == "acceptance.min_improvement_pct")
    assert cli.main(["task", "intake", "evaluate", "--record", str(record_path),
                     "--set", "acceptance.metric_key=p99_ttft", "--json"]) == 0
    capsys.readouterr()
    assert cli.main(["task", "intake", "answer", "--record", str(record_path),
                     "--question", question["id"], "--value", "5", "--json"]) == 2
    error = json.loads(capsys.readouterr().out)
    assert error["error"] in ("stale_answer", "already_answered")


def test_frozen_values_read_the_gate_task_file():
    values = task_intake.frozen_values(PERFORMANCE / "frozen-gate.yaml")
    assert values["acceptance.metric_key"] == "p95_ttft"
    assert values["acceptance.min_improvement_pct"] == 10.0
    assert "acceptance.reference" not in values


def test_matching_frozen_gate_keeps_a_complete_record_complete():
    frozen = task_intake.frozen_values(PERFORMANCE / "frozen-gate.yaml")
    view = intake.evaluate(approved_record(), spec_for(), frozen=frozen)
    assert view["conflicts"] == [] and view["complete"] is True


@pytest.mark.parametrize("source", ["prompt", "task_file", "grilling_brief", "repo_inspection"])
def test_only_the_issue_or_frozen_record_confirms_an_acceptance_value(source):
    spec = spec_for()
    record = intake.new_record("task-performance", record_id="intake-source")
    record = intake.set_fields(record, spec, {"acceptance.metric_key": "p95_ttft"}, source=source)
    expected = "proposed" if source in ("prompt", "grilling_brief") else "assumed"
    assert record["fields"]["acceptance.metric_key"]["status"] == expected


def test_campaign_gate_blocks_until_complete(tmp_path):
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps(build(set(PARTIAL["fields"]["values"]))), encoding="utf-8")
    gate, _ = task_intake.campaign_gate(partial)
    assert gate["status"] == "blocked"
    assert gate["allowed_next"] == ["read_only_preparation"]
    complete = tmp_path / "complete.json"
    complete.write_text(json.dumps(approved_record()), encoding="utf-8")
    gate, gated = task_intake.campaign_gate(complete)
    assert gate["status"] == "ready"
    assert gate["complete"] is True
    assert gated == approved_record()


def test_campaign_start_refuses_an_incomplete_record_before_writing(project, tmp_path, capsys):  # noqa: F811
    record = tmp_path / "record.json"
    record.write_text(json.dumps(build(set(PARTIAL["fields"]["values"]))), encoding="utf-8")
    assert cli.main(start_arguments(project, extra=("--intake", str(record)))) == 2
    gate = json.loads(capsys.readouterr().out)
    assert gate["status"] == "blocked" and gate["execution"] == "not started"
    assert not project[3].exists()


@pytest.mark.parametrize("legacy_crlf", [False, True], ids=["current", "legacy-windows"])
def test_campaign_start_retains_the_record_it_gated(project, capsys, legacy_crlf):  # noqa: F811
    args = approved_start(start_arguments(project))
    record = Path(args[-1])
    approved = record.read_bytes()
    if legacy_crlf:
        approved = approved.replace(b"\n", b"\r\n")
        record.write_bytes(approved)
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    retained = (project[3] / "intake.json").read_bytes()
    assert result["intake"]["gate"] == "ready"
    digest = hashlib.sha256(retained).hexdigest()
    assert result["intake"]["sha256"] == digest
    assert b"\r\n" not in retained
    assert json.loads(retained) == json.loads(approved)
    assert record.read_bytes() == approved
    plan = json.loads((project[3] / "plan.json").read_bytes())
    assert plan["intake_receipt"] == f"plan/intake-{digest}.json"
    assert json.loads((project[3] / plan["intake_receipt"]).read_bytes()) == result["intake"]
    assert cli.main(["session", "status", "--directory", str(project[3])]) == 0


def test_campaign_start_without_a_record_is_blocked(project, capsys):  # noqa: F811
    assert cli.main(start_arguments(project)) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "missing_intake"
    assert not project[3].exists()


def test_day0_blocks_only_device_execution():
    spec = spec_for("task-day-0")
    view = intake.evaluate(intake.new_record("task-day-0", record_id="intake-day0"), spec)
    stages = {item["stage"] for item in view["blockers"]}
    assert stages == {"device_execution"}
    assert "device_execution" not in view["allowed_next"]
    record = intake.new_record("task-day-0", record_id="intake-day0")
    record = intake.set_fields(record, spec, {
        "day0.checkpoint": "checkpoints/model-v1",
        "day0.tokenizer_or_processor": "tokenizer-v1",
        "day0.target_engine_and_device": "engine x.y on device Z",
        "day0.first_scope": "text generation",
        "day0.reference_implementation": "reference wheel 1.0",
        "day0.replayable_inputs": "fixtures/day0-inputs",
        "day0.consistency_criteria": "top-1 token agreement >= 99%",
    }, source="prompt")
    view = intake.evaluate(record, spec)
    assert view["complete"] is True
    assert "device_execution" not in view["allowed_next"]


def test_partial_fixture_asks_only_the_remaining_first_batch():
    spec = spec_for()
    record = build(set(PARTIAL["fields"]["values"]))
    view = intake.evaluate(record, spec)
    asked = {question["field"] for question in view["questions"]}
    assert "optimization.objective" not in asked
    assert "protocol.timing_boundary" not in asked
    assert "acceptance.metric_key" in asked


def test_frozen_conflict_via_cli(tmp_path, capsys):
    record_path = tmp_path / "complete.json"
    record_path.write_text(json.dumps(build()), encoding="utf-8")
    assert cli.main([
        "task", "intake", "evaluate", "--record", str(record_path),
        "--frozen", str(PERFORMANCE / "frozen-mismatch.yaml"), "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["complete"] is False
    assert result["conflicts"][0]["field"] == "acceptance.metric_key"
    assert result["conflicts"][0]["frozen_value"] == "p99_ttft"


def test_self_written_gate_keeps_campaign_blocked(project, tmp_path, capsys):  # noqa: F811
    record_path = tmp_path / "record.json"
    gate_file = tmp_path / "gate.json"
    proposed = {**COMPLETE["acceptance"]["values"], intake.REFERENCE: str(gate_file)}
    gate_file.write_text(json.dumps({"schema_version": 1, "acceptance": {
        key.removeprefix("acceptance."): value for key, value in proposed.items()
    }}))
    cmd = ["task", "intake", "evaluate", "--record", str(record_path), "--json"]
    guesses = dict(COMPLETE["fields"]["values"])
    guesses.pop(intake.REFERENCE)
    for source, values, options in (
        ("workspace", guesses, ["--task", "task-performance"]),
        ("frozen_gate", proposed, ["--frozen", str(gate_file)]),
    ):
        args = []
        for key, value in values.items():
            args.extend(("--set", f"{key}={value}"))
        assert cli.main([*cmd, *options, "--source", source, *args]) == 0
        result = json.loads(capsys.readouterr().out)
    assert result["needs_user_input"] and not result["complete"]
    assert result["allowed_next"] == ["read_only_preparation"]
    questions = {q["field"]: q for q in result["questions"]}
    assert {"optimization.objective", "acceptance.metric_key", intake.REFERENCE} <= questions.keys()
    metric_option = questions["acceptance.metric_key"]["options"][0]
    assert metric_option["value"] == proposed["acceptance.metric_key"]
    assert result["fields"]["environment.backend"]["status"] == "confirmed"
    assert result["fields"]["optimization.objective"]["status"] == "assumed"
    assert result["fields"]["acceptance.metric_key"]["status"] == "assumed"
    assert cli.main([*cmd, "--set", f"{intake.REFERENCE}={gate_file}"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "user_answer_required"
    assert cli.main(start_arguments(project, extra=("--intake", str(record_path)))) == 2
    capsys.readouterr()
    assert not project[3].exists()

    record = json.loads(record_path.read_text())
    for field in record["fields"].values():
        field["status"] = "confirmed"
    record.update(complete=True, open_questions=[], allowed_next=["candidate_search"])
    record_path.write_text(json.dumps(record))
    assert task_intake.campaign_gate(record_path)[0]["status"] == "blocked"


def test_selected_gate_imports_only_its_values_and_changed_file_reopens_card(tmp_path, capsys):
    record = tmp_path / "record.json"
    gate = tmp_path / "gate.yaml"
    gate.write_bytes((PERFORMANCE / "frozen-gate.yaml").read_bytes())
    cmd = ["task", "intake", "evaluate", "--record", str(record), "--json"]
    assert cli.main([*cmd, "--task", "task-performance"]) == 0
    capsys.readouterr()
    reference_card = card_id(task_intake.read_record(record), intake.REFERENCE)
    answer = ["task", "intake", "answer", "--record", str(record), "--question",
              reference_card, "--value", str(gate), "--frozen", str(gate), "--json"]
    assert cli.main(answer) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["fields"]["acceptance.metric_key"]["status"] == "confirmed"
    assert view["fields"][intake.REFERENCE]["source"] == "answer:" + reference_card
    assert cli.main([*cmd, "--source", "frozen_gate", "--set",
                     "acceptance.min_improvement_pct=99"]) == 0
    assert json.loads(capsys.readouterr().out)["fields"]["acceptance.min_improvement_pct"][
        "value"] == 10

    gate.write_bytes((PERFORMANCE / "frozen-mismatch.yaml").read_bytes())
    assert cli.main([*cmd, "--frozen", str(gate)]) == 0
    view = json.loads(capsys.readouterr().out)
    assert any(q["field"] == intake.REFERENCE for q in view["questions"])
    assert view["fields"]["acceptance.metric_key"]["status"] == "assumed"
    assert task_intake.campaign_gate(record)[0]["status"] == "blocked"


@pytest.mark.parametrize("replace_gate", [False, True], ids=["approve", "revise"])
def test_fully_specified_request_still_needs_final_card(tmp_path, capsys, replace_gate):
    gate = tmp_path / "gate.yaml"
    shutil.copyfile(PERFORMANCE / "frozen-gate.yaml", gate)
    record = tmp_path / "record.json"
    values = {**COMPLETE["fields"]["values"], intake.REFERENCE: str(gate)}
    args = ["task", "intake", "evaluate", "--task", "task-performance", "--record",
            str(record), "--frozen", str(gate), "--json"]
    for key, value in values.items():
        args.extend(("--set", f"{key}={value}"))
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert not result["complete"] and result["needs_user_input"]
    assert result["brief_review"] == "awaiting_confirmation"
    assert task_intake.campaign_gate(record)[0]["status"] == "blocked"
    brief_id = result["task_brief"]["id"]
    answer = ["task", "intake", "answer", "--record", str(record), "--question", brief_id, "--json"]
    if replace_gate:
        replacement = tmp_path / "replacement.yaml"
        gate.rename(replacement)
        assert cli.main([*answer, "--value", "revise", "--frozen", str(replacement)]) == 0
        assert json.loads(capsys.readouterr().out)["brief_review"] == "changes_requested"
        assert cli.main(["task", "intake", "evaluate", "--record", str(record), "--json", "--set",
                         f"{intake.REFERENCE}={replacement}", "--frozen", str(replacement)]) == 0
        revised = json.loads(capsys.readouterr().out)
        assert revised["brief_review"] == "awaiting_confirmation"
        assert revised["task_brief"]["id"] != brief_id
        return
    assert cli.main([*answer, "--value", "approve"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    assert task_intake.campaign_gate(record)[0]["status"] == "ready"


def test_user_can_replace_suggested_goal_and_settle_a_conflict():
    spec = spec_for()
    record = intake.new_record("task-performance", record_id="intake-suggested")
    record = intake.set_fields(record, spec, {"optimization.objective": "throughput"},
                               source="repo_inspection")
    record, _ = ask(record, spec)
    record = intake.answer(record, spec, question_id=card_id(record, "optimization.objective"),
                           value="latency")
    assert record["fields"]["optimization.objective"]["value"] == "latency"
    assert record["fields"]["optimization.objective"]["status"] == "confirmed"
    record = intake.set_fields(record, spec, {"optimization.objective": "memory"}, source="prompt")
    record, view = ask(record, spec)
    assert view["questions"][0]["field"] == "optimization.objective"
    record = intake.answer(record, spec, question_id=card_id(record, "optimization.objective"),
                           value="latency")
    assert record["fields"]["optimization.objective"]["status"] == "confirmed"

@pytest.mark.parametrize("path", ["protocol.target_value", "protocol.quality_limit",
                                  "protocol.quality_benchmark", "protocol.quality_unit"])
def test_numeric_targets_and_benchmark_require_user_selection(path):
    spec = spec_for()
    record = build(set(ALL_VALUES) - {path})
    record = intake.set_fields(record, spec, {path: ALL_VALUES[path]}, source="repo_inspection")
    view = intake.evaluate(record, spec)
    assert [q["field"] for q in view["questions"]] == [path]
    assert view["task_brief"] is None
    assert view["allowed_next"] == ["read_only_preparation"]


def test_brief_answer_must_match_the_current_issued_revision():
    spec = spec_for()
    original = build()
    original["fields"]["protocol.target_value"]["value"] = 12
    record, view = ask(original, spec)
    review = view["task_brief"]["id"]
    with pytest.raises(intake.IntakeError):
        intake.answer(build(), spec, question_id=review, value="approve")
    with pytest.raises(intake.IntakeError):
        intake.answer(record, spec, question_id=review, value="yes by default")
    changed = intake.set_fields(record, spec, {"protocol.target_kind": "relative_improvement_pct"},
                                source="prompt")
    with pytest.raises(intake.IntakeError):
        intake.answer(changed, spec, question_id=review, value="approve")
    changed, _ = ask(changed, spec)
    changed = intake.answer(changed, spec, question_id=card_id(changed, "protocol.target_kind"),
                            value="relative_improvement_pct")
    changed, next_view = ask(changed, spec)
    assert "12%" in next_view["task_brief"]["performance_target"]
    assert next_view["task_brief"]["id"] != review
    assert next_view["brief_review"] == "awaiting_confirmation"
    assert intake.answer(changed, spec, question_id=next_view["task_brief"]["id"],
                         value="approve")["brief_decision"]["value"] == "approve"


@pytest.mark.parametrize("reply", [{"value": "revise"}, {"unknown": True}])
def test_returned_brief_waits_for_edits_then_requires_new_review(reply):
    spec = spec_for()
    record, view = ask(build(), spec)
    record = intake.answer(record, spec, question_id=view["task_brief"]["id"], **reply)
    view = intake.evaluate(record, spec)
    assert not view["complete"] and not view["questions"]
    assert view["brief_review"] == "changes_requested"
    with pytest.raises(intake.IntakeError):
        intake.answer(record, spec, question_id=view["task_brief"]["id"], value="approve")
    edited = intake.set_fields(record, spec, {"protocol.quality_limit": 2}, source="prompt")
    edited, _ = ask(edited, spec)
    edited = intake.answer(edited, spec, question_id=card_id(edited, "protocol.quality_limit"),
                          value=2)
    assert intake.evaluate(edited, spec)["brief_review"] == "awaiting_confirmation"


def test_campaign_checks_live_gate_and_exact_brief(project, tmp_path, capsys):  # noqa: F811
    gate = tmp_path / "gate.yaml"
    gate.write_bytes((PERFORMANCE / "frozen-gate.yaml").read_bytes())
    path = tmp_path / "record.json"
    args = ["task", "intake", "evaluate", "--task", "task-performance", "--record",
            str(path), "--frozen", str(gate), "--json"]
    for key, value in (COMPLETE["fields"]["values"] | {intake.REFERENCE: str(gate)}).items():
        args.extend(("--set", f"{key}={value}"))
    assert cli.main(args) == 0
    brief = json.loads(capsys.readouterr().out)["task_brief"]
    assert cli.main(start_arguments(project, extra=("--intake", str(path)))) == 2
    assert json.loads(capsys.readouterr().out)["brief_review"] == "awaiting_confirmation"
    assert not project[3].exists()
    assert cli.main(["task", "intake", "answer", "--record", str(path), "--question",
                     brief["id"], "--value", "approve", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    gate.write_bytes((PERFORMANCE / "frozen-mismatch.yaml").read_bytes())
    assert cli.main(start_arguments(project, extra=("--intake", str(path)))) == 2
    assert json.loads(capsys.readouterr().out)["brief_review"] == "collecting_inputs"
    assert not project[3].exists()


@pytest.mark.parametrize("change", [
    "pending_answer", "during_answer", "approved_launch", "during_staging", "legacy_snapshot",
])
def test_campaign_binds_the_exact_frozen_gate(project, tmp_path, capsys, monkeypatch, change):  # noqa: F811
    gate = tmp_path / "gate.yaml"
    invocation = start_arguments(project)
    seed = write_start_record(invocation, overrides={intake.REFERENCE: str(gate)})
    fields = {key: entry["value"] for key, entry in task_intake.read_record(seed)["fields"].items()}
    gate_document = {
        "schema_version": 1,
        "optimization": {"model": fields["optimization.model"]},
        "acceptance": {key.removeprefix(intake.ACCEPTANCE): value
                       for key, value in fields.items() if key.startswith(intake.ACCEPTANCE)},
    }
    gate.write_text(json.dumps(gate_document), encoding="utf-8")
    original_digest = hashlib.sha256(gate.read_bytes()).hexdigest()
    original_values = task_intake.frozen_values(gate)

    path = tmp_path / "record.json"
    evaluate = ["task", "intake", "evaluate", "--record", str(path), "--json"]
    answer = ["task", "intake", "answer", "--record", str(path), "--json"]
    invocation.extend(("--intake", str(path)))
    stated = [arg for key, value in fields.items() for arg in ("--set", f"{key}={value}")]

    def call(args, expected=0):
        assert cli.main(args) == expected
        return json.loads(capsys.readouterr().out)

    call([*evaluate, "--task", "task-performance", "--frozen", str(gate), *stated])
    prepared = call([*invocation, "--prepare-intake"])
    brief = prepared["task_brief"]
    assert brief["frozen_gate_sha256"] == original_digest
    original_answer = [*answer, "--question", brief["id"], "--value", "approve"]
    pending = change in ("pending_answer", "during_answer")
    if not pending:
        assert call(original_answer)["complete"]
        assert call([*invocation, "--prepare-intake"])["brief_review"] == "approved"

    def change_gate():
        gate_document["optimization"]["model"] = "replacement-model"
        gate.write_text(json.dumps(gate_document), encoding="utf-8")
        assert task_intake.frozen_values(gate) == original_values

    def change_before(operation):
        def run(*args, **kwargs):
            change_gate()
            return operation(*args, **kwargs)

        return run

    if change == "legacy_snapshot":
        record = task_intake.read_record(path)
        del record["selected_gate"]["sha256"]
        task_intake.write_record(path, record)
    elif change in ("pending_answer", "approved_launch"):
        change_gate()

    with monkeypatch.context() as during_command:
        if change == "during_answer":
            during_command.setattr(intake, "answer", change_before(intake.answer))
        if change == "during_staging":
            during_command.setattr(campaign_intake, "_conflicts", change_before(
                campaign_intake._conflicts))
        if pending:
            saved = path.read_bytes()
            assert call(original_answer, expected=2)["error"] == "stale_answer"
            assert path.read_bytes() == saved
        blocked = call(invocation, expected=2)
    assert blocked["allowed_next"] == ["read_only_preparation"]
    assert not project[3].exists()

    call(evaluate)
    reference_question = card_id(task_intake.read_record(path), intake.REFERENCE)
    call([*answer, "--question", reference_question, "--value", str(gate), "--frozen", str(gate)])
    revised = call([*invocation, "--prepare-intake"])["task_brief"]
    assert revised["id"] != brief["id"]
    assert revised["frozen_gate_sha256"] == hashlib.sha256(gate.read_bytes()).hexdigest()
    assert call([*answer, "--question", revised["id"], "--value", "approve"])["complete"]
    started = call(invocation)
    retained = project[3] / "intake.json"
    assert started["intake"]["brief_id"] == revised["id"]
    assert started["intake"]["sha256"] == hashlib.sha256(retained.read_bytes()).hexdigest()
    assert task_intake.read_record(retained)["selected_gate"]["sha256"] == revised[
        "frozen_gate_sha256"]


def test_old_or_modified_record_cannot_reuse_a_cached_approval(tmp_path):
    path = tmp_path / "record.json"
    record = approved_record()
    record["fields"]["environment.rounds"]["value"] += 1
    path.write_text(json.dumps(record))
    assert task_intake.campaign_gate(path)[0]["brief_review"] == "awaiting_confirmation"
    record.pop("brief_decision")
    del record["fields"]["protocol.target_value"]
    record["complete"] = True
    path.write_text(json.dumps(record))
    assert task_intake.campaign_gate(path)[0]["brief_review"] == "collecting_inputs"


def test_brief_displays_the_full_precision_of_both_thresholds():
    record = build()
    for path in ("protocol.target_value", "protocol.quality_limit"):
        record["fields"][path]["value"] = 0.123456789
    brief = intake.evaluate(record, spec_for())["task_brief"]
    assert brief["performance_target"] == "p95_ttft <= 0.123456789 ms"
    assert brief["quality_gate"] == "token mismatches <= 0.123456789 tokens"


def test_user_can_choose_a_different_gate_after_returning_the_brief(tmp_path, capsys):
    path = tmp_path / "intake.json"
    record, view = ask(build(), spec_for())
    path.write_text(json.dumps(record))
    assert cli.main(["task", "intake", "answer", "--record", str(path), "--question",
                     view["task_brief"]["id"], "--value", "revise", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["brief_review"] == "changes_requested"
    gate = PERFORMANCE / "frozen-mismatch.yaml"
    assert cli.main(["task", "intake", "evaluate", "--record", str(path), "--set",
                     f"{intake.REFERENCE}={gate}", "--frozen", str(gate), "--json"]) == 0
    updated = json.loads(capsys.readouterr().out)
    assert updated["fields"]["acceptance.metric_key"]["value"] == "p99_ttft"
    assert updated["fields"]["acceptance.metric_key"]["source"] == "frozen_gate"
    assert updated["brief_review"] == "awaiting_confirmation"
    assert updated["task_brief"]["id"] != view["task_brief"]["id"]

@pytest.mark.parametrize(("key", "invalid", "valid"), [
    ("environment.repetitions", 0, 1),
    ("environment.rounds", -1, 1),
    ("environment.max_minutes", -5, 0.5),
    ("environment.max_minutes", 10081, 10080),
    ("acceptance.min_improvement_pct", -1, 0),
])
def test_execution_bounds_apply_to_set_and_open_card(tmp_path, capsys, key, invalid, valid):
    path = tmp_path / "intake.json"
    record = ["--record", str(path), "--json"]
    path.write_text(json.dumps(build(set(ALL_VALUES) - {key})))
    assert cli.main(["task", "intake", "evaluate", *record]) == 0
    view = json.loads(capsys.readouterr().out)
    question = next(q for q in view["questions"] if q["field"] == key)
    unchanged = path.read_bytes()
    for cmd in (["evaluate", "--set", f"{key}={invalid}"],
                ["answer", "--question", question["id"], "--value", str(invalid)]):
        assert cli.main(["task", "intake", *cmd, *record]) == 2
        error = json.loads(capsys.readouterr().out)
        assert error["error"] == "invalid_value" and key in error["message"]
        assert path.read_bytes() == unchanged
    assert cli.main(["task", "intake", "answer", "--question", question["id"],
                     "--value", str(valid), *record]) == 0
    assert json.loads(capsys.readouterr().out)["fields"][key]["value"] == valid


def test_loaded_approved_record_reopens_unusable_execution_values(project, tmp_path, capsys):  # noqa: F811
    path = tmp_path / "intake.json"
    record = approved_record()
    invalid = {"environment.repetitions": 0, "environment.rounds": -1,
               "environment.max_minutes": -5}
    for key, value in invalid.items():
        record["fields"][key]["value"] = value
    record["complete"] = True
    path.write_text(json.dumps(record))
    assert cli.main(start_arguments(project, extra=("--intake", str(path)))) == 2
    gate = json.loads(capsys.readouterr().out)
    assert gate["status"] == "blocked" and gate["task_brief"] is None
    assert gate["allowed_next"] == ["read_only_preparation"]
    assert not project[3].exists()

    cmd = ["task", "intake", "evaluate", "--record", str(path), "--json"]
    assert cli.main(cmd) == 0
    reopened = json.loads(capsys.readouterr().out)
    assert all(reopened["fields"][key]["status"] == "unknown" for key in invalid)
    assert "brief_decision" not in json.loads(path.read_text())
    assert reopened["revision"] > record["revision"]
    for key in ("environment.repetitions", "environment.max_minutes", "environment.rounds"):
        token = card_id(task_intake.read_record(path), key)
        assert cli.main(["task", "intake", "answer", "--record", str(path), "--json",
                         "--question", token, "--value", "1"]) == 0
        view = json.loads(capsys.readouterr().out)
    assert view["brief_review"] == "awaiting_confirmation"
    assert not view["complete"]


@pytest.mark.parametrize(("field", "kind", "bad", "replacement"), [
    ("environment.repetitions", "integer", 0, "1"),
    ("environment.rounds", "integer", -1, "2"),
    ("environment.max_minutes", "number", -5, "0.5"),
])
def test_packaged_launch_limit_reopens_on_read(tmp_path, capsys, field, kind, bad, replacement):
    spec = task_intake.load_spec("task-performance")
    definition = next(item for item in spec["fields"] if item["path"] == field)
    assert (definition["maps_to"], definition["type"]) == ("task-input/v1", kind)
    path = tmp_path / "previously-approved.json"
    args = ["--record", str(path), "--json"]
    record = approved_record()
    record["fields"][field]["value"] = bad
    task_intake.write_record(path, record)

    assert cli.main(["task", "intake", "evaluate", *args]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["task_brief"] is None
    assert response["allowed_next"] == ["read_only_preparation"]
    question = next(q for q in response["questions"] if q["field"] == field)
    assert "brief_decision" not in task_intake.read_record(path)
    assert cli.main(["task", "intake", "answer", *args, "--question", question["id"],
                     "--value", replacement]) == 0
    corrected = json.loads(capsys.readouterr().out)
    assert corrected["brief_review"] == "awaiting_confirmation"
    assert corrected["fields"][field]["value"] == float(replacement)


@pytest.mark.parametrize("placeholder", ["", "  ", "UnKnown", "UNSPECIFIED", " n/a "])
def test_approved_intake_rejects_placeholder_quality_unit(project, capsys, placeholder):  # noqa: F811
    command = approved_start(start_arguments(project))
    path = Path(command[-1])
    field = "protocol.quality_unit"
    saved = task_intake.read_record(path)
    saved["fields"][field]["value"] = placeholder
    task_intake.write_record(path, saved)

    assert cli.main(command) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["task_brief"] is None
    assert not project[3].exists()

    base = ["task", "intake"]
    record_args = ["--record", str(path), "--json"]
    assert cli.main([*base, "evaluate", *record_args]) == 0
    response = json.loads(capsys.readouterr().out)
    question = next(item["id"] for item in response["questions"] if item["field"] == field)
    answer = [*base, "answer", *record_args, "--question", question, "--value"]
    previous = path.read_bytes()
    assert cli.main([*answer, placeholder]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_value"
    assert previous == path.read_bytes()

    assert cli.main([*answer, "%"]) == 0
    corrected = json.loads(capsys.readouterr().out)
    assert corrected["brief_review"] == "awaiting_confirmation"
    assert corrected["fields"][field]["value"] == "%"


@pytest.mark.parametrize(("flag", "value", "reason"), [
    ("--metric-unit", "other", "launch_conflict"),
    ("--measure-command", "{python} {protocol}/different.py {result}", "launch_conflict"),
    ("--rounds", "2", "launch_conflict"),
    ("--quality-key", "different", "launch_changed"),
    ("--quality-benchmark", "wrong-corpus", "launch_conflict"),
    ("--warmups", "7", "launch_changed"),
])
def test_changed_launch_never_creates_campaign(project, capsys, flag, value, reason):  # noqa: F811
    args = approved_start(start_arguments(project))
    assert cli.main(calibrated_start([*args, flag, value])) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == reason
    assert not project[3].exists()


def test_preparation_invalidates_only_changed_brief(project, capsys):  # noqa: F811
    args = approved_start(start_arguments(project))
    record = Path(args[-1])
    approved = json.loads(record.read_bytes())["brief_decision"]
    assert cli.main([*args, "--prepare-intake"]) == 0
    unchanged = json.loads(capsys.readouterr().out)
    assert unchanged["brief_review"] == "approved"
    assert json.loads(record.read_bytes())["brief_decision"] == approved
    assert cli.main(calibrated_start([*args, "--warmups", "2", "--prepare-intake"])) == 0
    revised = json.loads(capsys.readouterr().out)
    assert revised["brief_review"] == "awaiting_confirmation"
    assert revised["task_brief"]["id"] != unchanged["task_brief"]["id"]
    assert cli.main([*args, "--warmups", "2"]) == 2
    assert not project[3].exists()


@pytest.mark.parametrize("exploratory", [False, True])
def test_ci_policy_approves_only_the_reviewed_launch(
    project, tmp_path, capsys, exploratory,  # noqa: F811
):
    def start_with_review(arguments):
        return arguments if exploratory else calibrated_start(arguments)

    if exploratory:
        guard = tmp_path / "guard.json"
        guard.write_text('{"max_age_seconds": 600}')
        start = start_arguments(project, comparison=None, extra=(
            "--reference-guard", str(guard), "--device-scope", "single CPU",
            "--min-improvement-pct", "0", "--exploratory-target",
        ))
        review_index = start.index("--target-review")
        del start[review_index:review_index + 2]
    else:
        start = start_arguments(project)
    record = write_start_record(start)
    command = [*start, "--intake", str(record)]
    assert cli.main([*command, "--prepare-intake"]) == 0
    prepared = json.loads(capsys.readouterr().out)
    policy = tmp_path / "ci-policy.json"
    rule = {
        "enabled": True, "expires_at": None if exploratory else "2099-01-01T00:00:00Z",
        "launch_sha256": prepared["ci_launch_sha256"],
    }
    policy_data = {"schema_version": 1, "rules": {
        "cpu": rule, "revoked": {**rule, "enabled": False},
        "expired": {**rule, "expires_at": "2000-01-01T00:00:00Z"},
        "no-expiry-field": {key: value for key, value in rule.items() if key != "expires_at"},
    }}
    policy.write_text(json.dumps(policy_data))
    ci_args = ["--ci-policy", str(policy), "--ci-rule", "cpu"]

    for denied_rule in ("revoked", "expired", "missing", "no-expiry-field"):
        assert cli.main([*command, *ci_args[:-1], denied_rule]) == 2
        assert json.loads(capsys.readouterr().out)["reason"] == "ci_policy_denied"
        assert not project[3].exists()

    assert cli.main(start_with_review([*command, *ci_args, "--quality-key", "different"])) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "ci_policy_denied"
    assert not project[3].exists()
    command = start_with_review(command)
    assert cli.main(command) == 2
    capsys.readouterr()

    assert cli.main([*command, *ci_args]) == 0
    saved = task_intake.read_record(project[3] / "intake.json")
    assert saved["ci_authorization"]["rule"] == "cpu"
    assert saved["ci_authorization"]["launch_sha256"] == rule["launch_sha256"]
    assert saved["ci_authorization"]["expires_at"] == rule["expires_at"]
    assert "brief_decision" not in task_intake.read_record(record)


@pytest.mark.parametrize("branch", ["main", "baseline/example"])
def test_rolling_ci_policy_freezes_two_upstream_revisions(project, tmp_path, capsys, branch):  # noqa: F811
    repo, protocol, _, campaign_dir = project
    repository = "https://example.invalid/upstream/omni.git"
    _git_fixture(repo, "init", "-q")
    _git_fixture(repo, "remote", "add", "origin", repository)
    runner = protocol / "upstream-omni"
    runner.mkdir()
    cases = runner / "cases.json"
    cases.write_text('{"scenario": "fixed"}', encoding="utf-8")
    guard = tmp_path / "guard.json"
    guard.write_text('{"max_age_seconds": 600}', encoding="utf-8")
    policy = tmp_path / "ci-policy.json"
    authorization = ["--ci-policy", str(policy), "--ci-rule", "rolling"]
    receipts = []

    for version in (1, 2):
        (repo / "config.json").write_text(json.dumps({"metric": version}), encoding="utf-8")
        (repo / "runner.py").write_text(f"version = {version}\n", encoding="utf-8")
        _git_fixture(repo, "add", ".")
        _git_fixture(repo, "commit", "-qm", f"Upstream version {version}")
        revision = _git_fixture(repo, "rev-parse", "HEAD")
        _git_fixture(repo, "update-ref", f"refs/remotes/origin/{branch}", revision)
        shutil.copyfile(repo / "runner.py", runner / "runner.py")
        command = start_arguments(project, comparison=None, extra=(
            "--reference-guard", str(guard), "--device-scope", "single CPU",
            "--min-improvement-pct", "0", "--exploratory-target",
        ))
        index = command.index("--target-review")
        del command[index:index + 2]
        record = write_start_record(command, overrides={"acceptance.baseline_revision": revision})
        command.extend(["--intake", str(record)])
        assert cli.main([*command, "--prepare-intake"]) == 0
        prepared = json.loads(capsys.readouterr().out)
        if not policy.exists():
            policy.write_text(json.dumps({"schema_version": 1, "rules": {"rolling": {
                "enabled": True, "expires_at": None, "upstream_repository": repository,
                **({"upstream_ref": f"refs/heads/{branch}"} if branch != "main" else {}),
                "launch_scope_sha256": prepared["ci_launch_scope_sha256"],
            }}}), encoding="utf-8")
        assert cli.main([*command, *authorization]) == 0
        saved = task_intake.read_record(campaign_dir / "intake.json")
        receipts.append(saved["ci_authorization"])
        assert receipts[-1]["upstream_ref"] == f"refs/heads/{branch}"
        assert receipts[-1]["upstream_revision"] == revision
        campaign_dir.rename(tmp_path / f"campaign-{version}")
        capsys.readouterr()

    if branch != "main":
        original = policy.read_text(encoding="utf-8")
        for invalid in ("refs/tags/example", "refs/heads/a..b"):
            policy.write_text(original.replace(f"refs/heads/{branch}", invalid), encoding="utf-8")
            assert cli.main([*command, *authorization]) == 2
            assert json.loads(capsys.readouterr().out)["reason"] == "ci_policy_denied"
        policy.write_text(original, encoding="utf-8")
    assert receipts[0]["launch_scope_sha256"] == receipts[1]["launch_scope_sha256"]
    assert receipts[0]["launch_sha256"] != receipts[1]["launch_sha256"]
    _git_fixture(repo, "update-ref", f"refs/remotes/origin/{branch}", "HEAD^")
    assert cli.main([*command, *authorization]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "ci_policy_denied"
    _git_fixture(repo, "update-ref", f"refs/remotes/origin/{branch}", "HEAD")
    (runner / "runner.py").write_text("modified outside upstream checkout", encoding="utf-8")
    assert cli.main([*command, *authorization]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "ci_policy_denied"
    shutil.copyfile(repo / "runner.py", runner / "runner.py")
    cases.write_text('{"scenario": "changed"}', encoding="utf-8")
    assert cli.main([*command, *authorization]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "ci_policy_denied"
    assert not campaign_dir.exists()

    pinned = receipts[0]["upstream_revision"]
    _git_fixture(repo, "checkout", "--quiet", "--detach", pinned)
    assert _git_fixture(repo, "rev-parse", f"refs/remotes/origin/{branch}") != pinned
    shutil.copyfile(repo / "runner.py", runner / "runner.py")
    cases.write_text('{"scenario": "fixed"}', encoding="utf-8")
    write_start_record(command, overrides={"acceptance.baseline_revision": pinned})
    assert cli.main([*command, *authorization]) == 0
    saved = task_intake.read_record(campaign_dir / "intake.json")
    assert saved["ci_authorization"] == receipts[0]


@pytest.mark.parametrize("guard", [
    {"max_rounds_without_refresh": 2}, {"disabled": True, "reason": "Isolated CPU fixture"},
])
def test_sequential_launch_uses_exact_guard_from_approved_brief(
    project, tmp_path, capsys, guard,  # noqa: F811
):
    guard_path = tmp_path / "guard.json"
    guard_path.write_text(json.dumps(guard))
    start = start_arguments(project, comparison=None, extra=("--reference-guard", str(guard_path)))
    record = write_start_record(start)
    arguments = [*start, "--intake", str(record)]
    assert cli.main([*arguments, "--prepare-intake"]) == 0
    brief = json.loads(capsys.readouterr().out)["task_brief"]
    assert brief["conditions"][intake.REFERENCE_GUARD] == guard
    assert brief["campaign_launch"]["comparison"]["reference_guard"] == guard
    assert cli.main(arguments) == 2
    assert json.loads(capsys.readouterr().out)["brief_review"] == "awaiting_confirmation"
    assert not project[3].exists()

    assert cli.main(["task", "intake", "answer", "--record", str(record), "--question",
                     brief["id"], "--value", "approve", "--json"]) == 0
    capsys.readouterr()
    different = ({"max_rounds_without_refresh": 3} if guard.get("disabled") else
                 {"disabled": True, "reason": "Unapproved disable"})
    guard_path.write_text(json.dumps(different))
    assert cli.main(arguments) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["reason"] == "launch_conflict"
    assert [item["field"] for item in blocked["conflicts"]] == [intake.REFERENCE_GUARD]
    assert not project[3].exists()

    guard_path.write_text(json.dumps(guard))
    assert cli.main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "needs_baseline"
    plan = json.loads((project[3] / "plan.json").read_text())
    assert plan["schema_version"] == 4 and plan["comparison"]["reference_guard"] == guard


@pytest.mark.parametrize("collector", ["initial", "formal", "absent"])
def test_managed_profiling_must_match_the_answer(campaign, capsys, collector):  # noqa: F811
    if collector == "formal":
        configure_stages(campaign)
    config = json.loads(campaign["config"].read_text())
    if collector != "initial":
        profile = config["commands"].pop("profile")
        campaign["config"].write_text(json.dumps(config))
        if collector == "formal":
            formal = campaign["config"].parent / "protocol/formal.json"
            stage = json.loads(formal.read_text())
            stage["commands"]["profile"] = profile
            formal.write_text(json.dumps(stage))
    answer = "yes" if collector == "absent" else "no"
    arguments = calibrated_start(campaign["start"])
    record = write_start_record(arguments, overrides={"protocol.profiling": answer})
    assert cli.main([*arguments, "--intake", str(record), "--prepare-intake"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["conflicts"] == [{
        "field": "protocol.profiling", "approved": answer,
        "actual": "no" if collector == "absent" else "yes",
    }]
    assert not campaign["root"].exists()


@pytest.mark.parametrize("legacy_flag", [False, True])
def test_managed_intake_binds_service_lifecycle_and_guard(campaign, capsys, legacy_flag):  # noqa: F811
    arguments = list(campaign["start"])
    if not legacy_flag:
        option = arguments.index("--evaluation-mode")
        del arguments[option:option + 2]
    config = json.loads(campaign["config"].read_text())
    guard = {"max_rounds_without_refresh": 3}
    config["reference_guard"] = guard
    campaign["config"].write_text(json.dumps(config))
    launch = approved_start(arguments)
    gate, _ = task_intake.campaign_gate(Path(launch[-1]))
    conditions = gate["task_brief"]["conditions"]
    assert conditions[intake.COMPARISON] == "reference_then_candidate"
    assert conditions[intake.EXECUTION_PROTOCOL] == "attempt"
    assert conditions[intake.REFERENCE_GUARD] == guard
    assert conditions[intake.SERVICE_LIFECYCLE] == "fixture owned process"
    invalid = {**config, "reference_guard": {"max_rounds_without_refresh": 0}}
    campaign["config"].write_text(json.dumps(invalid))
    with pytest.raises(SystemExit) as error:
        cli.main(launch)
    assert error.value.code == 2
    assert "must be a positive integer" in capsys.readouterr().err
    assert not campaign["root"].exists()
    campaign["config"].write_text(json.dumps(config))
    assert cli.main(launch) == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["state"] == "needs_baseline"
    assert ("--evaluation-mode service_reuse is deprecated" in result.err) is legacy_flag
    plan = json.loads((campaign["root"] / "plan.json").read_text())
    assert plan["comparison"]["reference_guard"] == guard


def test_old_service_intake_only_launches_with_explicit_legacy_flag(campaign, capsys):  # noqa: F811
    approved = approved_start(campaign["start"])
    record = Path(approved[-1])
    saved = record.read_bytes()
    default = list(approved)
    option = default.index("--evaluation-mode")
    del default[option:option + 2]
    capsys.readouterr()
    for arguments in (default, [*default, "--comparison", "reference_then_candidate"]):
        assert cli.main(arguments) == 2
        result = json.loads(capsys.readouterr().out)
        assert result["reason"] == "launch_conflict"
        assert intake.REFERENCE_GUARD in result["message"]
        assert not campaign["root"].exists() and record.read_bytes() == saved
    assert cli.main(approved) == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["state"] == "needs_baseline"
    assert "--evaluation-mode service_reuse is deprecated" in result.err
    plan = json.loads((campaign["root"] / "plan.json").read_text())
    assert plan["comparison"] == {"protocol": "reference_then_candidate"}
    assert record.read_bytes() == saved


def test_legacy_intake_can_be_migrated_and_reapproved(campaign, capsys):  # noqa: F811
    arguments = approved_start(campaign["start"])
    record = Path(arguments[-1])
    old = task_intake.read_record(record)
    old_id = old["brief_decision"]["question"]
    option = arguments.index("--evaluation-mode")
    del arguments[option:option + 2]
    config = json.loads(campaign["config"].read_text())
    guard = {"max_rounds_without_refresh": 3}
    config["reference_guard"] = guard
    campaign["config"].write_text(json.dumps(config))

    assert cli.main(["task", "intake", "evaluate", "--record", str(record), "--json",
                     "--set", f"{intake.REFERENCE_GUARD}={json.dumps(guard)}",
                     "--set", f"{intake.COMPARISON}=reference_then_candidate",
                     "--set", f"{intake.EXECUTION_PROTOCOL}=attempt"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["brief_review"] == "awaiting_confirmation"
    assert view["task_brief"]["id"] != old_id
    migrated = task_intake.read_record(record)
    assert migrated["record_id"] == old["record_id"]
    assert migrated["revision"] > old["revision"]
    assert "brief_decision" not in migrated and "campaign_launch" not in migrated
    assert cli.main(arguments) == 2
    capsys.readouterr()
    assert not campaign["root"].exists()

    assert cli.main([*arguments, "--prepare-intake"]) == 0
    brief = json.loads(capsys.readouterr().out)["task_brief"]
    assert brief["campaign_launch"]["comparison"]["reference_guard"] == guard
    assert cli.main(["task", "intake", "answer", "--record", str(record), "--json",
                     "--question", brief["id"], "--value", "approve"]) == 0
    capsys.readouterr()
    assert cli.main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "needs_baseline"


def test_legacy_intake_launch_validates_options_then_acquires_record_lock(campaign, capsys):  # noqa: F811
    arguments = approved_start(campaign["start"])
    record = Path(arguments[-1])
    option = arguments.index("--evaluation-mode")
    del arguments[option:option + 2]
    capsys.readouterr()

    with file_lock(record.with_name(record.name + ".lock")):
        record.write_text("{")
        with pytest.raises(SystemExit) as error:
            cli.main([*arguments, "--decision", "paired"])
        assert error.value.code == 2
        assert "apply to AB/BA" in capsys.readouterr().err
        assert cli.main(arguments) == 2
        assert json.loads(capsys.readouterr().out)["reason"] == "record_busy"
    assert not campaign["root"].exists()


def test_legacy_abba_alias_preserves_approved_intake_and_stdout(project, capsys):  # noqa: F811
    approved = approved_start(start_arguments(project))
    approved[approved.index("--comparison")] = "--evaluation-mode"
    assert cli.main(approved) == 0
    result = capsys.readouterr()
    assert json.loads(result.out)["comparison"]["protocol"] == "abba"
    assert "--evaluation-mode abba is deprecated" in result.err


@pytest.mark.parametrize("options", [("--evaluation-mode", "abba", "--comparison", "abba"), ()])
def test_project_admission_rejects_before_lock_or_campaign_write(
    project, tmp_path, capsys, options,  # noqa: F811
):
    record = tmp_path / "unreviewed.json"
    record.write_text(json.dumps(approved_record()))
    arguments = start_arguments(project, comparison=None, extra=(*options, "--intake", str(record)))
    before = set(tmp_path.rglob("*"))
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2
    expected = "Cannot combine" if options else "reference_guard"
    assert expected in capsys.readouterr().err
    assert set(tmp_path.rglob("*")) == before


def test_new_managed_launch_without_guard_does_not_create_a_lock(campaign, capsys):  # noqa: F811
    arguments = list(campaign["start"])
    option = arguments.index("--evaluation-mode")
    del arguments[option:option + 2]
    record = write_start_record(arguments)
    with pytest.raises(SystemExit) as error:
        cli.main([*arguments, "--intake", str(record)])
    assert error.value.code == 2
    assert "requires a config reference_guard" in capsys.readouterr().err
    assert not record.with_name(record.name + ".lock").exists()
    assert not campaign["root"].exists()


@pytest.mark.parametrize("kind", ["missing", "invalid", "symlink"])
def test_one_shot_rejects_unreadable_guard_before_lock_or_campaign(
    project, tmp_path, capsys, kind,  # noqa: F811
):
    guard = tmp_path / "guard.json"
    if kind == "invalid":
        guard.write_text("{")
    elif kind == "symlink":
        target = tmp_path / "guard-target.json"
        target.write_text(json.dumps({"max_rounds_without_refresh": 3}))
        try:
            guard.symlink_to(target)
        except OSError:
            pytest.skip("Creating symlinks is not supported")
    record = tmp_path / "unreviewed.json"
    task_intake.write_record(record, approved_record())
    arguments = start_arguments(project, comparison=None,
                                extra=("--reference-guard", str(guard), "--intake", str(record)))
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2
    assert "Invalid reference_guard file" in capsys.readouterr().err
    assert not record.with_name(record.name + ".lock").exists()
    assert not project[3].exists()


def test_planning_only_and_changed_protocol_are_refused(project, capsys):  # noqa: F811
    args = start_arguments(project)
    path = project[3].with_suffix(".intake.json")
    task_intake.write_record(path, approved_record())
    assert cli.main([*args, "--intake", str(path)]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "unbound_brief"
    approved = approved_start(args)
    script = project[1] / "quality.py"
    script.write_text(script.read_text() + "\n# Updated validator\n")
    assert cli.main(calibrated_start(approved)) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "launch_changed"
    assert not project[3].exists()


@pytest.mark.parametrize(("kind", "goal"), [("absolute", 30), ("relative_improvement_pct", 200)])
def test_independent_final_checks_approved_target(project, capsys, kind, goal):  # noqa: F811
    from tests.apps.test_project_optimization import submit
    from tests.fixtures.diagnosis import diagnosis_args

    args = approved_start(start_arguments(project), overrides={
        "protocol.target_kind": kind, "protocol.target_value": goal})
    assert cli.main(args) == 0
    capsys.readouterr()
    assert cli.main(diagnosis_args(project[3], "session")) == 0
    capsys.readouterr()
    code, view = submit(project, capsys, 20)
    assert code == 0 and view["best"]["score"] == 20
    cli.main(["session", "final", "--directory", str(project[3]), "--reason", "retest"])
    capsys.readouterr()
    final = json.loads((project[3] / "state.json").read_bytes())["final"]["assessment"]
    assert (final["verdict"], final["reason"]) == ("FAIL", "final_performance_target_not_met")


def test_boolean_quality_success_does_not_override_numeric_limit(project, capsys):  # noqa: F811
    from tests.apps.test_project_optimization import submit
    from tests.fixtures.diagnosis import diagnosis_args

    (project[1] / "quality.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "value = json.loads((Path(sys.argv[1])/'config.json').read_text())['metric']\n"
        "result = {'correct':True,'errors':value-10,'unit':'tokens','dataset':'fixture-exact-v1'}\n"
        "Path(sys.argv[2]).write_text(json.dumps(result))\n")
    args = approved_start(start_arguments(project), overrides={
        "protocol.quality_metric": "errors", "protocol.quality_limit": 0,
        "protocol.quality_comparator": "at_most", "protocol.quality_unit": "tokens"})
    assert cli.main(args) == 0
    capsys.readouterr()
    assert cli.main(diagnosis_args(project[3], "session")) == 0
    capsys.readouterr()
    _, view = submit(project, capsys, 20)
    assert view["best"]["kind"] == "baseline"
    assert view["latest_observation"]["assessment"]["quality_passed"] is False


@pytest.mark.parametrize("reported", ["wrong-corpus", None])
def test_abba_quality_rejects_foreign_or_missing_corpus(project, capsys, reported):  # noqa: F811
    from tests.apps.test_project_optimization import submit
    from tests.fixtures.diagnosis import diagnosis_args

    (project[1] / "quality.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "result = {'correct':True,'accuracy':100,'unit':'points','dataset':'fixture-exact-v1'}\n"
        "if Path(sys.argv[1]).name == 'candidate':\n"
        f"    result['dataset'] = {reported!r}\n"
        "    if result['dataset'] is None: del result['dataset']\n"
        "Path(sys.argv[2]).write_text(json.dumps(result))\n")
    args = approved_start(start_arguments(project), overrides={
        "protocol.quality_metric": "accuracy", "protocol.quality_limit": 95,
        "protocol.quality_comparator": "at_least", "protocol.quality_unit": "points"})
    assert cli.main(args) == 0
    capsys.readouterr()
    plan = json.loads((project[3] / "plan.json").read_bytes())
    assert plan["evaluation_settings"]["quality_benchmark"] == "fixture-exact-v1"
    assert cli.main(diagnosis_args(project[3], "session")) == 0
    capsys.readouterr()
    code, result = submit(project, capsys, 20)
    assessment = result["latest_observation"]["assessment"]
    assert code == 2 and result["best"]["kind"] == "baseline"
    assert (assessment["verdict"], assessment["reason"]) == (
        "INCONCLUSIVE", "quality_benchmark_mismatch")


@pytest.mark.parametrize(("score", "unit", "verdict"), [
    (0.02, "fraction", "FAIL"), (0.005, "fraction", "PASS"),
    (0.005, None, "INCONCLUSIVE"), (0.005, "tokens", "INCONCLUSIVE"),
])
def test_abba_scores_in_the_approved_quality_unit(project, capsys, score, unit, verdict):  # noqa: F811
    from tests.apps.test_project_optimization import submit
    from tests.fixtures.diagnosis import diagnosis_args

    (project[1] / "quality.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "candidate = Path(sys.argv[1]).name == 'candidate'\n"
        "result = {'correct': True, 'dataset': 'fixture-exact-v1', 'errors': 0.5, 'unit': '%'}\n"
        f"if candidate: result.update(errors={score!r}, unit={unit!r})\n"
        "if result['unit'] is None: del result['unit']\n"
        "Path(sys.argv[2]).write_text(json.dumps(result))\n")
    args = approved_start(start_arguments(project), overrides={
        "protocol.quality_metric": "errors", "protocol.quality_limit": 1,
        "protocol.quality_comparator": "at_most", "protocol.quality_unit": "%"})
    assert cli.main(args) == 0
    capsys.readouterr()
    frozen = json.loads((project[3] / "plan.json").read_bytes())["evaluation_settings"]
    gate, _ = task_intake.campaign_gate(Path(args[-1]))
    approved = gate["task_brief"]["campaign_launch"]["evaluation_settings"]["quality_bound"]
    assert approved == frozen["quality_bound"]
    assert approved == {"metric": "errors", "limit": 1, "comparator": "at_most", "unit": "%"}
    assert cli.main(diagnosis_args(project[3], "session")) == 0
    capsys.readouterr()
    _, result = submit(project, capsys, 20)
    assessment = result["latest_observation"]["assessment"]
    assert assessment["verdict"] == verdict
    if verdict == "PASS":
        assert cli.main(["session", "final", "--directory", str(project[3]),
                         "--reason", "independent retest"]) == 0
        capsys.readouterr()
        final = json.loads((project[3] / "state.json").read_bytes())["final"]["assessment"]
        assert final["verdict"] == "PASS"
    else:
        assert result["best"]["kind"] == "baseline"
        if verdict == "INCONCLUSIVE":
            assert assessment["reason"] == "quality_unit_mismatch"


def test_reissued_field_rejects_delayed_reply_and_keeps_unaffected_sibling(tmp_path, capsys):
    path = tmp_path / "intake.json"
    base = ["task", "intake"]
    record = ["--record", str(path), "--json"]
    metric = "acceptance.metric_key"
    gain = "acceptance.min_improvement_pct"
    sibling = "protocol.timing_boundary"
    assert cli.main([*base, "evaluate", *record, "--task", "task-performance",
                     "--set", "acceptance.reference=fixture", "--set", f"{metric}=p95"]) == 0
    capsys.readouterr()
    original = task_intake.read_record(path)
    assert cli.main([*base, "evaluate", *record, "--source", "issue",
                     "--set", "acceptance.reference=fixture", "--set", f"{metric}=p99"]) == 0
    capsys.readouterr()
    current = task_intake.read_record(path)
    assert card_id(original, gain) != card_id(current, gain)
    assert card_id(original, sibling) == card_id(current, sibling)
    before = path.read_bytes()
    for stale in (card_id(original, gain), f"q:{gain}"):
        assert cli.main([*base, "answer", *record, "--question", stale, "--value", "5"]) == 2
        assert json.loads(capsys.readouterr().out)["error"] == "stale_answer"
        assert path.read_bytes() == before
    assert cli.main([*base, "answer", *record, "--question", card_id(original, sibling),
                     "--value", "end-to-end"]) == 0
    capsys.readouterr()
    assert cli.main([*base, "answer", *record, "--question", card_id(current, gain),
                     "--value", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["fields"][gain]["value"] == 5


def test_issued_field_token_binds_record_and_conflict_options():
    spec = spec_for()
    key = "optimization.objective"
    record = intake.new_record("task-performance", record_id="first")
    for value in ("throughput", "latency"):
        record = intake.set_fields(record, spec, {key: value}, source="prompt")
    record, _ = ask(record, spec)
    original = card_id(record, key)
    for updated in ({**record, "record_id": "second"},
                    intake.set_fields(record, spec, {key: "memory"}, source="prompt")):
        updated, _ = ask(updated, spec)
        assert card_id(updated, key) != original
        with pytest.raises(intake.IntakeError) as rejected:
            intake.answer(updated, spec, question_id=original, value="latency")
        assert rejected.value.code == "stale_answer"
        chosen = intake.answer(updated, spec, question_id=card_id(updated, key), value="latency")
        assert chosen["fields"][key]["status"] == "confirmed"


def test_legacy_open_token_must_be_reissued_but_settled_answers_keep_provenance():
    spec = spec_for()
    key = "optimization.objective"
    record, _ = ask(build({intake.REFERENCE}), spec)
    reference = record["fields"][intake.REFERENCE]
    reference["source"] = f"answer:q:{intake.REFERENCE}"
    for card in record["open_questions"]:
        card["id"] = "q:" + card["field"]
        card.pop("issued_revision")
    with pytest.raises(intake.IntakeError) as rejected:
        intake.answer(record, spec, question_id="q:" + key, value="latency")
    assert rejected.value.code == "stale_answer"
    assert intake.selected_reference(record) == reference["value"]
    record, _ = ask(record, spec)
    reply = intake.answer(record, spec, question_id=card_id(record, key), value="latency")
    assert reply["fields"][key]["status"] == "confirmed"


def _sample_box_local_spec() -> dict:
    return {
        "device": "cpu-local-device",
        "module": "engine",
        "module_path": "engine.py",
        "targets": ["predict"],
        "workload": "predict",
        "workload_input": 1,
        "reset_items": ["requests"],
        "warmup_requests": 1,
        "participant": "cpu-local-process",
    }


def _box_stage_patch(kind: str) -> dict:
    if kind == "registered_profile":
        return {"box_search_profile": "sha256:" + "a" * 64}
    if kind == "registered_profile_explicit":
        return {
            "box_enrollment_mode": "registered_profile",
            "box_search_profile": "sha256:" + "a" * 64,
        }
    if kind == "ad_hoc_local_search_only":
        return {
            "box_enrollment_mode": "ad_hoc_local_search_only",
            "box_local_spec": _sample_box_local_spec(),
        }
    raise ValueError(f"Unknown box patch kind: {kind}")


def _managed_sequential_start(service_campaign, *, staged: bool = False):
    if staged:
        configure_stages(service_campaign)
    arguments = list(service_campaign["start"])
    if "--evaluation-mode" in arguments:
        option = arguments.index("--evaluation-mode")
        del arguments[option:option + 2]
    guard = {"max_rounds_without_refresh": 3}
    config = json.loads(service_campaign["config"].read_text(encoding="utf-8"))
    config["reference_guard"] = guard
    service_campaign["config"].write_text(json.dumps(config), encoding="utf-8")
    formal_path = None
    if staged:
        formal_path = service_campaign["config"].parent / "protocol/formal.json"
        formal = json.loads(formal_path.read_text(encoding="utf-8"))
        formal["reference_guard"] = guard
        formal_path.write_text(json.dumps(formal), encoding="utf-8")
    return arguments, service_campaign["config"], formal_path


def test_omitted_box_opt_in_leaves_non_box_cards_summary_and_brief_unchanged():
    spec = spec_for()
    non_box_spec = {
        **spec,
        "fields": [
            field for field in spec["fields"]
            if field["path"] not in (intake.HOT_RELOAD_BOX, intake.BOX_ENROLLMENT_MODE)
        ],
    }
    records = [
        intake.new_record("task-performance", record_id="intake-empty"),
        build(set(PARTIAL["fields"]["values"])),
        build(set(ALL_VALUES) - {"protocol.profiling"}),
        build(),
    ]
    for record in records:
        actual_view = intake.evaluate(record, spec)
        baseline_view = intake.evaluate(record, non_box_spec)
        assert actual_view["questions"] == baseline_view["questions"]
        assert actual_view["blockers"] == baseline_view["blockers"]
        assert actual_view["task_brief"] == baseline_view["task_brief"]
        actual_summary = intake.summary(record, spec)
        baseline_summary = intake.summary(record, non_box_spec)
        assert actual_summary["unknown"] == baseline_summary["unknown"]
        assert intake.HOT_RELOAD_BOX not in actual_summary["unknown"]
        assert intake.BOX_ENROLLMENT_MODE not in actual_summary["unknown"]
    complete_view = intake.evaluate(build(), spec)
    assert "box_screening" not in complete_view["task_brief"]
    assert intake.HOT_RELOAD_BOX not in complete_view["task_brief"]["conditions"]
    assert intake.BOX_ENROLLMENT_MODE not in complete_view["task_brief"]["conditions"]

    explicit_off = intake.set_fields(build(), spec, {intake.HOT_RELOAD_BOX: "off"}, source="prompt")
    off_view = intake.evaluate(explicit_off, spec)
    assert off_view["brief_review"] == "awaiting_confirmation"
    assert "box_screening" not in off_view["task_brief"]
    assert off_view["task_brief"]["conditions"][intake.HOT_RELOAD_BOX] == "off"
    assert intake.BOX_ENROLLMENT_MODE not in off_view["task_brief"]["conditions"]
    assert intake.BOX_ENROLLMENT_MODE not in intake.summary(explicit_off, spec)["unknown"]


@pytest.mark.parametrize(
    "source", ["repo_inspection", "workspace", "derived", "default", "task_file"]
)
def test_non_user_source_cannot_silently_enable_box_screen_only(tmp_path, source):
    spec = spec_for()
    record = intake.set_fields(build(), spec, {intake.HOT_RELOAD_BOX: "screen_only"}, source=source)
    assert record["fields"][intake.HOT_RELOAD_BOX]["status"] == "assumed"
    record, view = ask(record, spec)
    assert view["task_brief"] is None
    assert view["complete"] is False
    assert view["allowed_next"] == ["read_only_preparation"]
    assert [q["field"] for q in view["questions"]] == [intake.HOT_RELOAD_BOX]

    tampered = json.loads(json.dumps(record))
    tampered["fields"][intake.HOT_RELOAD_BOX]["status"] = "confirmed"
    tampered["complete"] = True
    tampered_path = tmp_path / f"tampered-{source}.json"
    task_intake.write_record(tampered_path, tampered)
    gate, reconciled = task_intake.campaign_gate(tampered_path)
    assert gate["status"] == "blocked"
    assert gate["task_brief"] is None
    assert reconciled["fields"][intake.HOT_RELOAD_BOX]["status"] == "assumed"

    declined = intake.answer(
        record, spec, question_id=card_id(record, intake.HOT_RELOAD_BOX), value="off"
    )
    declined_view = intake.evaluate(declined, spec)
    assert declined_view["brief_review"] == "awaiting_confirmation"
    assert "box_screening" not in declined_view["task_brief"]

    opted = intake.set_fields(
        build(), spec, {intake.HOT_RELOAD_BOX: "screen_only"}, source="prompt"
    )
    suggested_mode = intake.set_fields(
        opted, spec, {intake.BOX_ENROLLMENT_MODE: "ad_hoc_local_search_only"}, source=source
    )
    assert suggested_mode["fields"][intake.BOX_ENROLLMENT_MODE]["status"] == "assumed"
    mode_view = intake.evaluate(suggested_mode, spec)
    assert mode_view["task_brief"] is None
    assert [q["field"] for q in mode_view["questions"]] == [intake.BOX_ENROLLMENT_MODE]


@pytest.mark.parametrize("stage", ["initial", "formal"])
@pytest.mark.parametrize("hot_reload_override", [None, "off"])
@pytest.mark.parametrize("box_patch", [
    {"box_search_profile": "sha256:" + "a" * 64},
    {"box_enrollment_mode": "ad_hoc_local_search_only", "box_local_spec": _sample_box_local_spec()},
    {"box_enrollment_mode": "registered_profile"},
    {"box_resident": {"enabled": True, "idle_timeout_seconds": 60}},
])
def test_unapproved_box_config_blocked_in_initial_and_transition_stage(
    campaign, capsys, stage, hot_reload_override, box_patch,  # noqa: F811
):
    staged = stage == "formal"
    arguments, initial_path, formal_path = _managed_sequential_start(campaign, staged=staged)
    target_path = formal_path if staged else initial_path
    target = json.loads(target_path.read_text(encoding="utf-8"))
    target.update(box_patch)
    target_path.write_text(json.dumps(target), encoding="utf-8")

    arguments = calibrated_start(arguments)
    overrides = ({intake.HOT_RELOAD_BOX: hot_reload_override}
                 if hot_reload_override is not None else None)
    record = write_start_record(arguments, overrides=overrides)
    assert cli.main([*arguments, "--intake", str(record), "--prepare-intake"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "blocked"
    assert result["reason"] == "launch_conflict"
    assert len(result["conflicts"]) == 1
    conflict = result["conflicts"][0]
    assert conflict["field"] == intake.HOT_RELOAD_BOX
    assert conflict["approved"] == "off"
    assert conflict["stage"] == ("formal" if staged else "initial")
    assert not campaign["root"].exists()


@pytest.mark.parametrize("stage_target", ["initial", "transition"])
@pytest.mark.parametrize("box_choice", [None, "off"])
@pytest.mark.parametrize(("box_patch", "expected_actual"), [
    ({"box_enrollment_mode": None}, "invalid_box_enrollment_mode"),
    (
        {"box_enrollment_mode": None, "box_resident_idle_timeout_seconds": 60},
        "invalid_box_enrollment_mode",
    ),
    ({"box_enrollment_mode": "unknown_mode"}, "unknown_mode"),
])
def test_null_and_unknown_box_enrollment_mode_blocked_without_opt_in(
    campaign, capsys, stage_target, box_choice, box_patch, expected_actual,  # noqa: F811
):
    arguments, initial_path, formal_path = _managed_sequential_start(campaign, staged=True)
    target_path = formal_path if stage_target == "transition" else initial_path
    target = json.loads(target_path.read_text(encoding="utf-8"))
    target.update(box_patch)
    target_path.write_text(json.dumps(target), encoding="utf-8")

    arguments = calibrated_start(arguments)
    overrides = {intake.HOT_RELOAD_BOX: box_choice} if box_choice is not None else None
    record = write_start_record(arguments, overrides=overrides)
    assert cli.main([*arguments, "--intake", str(record), "--prepare-intake"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "blocked"
    assert result["reason"] == "launch_conflict"
    assert result["conflicts"] == [{
        "field": intake.HOT_RELOAD_BOX,
        "approved": "off",
        "actual": expected_actual,
        "stage": "formal" if stage_target == "transition" else "quick",
    }]
    assert not campaign["root"].exists()


@pytest.mark.parametrize("box_choice", [None, "off"])
def test_absent_box_keys_on_staged_configs_preserve_zero_disturbance(
    campaign, capsys, box_choice,  # noqa: F811
):
    arguments, initial_path, formal_path = _managed_sequential_start(campaign, staged=True)
    for path in (initial_path, formal_path):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        assert not any(key.startswith("box_") for key in cfg)

    arguments = calibrated_start(arguments)
    overrides = {intake.HOT_RELOAD_BOX: box_choice} if box_choice is not None else None
    record = write_start_record(arguments, overrides=overrides)
    assert cli.main([*arguments, "--intake", str(record), "--prepare-intake"]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["status"] == "prepared"
    assert prepared["execution"] == "not started"
    assert prepared["brief_review"] == "awaiting_confirmation"
    assert prepared["conflicts"] == []
    assert prepared["blockers"] == [
        {
            "stage": stage,
            "blocked_by": [{"field": "task_brief", "status": "awaiting_confirmation"}],
        }
        for stage in ("baseline_measurement", "candidate_search")
    ]
    brief = prepared["task_brief"]
    assert [q["id"] for q in prepared["questions"]] == [brief["id"]]
    assert "box_screening" not in brief
    assert intake.BOX_ENROLLMENT_MODE not in brief["conditions"]
    if box_choice is None:
        assert intake.HOT_RELOAD_BOX not in brief["conditions"]
    else:
        assert brief["conditions"][intake.HOT_RELOAD_BOX] == "off"
    assert "Box screening:" not in task_intake.render(prepared)
    assert not campaign["root"].exists()


def test_managed_start_asks_for_box_once_before_the_brief(campaign, capsys):  # noqa: F811
    arguments, _, _ = _managed_sequential_start(campaign)
    arguments = calibrated_start(arguments)
    record = write_start_record(arguments)
    prepare = [*arguments, "--intake", str(record), "--prepare-intake", "--ask-box"]

    assert cli.main(prepare) == 2
    first = json.loads(capsys.readouterr().out)
    question, = first["questions"]
    assert question["field"] == intake.HOT_RELOAD_BOX
    assert [option["value"] for option in question["options"]] == ["off", "on"]
    assert cli.main(prepare) == 2
    assert json.loads(capsys.readouterr().out)["questions"] == [question]

    assert cli.main([
        "task", "intake", "answer", "--record", str(record),
        "--question", question["id"], "--value", "off", "--json",
    ]) == 0
    capsys.readouterr()
    assert cli.main(prepare) == 0
    prepared = json.loads(capsys.readouterr().out)
    brief = prepared["task_brief"]
    assert brief["conditions"][intake.HOT_RELOAD_BOX] == "off"
    assert "box_round" not in brief["campaign_launch"]
    assert [question["id"] for question in prepared["questions"]] == [brief["id"]]
    assert not campaign["root"].exists()


def test_formal_box_brief_waits_for_frozen_enrollment():
    spec = spec_for()
    record = intake.set_fields(build(), spec, {intake.HOT_RELOAD_BOX: "on"}, source="prompt")
    assert "enrollment_mode" not in intake.evaluate(record, spec)["task_brief"]["box_round"]
    for mode, frozen in (
        ("registered_profile", {"registration": "existing"}),
        ("local_runtime", {"enrollment_mode": "local_runtime"}),
    ):
        record["campaign_launch"] = {"box_round": frozen}
        assert intake.evaluate(record, spec)["task_brief"]["box_round"]["enrollment_mode"] == mode


@pytest.mark.parametrize("mode", ["registered_profile", "ad_hoc_local_search_only"])
def test_explicit_box_screen_only_requires_enrollment_mode_and_discloses_in_brief(mode):
    spec = spec_for()
    baseline_id = intake.evaluate(build(), spec)["task_brief"]["id"]
    record = intake.set_fields(
        build(), spec, {intake.HOT_RELOAD_BOX: "screen_only"}, source="prompt"
    )
    record, view = ask(record, spec)
    assert view["task_brief"] is None
    assert view["complete"] is False
    assert view["allowed_next"] == ["read_only_preparation"]
    question, = view["questions"]
    assert question["field"] == intake.BOX_ENROLLMENT_MODE
    assert [option["value"] for option in question["options"]] == [
        "registered_profile", "ad_hoc_local_search_only",
    ]
    assert intake.BOX_ENROLLMENT_MODE in intake.summary(record, spec)["unknown"]

    record = intake.answer(record, spec, question_id=question["id"], value=mode)
    record, view = ask(record, spec)
    assert view["brief_review"] == "awaiting_confirmation"
    brief = view["task_brief"]
    assert brief["id"] != baseline_id
    assert brief["conditions"][intake.HOT_RELOAD_BOX] == "screen_only"
    assert brief["conditions"][intake.BOX_ENROLLMENT_MODE] == mode
    disclosure = brief["box_screening"]
    assert disclosure["mode"] == "screen_only"
    assert disclosure["enrollment_mode"] == mode
    assert disclosure["qualification"] == "search_only"
    assert disclosure["no_silent_downgrade"] is True
    assert disclosure["cold_baseline_required"] is True
    assert disclosure["cold_final_required"] is True
    assert mode in disclosure["summary"]
    assert "Box screening:" in task_intake.render(view)

    approved = intake.answer(record, spec, question_id=brief["id"], value="approve")
    final_view = intake.evaluate(approved, spec)
    assert final_view["complete"] is True
    assert final_view["brief_review"] == "approved"


@pytest.mark.parametrize(("approved_mode", "initial_kind", "formal_kind"), [
    ("registered_profile", "registered_profile", None),
    ("registered_profile", "registered_profile_explicit", None),
    ("ad_hoc_local_search_only", "ad_hoc_local_search_only", None),
    ("registered_profile", "registered_profile", "registered_profile"),
    ("ad_hoc_local_search_only", "ad_hoc_local_search_only", "ad_hoc_local_search_only"),
    ("registered_profile", "registered_profile", "cold_only"),
    ("ad_hoc_local_search_only", "ad_hoc_local_search_only", "cold_only"),
])
def test_box_screen_only_launch_permits_matching_single_and_staged_configs(
    campaign, capsys, approved_mode, initial_kind, formal_kind,  # noqa: F811
):
    staged = formal_kind is not None
    arguments, initial_path, formal_path = _managed_sequential_start(campaign, staged=staged)
    initial_cfg = json.loads(initial_path.read_text(encoding="utf-8"))
    initial_cfg.update(_box_stage_patch(initial_kind))
    initial_path.write_text(json.dumps(initial_cfg), encoding="utf-8")
    if staged and formal_kind != "cold_only":
        formal_cfg = json.loads(formal_path.read_text(encoding="utf-8"))
        formal_cfg.update(_box_stage_patch(formal_kind))
        formal_path.write_text(json.dumps(formal_cfg), encoding="utf-8")

    launch = approved_start(
        arguments,
        overrides={
            intake.HOT_RELOAD_BOX: "screen_only",
            intake.BOX_ENROLLMENT_MODE: approved_mode,
        },
    )
    gate, _ = task_intake.campaign_gate(Path(launch[-1]))
    assert gate["task_brief"]["box_screening"]["enrollment_mode"] == approved_mode
    assert gate["task_brief"]["box_screening"]["qualification"] == "search_only"
    assert gate["task_brief"]["box_screening"]["no_silent_downgrade"] is True
    assert gate["task_brief"]["box_screening"]["cold_final_required"] is True

    assert cli.main(launch) == 0
    started = json.loads(capsys.readouterr().out)
    assert started["state"] == "needs_baseline"


@pytest.mark.parametrize(("approved_mode", "stage", "bad_patch", "expected_actual"), [
    (
        "registered_profile", "initial",
        _box_stage_patch("ad_hoc_local_search_only"), "ad_hoc_local_search_only",
    ),
    (
        "registered_profile", "formal",
        _box_stage_patch("ad_hoc_local_search_only"), "ad_hoc_local_search_only",
    ),
    (
        "ad_hoc_local_search_only", "initial",
        _box_stage_patch("registered_profile"), "registered_profile",
    ),
    (
        "ad_hoc_local_search_only", "formal",
        _box_stage_patch("registered_profile"), "registered_profile",
    ),
    (
        "registered_profile", "initial",
        {**_box_stage_patch("registered_profile"), "box_local_spec": _sample_box_local_spec()},
        "conflicting_box_enrollment_policy",
    ),
    (
        "ad_hoc_local_search_only", "formal",
        {
            **_box_stage_patch("ad_hoc_local_search_only"),
            "box_search_profile": "sha256:" + "b" * 64,
        },
        "conflicting_box_enrollment_policy",
    ),
    (
        "registered_profile", "initial",
        {"box_enrollment_mode": "registered_profile"}, "missing_box_search_profile",
    ),
    (
        "ad_hoc_local_search_only", "formal",
        {"box_enrollment_mode": "ad_hoc_local_search_only"}, "missing_box_local_spec",
    ),
])
def test_box_screen_only_launch_rejects_swapped_or_downgraded_stage_config(
    campaign, capsys, approved_mode, stage, bad_patch, expected_actual,  # noqa: F811
):
    staged = stage == "formal"
    arguments, initial_path, formal_path = _managed_sequential_start(campaign, staged=staged)
    if staged:
        initial_cfg = json.loads(initial_path.read_text(encoding="utf-8"))
        initial_cfg.update(_box_stage_patch(approved_mode))
        initial_path.write_text(json.dumps(initial_cfg), encoding="utf-8")
        formal_cfg = json.loads(formal_path.read_text(encoding="utf-8"))
        formal_cfg.update(bad_patch)
        formal_path.write_text(json.dumps(formal_cfg), encoding="utf-8")
    else:
        initial_cfg = json.loads(initial_path.read_text(encoding="utf-8"))
        initial_cfg.update(bad_patch)
        initial_path.write_text(json.dumps(initial_cfg), encoding="utf-8")

    arguments = calibrated_start(arguments)
    record = write_start_record(
        arguments,
        overrides={
            intake.HOT_RELOAD_BOX: "screen_only",
            intake.BOX_ENROLLMENT_MODE: approved_mode,
        },
    )
    assert cli.main([*arguments, "--intake", str(record), "--prepare-intake"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "blocked"
    assert result["reason"] == "launch_conflict"
    assert result["conflicts"] == [{
        "field": intake.BOX_ENROLLMENT_MODE,
        "approved": approved_mode,
        "actual": expected_actual,
        "stage": "formal" if staged else "initial",
    }]
    assert not campaign["root"].exists()


def test_box_screen_only_rejects_missing_box_config_and_post_approval_stage_swap(
    campaign, capsys,  # noqa: F811
):
    arguments, initial_path, formal_path = _managed_sequential_start(campaign, staged=True)
    calibrated = calibrated_start(arguments)
    overrides = {
        intake.HOT_RELOAD_BOX: "screen_only",
        intake.BOX_ENROLLMENT_MODE: "registered_profile",
    }
    record = write_start_record(calibrated, overrides=overrides)
    assert cli.main([*calibrated, "--intake", str(record), "--prepare-intake"]) == 2
    missing = json.loads(capsys.readouterr().out)
    assert missing["reason"] == "launch_conflict"
    assert missing["conflicts"] == [{
        "field": intake.HOT_RELOAD_BOX,
        "approved": "screen_only",
        "actual": "off",
        "stage": "quick",
    }]
    assert not campaign["root"].exists()

    for path in (initial_path, formal_path):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg.update(_box_stage_patch("registered_profile"))
        path.write_text(json.dumps(cfg), encoding="utf-8")
    launch = approved_start(arguments, overrides=overrides)

    swapped_formal = json.loads(formal_path.read_text(encoding="utf-8"))
    swapped_formal.pop("box_search_profile")
    swapped_formal.update(_box_stage_patch("ad_hoc_local_search_only"))
    formal_path.write_text(json.dumps(swapped_formal), encoding="utf-8")

    assert cli.main(calibrated_start(launch)) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["reason"] == "launch_conflict"
    assert blocked["conflicts"] == [{
        "field": intake.BOX_ENROLLMENT_MODE,
        "approved": "registered_profile",
        "actual": "ad_hoc_local_search_only",
        "stage": "formal",
    }]
    assert not campaign["root"].exists()


@pytest.mark.parametrize(("approved_mode", "formal_kind"), [
    ("ad_hoc_local_search_only", "ad_hoc_local_search_only"),
    ("registered_profile", "registered_profile"),
    ("registered_profile", "registered_profile_explicit"),
])
def test_box_screen_only_rejects_transition_only_box_config(
    campaign, capsys, approved_mode, formal_kind,  # noqa: F811
):
    arguments, initial_path, formal_path = _managed_sequential_start(campaign, staged=True)
    formal_cfg = json.loads(formal_path.read_text(encoding="utf-8"))
    formal_cfg.update(_box_stage_patch(formal_kind))
    formal_path.write_text(json.dumps(formal_cfg), encoding="utf-8")

    overrides = {
        intake.HOT_RELOAD_BOX: "screen_only",
        intake.BOX_ENROLLMENT_MODE: approved_mode,
    }
    calibrated = calibrated_start(arguments)
    record = write_start_record(calibrated, overrides=overrides)
    assert cli.main([*calibrated, "--intake", str(record), "--prepare-intake"]) == 2
    prepared_block = json.loads(capsys.readouterr().out)
    assert prepared_block["status"] == "blocked"
    assert prepared_block["reason"] == "launch_conflict"
    assert prepared_block["conflicts"] == [{
        "field": intake.HOT_RELOAD_BOX,
        "approved": "screen_only",
        "actual": "off",
        "stage": "quick",
    }]
    assert not campaign["root"].exists()

    initial_cfg = json.loads(initial_path.read_text(encoding="utf-8"))
    initial_cfg.update(_box_stage_patch(formal_kind))
    initial_path.write_text(json.dumps(initial_cfg), encoding="utf-8")
    launch = approved_start(arguments, overrides=overrides)

    stripped_initial = json.loads(initial_path.read_text(encoding="utf-8"))
    for key in list(stripped_initial):
        if key.startswith("box_"):
            stripped_initial.pop(key)
    initial_path.write_text(json.dumps(stripped_initial), encoding="utf-8")

    assert cli.main(calibrated_start(launch)) == 2
    launch_block = json.loads(capsys.readouterr().out)
    assert launch_block["status"] == "blocked"
    assert launch_block["reason"] == "launch_conflict"
    assert launch_block["conflicts"] == [{
        "field": intake.HOT_RELOAD_BOX,
        "approved": "screen_only",
        "actual": "off",
        "stage": "quick",
    }]
    assert not campaign["root"].exists()


def _git_fixture(repo: Path, *argv: str) -> str:
    return subprocess.check_output(
        [
            "git", "-C", str(repo), "-c", "user.name=Fixture",
            "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *argv,
        ],
        text=True,
    ).strip()


def _commit_fixture(repo: Path, rel_path: str, source: str) -> str:
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    _git_fixture(repo, "add", ".")
    _git_fixture(repo, "commit", "-qm", "Synthetic Box fixture")
    return _git_fixture(repo, "rev-parse", "HEAD")


def _staged_ad_hoc_box_campaign(tmp_path: Path, *, formal_kind: str):
    repo, protocol, root = (tmp_path / name for name in ("repo", "protocol", "campaign"))
    repo.mkdir()
    protocol.mkdir()
    _git_fixture(repo, "init", "-q")
    baseline = _commit_fixture(
        repo, "engine.py", "def predict(value):\n    return value + 1, 100\n",
    )
    candidate = tmp_path / "cand-1"
    _git_fixture(repo, "worktree", "add", "--quiet", "--detach", str(candidate), baseline)
    cand_rev = _commit_fixture(
        candidate, "engine.py", "def predict(value):\n    return 1 + value, 80\n",
    )

    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "fixtures" / "box_serving_protocol.py",
        protocol / "protocol.py",
    )
    quick = service_settings()
    quick["commands"].pop("profile")
    quick["conditions"]["effective_config"] = {"fault": None}
    quick["sampling"]["stage_timeout_seconds"] = 10.0
    quick["scenarios"] = [
        {"id": "a", "workload": "synthetic", "requests": 2, "required_successes": 2}
    ]
    quick["objectives"] = [{**quick["objectives"][0], "id": "latency"}]
    quick["ranking"] = ["latency"]
    quick["reference_guard"] = {"max_rounds_without_refresh": 3}

    formal = json.loads(json.dumps(quick))
    formal["protocol_id"] = "formal"
    if formal_kind != "cold_only":
        formal.update(_box_stage_patch(formal_kind))
    (protocol / "formal.json").write_text(json.dumps(formal), encoding="utf-8")

    quick.update(_box_stage_patch("ad_hoc_local_search_only"))
    quick["staged_evaluation"] = {
        "initial_stage_id": "quick",
        "formal_stage_id": "formal",
        "transitions": [{
            "stage_id": "formal",
            "after_completed_rounds": 3,
            "evaluation_config": "./formal.json",
            "switch_timeout_seconds": 25,
            "first_round_timeout_seconds": 15,
        }],
    }
    config_path = tmp_path / "evaluation.json"
    config_path.write_text(json.dumps(quick), encoding="utf-8")
    instructions = tmp_path / "TASK.md"
    instructions.write_text("Staged ad-hoc local Box intake fixture.\n", encoding="utf-8")
    arguments = [
        "session", "start", "project",
        "--session", str(root),
        "--repo", str(repo),
        "--include", "engine.py",
        "--protocol", str(protocol),
        "--instructions", str(instructions),
        "--evaluation-config", str(config_path),
        "--rounds", "5",
        "--max-minutes", "4",
        "--evaluation-timeout-seconds", "15",
        "--final-reserve-seconds", "30",
        "--python", sys.executable,
        "--evaluation-prefix", "",
    ]
    return root, baseline, candidate, cand_rev, arguments


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"),
    reason="private Unix socket and flock fixture",
)
@pytest.mark.parametrize("formal_kind", ["cold_only", "ad_hoc_local_search_only"])
def test_staged_ad_hoc_box_intake_binds_cli_device_lease_for_screen_candidates(
    tmp_path, capsys, monkeypatch, formal_kind,
):
    root, baseline, candidate, cand_rev, arguments = _staged_ad_hoc_box_campaign(
        tmp_path, formal_kind=formal_kind,
    )
    launch = approved_start(
        arguments,
        overrides={
            intake.HOT_RELOAD_BOX: "screen_only",
            intake.BOX_ENROLLMENT_MODE: "ad_hoc_local_search_only",
        },
    )
    assert cli.main(launch) == 0
    capsys.readouterr()
    assert cli.main(["session", "baseline", "--session", str(root)]) == 0
    capsys.readouterr()
    assert cli.main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()

    lease_dir = tmp_path / "box-leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease_dir))

    screen_argv = [
        "session", "screen-candidates",
        "--session", str(root),
        "--candidate", str(candidate),
        "--box-lease-dir", str(lease_dir),
    ]
    profiles, lease = cli._box_search_runtime(cli_parser().parse_args(screen_argv))
    assert profiles is None
    assert isinstance(lease, DeviceLease)
    assert lease.directory == lease_dir.resolve()

    env_profiles, env_lease = cli._box_search_runtime(cli_parser().parse_args(screen_argv[:-2]))
    assert env_profiles is None
    assert isinstance(env_lease, DeviceLease)
    assert env_lease.directory == lease_dir.resolve()

    assert cli.main(screen_argv) == 0
    screened = json.loads(capsys.readouterr().out)
    assert screened["status"] == "completed", screened
    assert screened["source"] == "box_hot_search"
    assert screened["enrollment_mode"] == "ad_hoc_local_search_only"
    assert screened["qualification"] == "search_only"
    assert screened["profile"] is None
    assert screened["cleanup_verified"] is True
    assert [row["revision"] for row in screened["attempts"]] == [baseline, cand_rev]
    assert (lease_dir / "cpu-local-device").exists()
    with DeviceLease(lease_dir).acquire("cpu-local-device"):
        pass


def test_box_screen_only_rejected_for_task_protocol_launch(project, capsys):  # noqa: F811
    arguments = calibrated_start(start_arguments(project))
    record = write_start_record(
        arguments,
        overrides={
            intake.HOT_RELOAD_BOX: "screen_only",
            intake.BOX_ENROLLMENT_MODE: "registered_profile",
        },
    )
    assert cli.main([*arguments, "--intake", str(record), "--prepare-intake"]) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["reason"] == "launch_conflict"
    assert blocked["conflicts"] == [{
        "field": intake.HOT_RELOAD_BOX,
        "approved": "screen_only",
        "actual": "off",
    }]
    assert not project[3].exists()
