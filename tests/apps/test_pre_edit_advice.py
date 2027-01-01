"""An advisory result cannot change the diagnosis, knowledge bytes or authority."""

import json
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main, pre_edit
from inferrsi.apps.views.capture_delivery import (
    capture_event,
    managed_envelopes,
    managed_local_output,
)
from inferrsi.apps.workflows.decision_guidance import delivered_method, guided_read
from inferrsi.harness.records import knowledge_capture
from inferrsi.knowledge.atomic.json import stable_json
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start_arguments
from tests.apps.test_session_scoped_records import run
from tests.apps.test_session_scoped_records import scoped as scoped
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args
from tests.knowledge.test_eligibility import END


def _evidence(best, epoch):
    return {"optimization": {
        "schema_version": 1, "source_sha256": best, "reference_epoch": epoch, "candidates": [{
            "method": "loop_reuse", "validation_seconds": 4, "check_seconds": 1,
            "facts": {"executed": True, "editable": True, "quality_compatible": True,
                      "repeated_calls": True, "unchanged_inputs": True,
                      "unchanged_parameters": True, "same_branch": True,
                      "no_alias_writes": True, "reset_per_invocation": True},
        }],
    }}


def _register(root, capsys, evidence):
    args = diagnosis_args(root, "session")
    summary = root.with_name(root.name + "-measurement.txt")
    summary.write_text(json.dumps(evidence), encoding="utf-8")
    result = run(args, capsys)
    assert result["diagnosis"] == json.loads((root / "state.json").read_bytes())["diagnoses"][-1]
    return result


@pytest.mark.parametrize("seq", [False, True])
@pytest.mark.parametrize("switches", ["00", "01", "10", "11"])
def test_registration_delivers_only_on_requested_path(project, capsys, monkeypatch, seq, switches):
    root = project[-1]
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", switches[0])
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", switches[1])
    extra = []
    if seq:
        guard = root.with_name("guard.json")
        guard.write_text(json.dumps({"max_rounds_without_refresh": 2}), encoding="utf-8")
        extra.extend(["--reference-guard", str(guard)])
    args = start_arguments(project, comparison=None if seq else "abba", extra=extra)
    run(approved_start(args, overrides={"protocol.profiling": "no"}), capsys)
    if seq:
        run(["session", "baseline", "--session", str(root)], capsys)
    state = json.loads((root / "state.json").read_bytes())
    source = state["best"]["sha256"]
    evidence = _evidence(source, state.get("reference_epoch"))
    result = _register(root, capsys, evidence)
    if switches[0] == "0":
        assert set(result) == {"diagnosis"}
        return
    hint = result["agent_guidance"]["optimization"]
    assert hint["diagnosis_id"] == result["diagnosis"]["id"]
    assert hint["source_sha256"] == source
    assert hint["reference_epoch"] == state.get("reference_epoch")
    assert hint["advice"]["kind"] == "check" and hint["advice"]["condition"] == "unchanged_mask"
    evidence["optimization"]["candidates"][0]["facts"]["unchanged_mask"] = True
    hint = _register(root, capsys, evidence)["agent_guidance"]["optimization"]
    assert hint["advice"]["kind"] == "trial" and hint["estimated_saving_seconds"] is None
    evidence["optimization"]["reference_epoch" if seq else "source_sha256"] = 1 if seq else "b"*64
    stale = _register(root, capsys, evidence)["agent_guidance"]["optimization"]
    assert stale["reason"] == "stale_reference" and stale["advice"] is None


def test_packaged_prose_and_optional_failure_preserve_the_original(session, monkeypatch, capsys):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    result = run(diagnosis_args(session, "session"), capsys)
    hint = result["agent_guidance"]["optimization"]
    assert hint["advice"]["kind"] == "check" and hint["advice"]["method"] is None
    assert hint["estimated_saving_seconds"] is None
    monkeypatch.setattr(pre_edit, "advise", lambda _: 1 / 0)
    assert set(run(diagnosis_args(session, "session"), capsys)) == {"diagnosis"}


def _audit(session, read):
    ref = read["reference"]
    doc = knowledge_capture.read_retained(session, ref)
    record = (doc, ref["path"], ref["sha256"])
    key = doc["context_id"]
    expected = managed_envelopes({key: record})[key]
    raw = {k: v for k, v in read.items() if k != "agent_guidance"}
    assert expected == stable_json(raw).decode()

    def verify(wire):
        event = capture_event(key, record, return_chunks=[wire + "\n"], return_line=3)
        return "delivery" in event, managed_local_output(wire) == expected

    wire = stable_json(read).decode()
    assert verify(wire) == (True, True)
    assert verify(expected) == (True, True)
    hint = read["agent_guidance"]
    for altered in (
        wire[:-1], " " + wire, wire.replace('{"agent_guidance":', '{"x":1,"agent_guidance":'),
        wire.replace('{"agent_guidance":', '{"agent_guidance":null,"agent_guidance":'),
        stable_json({**read, "agent_guidance": {**hint, "item_revision": "wrong"}}).decode(),
        stable_json({**read, "agent_guidance": {**hint, "extra": True}}).decode(),
        stable_json({**read, "revision": "wrong"}).decode(),
    ):
        assert verify(altered) == (False, False)


@pytest.mark.parametrize("plugin", [False, True])
@pytest.mark.parametrize("trace", ["0", "1"])
def test_read_may_refine_the_check_once_without_breaking_audits(
    scoped, session, capsys, monkeypatch, tmp_path, plugin, trace,
):
    _, _, _, clock, find = scoped
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", trace)
    found = run(find, capsys)
    assert "agent_guidance" not in found
    hit, = found["items"]
    command = (["plugin", "invoke", "session_bound"] if plugin else []) + hit["read_args"]
    (tmp_path / "conditions.json").unlink()
    clock[0] = END
    over = run([*command, "--max-bytes", "1"], capsys)
    assert over["status"] == "over_budget" and "agent_guidance" not in over
    read = run([*command, "--max-bytes", "65536"], capsys)
    assert [row["id"] for row in read["decision_view"]["items"]] == ["a", "c"]
    hint = read["agent_guidance"]
    assert hint["item_revision"] == read["decision_view"]["items"][0]["item_revision"]
    assert hint["advice"]["kind"] == "check" and hint["advice"]["method"] is None
    _audit(session, read)
    repeat = run(command, capsys)
    assert repeat["status"] == "delivered" and "agent_guidance" not in repeat

    original = {k: v for k, v in read.items() if k != "agent_guidance"}
    receipt = original["decision_receipt"]
    extra = len(stable_json(read)) - len(stable_json(original))
    limit = receipt["bytes"] + extra
    for size in (limit - 1, limit):
        constrained = {**original, "decision_receipt": {**receipt, "max_bytes": size}}
        output = guided_read(constrained, delivered_method(constrained))
        assert ("agent_guidance" in output) is (size == limit)
    for item in read["decision_view"]["items"]:
        item["restrictions"] = ["not applicable"]
    assert delivered_method(read) is None


def test_invalid_evidence_cannot_silently_turn_into_a_trial():
    source = "d" * 64
    raw = json.dumps(_evidence(source, 0))
    for altered in (
        raw.replace('"reference_epoch": 0', '"reference_epoch": false'),
        raw.replace('"executed": true', '"executed": false, "executed": true'),
        raw.replace('"schema_version": 1', '"schema_version": true'),
        raw.replace('"schema_version": 1', '"constraint": false, "schema_version": 1'),
        raw.replace('"validation_seconds": 4', '"validation_seconds": NaN'),
    ):
        with pytest.raises(ValueError):
            pre_edit._read_candidates(altered, source, 0)


@pytest.mark.parametrize("switches", ["00", "11"])
@pytest.mark.parametrize("prefix", [[], ["plugin", "invoke", "session_bound"]])
def test_optional_module_failure_cannot_hide_an_already_registered_read(
    scoped, session, monkeypatch, capsys, switches, prefix,
):
    import sys

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", switches[0])
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", switches[1])
    hit, = run(scoped[-1], capsys)["items"]
    monkeypatch.setitem(sys.modules, "inferrsi.apps.cli.pre_edit", None)
    read = run([*prefix, *hit["read_args"]], capsys)
    assert "agent_guidance" not in read and read["status"] == "delivered"
    doc = knowledge_capture.read_retained(session, read["reference"])
    assert doc["assembled_text"].encode() == stable_json(read["decision_view"])


def test_absolute_time_objective_only_uses_matching_units():
    plan = {"selection": {"direction": "minimize"},
            "evaluation_settings": {"metric_unit": "s"},
            "performance_target": {"target_kind": "absolute", "target_value": 9.7}}
    assert pre_edit._savings(plan, {"best": {"score": 10}})["required_saving_seconds"] == 0.3
    for field, value in (("selection", {"direction": "maximize"}),
                         ("evaluation_settings", {"metric_unit": "ms"}),
                         ("performance_target", {"target_kind": "relative"})):
        detail = pre_edit._savings({**plan, field: value}, {"best": {"score": 10}})
        assert detail["required_saving_seconds"] is None
    assert pre_edit._savings(plan, {"best": {"score": None}})["required_saving_seconds"] is None
    paired = {**plan, "task_source": "project", "schema_version": 2}
    assert pre_edit._savings(paired, {"best": {"score": 10}})["required_saving_seconds"] is None


def test_action_scope_is_only_for_the_next_proposal(session, scoped, capsys):
    read = run(run(scoped[-1], capsys)["items"][0]["read_args"], capsys)
    state = json.loads((session / "state.json").read_bytes())
    assert pre_edit._same_proposal(state, read, len(state["rounds"]) + 1)
    time = state["diagnoses"][-1]["recorded_at"]
    state["rounds"].append({"started_at": time + 1})
    assert not pre_edit._same_proposal(state, read, len(state["rounds"]) + 1)
    for entry in state["contexts"]:
        entry["round"] = 2
    assert not pre_edit._same_proposal(state, read, len(state["rounds"]) + 1)
    state["diagnoses"][-1]["recorded_at"] = time + 2
    assert pre_edit._same_proposal(state, read, len(state["rounds"]) + 1)
    state["reference_epoch"] = 1
    assert not pre_edit._same_proposal(state, read, len(state["rounds"]) + 1)


@pytest.mark.parametrize("first", ["00", "01", "error"])
def test_a_read_with_no_reminder_cannot_consume_the_first_trace_offer(
    session, scoped, monkeypatch, capsys, first,
):
    args = run(scoped[-1], capsys)["items"][0]["read_args"]
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    with monkeypatch.context() as off:
        if first == "error":
            off.setattr(pre_edit, "advise", lambda _: 1 / 0)
        else:
            off.setenv("INFERRSI_AGENT_GUIDANCE", first[0])
            off.setenv("INFERRSI_AGENT_TRACE", first[1])
        assert "agent_guidance" not in run(args, capsys)
    assert "agent_guidance" in run(args, capsys)
    assert "agent_guidance" not in run(["plugin", "invoke", "session_bound", *args], capsys)


def test_trace_offer_is_scoped_to_the_authorized_diagnosis(session, scoped, monkeypatch, capsys):
    from inferrsi.harness.records import agent_trace

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    for _ in range(2):
        run(diagnosis_args(session, "session"), capsys)
        for expected in (True, False):
            hit, = run(scoped[-1], capsys)["items"]
            result = run(hit["read_args"], capsys)
            assert ("agent_guidance" in result) is expected
    events, invalid = agent_trace.read_events(session)
    assert invalid == 0
    offers = [row for row in events if row.get("action") == "read" and row["type"] == "guidance"]
    assert len(offers) == 2 and len({row["event_id"] for row in offers}) == 2
    assert result["ref"] not in json.dumps(offers)


def test_first_check_prefers_an_extension_of_the_delivered_scope_only():
    def action(key, scope, **overrides):
        return {"ref": "r", "id": key, "item_revision": key, "when": [{"backend": "cuda"}],
                "requires": [{"use": "mechanism", "when": [scope]}],
                "restrictions": [], **overrides}

    common = action("common", {})
    engine = action("narrow", {"model": ["m"], "engine": "e"})
    items = [common, engine, action("tie", {"model": ["m"], "engine": "e"}),
             action("other", {"workload": "w", "dtype": "d", "device": "x"}),
             action("different", {"engine": "other", "model": ["m"], "dtype": "d"})]
    binding = {"purpose": "action", "generation": "g", "ref": "r", "revision": "rev"}
    receipt = {"binding": binding, "delivered": items.copy(), "omitted": []}
    view = {"binding": binding, "items": items, "warnings": []}
    result = {"ref": "r", "revision": "rev", "knowledge_generation": "g", "status": "delivered",
              "decision_receipt": receipt, "decision_view": view}
    chosen = delivered_method(result)
    assert chosen.item_revision == "narrow"
    assert chosen.declared_fields == ("backend", "engine", "model")
    assert view["items"][0] == common

    view["items"] = [common, engine]
    view["warnings"] = [{"ref": "r", "id": "narrow"}]
    assert delivered_method(result).item_revision == "common"
    view["warnings"] = []
    receipt["delivered"] = [common]
    assert delivered_method(result).item_revision == "common"
    receipt["delivered"].append(engine)
    engine["restrictions"] = ["check first"]
    assert delivered_method(result).item_revision == "common"
    engine["restrictions"] = []
    engine["requires"][0]["use"] = "observation"
    assert delivered_method(result).item_revision == "common"


def _sequential_time_project(
    project, capsys, monkeypatch, percent, guard, *, kind="absolute", target=9.95,
):
    from tests.fixtures.target_review import calibrated_start

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    root = project[-1]
    path = root.with_name("guard.json")
    path.write_text(json.dumps(guard), encoding="utf-8")
    args = start_arguments(project, comparison=None, direction="minimize",
                           extra=["--reference-guard", str(path)])
    args = args[:args.index("--target-review")]
    for key, value in (("--metric-unit", "s"), ("--rounds", "2"),
                       ("--min-improvement-pct", str(percent))):
        args[args.index(key) + 1] = value
    overrides = {"protocol.profiling": "no", "protocol.target_kind": kind,
                 "protocol.target_value": target}
    run(approved_start(calibrated_start(args), overrides=overrides), capsys)
    run(["session", "baseline", "--session", str(root)], capsys)
    return root


def _two_windows(root, capsys, *, short=0.06):
    state = json.loads((root / "state.json").read_bytes())
    form = _evidence(state["best"]["sha256"], state["reference_epoch"])
    first, = form["optimization"]["candidates"]
    first["facts"]["unchanged_mask"] = True
    first.update(site="short", window_seconds=short, complete_window=True, other_work_fixed=True,
                 validation_seconds=2, on_critical_path=True)
    form["optimization"]["candidates"].append(
        {**first, "site": "long", "window_seconds": 0.2, "validation_seconds": 3})
    return _register(root, capsys, form)["agent_guidance"]["optimization"]


@pytest.mark.parametrize("percent,site", [(1, "long"), (0.5, "short")])
def test_sequential_round_threshold_can_exceed_the_final_gap(
    project, monkeypatch, capsys, percent, site,
):
    root = _sequential_time_project(project, capsys, monkeypatch, percent,
                                    {"max_rounds_without_refresh": 3})
    result = _two_windows(root, capsys)
    assert result["advice"]["site"] == site
    assert result["round_required_saving_seconds"] == percent / 10
    assert result["final_target_gap_seconds"] == 0.05
    assert result["required_saving_seconds"] == percent / 10
    assert result["estimated_saving_seconds"] is None


@pytest.mark.parametrize("percent,kind,target,required,site", [
    (1, "absolute", 9.95, 0.09975000000000002, "long"),
    (0.5, "relative_improvement_pct", 1, 0.09975000000000002, "long"),
    (0.5, "absolute", 9.875250000000001, 0.09975, "short"),
])
def test_complete_window_respects_the_recorded_decimal_boundary(
    project, monkeypatch, capsys, percent, kind, target, required, site,
):
    # The median of 9.97 and 9.98 is recorded as 9.975000000000001.
    (project[0] / "config.json").write_text('{"metric": 9.975000000000001}', encoding="utf-8")
    root = _sequential_time_project(project, capsys, monkeypatch, percent,
                                    {"max_rounds_without_refresh": 3}, kind=kind, target=target)
    result = _two_windows(root, capsys, short=0.09975)
    assert result["advice"]["site"] == site
    assert result["required_saving_seconds"] == required


def test_elapsed_reference_precludes_an_edit_without_an_extra_probe(project, monkeypatch, capsys):
    root = _sequential_time_project(project, capsys, monkeypatch, 1, {"max_age_seconds": 120})
    plan = json.loads((root / "plan.json").read_bytes())
    _two_windows(root, capsys)
    state = json.loads((root / "state.json").read_bytes())

    now = state["reference_guard_state"]["established_at"]
    for delta, reason in ((121, "stale_reference"), (120, "eligible")):
        monkeypatch.setattr(pre_edit, "time", SimpleNamespace(time=lambda: now + delta))
        outcome = pre_edit._assess(plan, state)
        assert outcome.reason == reason
        assert (outcome.advice is None) == (delta > 120)


def test_refresh_reuses_the_open_slot_but_expired_references_cannot_offer_a_trial(
    project, monkeypatch, capsys,
):
    root = _sequential_time_project(project, capsys, monkeypatch, 1,
                                    {"max_rounds_without_refresh": 1})
    candidate = project[0]

    def attempt(score, expected=0):
        (candidate / "config.json").write_text(json.dumps({"metric": score}), encoding="utf-8")
        args = ["session", "round", "--session", str(root), "--candidate", str(candidate),
                "--hypothesis", "Change the synthetic metric"]
        assert main(args) == expected
        return json.loads(capsys.readouterr().out)

    assert _two_windows(root, capsys)["reason"] == "eligible"
    attempt(9.8)
    expired = _two_windows(root, capsys)
    assert expired["reason"] == "stale_reference" and expired["advice"] is None
    blocked = attempt(9.6, expected=2)
    assert blocked["reference_block_reason"] == "reference_rounds_exceeded"
    run(["session", "refresh-references", "--session", str(root),
         "--drift", "--reason", "Synthetic reference refresh"], capsys)
    current = _two_windows(root, capsys)
    assert current["reference_epoch"] == 1 and current["reason"] == "eligible"
    assert current["round_required_saving_seconds"] == 0.098
    assert current["final_target_gap_seconds"] == 0
    assert current["advice"]["site"] == "long"
    assert attempt(9.6)["completed_rounds"] == 2


def test_after_refresh_the_measured_initial_limit_can_exceed_the_parent_minimum():
    plan = {"schema_version": 4, "selection": {"direction": "minimize"},
            "evaluation_settings": {"metric_unit": "s", "min_improvement_pct": 1,
                                    "cumulative_regression_limit": 2},
            "performance_target": {"target_kind": "relative_improvement_pct", "target_value": 5}}
    state = {"best": {"score": 11}, "initial_reference": {"score": 10},
             "comparison_parent": {"score": 11}}
    assert pre_edit._savings(plan, state) == {
        "round_required_saving_seconds": 0.8, "final_target_gap_seconds": 1.5,
        "required_saving_seconds": 1.5,
    }
