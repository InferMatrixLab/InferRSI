"""Current, settled attempts drive feedback. A change of incumbent is optional."""

import json
import time
from copy import deepcopy

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.records import agent_trace
from tests.apps.test_optimization_session import round_arguments, start_args
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start_arguments, submit
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.search_profiler import fake_msprof as fake_msprof


def _run(capsys, args):
    assert main(args) == 0
    view = json.loads(capsys.readouterr().out)
    return view.get("receipt", view), view.get("agent_guidance", {}).get("optimization")


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("static", [False, True])
def test_same_retained_source_still_gets_a_new_assessment(
    project, capsys, monkeypatch, fake_msprof, sequential, static,
):
    candidate, _, _, root = project
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    extra = ["--profiling", "auto"]
    if static:
        extra.extend(["--candidate-pre-check", "l0"])
    if sequential:
        guard = root.with_name("guard.json")
        guard.write_text(json.dumps({"max_rounds_without_refresh": 3}), encoding="utf-8")
        extra.extend(["--reference-guard", str(guard)])
    args = start_arguments(project, comparison=None if sequential else "abba", extra=extra)
    _run(capsys, approved_start(args, overrides={"protocol.profiling": "yes"}))
    if sequential:
        _run(capsys, ["session", "baseline", "--session", str(root)])
    _run(capsys, diagnosis_args(root, "session"))
    outcomes = []
    for score in (20, 15, 25):
        (candidate / "config.json").write_text(json.dumps({"metric": score}), encoding="utf-8")
        receipt, update = _run(capsys, ["session", "round", "--session", str(root),
                                       "--candidate", str(candidate),
                                       "--hypothesis", "One synthetic configuration change"])
        assert update["source"] == receipt["best"]["sha256"]
        assert update["measurement"]["value"] == score
        assert update["reference_epoch"] == receipt.get("reference_epoch")
        assert update["round"] == receipt["completed_rounds"]
        outcomes.append(update)
    win, loss, last = outcomes
    assert win["selected"] and win["reason"] == "advanced"
    assert win["focus"]["name"] and win["focus"]["capture_id"]
    assert loss["source"] == win["source"] and loss["attempt_id"] != win["attempt_id"]
    assert not loss["selected"] and loss["reason"] == "incumbent_retained"
    assert loss["verdict"] == ("FAIL" if sequential else "PASS")
    assert loss["measurement"]["retained_value"] == 20
    if sequential:
        assert loss["measurement"]["change_basis"] == "relative_percent"
        assert loss["measurement"]["initial_change"] == 50
        assert loss["measurement"]["parent_change"] == -25
    assert loss["focus"] is None and loss["advice"]["falsifier"]
    assert last["selected"] and last["advice"] is None
    assert not _run(capsys, ["session", "status", "--session", str(root)])[1]
    assert not _run(capsys, ["session", "status", "--session", str(root),
                             "--round-receipt", "2"])[1]


def _start(capsys, task, root, asynchronous=False, *, policy=None):
    if asynchronous:
        execution = {"box": "off", "async_overlap": True, "adapter": "python_worker"}
        (task / "task.json").write_text(json.dumps({"round_execution": execution}))
    args = ["session", "start", "benchmark", *start_args(task, root)[3:]]
    if policy:
        args.extend(["--round-mode", policy])
    _run(capsys, args)
    _run(capsys, diagnosis_args(root, "session"))


@pytest.mark.parametrize("guidance, legacy", [("0", False), ("1", True)])
def test_settlement_request_requires_guidance_and_the_primary_session_cli(
    task, tmp_path, capsys, monkeypatch, guidance, legacy,
):
    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "0")
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", guidance)
    monkeypatch.setenv("INFERRSI_AGENT_SETTLEMENT_ADVICE", "1")
    _start(capsys, task, root)
    args = round_arguments(root, 2)
    receipt, update = _run(capsys, args if legacy else args[1:])
    assert receipt["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert update is None and not (root / agent_trace.FILENAME).exists()


@pytest.mark.parametrize("knowledge", ["on", "off"])
def test_untraced_round_advice_is_a_per_call_request(
    task, tmp_path, capsys, monkeypatch, knowledge,
):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "0")
    root = tmp_path / "session"
    _run(capsys, ["session", "start", "benchmark", *start_args(task, root)[3:],
                  "--knowledge", knowledge])
    _run(capsys, diagnosis_args(root, "session"))
    before = (root / "plan.json").read_bytes()
    for score, setting in [(2, "true"), (3, "1"), (4, None)]:
        args = round_arguments(root, score)[1:]
        if setting is None:
            monkeypatch.delenv("INFERRSI_AGENT_SETTLEMENT_ADVICE")
        else:
            monkeypatch.setenv("INFERRSI_AGENT_SETTLEMENT_ADVICE", setting)
        assert main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["latest_observation"]["assessment"]["verdict"] == "PASS"
        if setting == "1":
            assert result["agent_guidance"]["optimization"]["measurement"]["value"] == score
            assert "knowledge" not in result["agent_guidance"]
        else:
            assert "agent_guidance" not in result
        assert not (root / agent_trace.FILENAME).exists()
        assert (root / "plan.json").read_bytes() == before


@pytest.mark.parametrize("mode", ["00", "01", "10", "11"])
def test_synchronous_feedback_respects_the_host_and_quality_gate(
    task, tmp_path, monkeypatch, capsys, mode,
):
    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", mode[0])
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", mode[1])
    # The stock failure has no quality observation. Supply one only on the next attempt.
    with (task / "benchmark.py").open("a", encoding="utf-8") as stream:
        stream.write(
            "if value == 3:\n"
            "    failed = dict(status='completed', verdict='FAIL', score=value, "
            "quality_passed=False, eligible=False)\n"
            "    (output/'result.json').write_text(json.dumps(failed))\n"
        )
    _start(capsys, task, root)
    monkeypatch.setenv("INFERRSI_AGENT_SETTLEMENT_ADVICE", "1" if mode == "10" else "0")
    unknown, gap = _run(capsys, round_arguments(root, 0)[1:])
    assert unknown["latest_observation"]["assessment"]["verdict"] == "FAIL"
    if mode[0] == "1":
        assert gap["quality_passed"] is None and gap["reason"] == "evidence_gap"
    receipt, update = _run(capsys, round_arguments(root, 3)[1:])
    assert receipt["latest_observation"]["assessment"]["quality_passed"] is False
    assert (root / agent_trace.FILENAME).exists() is (mode == "11")
    if mode[0] == "0":
        assert update is None
    else:
        assert update["reason"] == "quality_failed"
        assert not update["selected"] and update["advice"]["condition"] == "correctness"


@pytest.mark.parametrize("recorded", [True, False])
def test_wait_can_exhaust_the_search_window_while_verifying_the_runtime(
    task, tmp_path, monkeypatch, capsys, recorded,
):
    from inferrsi.harness import manager

    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    _start(capsys, task, root, asynchronous=True)
    submitted, _ = _run(capsys, round_arguments(root, 2)[1:])
    state = json.loads((root / "state.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    cutoff = state["deadline"] - plan["final_reserve_seconds"]
    identity = manager.session_runtime_identity
    args = ["session", "wait", "--session", str(root), "--until", "settled"]

    def verify():
        value = identity()
        monkeypatch.setattr(time, "time", lambda: cutoff)
        return value

    monkeypatch.setattr(manager, "session_runtime_identity", verify)
    if not recorded:
        monkeypatch.setattr(agent_trace, "observe_guidance", lambda *a, **kw: False)
    assert main(args) == 0
    view = json.loads(capsys.readouterr().out)
    receipt, hint = view.get("receipt", view), view.get("agent_guidance", {})
    assert time.time() == cutoff and receipt["remaining_search_seconds"] > 0
    assert receipt["verdict"] == "PASS"
    assert receipt["next_action"] == "edit_candidate_and_submit_round"
    assert {"round", "before_wait", "knowledge"}.isdisjoint(hint)
    final = ["consider_independent_final"] if receipt.get("can_finalize") else []
    assert hint.get("suggestions", []) == final
    # The positive-budget receipt expired before reservation. Only a fresh wait
    # may deliver the no-action assessment under its new budget.
    key = ("settlement", None, submitted["attempt_id"])
    assert "optimization" not in hint and not agent_trace.guidance_already_offered(root, key)
    repeated, retry = _run(capsys, args)
    assert repeated["observation"] == receipt["observation"]
    if recorded:
        assert retry["attempt_id"] == submitted["attempt_id"]
        assert not retry["search_available"] and retry["advice"] is None
    else:
        assert retry is None
    assert _run(capsys, args)[1] is None


@pytest.mark.parametrize("policy", ["exact", "up_to"])
@pytest.mark.parametrize("crossing", ["reject", "locked", "committed", "fallback"])
def test_wait_rechecks_budget_after_trace_write(
    task, tmp_path, monkeypatch, capsys, policy, crossing,
):
    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    _start(capsys, task, root, asynchronous=True, policy=policy)
    submitted, _ = _run(capsys, round_arguments(root, 2)[1:])
    plan = json.loads((root / "plan.json").read_bytes())
    state = json.loads((root / "state.json").read_bytes())
    cutoff = state["deadline"] - plan["final_reserve_seconds"]
    args = ["session", "wait", "--session", str(root), "--until", "settled"]
    key = ("settlement", None, submitted["attempt_id"])
    marker = agent_trace._guidance_marker(key)
    append = agent_trace._append
    lock_writer = agent_trace._lock_writer
    crossed = False

    def expire():
        nonlocal crossed
        assert not crossed and time.time() < cutoff
        crossed = True
        monkeypatch.setattr(time, "time", lambda: cutoff + 0.036)

    def delayed(path, line, once=None, **kwargs):
        if not crossed and json.loads(line)["type"] == "guidance":
            if once == marker and crossing == "fallback":
                return False  # Only the subsequent ordinary write is slow.
            assert once == (None if crossing == "fallback" else marker)
            if crossing == "committed":
                assert append(path, line, once, **kwargs)
                expire()  # The marker is already durable when presentation resumes.
                return True
            if crossing == "locked":
                # Successful file locking must not admit an expired reservation.
                def after_lock(fd):
                    lock_writer(fd)
                    expire()

                with monkeypatch.context() as slow:
                    slow.setattr(agent_trace, "_lock_writer", after_lock)
                    return append(path, line, once, **kwargs)
            expire()
            if crossing == "reject":
                raise BlockingIOError
        return append(path, line, once, **kwargs)

    monkeypatch.setattr(agent_trace, "_append", delayed)
    assert main(args) == 0
    view = json.loads(capsys.readouterr().out)
    receipt, hint = view.get("receipt", view), view.get("agent_guidance", {})
    assert crossed and receipt["remaining_search_seconds"] > 0
    assert receipt["verdict"] == "PASS"
    assert receipt["next_action"] == "edit_candidate_and_submit_round"
    assert {"round", "before_wait", "knowledge"}.isdisjoint(hint)
    final = ["consider_independent_final"] if policy == "up_to" else []
    assert hint.get("suggestions", []) == final
    assert agent_trace.guidance_already_offered(root, key) is (crossing == "committed")
    if crossing == "committed":
        update = hint["optimization"]
        assert update["attempt_id"] == submitted["attempt_id"]
        assert not update["search_available"] and update["advice"] is None
    else:
        assert "optimization" not in hint
    repeated, retry = _run(capsys, args)
    assert repeated["observation"] == receipt["observation"]
    if crossing == "committed":
        assert retry is None
    else:
        assert retry["attempt_id"] == submitted["attempt_id"]
        assert not retry["search_available"] and retry["advice"] is None
    assert agent_trace.guidance_already_offered(root, key) is (crossing == "committed")
    assert agent_trace.guidance_already_offered(root, (*key, "no_action")) is (
        crossing != "committed")
    assert _run(capsys, args)[1] is None


@pytest.mark.parametrize("rejection", ["different_runtime", "unreadable_runtime", "changed_state"])
def test_wait_keeps_receipt_read_only_when_runtime_verification_fails(
    task, tmp_path, monkeypatch, capsys, rejection,
):
    from inferrsi.apps.cli import evaluation_window
    from inferrsi.harness import manager

    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    _start(capsys, task, root, asynchronous=True)
    submitted, _ = _run(capsys, round_arguments(root, 2)[1:])
    args = ["session", "wait", "--session", str(root), "--until", "settled"]
    plan = json.loads((root / "plan.json").read_bytes())
    state = json.loads((root / "state.json").read_bytes())
    cutoff = state["deadline"] - plan["final_reserve_seconds"]
    identity = manager.session_runtime_identity

    with monkeypatch.context() as delayed:
        def verify():
            runtime = identity()
            delayed.setattr(time, "time", lambda: cutoff)
            if rejection == "unreadable_runtime":
                raise OSError("unavailable")
            if rejection == "changed_state":
                delayed.setattr(evaluation_window, "snapshot", lambda *args: None)
                return runtime
            return {}

        delayed.setattr(manager, "session_runtime_identity", verify)
        assert main(args) == 0
        view = json.loads(capsys.readouterr().out)
        receipt, hint = view.get("receipt", view), view.get("agent_guidance", {})
        assert time.time() == cutoff and receipt["remaining_search_seconds"] > 0
        assert receipt["verdict"] == "PASS"
        if rejection == "changed_state":
            # The runtime still matches. The post-read snapshot check can suppress
            # settlement advice, while the authoritative receipt remains usable.
            assert receipt["next_action"] == "edit_candidate_and_submit_round"
            assert "read_only" not in receipt
            assert {"optimization", "round", "before_wait", "knowledge"}.isdisjoint(hint)
        else:
            assert receipt["read_only"] is True
            assert receipt["can_finalize"] is False and receipt["can_continue"] is False
            assert receipt["next_action"] == "restore_frozen_runtime"
            assert {"optimization", "round", "before_wait", "knowledge"}.isdisjoint(hint)
            assert hint["suggestions"] == ["restore_frozen_runtime"]
    # The failed check preserved the authoritative receipt and did not reserve an offer.
    again, update = _run(capsys, args)
    assert again["observation"] == receipt["observation"]
    assert update["attempt_id"] == submitted["attempt_id"] and update["search_available"]


def test_wait_rechecks_the_snapshot_after_verifying_the_runtime(
    task, tmp_path, monkeypatch, capsys,
):
    from inferrsi.apps.cli import evaluation_window
    from inferrsi.harness import manager

    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    _start(capsys, task, root, asynchronous=True)
    submitted, _ = _run(capsys, round_arguments(root, 2)[1:])
    args = ["session", "wait", "--session", str(root), "--until", "settled"]
    original = manager.session_runtime_identity
    snapshot = evaluation_window.snapshot
    scanned = False

    def verify():
        nonlocal scanned
        value = original()
        scanned = True
        return value

    def advancing(*a):
        state = snapshot(*a)
        return {**state, "pending": {"round": 2}} if scanned else state

    with monkeypatch.context() as busy:
        busy.setattr(manager, "session_runtime_identity", verify)
        busy.setattr(evaluation_window, "snapshot", advancing)
        first, skipped = _run(capsys, args)
        assert scanned and first["verdict"] == "PASS" and skipped is None
    # The original wait made no reservation. A fresh read can still offer.
    second, update = _run(capsys, args)
    assert second["observation"] == first["observation"]
    assert update["attempt_id"] == submitted["attempt_id"]


@pytest.mark.parametrize("explicit_first", [False, True])
def test_wait_rechecks_the_active_attempt_and_never_reissues_the_offer(
    task, tmp_path, monkeypatch, capsys, explicit_first,
):
    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    _start(capsys, task, root, asynchronous=True)
    from inferrsi.harness import manager

    identity = manager.session_runtime_identity
    scans = []

    def counted():
        scans.append(True)
        return identity()

    monkeypatch.setattr(manager, "session_runtime_identity", counted)
    for score in (2, 1.5):
        submission, update = _run(capsys, round_arguments(root, score)[1:])
        assert submission["status"] == "submitted" and update is None
        implicit = ["session", "wait", "--session", str(root), "--until", "settled"]
        explicit = [*implicit, "--attempt", submission["attempt_id"]]
        first, other = (explicit, implicit) if explicit_first else (implicit, explicit)
        scans.clear()
        if score == 2:
            # A historical benchmark wait still returns the stored verdict. Its receipt
            # lacks the read_only field that normally accompanies a runtime mismatch.
            from inferrsi.harness.manager import _runtime

            with monkeypatch.context() as old:
                old.setattr(_runtime, "files", lambda _: tmp_path)
                stale, skipped = _run(capsys, first)
                assert stale["authoritative"] and stale["reached"] == "settled"
                assert stale["verdict"] == "PASS" and skipped is None
                assert len(scans) == 1
                scans.clear()
            # This attempt has not delivered a settlement offer yet. The private
            # handoff may satisfy the same-command positive control without an
            # identity scan. A later independent preview must still rescan.
            from inferrsi.apps.cli.settlement import current_settlement
            from inferrsi.harness.manager._async_round import _WaitReceipt

            plan = json.loads((root / "plan.json").read_bytes())
            retained = _WaitReceipt(stale)
            retained._wait_runtime_identity = plan["runtime_identity"]
            with monkeypatch.context() as same_command:
                same_command.setattr(
                    manager, "session_runtime_identity",
                    lambda: (_ for _ in ()).throw(AssertionError("unexpected scan")),
                )
                assert current_settlement(
                    root, plan, "wait", retained, submission["attempt_id"],
                    offering=True, checked_runtime_identity=plan["runtime_identity"],
                ) is not None
            # Observing that copy must not consume the matching runtime's first offer.
        result, update = _run(capsys, first)
        assert result["authoritative"] is True and result["reached"] == "settled"
        assert update["attempt_id"] == submission["attempt_id"]
        assert update["reason"] == ("advanced" if score == 2 else "incumbent_retained")
        assert len(scans) == 1
        token = update["attempt_id"]
        assert agent_trace.guidance_already_offered(root, ("settlement", None, token))
        assert not agent_trace.guidance_already_offered(root, ("settlement", 1, token))
        assert not agent_trace.guidance_already_offered(root, ("read", None, token))
        before = (root / "state.json").read_bytes()
        for wait in (other, first):
            again, repeat = _run(capsys, wait)
            assert again["observation"] == result["observation"] and repeat is None
        # Each CLI wait is a separate command and therefore rechecks the runtime.
        assert len(scans) == 3
        assert (root / "state.json").read_bytes() == before
        if score == 2:
            previous = explicit
    assert _run(capsys, previous)[1] is None
    from inferrsi.apps.cli.settlement import current_settlement

    plan = json.loads((root / "plan.json").read_bytes())
    stamp = result["attempt_id"]

    def preview(value):
        return current_settlement(root, plan, "wait", value, stamp)

    assert len(scans) == 4
    assert preview(result)["attempt_id"] == stamp
    assert len(scans) == 5  # An independent preview still verifies the runtime.
    for key, value in (("reached", "measured"), ("authoritative", False), ("timed_out", True),
                       ("exit_code", 2),
                       ("attempt_id", "0"*32), ("reference_epoch", 1), ("pending", {"round": 3})):
        assert preview({**result, key: value}) is None
    mismatched = deepcopy(result)
    mismatched["latest_observation"]["assessment"]["score"] = 99
    assert preview(mismatched) is None
    assert current_settlement(root, plan, "wait", result, "b" * 32) is None

    # An independent preview never trusts a retained in-process handoff.
    from inferrsi.harness.manager._async_round import _WaitReceipt

    retained = _WaitReceipt(result)
    retained._wait_runtime_identity = plan["runtime_identity"]
    with monkeypatch.context() as changed:
        scans = []

        def count_identity():
            scans.append(True)
            return {"changed": "runtime"}

        changed.setattr(manager, "session_runtime_identity", count_identity)
        assert current_settlement(root, plan, "wait", retained, stamp) is None
        assert len(scans) == 1


@pytest.mark.parametrize("failure", ["import", "presentation"])
def test_optional_settlement_failure_preserves_provisional_guidance(tmp_path, monkeypatch, failure):
    import sys
    from types import SimpleNamespace

    from inferrsi.apps.cli import orchestration, settlement

    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    plan = {"task_source": "project", "knowledge_allowed": True}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    stamp = "d" * 32
    args = SimpleNamespace(session=tmp_path, command="session",
                           session_action="wait", attempt=stamp)
    receipt = {"attempt_id": stamp, "authoritative": False, "round_number": 1,
               "progress": {"attempt_id": stamp, "round_number": 1, "stage": "measured",
                            "authoritative": False, "verdict": None, "schema_version": 1,
                            "clock": "time.time"}}
    original = orchestration.guidance(tmp_path, "wait", receipt, plan, stamp)
    assert original["progress"] == "provisional"
    assert "wait_for_settlement" in original["suggestions"]
    if failure == "import":
        monkeypatch.setitem(sys.modules, settlement.__name__, None)
    else:
        monkeypatch.setattr(settlement, "offer", lambda *a, **kw: 1 / 0)
    assert orchestration.present(args, receipt) == {"receipt": receipt, "agent_guidance": original}


@pytest.mark.parametrize("overlap", [False, True])
def test_packaged_rejection_before_execution_is_a_settled_round(
    task, tmp_path, capsys, monkeypatch, overlap,
):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    if overlap:
        execution = {"box": "off", "async_overlap": True, "adapter": "python_worker"}
        (task / "task.json").write_text(json.dumps({"round_execution": execution}))
    root = tmp_path / "session"
    path = "scheduler/policy.py"
    policy = {"version": 1, "allow": [{"path": path, "setting": "quantization", "value": "awq"}]}
    (task / "s0-precision.json").write_text(json.dumps(policy))
    _run(capsys, ["session", "start", "benchmark", *start_args(task, root)[3:],
                  "--multistage", "--candidate-target-path", path])
    _run(capsys, diagnosis_args(root, "session"))
    command = round_arguments(root, 2)[1:]
    (root / "work/candidate.py").write_text("FACTOR = 2\nquantization = 'int4'\n")
    receipt, update = _run(capsys, command)
    latest = receipt["latest_observation"]
    assert latest["pre_check"]["verdict"] == "FAIL" and latest["execution"] is None
    assert latest["assessment"]["status"] == "candidate_failure"
    assert receipt["completed_rounds"] == 1
    assert update and update["verdict"] == "FAIL" and update["quality_passed"] is None
    assert update["reason"] == "evidence_gap" and update["advice"]["condition"] == "pre_check"
    assert _run(capsys, ["session", "status", "--session", str(root)])[1] is None


@pytest.mark.parametrize("sequential", [False, True])
def test_project_rejection_before_execution_has_no_metric(project, capsys, monkeypatch, sequential):
    candidate, _, _, root = project
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "0")
    extra = ["--multistage"]
    if sequential:
        guard = root.with_name("guard.json")
        guard.write_text(json.dumps({"max_rounds_without_refresh": 3}))
        extra.extend(["--reference-guard", str(guard)])
    args = start_arguments(project, comparison=None if sequential else "abba", extra=extra)
    _run(capsys, approved_start(args, overrides={"protocol.profiling": "no"}))
    if sequential:
        _run(capsys, ["session", "baseline", "--session", str(root)])
    _run(capsys, diagnosis_args(root, "session"))
    monkeypatch.setenv("INFERRSI_AGENT_SETTLEMENT_ADVICE", "1")
    (candidate / "engine.py").write_text("def invalid(:\n")
    receipt, update = _run(capsys, ["session", "round", "--session", str(root),
                                    "--candidate", str(candidate),
                                    "--hypothesis", "Check an edit"])
    latest = receipt["latest_observation"]
    assert latest["pre_check"]["verdict"] == "FAIL" and latest["execution"] is None
    assert latest["assessment"]["status"] == "candidate_failure"
    assert receipt["completed_rounds"] == 1
    assert update and update["quality_passed"] is None and update["measurement"]["value"] is None
    assert update["advice"]["condition"] == "pre_check"


def _staged_service(tmp_path):
    from inferrsi.harness.records import service_io

    stamp = "a" * 32
    path = "frozen/formal.json"
    formal = {"protocol_id": "formal-v2", "ranking": ["throughput"]}
    (tmp_path / "frozen").mkdir()
    (tmp_path / path).write_text(json.dumps(formal))
    stage = {"stage_id": "formal", "stage_protocol": path, "protocol_id": formal["protocol_id"]}
    transitions = [{"stage_id": "formal", "settings": formal, "stage_protocol": path}]
    plan = {"task_source": "project", "schema_version": service_io.ATTEMPT_PLAN_SCHEMA,
            "selection": {"ranking": ["latency"]}, "stage_transitions": transitions,
            "round_limit": 4, "final_reserve_seconds": 10,
            "evaluation_settings": {"protocol_id": "initial",
            "staged_evaluation": {"initial_stage_id": "quick"}}}
    switch = {"kind": "refresh", "attempt_id": "e" * 32, "execution": {},
              "switch_target": "formal", "assessment": {"verdict": "PASS"},
              "stage_protocol": path}
    context = {"reference_epoch": 1, "conditions": {"id": "live"}}
    best = {**context, "attempt_id": "c" * 32, "revision": "before",
            "measurements": {"values": {"throughput": 80}}}
    metrics = {"throughput": {"value": 70, "unit": "req/s", "parent_change": -12.5,
                              "thresholds": {"threshold_type": "relative_percent"}}}
    latest = {**stage, **context, "kind": "round", "execution": {},
              "path": f"rounds/round-2/attempt-{stamp}",
              "round_number": 2, "attempt_id": stamp, "async_round": True, "selected": False,
              "best_after": best, "assessment": {"verdict": "FAIL", "quality_passed": True,
                                                "performance": {"metrics": metrics}}}
    shared = {**stage, **context, "state": "active",
              "requires_current_conditions_acceptance": False,
              "best": best, "initial_reference": best, "comparison_parent": best}
    slot = {"terminal": True, "stage_id": "formal", "number": 2, "reference_epoch": 1,
            "attempt_ids": [stamp]}
    state = {**shared, "schema_version": 2, "rounds": [{}, slot], "attempts": [switch, latest],
             "stagnation": {"events": []}, "final": None, "pending": None,
             "stage_transitions": transitions, "stage_index": 1, "deadline": time.time() + 90}
    receipt = {**shared, "round_number": 2, "attempt_id": stamp, "completed_rounds": 2,
               "latest_observation": latest, "observation": latest, "reached": "settled",
               "authoritative": True, "remaining_search_seconds": 60, "round_limit": 4,
               "next_action": "edit_candidate_and_submit_round"}
    return plan, state, receipt


def test_backfill_can_restore_time_on_the_same_service_attempt(tmp_path, monkeypatch):
    from inferrsi.apps.cli.settlement import offer

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    state["deadline"] = 100
    monkeypatch.setattr(time, "time", lambda: 90.25)
    key = ("settlement", state["reference_epoch"], receipt["attempt_id"])
    (tmp_path / "state.json").write_text(json.dumps(state))
    expired = {**receipt, "remaining_search_seconds": 0}
    # A profile can still be preparing an older round before pending becomes visible.
    assert offer(tmp_path, plan, "wait", expired)["optimization"]["advice"] is None
    assert offer(tmp_path, plan, "wait", expired) is None
    assert agent_trace.guidance_already_offered(tmp_path, (*key, "no_action"))
    assert not agent_trace.guidance_already_offered(tmp_path, key)
    state["profiling_accounting"] = {"profile": {"elapsed_seconds": 2.25}}
    (tmp_path / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr(time, "time", lambda: 91.25)
    fresh = {**receipt, "remaining_search_seconds": 1}
    assert offer(tmp_path, plan, "wait", fresh)["optimization"]["advice"]
    assert agent_trace.guidance_already_offered(tmp_path, key)
    assert offer(tmp_path, plan, "wait", fresh) is None


@pytest.mark.parametrize("concurrent", [False, True])
def test_an_action_supersedes_any_later_no_action_offer(tmp_path, monkeypatch, concurrent):
    from inferrsi.apps.cli.settlement import offer

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    (tmp_path / "state.json").write_text(json.dumps(state))
    key = ("settlement", state["reference_epoch"], receipt["attempt_id"])
    append = agent_trace._append
    accepted = []

    def admit_action():
        accepted.append(offer(tmp_path, plan, "wait", receipt)["optimization"]["advice"])

    def before_lock(*args, **kwargs):
        monkeypatch.setattr(agent_trace, "_append", append)
        admit_action()
        return append(*args, **kwargs)

    if concurrent:
        monkeypatch.setattr(agent_trace, "_append", before_lock)
    else:
        admit_action()
    expired = {**receipt, "remaining_search_seconds": 0}
    assert offer(tmp_path, plan, "wait", expired) is None
    assert len(accepted) == 1 and accepted[0]
    assert agent_trace.guidance_already_offered(tmp_path, key)
    assert not agent_trace.guidance_already_offered(tmp_path, (*key, "no_action"))


@pytest.mark.parametrize("late", [False, True])
def test_unmatched_wait_fallback_uses_the_live_service_cutoff(tmp_path, monkeypatch, late):
    from inferrsi.apps.cli.orchestration import _round_or_wait, guidance

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    state.update(deadline=100, profiling_accounting={"old": {"elapsed_seconds": 5}})
    (tmp_path / "state.json").write_text(json.dumps(state))
    # A wait can return an older observation alongside today's campaign status.
    old = {**receipt["observation"], "reference_epoch": 0}
    receipt.update(latest_observation=old, observation=old, remaining_search_seconds=0.5,
                   can_finalize=True)
    monkeypatch.setattr(time, "time", lambda: 94.5)

    def fail(fd):
        if late:
            monkeypatch.setattr(time, "time", lambda: 95)
        raise BlockingIOError

    monkeypatch.setattr(agent_trace, "_lock_writer", fail)
    hint = guidance(tmp_path, "wait", receipt, plan)
    assert "round" in hint
    result = _round_or_wait(tmp_path, "wait", receipt, plan, None, hint)
    assert "optimization" not in result
    assert "consider_independent_final" in result["suggestions"]
    assert ("round" in result) is not late
    assert ("before_wait" in result) is not late


@pytest.mark.parametrize("during", ["reservation", "fallback"])
def test_new_pending_attempt_before_trace_admission_retires_old_offer(
    tmp_path, monkeypatch, during,
):
    from inferrsi.apps.cli.orchestration import _round_or_wait, guidance

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    (tmp_path / "state.json").write_text(json.dumps(state))
    key = ("settlement", state["reference_epoch"], receipt["attempt_id"])
    lock = agent_trace._lock_writer
    calls = []

    def advance(fd):
        lock(fd)
        calls.append(True)
        if len(calls) == 1 and during == "fallback":
            raise BlockingIOError
        state["pending"] = {"attempt_id": "b" * 32}
        (tmp_path / "state.json").write_text(json.dumps(state))

    monkeypatch.setattr(agent_trace, "_lock_writer", advance)
    hint = guidance(tmp_path, "wait", receipt, plan)
    assert "round" in hint
    assert _round_or_wait(tmp_path, "wait", receipt, plan, None, hint) is None
    assert calls and state["pending"]
    assert not agent_trace.guidance_already_offered(tmp_path, key)
    assert agent_trace.read_events(tmp_path) == ([], 0)


@pytest.mark.parametrize("advance", ["pending", "complete", "refresh"])
def test_new_attempt_before_first_snapshot_retires_stale_guidance(tmp_path, monkeypatch, advance):
    from inferrsi.apps.cli.orchestration import _round_or_wait, guidance

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    if advance == "pending":
        state["pending"] = {"attempt_id": "b" * 32}
    elif advance == "refresh":
        state.update(reference_epoch=2, conditions={"id": "updated"},
                     requires_current_conditions_acceptance=True)
    else:
        state["rounds"].append({"number": 3})
    (tmp_path / "state.json").write_text(json.dumps(state))
    hint = guidance(tmp_path, "wait", receipt, plan)
    assert "round" in hint
    assert _round_or_wait(tmp_path, "wait", receipt, plan, None, hint) is None
    assert not (tmp_path / agent_trace.FILENAME).exists()


@pytest.mark.parametrize("finished", [False, True])
def test_open_service_slot_preserves_current_diagnosis_only(tmp_path, monkeypatch, finished):
    from inferrsi.apps.cli.orchestration import _round_or_wait, guidance

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    state["rounds"][0]["terminal"] = True
    state["rounds"][-1]["terminal"] = finished
    plan["round_limit"] = receipt["round_limit"] = 2
    # The requested observation predates a refresh. A slot awaiting retry
    # counts as allocated but does not consume a completed round.
    state.update(reference_epoch=2, requires_current_conditions_acceptance=True)
    receipt.update(reference_epoch=2, requires_current_conditions_acceptance=True,
                   completed_rounds=1, allocated_rounds=2,
                   next_action="record_bottleneck_diagnosis")
    (tmp_path / "state.json").write_text(json.dumps(state))
    hint = guidance(tmp_path, "wait", receipt, plan)
    assert "record_measured_bottleneck" in hint["suggestions"]
    result = _round_or_wait(tmp_path, "wait", receipt, plan, None, hint)
    assert result == (None if finished else hint)
    assert "optimization" not in (result or {})


@pytest.mark.parametrize("after", ["pending", "unreadable", "expired"])
def test_admitted_offer_survives_the_last_snapshot(tmp_path, monkeypatch, after):
    from inferrsi.apps.cli import evaluation_window, orchestration

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    state["deadline"] = 100
    receipt["can_finalize"] = True
    monkeypatch.setattr(time, "time", lambda: 89.5)
    (tmp_path / "state.json").write_text(json.dumps(state))
    key = ("settlement", state["reference_epoch"], receipt["attempt_id"])
    snapshot = evaluation_window.snapshot
    checked = []

    def advance(*args):
        current = snapshot(*args)
        if agent_trace.guidance_already_offered(tmp_path, key):
            checked.append(True)
            if after == "unreadable":
                raise OSError
            if after == "pending":
                return {**current, "pending": {"attempt_id": "b" * 32}}
            monkeypatch.setattr(time, "time", lambda: 90)
        return current

    monkeypatch.setattr(evaluation_window, "snapshot", advance)
    hint = orchestration.guidance(tmp_path, "wait", receipt, plan)
    assert "round" in hint
    result = orchestration._round_or_wait(tmp_path, "wait", receipt, plan, None, hint)
    assert checked and result["optimization"]["advice"] is None
    assert not result["optimization"]["search_available"]
    assert result["optimization"]["action_withdrawn"] is True
    assert {"round", "before_wait", "knowledge"}.isdisjoint(result)
    assert result["suggestions"] == (["consider_independent_final"] if after == "expired" else [])


def test_expired_reopened_action_does_not_repeat_the_initial_assessment(tmp_path, monkeypatch):
    from inferrsi.apps.cli.settlement import offer

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    state["deadline"] = 100
    monkeypatch.setattr(time, "time", lambda: 90)
    (tmp_path / "state.json").write_text(json.dumps(state))
    closed = {**receipt, "remaining_search_seconds": 0}
    initial = offer(tmp_path, plan, "wait", closed)["optimization"]
    assert initial["advice"] is None and "action_withdrawn" not in initial
    state["profiling_accounting"] = {"profile": {"elapsed_seconds": 2}}
    (tmp_path / "state.json").write_text(json.dumps(state))
    append = agent_trace._append

    def delayed(*args, **kwargs):
        written = append(*args, **kwargs)
        monkeypatch.setattr(time, "time", lambda: 92)
        return written

    monkeypatch.setattr(agent_trace, "_append", delayed)
    late = offer(tmp_path, plan, "wait", receipt)["optimization"]
    assert late == {**initial, "action_withdrawn": True}
    assert offer(tmp_path, plan, "wait", closed) is None
    events, rejected = agent_trace.read_events(tmp_path)
    assert not rejected and len(events) == 2
    assert all("action_withdrawn" not in event for event in events)


def test_service_settlement_accounts_for_profiling_and_the_final_reserve(tmp_path, monkeypatch):
    from inferrsi.apps.cli.settlement import current_settlement

    plan, state, receipt = _staged_service(tmp_path)
    state["deadline"] = 100
    state["profiling_accounting"] = {"a": {"elapsed_seconds": 2}, "b": {"elapsed_seconds": 3}}
    (tmp_path / "state.json").write_text(json.dumps(state))
    for now, available in ((94.5, True), (95, False), (96, False)):
        monkeypatch.setattr(time, "time", lambda now=now: now)
        review = current_settlement(tmp_path, plan, "wait", receipt)
        assert review["search_available"] is available
        assert (review["advice"] is not None) is available
        assert receipt["remaining_search_seconds"] == 60


@pytest.mark.parametrize("written_at, available", [(94.5, True), (95, False)])
def test_settlement_write_uses_the_service_clock(tmp_path, monkeypatch, written_at, available):
    from inferrsi.apps.cli.settlement import offer

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    state["deadline"] = 100
    state["profiling_accounting"] = {"a": {"elapsed_seconds": 2}, "b": {"elapsed_seconds": 3}}
    (tmp_path / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr(time, "time", lambda: 94)
    append = agent_trace._append

    def delayed(*args, **kwargs):
        monkeypatch.setattr(time, "time", lambda: written_at)
        return append(*args, **kwargs)

    monkeypatch.setattr(agent_trace, "_append", delayed)
    first = offer(tmp_path, plan, "wait", receipt)
    assert time.time() == written_at and receipt["remaining_search_seconds"] == 60
    key = ("settlement", state["reference_epoch"], receipt["attempt_id"])
    assert agent_trace.guidance_already_offered(tmp_path, key) is available
    if available:
        assert first["optimization"]["search_available"] and first["optimization"]["advice"]
    else:
        assert first is None
        fresh = {**receipt, "remaining_search_seconds": 0}
        retry = offer(tmp_path, plan, "wait", fresh)["optimization"]
        assert not retry["search_available"] and retry["advice"] is None
        assert offer(tmp_path, plan, "wait", fresh) is None


def _service_direct_receipt(state, receipt):
    from inferrsi.harness.manager.static_round_view import public_static_round_record
    from inferrsi.harness.records import service_observations

    view = service_observations.selection_view(state, state["attempts"][-1:])
    direct = {k: v for k, v in receipt.items()
              if k not in {"observation", "authoritative", "reached", "attempt_id"}}
    return {**direct, "latest_observation": public_static_round_record(view["attempts"][-1]),
            "best": view["best"]}


@pytest.mark.parametrize("quality,condition", [(True, "offsets"), (False, "correctness")])
@pytest.mark.parametrize("wait", [False, True])
def test_failed_attempt_after_service_refresh_can_retry(tmp_path, quality, condition, wait):
    from inferrsi.apps.cli.guidance import search_available
    from inferrsi.apps.cli.settlement import current_settlement

    plan, state, receipt = _staged_service(tmp_path)
    state["requires_current_conditions_acceptance"] = True
    receipt.update(requires_current_conditions_acceptance=True,
                   next_action="submit_current_conditions_candidate")
    latest = state["attempts"][-1]
    latest["assessment"]["quality_passed"] = quality
    if not wait:
        del latest["async_round"]
        receipt = _service_direct_receipt(state, receipt)
    (tmp_path / "state.json").write_text(json.dumps(state))

    def assess(**changes):
        return current_settlement(tmp_path, plan, "wait" if wait else "round",
                                  {**receipt, **changes}, latest["attempt_id"])

    assert not search_available(receipt)  # No new pre-wait or component suggestions.
    assert search_available(
        {**receipt, "allocated_rounds": receipt["round_limit"] - 1}, settled_service=True,
    )
    assert not search_available(
        {**receipt, "allocated_rounds": receipt["round_limit"]}, settled_service=True,
    )
    review = assess()
    assert review["search_available"] and not review["selected"]
    assert review["advice"]["condition"] == condition
    assert assess(requires_current_conditions_acceptance=False) is None
    assert assess(reference_block_reason="refresh_required") is None
    assert assess(state="paused") is None
    assert assess(remaining_search_seconds=0)["advice"] is None
    assert assess(next_action="switch_evaluation_stage")["advice"] is None
    assert assess(next_action="refresh_reference")["advice"] is None
    plan["round_limit"] = receipt["completed_rounds"]
    assert assess(round_limit=plan["round_limit"])["advice"] is None


@pytest.mark.parametrize("recovery", ["use_recorded_runtime_version", "restore_frozen_runtime"])
def test_read_only_service_wait_cannot_consume_an_offer(tmp_path, monkeypatch, recovery):
    from inferrsi.apps.cli.settlement import offer

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    plan, state, receipt = _staged_service(tmp_path)
    (tmp_path / "state.json").write_text(json.dumps(state))
    assert offer(tmp_path, plan, "wait", {**receipt, "next_action": recovery}) is None
    assert not (tmp_path / agent_trace.FILENAME).exists()
    assert offer(tmp_path, plan, "wait", receipt)["optimization"]["search_available"]


@pytest.mark.parametrize("requested_async", [False, True])
def test_committed_precheck_rejection_needs_no_worker(tmp_path, requested_async):
    from inferrsi.apps.cli.settlement import current_settlement

    plan, state, receipt = _staged_service(tmp_path)
    plan["candidate_pre_check"] = "multistage"
    record = state["attempts"][-1]
    if not requested_async:
        record.pop("async_round")
    record.update(assessment={"verdict": "FAIL"}, execution={"status": "not_started"},
                  pre_check={"candidate_pre_check": "multistage", "verdict": "FAIL",
                             "feedback": "unparseable source", "allow_downstream": False})

    def preview(**changes):
        (tmp_path / "state.json").write_text(json.dumps(state))
        direct = _service_direct_receipt(state, receipt)
        return current_settlement(tmp_path, plan, "round", {**direct, **changes})

    answer = preview()
    assert answer and answer["reason"] == "evidence_gap" and answer["quality_passed"] is None
    assert answer["advice"]["condition"] == "pre_check"
    assert answer["measurement"]["value"] is None
    assert preview(authoritative=False) is None and preview(status="submitted") is None
    state["rounds"][-1]["terminal"] = False
    assert preview() is None
    if requested_async:
        state["rounds"][-1]["terminal"] = True
        record["execution"]["status"] = "completed"
        assert preview() is None
        record["execution"]["status"] = "not_started"
        record["pre_check"]["verdict"] = "PASS"
        assert preview() is None


@pytest.mark.parametrize("trace", ["0", "1"])
def test_service_uses_the_committed_stage_and_current_reference_only(tmp_path, monkeypatch, trace):
    from inferrsi.apps.cli.settlement import current_settlement, offer
    from inferrsi.harness.manager import _service_stages

    plan, state, receipt = _staged_service(tmp_path)
    switch, latest = state["attempts"]
    slot = state["rounds"][-1]
    stamp = latest["attempt_id"]
    active = _service_stages.active_plan(tmp_path, plan, state)
    assert active["selection"]["ranking"] == ["throughput"]

    def assess(value, snapshot=state):
        (tmp_path / "state.json").write_text(json.dumps(snapshot))
        return current_settlement(tmp_path, plan, "wait", value, stamp)

    update = assess(receipt)
    assert update["measurement"]["metric"] == "throughput"
    assert update["measurement"]["value"] == 70 and update["measurement"]["retained_value"] == 80
    assert update["measurement"]["change_basis"] == "relative_percent"
    assert update["reason"] == "incumbent_retained"
    # A multistage asynchronous round can return a settled wait on the first poll.
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", trace)
    for key, value in (("status", "submitted"), ("authoritative", False), ("reached", "measured"),
                       ("observation", {}), ("timed_out", True), ("exit_code", 2),
                       ("attempt_id", "b" * 32)):
        assert offer(tmp_path, plan, "round", {**receipt, key: value}) is None
    assert offer(tmp_path, plan, "round", receipt)["optimization"] == update
    assert offer(tmp_path, plan, "wait", receipt, stamp) is None

    sync_latest = {k: v for k, v in latest.items() if k != "async_round"}
    sync_state = {**state, "attempts": [switch, sync_latest]}
    sync = _service_direct_receipt(sync_state, receipt)
    assert sync["latest_observation"] != sync_latest
    (tmp_path / "state.json").write_text(json.dumps(sync_state))
    assert current_settlement(tmp_path, plan, "round", sync) == update
    assert current_settlement(tmp_path, plan, "round", {**sync, "authoritative": False}) is None
    for key, value in (("stage_id", "quick"), ("protocol_id", "initial"), ("conditions", {}),
                       ("stage_protocol", "wrong"), ("comparison_parent", {}),
                       ("initial_reference", {}), ("requires_current_conditions_acceptance", True),
                       ("round_number", 1), ("round_limit", 5)):
        assert assess({**receipt, key: value}) is None
    for key, value in (("number", 1), ("reference_epoch", 0), ("stage_id", "quick")):
        assert assess(receipt, {**state, "rounds": [{}, {**slot, key: value}]}) is None
    assert assess(receipt, {**state, "stage_index": 0}) is None
    assert assess(receipt, {**state, "stage_transitions": []}) is None
    assert assess(receipt, {**state, "attempts": [latest]}) is None


@pytest.mark.parametrize("mode", ["10", "11"])
def test_packaged_static_check_uses_the_public_settled_view(
    task, tmp_path, monkeypatch, capsys, mode,
):
    root = tmp_path / "session"
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", mode[0])
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", mode[1])
    _run(capsys, ["session", "start", "benchmark", *start_args(task, root)[3:],
                  "--candidate-static-check"])
    _run(capsys, diagnosis_args(root, "session"))
    monkeypatch.setenv("INFERRSI_AGENT_SETTLEMENT_ADVICE", "1" if mode == "10" else "0")
    receipt, offer = _run(capsys, round_arguments(root, 2)[1:])
    assert receipt["latest_observation"]["pre_check"]["status"] == "clear"
    assert offer["reason"] == "advanced"
    from inferrsi.apps.cli.settlement import current_settlement

    plan = json.loads((root / "plan.json").read_bytes())
    altered = deepcopy(receipt)
    altered["latest_observation"]["pre_check"]["status"] = "failed"
    assert current_settlement(root, plan, "round", altered) is None


@pytest.mark.parametrize("resumed_metric, selected", [(14, True), (11, False)])
def test_sequential_resume_keeps_latest_settled_assessment(
    project, capsys, monkeypatch, resumed_metric, selected,
):
    """A nonterminal slot must not hide a later valid resumed round."""
    repo, protocol, _, root = project
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_SETTLEMENT_ADVICE", "1")
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 5}), encoding="utf-8")
    measure = protocol / "measure.py"
    original = measure.read_text(encoding="utf-8")
    measure.write_text(
        original + (
            "\nif config['metric'] == 13 and not any("
            "item.is_dir() and item != Path(sys.argv[2]).parents[2] "
            "for item in Path(sys.argv[2]).parents[2].parent.iterdir()): "
            "Path(sys.argv[2]).write_text('{}')\n"
        ),
        encoding="utf-8",
    )
    args = start_arguments(project, comparison=None, extra=["--reference-guard", str(guard)])
    assert main(approved_start(args)) == 0
    capsys.readouterr()
    assert main(["session", "baseline", "--session", str(root)]) == 0
    capsys.readouterr()
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()

    _, first = submit(project, capsys, 12)
    _, incomplete = submit(project, capsys, 13)
    assert first["completed_rounds"] == 1
    assert incomplete["completed_rounds"] == 1
    assert incomplete.get("agent_guidance") is None

    assert main(["session", "resume", "--directory", str(root),
                 "--reason", "Investigate missing metric"]) == 0
    capsys.readouterr()
    _, resumed = submit(project, capsys, resumed_metric)
    state = json.loads((root / "state.json").read_bytes())
    assert resumed["completed_rounds"] == 2
    assert [row.get("terminal") for row in state["rounds"]] == [True, False, True]
    assert resumed["agent_guidance"]["optimization"]["attempt_id"] == (
        resumed["latest_observation"]["attempt_id"]
    )
    assert resumed["agent_guidance"]["optimization"]["measurement"]["value"] == resumed_metric
    assert resumed["agent_guidance"]["optimization"]["selected"] is selected


def test_sequential_retry_completes_the_open_slot(project, capsys, monkeypatch):
    """A retry may close the missing-metric slot and still publish feedback."""
    repo, protocol, _, root = project
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_SETTLEMENT_ADVICE", "1")
    guard = root.with_name("guard.json")
    guard.write_text(json.dumps({"max_rounds_without_refresh": 5}), encoding="utf-8")
    measure = protocol / "measure.py"
    original = measure.read_text(encoding="utf-8")
    measure.write_text(
        original + (
            "\nif config['metric'] == 13 and not any("
            "item.is_dir() and item != Path(sys.argv[2]).parents[2] "
            "for item in Path(sys.argv[2]).parents[2].parent.iterdir()): "
            "Path(sys.argv[2]).write_text('{}')\n"
        ),
        encoding="utf-8",
    )
    args = start_arguments(project, comparison=None, extra=["--reference-guard", str(guard)])
    assert main(approved_start(args)) == 0
    capsys.readouterr()
    assert main(["session", "baseline", "--session", str(root)]) == 0
    capsys.readouterr()
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    _, _ = submit(project, capsys, 12)
    _, incomplete = submit(project, capsys, 13)
    attempt_id = incomplete["latest_observation"]["attempt_id"]
    retry_args = [
        "session", "round", "--directory", str(root), "--candidate", str(repo),
        "--hypothesis", "Retry the missing metric after investigation",
        "--retry-of", attempt_id, "--repair-reason", "Restore the missing measurement",
    ]
    assert main(retry_args) == 0
    retried = json.loads(capsys.readouterr().out)
    state = json.loads((root / "state.json").read_bytes())
    assert retried["completed_rounds"] == 2
    assert [row.get("terminal") for row in state["rounds"]] == [True, True]
    assert retried["latest_observation"]["retry_of"] == attempt_id
    assert retried["agent_guidance"]["optimization"]["measurement"]["value"] == 13
