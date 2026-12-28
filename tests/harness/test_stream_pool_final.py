"""Public-port faults for a CPU Final. Synthetic contract data, not a hardware result."""

import json
from copy import deepcopy
from threading import Event, Thread

import pytest

from inferrsi.harness.manager import FinalizeSession, SessionStatus
from inferrsi.harness.manager.stream_pool.final import rehearse
from inferrsi.harness.manager.stream_pool.final_evidence import NOTICE
from inferrsi.harness.records.stream_pool import final
from inferrsi.harness.records.stream_pool.candidates import root_chains
from inferrsi.harness.records.stream_pool.observation import root_id

SEARCH = "a" * 32


def _execution(attempt):
    binding = {"attempt_id": attempt, "revision": "B", "run_id": "run-" + attempt,
               "service_id": "service-" + attempt, "conditions": {"id": "cpu"},
               "effective_config": {"units": 10}}
    steps = [{"id": "precheck", "status": "completed",
              "result": {"status": "completed", "passed": True}},
             {"id": "service", "status": "completed", "pid": 432,
              "started_at": 10, "returncode": 0}]
    for name in ("ready", "measure-001", "quality", "stop"):
        steps.append({"id": name, "status": "completed",
                      "result": {"binding": binding, "status": "completed", "ready": True,
                                 "loaded_revision": "B", "cleanup_complete": True,
                                 "owner_pid": 432, "observed_config": {"units": 10}}})
    steps[3]["result"]["scenarios"] = {"sum": {"requests": 1, "successes": 1, "seconds": 2}}
    steps[4]["result"].update(quality=1, samples=1, dataset="data", scorer="exact", unit="points")
    return {
        "binding": binding, "status": "completed", "elapsed_seconds": 2,
        "measurements": {"values": {"compute": 2}, "samples": {"compute": [2]}},
        "quality_score": 1,
        "cleanup_verified": True, "external_cleanup_verified": True, "steps": steps,
        "assessment": {"verdict": "PASS", "status": "completed", "reason": "passed",
                       "eligible": True, "performance": {"passed": True}, "quality_passed": True},
    }


class Search:
    """Deliver copies of independent request, pending and settlement observations."""

    def __init__(self, root):
        names = ("round_pool", "session", "candidate", "host", "pool", "idle", "holdout")
        self.roots = {name: root / name for name in names}
        for path in self.roots.values():
            path.mkdir()
        self.extra = root / "other"
        self.extra.mkdir()
        self.session = self.roots["session"]
        self.folder = root / "pool/control/final" / SEARCH
        self.journal = self.folder / "operation.json"
        self.source = root / "round_pool/control/operation.json"
        self.source.parent.mkdir()
        self.calls = self.reads = self.observations = 0
        self.holder = "op"
        self.mode = "normal"
        self.change = lambda phase, value: None
        self.manifests = {
            "L3": {"notice": NOTICE, "role": "L3", "manifest_id": "L3", "samples": ["A"],
                   "reference": [1], "scorer": "exact", "unit": "integer"},
            "L4": {"notice": NOTICE, "role": "L4", "manifest_id": "L4", "samples": ["B"],
                   "mask": [True], "topology": "single", "cache": "empty", "aggregation": "paired",
                   "comparisons": ["baseline", "parent", "candidate"]},
        }
        project = str(self.roots["candidate"].resolve())
        job = {"pool_id": SEARCH, "slot_id": "A", "slot_generation": 3, "operation_id": "op",
               "candidate": project, "root": str(self.session.resolve()),
               "session_id": root_id(self.session), "revision": "B", "baseline_revision": "A",
               "reference_epoch": 0, "protocol_id": "cpu"}
        parent = {"attempt_id": "base", "revision": "A", "reference_epoch": 0}
        initial = {**parent, "parent_reference_at_acceptance": None}
        shared = {"candidate_id": "B1", "revision": "B", "source_repo": project,
                  "protocol_path": "frozen/protocol", "reference_epoch": 0}
        run = _execution("round")
        best = {**shared, "attempt_id": "round", "kind": "candidate", "binding": run["binding"],
                "parent_reference_at_acceptance": parent}
        common = {**shared, "initial": initial, "conditions": {"id": "cpu"},
                  "admission_failure": None, "retry_of": None}
        row = {**common, "role": "candidate", "kind": "round", "round_number": 1,
               "attempt_id": "round", "selected": True, "best_after": best, "parent": initial,
               "execution": run, "assessment": run["assessment"], "hypothesis": "change",
               "diagnosis_id": "d"}
        self.before = {
            "session": job["root"], "working_candidate": project,
            "evaluation_mode": "service_reuse",
            "state": "active", "pending": None, "final": None, "final_attempts": [],
            "reference_epoch": 0, "reference_block_reason": None, "initial_reference": initial,
            "requires_current_conditions_acceptance": False, "no_candidate_selected": False,
            "accepted_attempt_ids": ["round"], "best": best, "comparison_parent": best,
            "can_finalize": True, "final_block_reason": None, "latest_observation": row,
            "conditions": common["conditions"], "remaining_seconds": 21, "round_limit": 1,
            "allocated_rounds": 1, "completed_rounds": 1,
            "rounds": [{"round_number": 1, "attempt_id": "round", "verdict": "PASS"}],
        }
        result = {
            "status": "settled", "slot": "released", "verdict": "PASS", "reported_verdict": "PASS",
            "attempt_id": "round", "charge_attempt": "round", "run_id": "run-round",
            "native_candidate_id": "B1", "cleanup_verified": True, "native_cleanup_verified": True,
            "charge_pending": False, "promotion_allowed": False, "native_selected": True,
            "collection": "observed", "collect_exit": 0, "service": "stopped", "gaps": [],
            "record_gaps": [], "pool_gaps": [
                {"field": name, "reason_kind": "unverified", "reason": "no_pool_evidence",
                 "source": "native_session"} for name in ("S0", "S2", "same_window_canary")],
        }
        self.source.write_text(json.dumps({
            "job": job, "roots": root_chains(*self._paths()), "result": result, "conflicts": [],
            "binding": run["binding"], "diagnosis_id": "d", "hypothesis": "change",
            "baseline_attempt": "base",
        }))
        self.pending = {**common, "kind": "final", "role": "final", "attempt_id": "last",
                        "path": "final/attempt-last", "round_number": None, "parent": parent}
        self.native = _execution("last")

    def _paths(self):
        pool, *others = self.roots.values()
        return pool, (*others, self.extra)

    def settled(self):
        row = {**self.pending, "execution": self.native, "assessment": self.native["assessment"],
               "elapsed_seconds": 2}
        summary = {"attempt_id": "last", "candidate_id": "B1", "revision": "B",
                   "verdict": row["assessment"]["verdict"], "reason": row["assessment"]["reason"],
                   "observation": "final/attempt-last/observation.json"}
        return {**self.before, "state": "completed", "stop_reason": row["hypothesis"],
                "can_finalize": False, "final_block_reason": "unresolved_attempt_or_pause",
                "final_attempts": [summary], "final": row, "latest_observation": row,
                "remaining_seconds": 18}

    def snapshot(self):
        return json.loads(self.journal.read_bytes())

    def run(self, request):
        if isinstance(request, FinalizeSession):
            self.calls += 1
            assert self.snapshot()["selection"]["final_operation_id"] in request.reason
            self.pending["hypothesis"] = request.reason
            if self.mode == "crash":
                raise SystemExit
            if self.mode in ("pending", "lost"):
                raise ConnectionError
            view = deepcopy(self.settled())
            self.change("reply", view)
            return view
        assert isinstance(request, SessionStatus)
        self.reads += 1
        if self.calls == 0 or self.mode == "lost":
            view = self.before
        elif self.mode == "pending":
            view = {**self.before, "pending": self.pending, "can_finalize": False,
                    "final_block_reason": "unresolved_attempt_or_pause"}
        else:
            view = self.settled()
        view = deepcopy(view)
        self.change("after" if self.calls else self.reads, view)
        return view

    def observe(self, target):
        self.observations += 1
        self.change("actual", target)
        data = {"actual": target}
        for role in ("L3", "L4", "return"):
            data[role] = {"role": role, "notice": NOTICE, "target": target}
            if role != "return":
                manifest = self.manifests[role]
                data[role].update(manifest=manifest, samples=manifest["samples"], verdict="PASS")
        data["L4"]["revisions"] = {"baseline": "A", "parent": "A", "candidate": "B"}
        data["return"]["returned"] = True
        self.change("receipts", data)
        return data

    def deliver(self, **changes):
        inputs = dict(self.roots, search_id=SEARCH, selection_id="selection",
                      other_roots=(self.extra,), run=self.run, current_holder=lambda: self.holder,
                      observe=self.observe, manifests=self.manifests)
        return rehearse(**{**inputs, **changes})


@pytest.fixture
def search(tmp_path):
    return Search(tmp_path)


def test_one_rehearsal_per_search(search):
    result = search.deliver()
    assert result["verdict"] == "PASS" and result["match"] == "matched"
    assert result["execution_count"] == result["request_count"] == 1
    assert result["known_seconds"] == 2 and result["budget_delta_seconds"] == 3
    assert result["charge_attempt"] == "last" and result["reserved_seconds"] == 0
    assert result["publications"] == 0 and not result["promotion_allowed"]
    record = search.snapshot()
    assert record["selection"]["source_attempt_id"] == "round"
    assert record["projection"]["outcomes"][-1] == "matched"
    assert search.deliver(selection_id="another") == result
    assert search.calls == search.observations == 1 and search.reads == 3
    assert search.snapshot() == record


def test_budget_increase_before_dispatch_blocks_final(search):
    def increase(phase, state):
        if phase == 2:
            state["remaining_seconds"] = 22

    search.change = increase
    result = search.deliver()
    assert result["reason"] == "budget_increased" and result["status"] == "not_performed"
    assert result["conflicting_remaining_seconds"] == 22 and result["slot"] == "isolated"
    assert result["request_count"] == result["execution_count"] == search.calls == 0
    assert search.deliver(selection_id="changed") == result


@pytest.mark.parametrize("mode,reply,after,recovered,last_valid,conflict", [
    ("normal", 20.5, 18, None, 18, 20.5),
    ("normal", 20.5, None, None, 20, 20.5),
    ("normal", 19, 19.5, None, 19, 19.5),
    ("pending", None, 20.5, None, 20, 20.5),
    ("pending", None, 18, 18.5, 18, 18.5),
    ("lost", None, 20.5, None, 20, 20.5),
])
def test_increased_budget_retains_charge(search, mode, reply, after, recovered, last_valid,
                                        conflict):
    # Each increase remains below the original reservation of 21 seconds.
    search.mode = mode
    times = {2: 20, "reply": reply, "after": after}

    def adjust(step, state):
        if step in times:
            if times[step] is None:
                raise TimeoutError
            state["remaining_seconds"] = times[step]

    search.change = adjust
    result = search.deliver()
    if recovered is not None:
        assert result["status"] == "pending" and result["remaining_seconds"] == after
        search.mode = "normal"
        times["after"] = recovered
        result = search.deliver(reconcile_only=True)
    assert result["reason"] == "budget_increased" and result["verdict"] == "INCONCLUSIVE"
    assert result["status"] == "unknown" and result["slot"] == "isolated"
    assert result["charge_pending"] and result["reserved_seconds"] == 21
    assert result["conflicting_remaining_seconds"] == conflict
    assert result["remaining_seconds"] == last_valid
    assert result["budget_delta_seconds"] == 21 - last_valid
    if search.mode == "normal":
        assert result["known_seconds"] == 2 and result["attempt_id"] == "last"
    search.mode = "normal"
    assert search.deliver(reconcile_only=True) == result
    assert search.calls == 1 and search.observations == 0


@pytest.mark.parametrize("point", ["write", "reserved", "pre_call", "crash"])
def test_process_loss_does_not_grant_another_dispatch(search, monkeypatch, point):
    write = final.durable_write_json

    def interrupt(path, data, **options):
        if point == "write":
            raise OSError
        write(path, data, **options)
        if point == "reserved" or (point == "pre_call" and "pre_call" in data):
            raise SystemExit

    search.mode = point
    with monkeypatch.context() as patch:
        patch.setattr(final, "durable_write_json", interrupt)
        with pytest.raises(OSError if point == "write" else SystemExit):
            search.deliver()
    if point == "write":
        assert search.calls == 0 and not search.journal.exists()
        with pytest.raises(ValueError, match="missing_final_reservation"):
            search.deliver(reconcile_only=True)
        return
    search.mode = "normal"
    result = search.deliver(selection_id="changed")
    if point == "crash":
        assert result["verdict"] == "PASS" and result["known_seconds"] == 2
        assert result["execution_count"] == search.calls == 1
    else:
        assert search.calls == 0 and result["request_count"] is None
        assert result["execution_count"] is None and result["reserved_seconds"] == 21
        assert result["status"] == "unknown" and result["slot"] == "isolated"


def test_concurrent_notifications_share_one_lock(search):
    entered, release = Event(), Event()
    results = []

    def pause(phase, view):
        if phase == "reply":
            entered.set()
            release.wait(timeout=10)

    search.change = pause
    worker = Thread(target=lambda: results.append(search.deliver()))
    worker.start()
    try:
        assert entered.wait(timeout=10)
        with pytest.raises(BlockingIOError):
            search.deliver(selection_id="second")
    finally:
        release.set()
        worker.join(timeout=10)
    assert search.deliver(selection_id="second") == results[0]
    assert search.calls == 1


def test_holdouts_cannot_be_changed_during_reconciliation(search):
    search.mode = "pending"
    result = search.deliver()
    search.manifests["L3"]["samples"] = ["replacement"]
    with pytest.raises(ValueError, match="holdouts_changed"):
        search.deliver(reconcile_only=True)
    assert result == search.snapshot()["result"] and search.calls == 1


def test_latest_final_cannot_coexist_with_a_zero_execution_claim(search):
    def inconsistent(request):
        if not search.calls and isinstance(request, SessionStatus):
            return search.run(request)
        if isinstance(request, FinalizeSession):
            search.calls += 1
            search.pending["hypothesis"] = request.reason
        return {**search.before, "can_finalize": False, "state": "completed",
                "stop_reason": "deadline_exhausted", "final_block_reason": "deadline_exhausted",
                "latest_observation": search.settled()["final"]}

    result = search.deliver(run=inconsistent)
    assert result["execution_count"] is None and result["charge_pending"]
    assert result["reason"] == "unexpected_latest_observation" and search.calls == 1


def test_multiple_ids_preserve_known_cost_even_without_a_reply(search):
    search.mode = "lost"

    def multiple(request):
        if not search.calls or isinstance(request, FinalizeSession):
            return search.run(request)
        state = search.settled()
        state["final_attempts"].append({"attempt_id": "unknown"})
        return state

    result = search.deliver(run=multiple)
    assert result["execution_count"] is None and result["reserved_seconds"] == 21
    assert result["observed_seconds"] == {"last": 2} and result["slot"] == "isolated"
    assert search.deliver() == result and search.calls == 1


@pytest.mark.parametrize("fault", ["overlap", "role", "duplicate_id", "empty", "absent"])
def test_require_separate_frozen_holdouts(search, fault):
    first, second = search.manifests.values()
    if fault == "overlap":
        second["samples"] = first["samples"]
    elif fault == "role":
        second["role"] = "L3"
    elif fault == "duplicate_id":
        second["manifest_id"] = first["manifest_id"]
    elif fault == "empty":
        second["samples"] = []
    else:
        del search.manifests["L4"]
    assert search.deliver()["status"] == "not_performed" and search.calls == 0


def test_settlement_deduplicates_an_identical_summary(search):
    def repeat(phase, data):
        if phase == "after":
            data["final_attempts"] *= 2

    search.change = repeat
    result = search.deliver()
    assert result["execution_count"] == 1 and result["verdict"] == "PASS"
    assert result["observed_seconds"] == {"last": 2}


def test_same_pending_and_settled_id_requires_quiescence(search):
    search.mode = "pending"
    original = search.run

    def concurrent(request):
        view = original(request)
        if view["pending"]:
            view.update(search.settled(), pending=view["pending"])
        return view

    pending = search.deliver(run=concurrent)
    assert pending["status"] == "pending" and pending["execution_count"] is None
    assert pending["known_seconds"] == 2 and pending["reserved_seconds"] == 21
    search.mode = "normal"
    assert search.deliver()["execution_count"] == search.calls == 1


def test_explicit_return_reconciliation_keeps_failed_checks_and_cost(search):
    def missing(phase, data):
        if phase == "receipts":
            data["return"]["returned"] = False
            data["L3"]["verdict"] = "FAIL"

    search.change = missing
    first = search.deliver()
    assert first["slot"] == "isolated" and first["verdict"] == "INCONCLUSIVE"
    search.change = lambda phase, data: None
    assert search.deliver() == first
    result = search.deliver(reconcile_only=True)
    assert result["slot"] == "released" and result["verdict"] == "FAIL"
    assert result["checks"]["L3"] == "FAIL" and result["checks"]["return"] == "PASS"
    assert result["known_seconds"] == 2 and result["execution_count"] == search.calls == 1
    record = search.snapshot()
    assert record["confirmed_return"]["returned"] and not record["receipts"]["return"]["returned"]
    assert search.deliver(reconcile_only=True) == result and search.observations == 2


@pytest.mark.parametrize("mode", ["none", "broken", "exception", "bad_target"])
def test_missing_synthetic_evidence_cannot_erase_execution(search, mode):
    def incomplete(target):
        if mode == "exception":
            raise ConnectionError
        if mode == "bad_target":
            return {"actual": {"attempt_id": "wrong"}}
        if mode == "broken":
            return {"L3": {"forbidden_digest": True}}

    result = search.deliver(observe=incomplete)
    assert result["verdict"] == "INCONCLUSIVE" and result["slot"] == "isolated"
    assert result["known_seconds"] == 2 and result["execution_count"] == 1


@pytest.mark.parametrize("mode", ["inconsistent", "lost", "unexplained", "native_block"])
def test_an_empty_attempt_list_is_insufficient_for_zero_execution(search, mode):
    def blocked(request):
        if isinstance(request, SessionStatus) and not search.calls:
            return search.run(request)
        if isinstance(request, FinalizeSession):
            search.calls += 1
            if mode == "lost":
                raise ConnectionError
        response = deepcopy(search.before)
        reason = "deadline_exhausted" if mode != "unexplained" else "unresolved_attempt_or_pause"
        if mode != "inconsistent" or isinstance(request, FinalizeSession):
            response.update(state="completed", can_finalize=False, final_block_reason=reason,
                            stop_reason=reason)
        return response

    result = search.deliver(run=blocked)
    if mode == "native_block":
        assert result["status"] == "not_performed" and result["execution_count"] == 0
    else:
        assert result["status"] == "unknown" and result["execution_count"] is None
        assert result["reserved_seconds"] == 21 and result["charge_pending"]
    assert search.deliver(run=blocked) == result
    assert result["request_count"] == search.calls == 1


@pytest.mark.parametrize("fault", [
    "no_holder", "new_epoch", "failed_refresh", "no_acceptance", "other_best", "round_pending",
    "pending_final", "prior_final", "cleanup", "blocked", "parent", "reference_block",
    "boolean_epoch", "protocol", "invalid_acceptance", "missing_cleanup", "changed_holder",
])
def test_no_dispatch_without_one_current_accepted_candidate(search, fault):
    def mutate(phase, state):
        if phase != 2:
            return
        if fault == "no_holder":
            search.holder = None
        elif fault == "changed_holder":
            search.holder = "other"
        elif fault == "new_epoch":
            state.update(reference_epoch=1, accepted_attempt_ids=[],
                         requires_current_conditions_acceptance=True)
        elif fault in ("round_pending", "pending_final", "failed_refresh"):
            kind = {"round_pending": "round", "pending_final": "final", "failed_refresh": "refresh"}
            state["pending"] = {"kind": kind[fault], "attempt_id": "other"}
        elif fault == "prior_final":
            state["final_attempts"] = [{"attempt_id": "prior"}]
        elif fault == "other_best":
            state["best"]["attempt_id"] = "other"
        elif fault == "no_acceptance":
            state["accepted_attempt_ids"] = []
        elif fault == "blocked":
            state["can_finalize"] = False
        elif fault == "reference_block":
            state["reference_block_reason"] = "stale"
        elif fault == "parent":
            state["best"]["parent_reference_at_acceptance"]["revision"] = "other"
        elif fault == "boolean_epoch":
            state["reference_epoch"] = False
        elif fault == "protocol":
            state["best"]["protocol_path"] = "new"
        elif fault == "invalid_acceptance":
            state["latest_observation"]["assessment"]["eligible"] = 1
        elif fault == "missing_cleanup":
            state["latest_observation"]["execution"]["steps"].pop()
        else:
            state["latest_observation"]["execution"]["cleanup_verified"] = False

    search.change = mutate
    result = search.deliver()
    assert result["status"] == "not_performed" and result["slot"] == "isolated"
    assert result["request_count"] == result["execution_count"] == search.calls == 0
    assert search.snapshot()["before"]["accepted_attempt_ids"] == ["round"]
    assert search.deliver(selection_id="replacement") == result
    assert search.calls == 0


def test_no_holder_projects_empty_slot_without_modifying_round(search):
    search.holder = None
    original = search.source.read_bytes()
    result = search.deliver()
    assert result["reason"] == "no_holder" and not search.calls
    assert search.snapshot()["projection"]["outcomes"] == ["no_candidate"]
    assert search.source.read_bytes() == original


@pytest.mark.parametrize("change", ["veto", "gap", "conflict", "charge_pending"])
def test_round_gaps_cannot_be_promoted(search, change):
    source = json.loads(search.source.read_bytes())
    if change == "veto":
        source["result"]["pool_gaps"][0]["reason_kind"] = "failed"
    elif change == "gap":
        source["result"]["record_gaps"] = ["missing"]
    elif change == "conflict":
        source["conflicts"] = ["inconsistent"]
    else:
        source["result"]["charge_pending"] = True
    search.source.write_text(json.dumps(source))
    result = search.deliver()
    assert result["status"] == "not_performed" and not search.calls
    assert result["pool_gaps"] == source["result"]["pool_gaps"]


@pytest.mark.parametrize("field,value", [
    ("revision", "C"), ("slot_generation", 4), ("final_protocol", "other"),
])
def test_identity_mismatch_keeps_actual_cost_without_reselection(search, field, value):
    def mutate(phase, data):
        if phase == "actual":
            data[field] = value

    search.change = mutate
    result = search.deliver()
    assert result["verdict"] == "INCONCLUSIVE" and result["match"] == "reselect"
    assert result["known_seconds"] == 2 and result["execution_count"] == 1
    assert search.snapshot()["projection"]["outcomes"][-1] == "reselect"
    assert result["slot"] == "isolated" and search.deliver() == result and search.calls == 1


@pytest.mark.parametrize("fault", [
    "two_ids", "stale_id", "missing_id", "wrong_parent", "changed_cost", "wrong_epoch",
    "lost_proof", "inconsistent_state", "failed_binding", "reuse_run", "pending_round",
    "foreign_session", "wrong_operation", "wrong_candidate", "changed_protocol_path",
])
def test_ambiguous_completion_is_not_refunded(search, fault):
    def change(phase, data):
        if phase != "after":
            return
        row = data["final"]
        if fault == "two_ids":
            data["final_attempts"].append({"attempt_id": "other"})
        elif fault == "stale_id":
            row["attempt_id"] = "round"
        elif fault == "missing_id":
            data["final_attempts"] = []
        elif fault == "wrong_parent":
            row["parent"]["revision"] = "other"
        elif fault == "changed_cost":
            row["elapsed_seconds"] += 1
        elif fault == "wrong_epoch":
            row["reference_epoch"] = 12
        elif fault == "lost_proof":
            del row["execution"]
        elif fault == "inconsistent_state":
            data["can_finalize"] = True
        elif fault == "failed_binding":
            row["execution"]["binding"]["attempt_id"] = "other"
        elif fault == "reuse_run":
            row["execution"]["binding"]["run_id"] = "run-round"
        elif fault == "pending_round":
            data["pending"] = {"kind": "round"}
        elif fault == "foreign_session":
            data["session"] = "other"
        elif fault == "wrong_operation":
            row["hypothesis"] = "other"
        elif fault == "wrong_candidate":
            row["candidate_id"] = "other"
        elif fault == "changed_protocol_path":
            row["protocol_path"] = "other"

    search.change = change
    result = search.deliver()
    assert result["status"] == "unknown" and result["verdict"] == "INCONCLUSIVE"
    assert result["execution_count"] is None and result["charge_pending"]
    assert result["known_seconds"] == 2 and result["reserved_seconds"] == 21
    assert result["slot"] == "isolated" and search.calls == 1
    assert search.deliver() == result and search.calls == 1


@pytest.mark.parametrize("role", ["native", "L3", "L4", "cleanup", "return"])
@pytest.mark.parametrize("failure", [False, True])
def test_match_is_not_acceptance(search, role, failure):
    if role == "native":
        if failure:
            search.native["assessment"]["verdict"] = "FAIL"
        else:
            del search.native["assessment"]["eligible"]
    if role == "cleanup":
        if failure:
            search.native["cleanup_verified"] = False
        else:
            search.native["steps"].pop()

    def mutate(phase, data):
        if phase != "receipts" or role not in data:
            return
        if not failure:
            del data[role]
        elif role == "return":
            data[role]["returned"] = False
        else:
            data[role]["verdict"] = "FAIL"

    search.change = mutate
    result = search.deliver()
    assert result["match"] == "matched" and result["execution_count"] == 1
    isolated = role in ("return", "cleanup")
    assert result["verdict"] == result["checks"][role] == (
        "FAIL" if failure and not isolated else "INCONCLUSIVE")
    assert (result["slot"] == "isolated") is isolated
    assert result["publications"] == 0 and search.deliver() == result
    assert search.calls == 1


@pytest.mark.parametrize("fault", ["wrong_role", "notice", "samples", "revisions", "other_id"])
def test_independent_checks_cannot_borrow_search_or_other_role_evidence(search, fault):
    def mutate(phase, data):
        if phase == "receipts":
            if fault == "wrong_role":
                data["L4"] = data["L3"]
            elif fault == "notice":
                del data["L4"]["notice"]
            elif fault == "samples":
                data["L4"]["samples"] = ["search"]
            elif fault == "other_id":
                data["L4"]["target"] = {**data["actual"], "attempt_id": "round"}
            else:
                data["L4"]["revisions"]["parent"] = "different"

    search.change = mutate
    result = search.deliver()
    assert result["checks"]["L4"] == result["verdict"] == "INCONCLUSIVE"
    assert result["checks"]["L3"] == "PASS"


@pytest.mark.parametrize("fault", ["other_search", "fresh_pool", "omitted", "nested", "replaced",
                                   "symlink", "round_link", "foreign", "legacy", "control_link"])
def test_root_provenance_precedes_writes(search, tmp_path, fault):
    pool = search.roots["pool"]
    changes = {}
    if fault == "other_search":
        changes["search_id"] = "b" * 32
    elif fault == "fresh_pool":
        changes["pool"] = tmp_path / "fresh"
        changes["pool"].mkdir()
    elif fault == "omitted":
        changes["other_roots"] = ()
    elif fault == "nested":
        changes["pool"] = search.session
    elif fault == "replaced":
        search.extra.rename(tmp_path / "old")
        search.extra.mkdir()
    elif fault == "symlink":
        changes["pool"] = tmp_path / "alias"
        changes["pool"].symlink_to(pool, target_is_directory=True)
    elif fault == "round_link":
        (tmp_path / "link").hardlink_to(search.source)
    elif fault == "foreign":
        (pool / "control/candidates").mkdir(parents=True)
    elif fault == "control_link":
        (pool / "control").symlink_to(search.session, target_is_directory=True)
    else:
        (pool / "control").mkdir()
        (pool / "control/replay.lock").write_text("unchanged")
    with pytest.raises(ValueError):
        search.deliver(**changes)
    assert not search.calls and not search.journal.exists()
    assert not (search.session / "control").exists()
    if fault == "legacy":
        assert (pool / "control/replay.lock").read_text() == "unchanged"


@pytest.mark.parametrize("field", ["extra", "lock", "control", "round"])
def test_drift_under_the_lock_cannot_authorize_dispatch(search, tmp_path, field):
    def replace(phase, data):
        if phase != 2:
            return
        if field == "extra":
            search.extra.rename(tmp_path / "retired")
            search.extra.mkdir()
        elif field == "lock":
            lock = search.folder / "operation.lock"
            lock.rename(tmp_path / "retired")
            lock.touch()
        elif field == "control":
            search.folder.rename(tmp_path / "retired")
            search.folder.mkdir()
        else:
            search.source.write_text("{}")

    search.change = replace
    with pytest.raises((ValueError, KeyError)):
        search.deliver()
    assert not search.calls


@pytest.mark.parametrize("mode", ["lost", "pending"])
def test_recover_without_resubmitting(search, mode):
    search.mode = mode
    pending = search.deliver()
    assert pending["status"] == ("pending" if mode == "pending" else "unknown")
    assert pending["charge_pending"] and pending["execution_count"] is None
    assert pending["reserved_seconds"] == 21 and pending["slot"] == "isolated"
    assert search.deliver() == pending
    search.mode = "normal"
    result = search.deliver(reconcile_only=True, selection_id="other")
    assert result["execution_count"] == search.calls == 1
    assert result["charge_attempt"] == "last" and result["known_seconds"] == 2
    assert search.deliver() == result


def test_pending_identity_is_pinned(search):
    search.mode = "pending"
    assert search.deliver()["attempt_id"] == "last"
    search.pending["attempt_id"] = "another"
    assert search.deliver()["reason"] == "changed_final_attempt"
    search.mode = "normal"
    search.pending["attempt_id"] = "last"
    result = search.deliver()
    assert result["execution_count"] is None and result["charge_pending"]
    assert search.calls == 1


@pytest.mark.parametrize("entry", ["journal", "folder", "control"])
def test_missing_history_never_reopens_dispatch(search, tmp_path, entry):
    search.mode = "lost"
    assert search.deliver()["status"] == "unknown"
    path = {"journal": search.journal, "folder": search.folder,
            "control": search.roots["pool"] / "control"}[entry]
    path.rename(tmp_path / "retired")
    with pytest.raises(ValueError):
        search.deliver(selection_id="different")
    assert search.calls == 1


@pytest.mark.parametrize("phase", ["progress", "result", "initial"])
def test_unfinished_round_is_isolated_even_before_collection(search, phase):
    source = json.loads(search.source.read_bytes())
    source.pop("result")
    if phase != "initial":
        source[phase] = {"status": "unresolved", "charge_pending": True}
    search.source.write_text(json.dumps(source))
    result = search.deliver()
    assert result["status"] == "not_performed" and result["reason"] == "round_unresolved"
    assert result["slot"] == "isolated" and not search.calls
    assert search.snapshot()["projection"]["outcomes"] == ["no_candidate"]


@pytest.mark.parametrize("fault", ["session", "rounds", "reasons"])
def test_a_conflicting_readback_cannot_be_erased_by_a_later_one(search, fault):
    def mutate(phase, view):
        if fault == "reasons" and phase in ("reply", "after"):
            reason = "deadline_exhausted" if phase == "reply" else "mandatory_stage_pending"
            view.update(search.before, state="completed", can_finalize=False, stop_reason=reason,
                        final_block_reason=reason)
        elif phase == "after" and fault == "session":
            view["session"] = "another"
        elif phase == "after" and fault == "rounds":
            del view["rounds"]

    search.change = mutate
    first = search.deliver()
    search.change = lambda phase, view: None
    assert first["verdict"] == "INCONCLUSIVE" and first["charge_pending"]
    assert search.snapshot()["conflict"]
    assert search.deliver(reconcile_only=True) == first and search.calls == 1


@pytest.mark.parametrize("fault", ["revision", "run", "summary", "elapsed"])
def test_overlapping_pending_and_settled_records_cannot_lose_conflicts(search, fault):
    search.mode = "pending"
    original = search.run

    def run(request):
        view = original(request)
        if view["pending"]:
            view.update(deepcopy(search.settled()), pending=view["pending"])
            if fault == "revision":
                view["final"]["revision"] = "different"
            elif fault == "run":
                view["final"]["execution"]["binding"]["run_id"] = "different"
            elif fault == "elapsed":
                view["final"]["elapsed_seconds"] = 1
            else:
                view["final_attempts"][0]["verdict"] = "FAIL"
        return view

    search.deliver(run=run)
    search.mode = "normal"
    result = search.deliver(reconcile_only=True)
    assert result["verdict"] == "INCONCLUSIVE" and result["charge_pending"]
    assert result["slot"] == "isolated" and search.calls == 1


def test_native_inconclusive_with_a_started_service_is_one_execution(search):
    search.native["assessment"].update(verdict="INCONCLUSIVE", eligible=False)
    search.native.update(status="failed", cleanup_verified=False)

    def blocked(phase, data):
        if phase in ("reply", "after"):
            data["state"] = "blocked"

    search.change = blocked
    result = search.deliver()
    assert result["verdict"] == result["checks"]["native"] == "INCONCLUSIVE"
    assert result["execution_count"] == 1 and result["known_seconds"] == 2
    assert result["charge_attempt"] == "last" and not result["charge_pending"]
    assert result["slot"] == "isolated" and search.deliver() == result


@pytest.mark.parametrize("source", [True, False])
@pytest.mark.parametrize("fault", ["precheck", "ready", "samples", "measure", "quality",
                                   "config", "binding", "missing_metric"])
def test_step_evidence_must_support_the_native_verdict(search, source, fault):
    execution = (search.before["latest_observation"]["execution"] if source else search.native)
    steps = {step["id"]: step.get("result") for step in execution["steps"]}
    if fault == "precheck":
        steps["precheck"]["passed"] = False
    elif fault == "ready":
        steps["ready"]["owner_pid"] = 99
    elif fault == "samples":
        steps["quality"]["samples"] = 0
    elif fault == "measure":
        steps["measure-001"]["scenarios"] = {}
    elif fault == "quality":
        steps["quality"]["quality"] = 0
    elif fault == "config":
        steps["quality"]["observed_config"]["units"] = 1
    elif fault == "binding":
        steps["measure-001"]["binding"] = {"run_id": "different"}
    else:
        del execution["measurements"]
    result = search.deliver()
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["execution_count"] == search.calls == int(not source)


def test_loaded_revision_mismatch_is_replayed_and_charged(search):
    ready = next(s for s in search.native["steps"] if s["id"] == "ready")
    ready["result"]["loaded_revision"] = "C"
    result = search.deliver()
    assert result["match"] == "reselect" and result["slot"] == "isolated"
    assert search.snapshot()["final_event"]["candidate_revision"] == "C"
    assert result["execution_count"] == 1 and result["known_seconds"] == 2


@pytest.mark.parametrize("role,field", [
    ("L3", "reference"), ("L3", "unit"), ("L3", "scorer"), ("L4", "mask"),
    ("L4", "topology"), ("L4", "cache"), ("L4", "aggregation"), ("L4", "comparisons"),
])
def test_role_name_and_samples_alone_do_not_freeze_a_protocol(search, role, field):
    del search.manifests[role][field]
    assert search.deliver()["status"] == "not_performed" and not search.calls


def test_unavailable_receipts_can_be_reconciled_without_rerunning_native(search):
    first = search.deliver(observe=lambda target: None)
    assert first["execution_count"] == 1 and first["verdict"] == "INCONCLUSIVE"
    assert search.deliver() == first
    recovered = search.deliver(reconcile_only=True)
    assert recovered["verdict"] == "PASS" and recovered["slot"] == "released"
    assert recovered["known_seconds"] == 2 and recovered["execution_count"] == search.calls == 1


@pytest.mark.parametrize("field", ["protocol_id", "slot_generation", "revision", "candidate_id"])
def test_holder_drift_blocks_before_dispatch_even_if_operation_id_matches(search, field):
    job = json.loads(search.source.read_bytes())["job"]
    holder = {k: v for k, v in job.items()
              if k not in ("root", "session_id", "candidate", "round_number")}

    def current():
        if search.reads == 2:
            holder[field] = "changed"
        return holder

    result = search.deliver(current_holder=current)
    assert result["reason"] == "holder_changed" and search.calls == 0


def test_native_status_timeout_is_still_reconcilable(search):
    def timeout(phase, view):
        if phase == "after":
            raise TimeoutError

    search.change = timeout
    first = search.deliver()
    assert first["reason"] == "status_unavailable" and first["known_seconds"] == 2
    search.change = lambda phase, view: None
    result = search.deliver(reconcile_only=True)
    assert result["verdict"] == "PASS" and result["execution_count"] == search.calls == 1


def test_confirming_return_cannot_suppress_a_conflicting_failure(search):
    def receipt(phase, data):
        if phase != "receipts":
            return
        if search.observations == 1:
            data["return"]["returned"] = False
        else:
            data["L4"]["verdict"] = "FAIL"

    search.change = receipt
    assert search.deliver()["slot"] == "isolated"
    result = search.deliver(reconcile_only=True)
    assert result["checks"]["L4"] == result["verdict"] == "INCONCLUSIVE"
    assert search.snapshot()["conflicting_receipts"]["L4"]["verdict"] == "FAIL"
    assert result["execution_count"] == search.calls == 1


def test_malformed_stop_receipt_isolates_without_losing_the_charge(search):
    search.native["steps"][-1]["result"] = "invalid"
    result = search.deliver()
    assert result["checks"]["cleanup"] == "INCONCLUSIVE" and result["slot"] == "isolated"
    assert result["execution_count"] == 1 and result["known_seconds"] == 2
