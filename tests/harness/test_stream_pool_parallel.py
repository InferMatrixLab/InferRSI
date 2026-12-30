"""CPU service processes with synthetic measurements and S2 probe results."""

import json
import shutil
from pathlib import Path

import pytest

from inferrsi.harness import manager
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.manager import _state
from inferrsi.harness.manager.stream_pool import comparison, parallel
from inferrsi.harness.manager.stream_pool import search as paired
from inferrsi.harness.manager.stream_pool.parallel import run_search
from inferrsi.harness.manager.stream_pool.search import PairedSearch
from tests.harness.test_stream_pool_search import DEVICES, calibration, native, request_for
from tests.harness.test_stream_pool_search import pair as pair


@pytest.mark.parametrize("pair", ["parallel"], indirect=True)
def test_parallel_search_calibrates_and_finishes_once(pair):
    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    devices = {"A": ["cpu-a", "cpu-a-2"], "B": ["cpu-b"]}
    finals = []

    def run(request):
        if isinstance(request, manager.FinalizeSession):
            finals.append(request.session)
            with lease.acquire("cpu-a"), lease.acquire("cpu-a-2"), pytest.raises(LeaseError):
                lease.acquire("cpu-b")
        return native(request)

    search = PairedSearch(pool, sessions, run=run)

    def batches():
        for number, (a, b) in enumerate(((80, 90), (75, 60), (65, 70)), 1):
            yield {s: request_for(search, s, number, value, meet=number == 1)
                   for s, value in (("A", a), ("B", b))}
            assert finals == []

    closed = run_search(search, batches(), devices=devices, lease=lease,
                        limits=calibration(sessions)["limits"])
    assert closed["comparison"]["status"] == "comparable", closed["comparison"]
    assert closed["phase"] == "closed" and len(closed["operations"]) == 6
    assert closed["best"]["attempt_id"] == closed["operations"]["B-2"]["attempt_id"]
    assert closed["final"]["source_attempt_id"] == closed["best"]["attempt_id"]
    assert closed["final"]["verdict"] == "PASS" and finals == [sessions["B"]]
    controls = closed["plan"]["controls"]
    assert comparison._overlap(*controls["parallel"].values())
    assert not comparison._overlap(*controls["serial"].values())
    assert any(comparison._overlap(a, b)
               for a in controls["parallel"]["A"]["windows"]
               for b in controls["parallel"]["B"]["windows"])
    steps = []
    for slot, root in sessions.items():
        state = manager.observe_service_records(root)[1]
        row = next(r for r in state["attempts"] if r["kind"] == "round")
        steps.append(next(s for s in row["execution"]["steps"] if s["id"] == "measure-001"))
        expected = ",".join(devices[slot])
        assert (root / row["path"] / "group.txt").read_text() == expected
        groups = [p.read_text() for p in (root / "calibration").rglob("group.txt")]
        assert groups == [expected] * 4
        assert row["service_devices"] == devices[slot]
        assert len(state["rounds"]) == 3
        for device in devices[slot]:
            with lease.acquire(device):
                pass
    assert comparison._overlap(*steps)


def test_parallel_duplicate_does_not_lose_first_result(pair):
    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    search = PairedSearch(pool, sessions, run=native)
    duplicate = {slot: request_for(search, slot, 1, 80) for slot in sessions}
    with pytest.raises(ValueError, match="snapshot_already_measured"):
        run_search(search, [duplicate], devices=DEVICES, lease=lease,
                   calibration=calibration(sessions))
    record = json.loads((pool / "control/operation.json").read_text())
    assert record["operations"]["A-1"]["verdict"] == "PASS" and record["final"] is None
    assert not native(manager.SessionStatus(session=sessions["B"]))["allocated_rounds"]
    with lease.acquire("cpu-a"), lease.acquire("cpu-b"):
        pass
    last = {"B": request_for(search, "B", 2, 65)}
    closed = run_search(search, [last], devices=DEVICES, lease=lease)
    assert set(closed["operations"]) == {"A-1", "B-2"}
    assert closed["operations"]["A-1"]["verdict"] == "PASS"
    assert closed["final"]["source_attempt_id"] == closed["operations"]["B-2"]["attempt_id"]


def test_parallel_lost_admission_and_final_recover_original_attempts(pair):
    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    calls = []

    def lose(request):
        result = native(request)
        if isinstance(request, (manager.EvaluateSessionRound, manager.FinalizeSession)):
            calls.append(request.action)
            raise TimeoutError(f"Lost {request.action}")
        return result

    search = PairedSearch(pool, sessions, run=lose)
    batch = {"A": request_for(search, "A", 1, 75)}
    with pytest.raises(TimeoutError, match="Lost final"):
        run_search(search, [batch], devices=DEVICES, lease=lease, calibration=calibration(sessions))
    reopened = PairedSearch(pool, sessions, run=lose)

    def remaining():
        yield pytest.fail("A closed search must not request another batch")

    with lease.acquire("cpu-a"):
        closed = run_search(reopened, remaining(), devices=DEVICES, lease=lease)
    assert calls == ["round", "final"]
    assert closed["final"]["status"] == "settled"
    assert closed["final"]["source_attempt_id"] == closed["operations"]["A-1"]["attempt_id"]


@pytest.mark.parametrize("busy,available", [("A", "B"), ("B", "A")])
def test_parallel_fallback_serializes_both_inputs_and_skips_final(pair, busy, available):
    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    search = PairedSearch(pool, sessions, run=native)
    batch = {s: request_for(search, s, 1, v, quality=0) for s, v in (("A", 75), ("B", 80))}
    with lease.acquire(DEVICES[busy]):
        closed = run_search(search, [batch], devices=DEVICES, lease=lease)
    assert closed["comparison"]["status"] == "INCONCLUSIVE"
    assert closed["final"] == {"status": "skipped", "reason": "no_candidate"}
    assert [j["slot_id"] for j in closed["operations"].values()] == [available, available]
    assert not native(manager.SessionStatus(session=sessions[busy]))["allocated_rounds"]
    with lease.acquire(DEVICES[available]):
        pass


def test_parallel_cancel_and_reopen_after_unconfirmed_cleanup(pair, monkeypatch):
    from inferrsi.harness.manager.stream_pool import parallel

    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    search = PairedSearch(pool, sessions, run=native)

    def batches():
        yield {s: request_for(search, s, 1, v) for s, v in (("A", 80), ("B", 70))}
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(parallel, "release_service_resources", lambda root: root == sessions["A"])
        with pytest.raises(LeaseError, match="unconfirmed"):
            run_search(search, batches(), devices=DEVICES, lease=lease,
                       calibration=calibration(sessions))
    with lease.acquire("cpu-a"), pytest.raises(LeaseError, match="quarantined"):
        lease.acquire("cpu-b")
    assert search.settle()["final"] is None
    closed = run_search(search, [], devices=DEVICES, lease=lease)
    assert closed["final"]["slot_id"] == "B"
    with lease.acquire("cpu-b"):
        pass


def test_parallel_restart_after_native_admission_before_pool_binding(pair, monkeypatch):
    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    calls = []

    def run(request):
        calls.append(request)
        return native(request)

    search = PairedSearch(pool, sessions, run=run)
    batch = {"A": request_for(search, "A", 1, 75)}

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(search, "_bind", interrupt)
        with pytest.raises(LeaseError, match="unconfirmed"):
            run_search(search, [batch], devices=DEVICES, lease=lease,
                       calibration=calibration(sessions))
    pending = native(manager.SessionStatus(session=sessions["A"]))["pending"]
    assert pending["revision"] is None
    reopened = PairedSearch(pool, sessions, run=run)
    closed = run_search(reopened, [], devices=DEVICES, lease=lease)
    assert closed["final"]["source_attempt_id"] == pending["attempt_id"]
    assert sum(isinstance(c, manager.EvaluateSessionRound) for c in calls) == 1
    assert sum(isinstance(c, manager.RecoverSession) for c in calls) == 1
    with lease.acquire("cpu-a"):
        pass


def test_parallel_busy_second_group_releases_first_and_replays_no_work(pair):
    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    search = PairedSearch(pool, sessions, run=native)
    batch = {s: request_for(search, s, 1, v) for s, v in (("A", 80), ("B", 60))}
    with lease.acquire("cpu-b"), pytest.raises(LeaseError, match="busy"):
        run_search(search, [batch], devices=DEVICES, lease=lease,
                   calibration=calibration(sessions))
    with lease.acquire("cpu-a"):
        pass
    closed = run_search(search, [batch], devices=DEVICES, lease=lease)
    assert closed["final"]["slot_id"] == "B"
    assert len(closed["operations"]) == 2
    for session in sessions.values():
        assert native(manager.SessionStatus(session=session))["completed_rounds"] == 1


@pytest.fixture
def driver(pair):
    pool, sessions = pair
    lease = DeviceLease(pool.parent / "leases")
    return PairedSearch(pool, sessions, run=native), {"devices": DEVICES, "lease": lease}


def journal(search):
    return json.loads((search.pool / "control/operation.json").read_text())


def snapshot(*roots):
    return {p: p.read_bytes() for root in roots for p in root.rglob("*") if p.is_file()}


def reject_before_recovery(search, batches, options, monkeypatch):
    roots = (search.pool, *search.sessions.values(), options["lease"].directory)
    before = snapshot(*roots)
    with monkeypatch.context() as patch:
        patch.setattr(parallel, "recover_service_control", lambda *a, **kw: pytest.fail("recovery"))
        patch.setattr(search, "run", lambda request: pytest.fail(request.action))
        with pytest.raises(ValueError, match="conflicting_operation"):
            run_search(search, batches, end_search=True, **options)
    assert snapshot(*roots) == before


@pytest.mark.parametrize("case", ["later", "same", "first_yield"])
def test_wrong_slot_replay_precedes_recovery_and_dispatch(driver, monkeypatch, case):
    search, options = driver
    original = dict(request_for(search, "B", 1, 75), strategy="fusion")
    opened = run_search(search, [{"B": original}], end_search=False,
                        calibration=calibration(search.sessions), **options)
    assert opened["comparison"]["status"] == "comparable"
    fresh = request_for(search, "A", 2, 70)
    batches = [{"A": fresh}, {"A": original}] if case == "later" else [{"B": fresh, "A": original}]
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    reject_before_recovery(reopened, iter(batches) if case == "first_yield" else batches,
                           options, monkeypatch)
    closed = run_search(reopened, [{"B": original}], **options)
    assert closed["operations"] == opened["operations"]
    assert closed["final"]["source_attempt_id"] == opened["operations"]["B-1"]["attempt_id"]


def test_repeated_id_cannot_change_explicit_slot_before_dispatch(driver, monkeypatch):
    search, options = driver
    original = request_for(search, "A", 1, 75)
    options["calibration"] = calibration(search.sessions)
    with pytest.raises(ValueError, match="conflicting_operation"):
        run_search(search, [{"A": original, "B": original}], **options)
    assert not (search.pool / "control/operation.json").exists()
    run_search(search, end_search=False, **options)
    reject_before_recovery(search, [{"A": original}, {"B": original}], options, monkeypatch)


def test_lazy_batch_checks_all_replays_before_its_first_submission(driver):
    search, options = driver
    original = request_for(search, "B", 1, 75)

    def batches():
        yield {"B": original}
        assert journal(search)["settled_operations"] == ["B-1"]
        yield {"B": request_for(search, "B", 2, 70), "A": original}

    with pytest.raises(ValueError, match="conflicting_operation"):
        run_search(search, batches(), calibration=calibration(search.sessions), **options)
    assert list(journal(search)["operations"]) == ["B-1"]
    assert journal(search)["final"] is None


@pytest.mark.parametrize("change_devices", [False, True])
def test_fallback_replay_follows_recorded_slot(driver, change_devices):
    search, options = driver
    original = request_for(search, "A", 1, 75)
    if change_devices:
        opened = run_search(search, [{"B": original}], end_search=False,
                            calibration=calibration(search.sessions), **options)
        assert opened["comparison"]["status"] == "comparable"
        options["devices"] = {**DEVICES, "A": "other"}
    else:
        with options["lease"].acquire("cpu-a"):
            opened = run_search(search, [{"A": original}], end_search=False, **options)
        assert opened["comparison"]["status"] == "INCONCLUSIVE"
    assert opened["operations"]["A-1"]["slot_id"] == "B"
    closed = run_search(search, [{"B": original}, {"A": original}], **options)
    assert closed["comparison"]["status"] == "INCONCLUSIVE"
    assert closed["operations"] == opened["operations"]
    assert closed["final"]["source_attempt_id"] == opened["operations"]["A-1"]["attempt_id"]


def test_conflicting_replay_cannot_recover_a_pending_round(driver, monkeypatch):
    search, options = driver
    original = dict(request_for(search, "A", 1, 75), strategy="fusion")

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(LeaseError, match="unconfirmed"):
        patch.setattr(search, "_bind", interrupt)
        run_search(search, candidates=[original],
                   calibration=calibration(search.sessions), **options)
    pending = native(manager.SessionStatus(session=search.sessions["A"]))["pending"]
    assert "attempt_id" not in journal(search)["operations"]["A-1"]
    roots = (search.pool, *search.sessions.values(), options["lease"].directory)
    before = snapshot(*roots)
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    changed = dict(original, strategy="different")
    reject_before_recovery(reopened, [{"B": original}], options, monkeypatch)
    reject_before_recovery(reopened, iter([{"B": original}]), options, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(parallel, "recover_service_control", lambda *a, **kw: pytest.fail("recovery"))
        patch.setattr(reopened, "run", lambda request: pytest.fail(request.action))
        with pytest.raises(ValueError, match="conflicting_operation"):
            reopened.submit("A", **changed)
        with pytest.raises(ValueError, match="conflicting_operation"):
            run_search(reopened, candidates=[changed], **options)
        with pytest.raises(ValueError, match="conflicting_operation"):
            run_search(reopened, [{"A": changed}], **options)
    assert snapshot(*roots) == before
    closed = run_search(reopened, candidates=[original], **options)
    assert closed["final"]["source_attempt_id"] == pending["attempt_id"]


def test_legacy_operation_checks_only_recorded_fields(driver, monkeypatch):
    search, options = driver
    original = dict(request_for(search, "A", 1, 75), strategy="fusion")
    run_search(search, candidates=[original], end_search=False,
               calibration=calibration(search.sessions), **options)
    with search._operation() as (record, save):
        job = record["operations"]["A-1"]
        del job["round_options"]
        save(record)
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    reject_before_recovery(reopened, [{"B": original}], options, monkeypatch)
    with pytest.raises(ValueError, match="conflicting_operation"):
        run_search(reopened, candidates=[dict(original, hypothesis="different")], **options)
    assert run_search(reopened, candidates=[original], end_search=False, **options) == record
    assert journal(search) == record


def test_conflicting_lease_cannot_recover_a_pending_round(driver, monkeypatch):
    search, options = driver
    lease = options["lease"]

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(LeaseError, match="unconfirmed"):
        patch.setattr(search, "_bind", interrupt)
        run_search(search, [{"A": request_for(search, "A", 1, 75)}],
                   calibration=calibration(search.sessions), **options)
    pending = native(manager.SessionStatus(session=search.sessions["A"]))["pending"]
    record = journal(search)
    owner = {"search_id": record["search_id"], "session_id": record["slots"]["A"]}
    assert lease.protected_by("cpu-a", owner)
    other = DeviceLease(search.pool.parent / "other")
    # Even a matching owner in a different directory must never be recovered.
    with other.acquire("cpu-a") as held:
        held.protect(owner)

    roots = (search.pool, *search.sessions.values(), lease.directory, other.directory)
    before = snapshot(*roots)
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    with monkeypatch.context() as patch:
        patch.setattr(parallel, "recover_service_control", lambda *a, **kw: pytest.fail("recovery"))
        patch.setattr(reopened, "run", lambda request: pytest.fail(request.action))
        with pytest.raises(ValueError, match="bound lease directory"):
            run_search(reopened, devices=DEVICES, lease=other)
    assert snapshot(*roots) == before
    closed = run_search(reopened, **options)
    assert closed["final"]["source_attempt_id"] == pending["attempt_id"]
    assert other.protected_by("cpu-a", owner)
    with lease.acquire("cpu-a"), lease.acquire("cpu-b"):
        pass


@pytest.mark.parametrize("replace_in_place", [False, True])
def test_unused_slot_cannot_recover_foreign_control(driver, monkeypatch, replace_in_place):
    from inferrsi.harness.manager import _service_stages

    search, options = driver
    lease = options["lease"]
    other = shutil.copytree(search.sessions["B"], search.pool.parent / "other")
    opened = run_search(search, candidates=[request_for(search, "A", 1, 75)],
                        end_search=False, **options)
    assert list(opened["operations"]) == ["A-1"]
    original = search.sessions["B"]
    if replace_in_place:
        original = original.rename(search.pool.parent / "original")
        other = other.rename(search.sessions["B"])

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_service_stages, "execute_attempt", interrupt)
        manager.measure_service_control(other, ("cpu-b",), lease)
    assert (other / "calibration/pending.json").is_file()
    assert (lease.directory / "cpu-b.quarantined").is_file()
    roots = (search.pool, search.sessions["A"], original, other, lease.directory)
    before = snapshot(*roots)
    recovered = []

    def recover(root, lease):
        recovered.append(root)
        manager.recover_service_control(root, lease)

    monkeypatch.setattr(parallel, "recover_service_control", recover)
    reopened = PairedSearch(search.pool, {**search.sessions, "B": other}, run=native)
    with pytest.raises(ValueError, match="wrong_session"):
        run_search(reopened, end_search=False, **options)
    assert not recovered
    assert snapshot(*roots) == before


def test_missing_unused_slot_still_allows_fallback(driver):
    search, options = driver
    run_search(search, end_search=False, **options)
    search.sessions["B"].rename(search.pool.parent / "offline")
    closed = run_search(search, candidates=[request_for(search, "A", 1, 75)], **options)
    assert closed["final"]["slot_id"] == "A"


def test_finish_closes_the_last_candidate_batch_in_one_settlement(driver, monkeypatch):
    search, options = driver
    settle = search.settle
    calls = []

    def observe(*, end_search):
        calls.append(end_search)
        return settle(end_search=end_search)

    monkeypatch.setattr(search, "settle", observe)
    closed = run_search(search, candidates=[request_for(search, "A", 1, 75)],
                        calibration=calibration(search.sessions), **options)
    assert calls == [True]
    assert closed["final"]["verdict"] == "PASS"


@pytest.mark.parametrize("pair", ["retry"], indirect=True)
def test_new_round_uses_other_slot_while_retry_stays_bound(driver):
    search, options = driver
    first = request_for(search, "A", 1, 72)
    opened = run_search(search, candidates=[first, request_for(search, "B", 2, 80)],
                        calibration=calibration(search.sessions), end_search=False, **options)
    failed = opened["operations"]["A-1"]
    assert failed["verdict"] == "INCONCLUSIVE"
    current = run_search(search, candidates=[request_for(search, "B", 3, 70)],
                         end_search=False, **options)
    assert current["operations"]["B-3"]["slot_id"] == "B"
    retry = dict(first, operation_id="retry", retry_of=failed["attempt_id"],
                 repair_reason="Recovered missing metric")
    closed = run_search(search, candidates=[retry], **options)
    job = closed["operations"]["retry"]
    assert job["slot_id"] == "A" and job["round_number"] == 1 and job["verdict"] == "PASS"
    assert closed["final"]["source_attempt_id"] == current["operations"]["B-3"]["attempt_id"]


@pytest.mark.parametrize("failure", ["busy", "interrupted"])
def test_partial_batch_preserves_frozen_tie_order(driver, monkeypatch, failure):
    search, options = driver
    batch = {"B": request_for(search, "B", 1, 80), "A": request_for(search, "A", 2, 80)}

    def interrupt(*args):
        raise KeyboardInterrupt

    with pytest.raises(LeaseError), monkeypatch.context() as patch:
        if failure == "interrupted":
            patch.setattr(search, "_bind", interrupt)
        with options["lease"].acquire("cpu-a"):
            run_search(search, [batch], calibration=calibration(search.sessions), **options)
    assert journal(search)["best"] is None
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    closed = run_search(reopened, [batch], **options)
    assert closed["final"]["slot_id"] == "A"
    assert all(j["verdict"] == "PASS" for j in closed["operations"].values())


@pytest.mark.parametrize("replay", ["uninterrupted", "suffix", "full"])
@pytest.mark.parametrize("pair,first,later,winner", [
    (None, 90, 80, "A-3"), ("noise", 20, 19, "B-1"),
], indirect=["pair"])
def test_batch_replay_keeps_the_same_winner_and_single_final(driver, replay, first, later, winner):
    search, options = driver
    batches = [{"B": request_for(search, "B", 1, first)}]

    def submit_batches():
        yield batches[0]
        batches.append({"B": request_for(search, "B", 2, later),
                        "A": request_for(search, "A", 3, later)})
        yield batches[1]

    search.start(devices=DEVICES, calibration=calibration(search.sessions))
    if replay == "uninterrupted":
        closed = run_search(search, submit_batches(), **options)
    else:
        with options["lease"].acquire("cpu-a"), pytest.raises(LeaseError, match="busy"):
            run_search(search, submit_batches(), **options)
        partial = journal(search)
        assert partial["best"]["attempt_id"] == partial["operations"]["B-1"]["attempt_id"]
        assert partial["operations"]["B-2"]["verdict"] == "PASS" and partial["final"] is None
        search = PairedSearch(search.pool, search.sessions, run=native)
        closed = run_search(search, batches if replay == "full" else batches[1:], **options)
    jobs = closed["operations"]
    assert set(jobs) == {"B-1", "B-2", "A-3"}
    assert all(job["verdict"] == "PASS" for job in jobs.values())
    assert closed["best"]["attempt_id"] == jobs[winner]["attempt_id"]
    assert closed["final"]["source_attempt_id"] == jobs[winner]["attempt_id"]
    assert run_search(search, batches, **options)["final"] == closed["final"]
    a, b = (native(manager.SessionStatus(session=root)) for root in search.sessions.values())
    assert (a["allocated_rounds"], b["allocated_rounds"]) == (1, 2)
    finals = [*a["final_attempts"], *b["final_attempts"]]
    assert len(finals) == 1 and finals[0]["attempt_id"] == closed["final"]["attempt_id"]
    assert closed["final"]["slot_id"] == jobs[winner]["slot_id"]
    assert closed["final"]["verdict"] == "PASS"


@pytest.mark.parametrize("status", ["unchanged", "unavailable", "changed"])
def test_undelivered_peer_does_not_hide_completed_attempt(driver, status):
    search, options = driver
    failed = False

    def run(request):
        nonlocal failed
        if (isinstance(request, manager.EvaluateSessionRound)
                and request.session == search.sessions["B"]):
            failed = True
            raise TimeoutError("not delivered")
        if failed and isinstance(request, manager.SessionStatus):
            if status == "unavailable":
                raise TimeoutError("status unavailable")
            if status == "changed":
                return {**native(request), "allocated_rounds": 1}
        return native(request)

    search.run = run
    batch = {s: request_for(search, s, i, 80) for i, s in enumerate(DEVICES, 1)}
    error = "status unavailable" if status == "unavailable" else "not delivered"
    with pytest.raises(TimeoutError, match=error):
        run_search(search, [batch], calibration=calibration(search.sessions), **options)
    jobs = journal(search)["operations"]
    assert jobs["A-1"]["verdict"] == "PASS"
    assert not native(manager.SessionStatus(session=search.sessions["B"]))["allocated_rounds"]
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    if status != "unchanged":
        assert "attempt_id" not in jobs["B-2"]
        with pytest.raises(ValueError, match="unbound_round"):
            run_search(reopened, [], **options)
        return
    assert "B-2" not in jobs
    closed = run_search(reopened, [batch], **options)
    assert closed["operations"]["A-1"] == jobs["A-1"]
    assert closed["operations"]["B-2"]["verdict"] == "PASS"
    assert closed["final"]["source_attempt_id"] == jobs["A-1"]["attempt_id"]


def test_final_recovery_settles_existing_execution(driver, monkeypatch):
    search, options = driver
    settle = _state._service_settle

    def interrupt(root, plan, state, pending, *args, **kwargs):
        if pending["kind"] == "final":
            assert (root / pending["path"] / "execution/execution.json").exists()
            raise KeyboardInterrupt
        return settle(root, plan, state, pending, *args, **kwargs)

    with monkeypatch.context() as patch, pytest.raises(LeaseError, match="unconfirmed"):
        patch.setattr(_state, "_service_settle", interrupt)
        run_search(search, [{"A": request_for(search, "A", 1, 75)}], **options)
    status = manager.SessionStatus(session=search.sessions["A"])
    attempt = native(status)["pending"]["attempt_id"]
    final = run_search(search, [], **options)["final"]
    assert final["status"] == "settled" and final["attempt_id"] == attempt
    assert len(native(status)["final_attempts"]) == 1
    with options["lease"].acquire("cpu-a"):
        pass


@pytest.mark.parametrize("pair", ["parallel"], indirect=True)
def test_interrupted_bind_reuses_frozen_controls(driver, monkeypatch):
    search, options = driver
    bind = paired.bind_service_sessions

    def interrupt(*args):
        bind(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(paired, "bind_service_sessions", interrupt)
        run_search(search, [], limits=calibration(search.sessions)["limits"], **options)
    frozen = journal(search)["plan"]
    assert frozen["status"] == "comparable"
    closed = run_search(search, [], limits=calibration(search.sessions)["limits"], **options)
    assert closed["plan"] == frozen
    with options["lease"].acquire("cpu-a"), options["lease"].acquire("cpu-b"):
        pass


def test_pending_recovery_uses_original_devices(driver, monkeypatch):
    search, options = driver

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(LeaseError, match="unconfirmed"):
        patch.setattr(search, "_bind", interrupt)
        run_search(search, [{"A": request_for(search, "A", 1, 75)}],
                   calibration=calibration(search.sessions), **options)
    lease = options["lease"]
    with lease.acquire("other"):
        closed = run_search(search, [], devices={**DEVICES, "A": "other"}, lease=lease)
    assert closed["final"]["verdict"] == "PASS"
    with lease.acquire("cpu-a"):
        assert run_search(search, [], **options)["final"] == closed["final"]


def test_parallel_reopens_existing_search_without_top_level_devices(driver):
    search, options = driver
    legacy = search.start(devices=DEVICES, calibration=calibration(search.sessions))
    assert "lease_dir" not in legacy
    with search._operation() as (record, save):
        record.pop("devices", None)
        save(record)
    closed = run_search(search, [{"A": request_for(search, "A", 1, 74)}], **options)
    assert journal(search)["lease_dir"] == str(options["lease"].directory.resolve())
    assert closed["final"]["verdict"] == "PASS"


@pytest.mark.parametrize("pair", ["cold"], indirect=True)
def test_native_busy_falls_back_before_admission(driver):
    search, options = driver
    with options["lease"].acquire("cpu-a"):
        closed = run_search(search, [{"A": request_for(search, "A", 1, 75)}], **options)
    assert closed["final"]["slot_id"] == "B"
    assert not native(manager.SessionStatus(session=search.sessions["A"]))["allocated_rounds"]


@pytest.mark.parametrize("missing", [[], None, "masked"])
def test_unavailable_group_keeps_usable_slot(driver, monkeypatch, missing):
    search, options = driver
    if missing == "masked":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "cpu-a,cpu-b")
        missing = ["cpu-a", "hidden"]
    options["devices"] = {**DEVICES, "A": missing}
    closed = run_search(search, [{"B": request_for(search, "B", 1, 76)}],
                        limits=calibration(search.sessions)["limits"], **options)
    assert closed["comparison"]["status"] == "INCONCLUSIVE"
    assert closed["final"]["slot_id"] == "B"
    assert not native(manager.SessionStatus(session=search.sessions["A"]))["allocated_rounds"]


@pytest.mark.parametrize("pair", ["parallel"], indirect=True)
def test_manual_submission_leaves_device_assignment_to_host(driver, monkeypatch):
    search, options = driver
    monkeypatch.delenv("INFERRSI_SERVICE_DEVICES", raising=False)
    search.start(devices=DEVICES, calibration=calibration(search.sessions))
    search.submit("A", **request_for(search, "A", 1, 75))
    search.settle(end_search=True)
    assert search.finalize("A")["verdict"] == "PASS"
    assert not list(search.sessions["A"].rglob("group.txt"))


@pytest.mark.parametrize("pair", ["cold"], indirect=True)
def test_native_calibration_returns_both_groups_and_one_final(driver, monkeypatch):
    search, options = driver
    native_lease = options["lease"]
    options["lease"] = DeviceLease(search.pool.parent / "pool-leases")
    monkeypatch.setenv("INFERRSI_TEST_PAIR", str(search.pool.parent))
    batch = {s: request_for(search, s, 1, value, meet=True)
             for s, value in (("A", 80), ("B", 75))}
    closed = run_search(search, [batch], limits=calibration(search.sessions)["limits"], **options)
    assert closed["comparison"]["status"] == "comparable", closed["comparison"]
    assert closed["final"]["slot_id"] == "B"
    assert closed["final"]["verdict"] == "PASS"
    assert run_search(search, [], **options)["final"] == closed["final"]
    for slot, root in search.sessions.items():
        assert not (root / "calibration/pending.json").exists()
        assert len(list((root / "calibration").glob("attempt-*"))) == 1
        state = manager.observe_service_records(root)[1]
        assert sum(row["kind"] == "final" for row in state["attempts"]) == (slot == "B")
    with native_lease.acquire("cpu-a"), native_lease.acquire("cpu-b"):
        pass


@pytest.mark.parametrize("pair", ["cold"], indirect=True)
@pytest.mark.parametrize("launch", ["a1", "a2"])
def test_native_calibration_interrupted_inside_guard(driver, monkeypatch, launch):
    from inferrsi.harness.executor.serving import _attempt

    search, options = driver
    leases = options["lease"]
    options["lease"] = DeviceLease(search.pool.parent / "pool-leases")
    execute = _attempt._execute_stages

    def interrupt(root, directory, *args, **kwargs):
        result = execute(root, directory, *args, **kwargs)
        if (directory.name == "a2") == (launch == "a2"):
            assert result["cleanup_verified"] is True
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_attempt, "_execute_stages", interrupt)
        run_search(search, [], limits=calibration(search.sessions)["limits"], **options)
    for slot, root in search.sessions.items():
        with pytest.raises(LeaseError, match="quarantined"):
            leases.acquire(DEVICES[slot])
        pending = json.loads((root / "calibration/pending.json").read_text())
        assert set(pending["launches"]) == ({"a1"} if launch == "a1" else {"a1", "a2"})
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    assert run_search(reopened, [], **options)["phase"] == "closed"
    for root in search.sessions.values():
        assert not (root / "calibration/pending.json").exists()
    with leases.acquire("cpu-a"), leases.acquire("cpu-b"):
        pass


def _interrupt_unlink(patch, target):
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == target:
            raise KeyboardInterrupt
        return unlink(path, *args, **kwargs)

    patch.setattr(Path, "unlink", interrupt)


@pytest.mark.parametrize("pair", ["cold"], indirect=True)
@pytest.mark.parametrize("launch", ["a1", "a2"])
@pytest.mark.parametrize("when", [
    "before_pending", "pending_locked", "before_bind", "after_bind", "after_callback",
])
def test_native_calibration_interrupted_at_precheck(driver, monkeypatch, launch, when):
    from inferrsi.harness.executor import device_lease
    from inferrsi.harness.executor.trials import external
    from inferrsi.harness.manager import _service_controller

    class Interrupted(BaseException):
        """Leave the last durable state intact, even inside the executor."""

    search, options = driver
    root = search.sessions["A"]
    leases = options["lease"]
    marker = root / "calibration/pending.json"
    write = _service_controller.durable_write_json
    bind = device_lease._Held.bind_launch
    trial = external.execute_trial

    def publish(path, data, **kwargs):
        if path == marker and launch in data["launches"]:
            if when == "before_pending":
                raise Interrupted
            if when == "pending_locked":
                raise PermissionError("pending.json is in use")
        write(path, data, **kwargs)

    def interrupt(held, launches):
        if launch in launches and when == "before_bind":
            raise Interrupted
        bind(held, launches)
        if launch in launches and when == "after_bind":
            raise Interrupted

    def precheck(command, cwd, path, *args, **kwargs):
        if (when == "after_callback" and path.name == "precheck"
                and (path.parent.parent.name == "a2") == (launch == "a2")):
            kwargs["before_spawn"]()
            raise Interrupted
        return trial(command, cwd, path, *args, **kwargs)

    error = LeaseError if when == "pending_locked" else Interrupted
    with monkeypatch.context() as patch, pytest.raises(error):
        patch.setattr(_service_controller, "durable_write_json", publish)
        patch.setattr(device_lease._Held, "bind_launch", interrupt)
        patch.setattr(external, "execute_trial", precheck)
        manager.measure_service_control(root, ("cpu-a",), leases)
    control = json.loads(marker.read_text())
    assert (launch in control["launches"]) == (when not in ("before_pending", "pending_locked"))
    if when == "pending_locked":
        child = root / control["path"] / ("a2" if launch == "a2" else "")
        assert not (child / "execution/precheck/execution.json").exists()
    with pytest.raises(LeaseError, match="quarantined"):
        leases.acquire("cpu-a")
    if when == "after_callback":
        with pytest.raises(LeaseError, match="unconfirmed"):
            manager.recover_service_control(root, leases)
        assert marker.exists()
        with pytest.raises(LeaseError, match="quarantined"):
            leases.acquire("cpu-a")
        return
    if launch == "a2":
        stop = root / control["path"] / "execution/stop/result.json"
        original = stop.read_bytes()
        stop.unlink()
        with pytest.raises(LeaseError, match="unconfirmed"):
            manager.recover_service_control(root, leases)
        with pytest.raises(LeaseError, match="quarantined"):
            leases.acquire("cpu-a")
        stop.write_bytes(original)
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        _interrupt_unlink(patch, marker)
        manager.recover_service_control(root, leases)
    with leases.acquire("cpu-a"):
        pass
    manager.recover_service_control(root, leases)
    assert not marker.exists()


@pytest.mark.parametrize("pair", ["cold"], indirect=True)
def test_native_calibration_requires_original_reservation_and_launches(driver, monkeypatch):
    from inferrsi.harness.manager import _service_stages

    search, options = driver
    root = search.sessions["A"]
    leases = options["lease"]
    pool = DeviceLease(search.pool.parent / "pool-leases")
    run = _service_stages.paired_baseline

    def interrupt(*args):
        assert run(*args)["cleanup_verified"] is True
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_service_stages, "paired_baseline", interrupt)
        manager.measure_service_control(root, ("cpu-a",), pool)
    marker = root / "calibration/pending.json"
    control = json.loads(marker.read_text())
    quarantine = leases.directory / "cpu-a.quarantined"
    owner = quarantine.read_bytes()

    def blocked():
        with pytest.raises(LeaseError, match="unconfirmed"):
            manager.recover_service_control(root, pool)
        assert marker.exists()
        with pytest.raises(LeaseError, match="quarantined"):
            leases.acquire("cpu-a")

    with monkeypatch.context() as patch:
        patch.setenv("INFERRSI_BOX_LEASE_DIR", str(pool.directory))
        blocked()
    for change in ({"devices": ["cpu-b"]}, {"lease_dir": str(pool.directory)}, {"launches": {}},
                   {"launches": {"a1": control["launches"]["a1"]}}):
        marker.write_text(json.dumps({**control, **change}))
        blocked()
    marker.write_text(json.dumps(control))
    quarantine.write_text('{"calibration":"unrelated"}')
    blocked()
    quarantine.write_bytes(owner)
    manager.recover_service_control(root, pool)
    assert not marker.exists()
    with leases.acquire("cpu-a"):
        pass


def _box_plan(root, lease):
    for name in ("plan.json", "campaign.json"):
        path = root / name
        data = json.loads(path.read_text())
        data["box_round"] = {"registration": "cpu-fixture", "lease_dir": str(lease.directory)}
        path.write_text(json.dumps(data))


def test_calibration_without_recorded_lease_directory_requires_original_owner(driver, monkeypatch):
    from inferrsi.harness.manager import _service_stages

    search, options = driver
    root = search.sessions["A"]
    leases = options["lease"]
    run = _service_stages.paired_baseline

    def interrupt(*args):
        assert run(*args)["cleanup_verified"] is True
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_service_stages, "paired_baseline", interrupt)
        manager.measure_service_control(root, ("cpu-a",), leases)
    marker = root / "calibration/pending.json"
    control = json.loads(marker.read_text())
    directory = root / control["path"]
    (directory / "control.json").unlink()
    marker.write_text(json.dumps({k: control[k] for k in ("path", "launches", "devices")}))
    owner = {"calibration": str(directory)}
    (leases.directory / "cpu-a.quarantined").write_text(json.dumps(owner))
    with pytest.raises(LeaseError, match="unconfirmed"):
        manager.recover_service_control(root, DeviceLease(search.pool.parent / "other"))
    assert marker.exists() and leases.protected_by("cpu-a", owner)
    manager.recover_service_control(root, leases)
    assert not marker.exists()
    with leases.acquire("cpu-a"):
        pass


@pytest.mark.parametrize("pair,devices", [
    ("cold", ["cpu-a"]), (None, ["cpu-a", "cpu-a-2"]),
], indirect=["pair"], ids=["cold", "box"])
def test_calibration_reopens_after_confirmed_release(driver, monkeypatch, devices):
    search, options = driver
    root = search.sessions["A"]
    leases = options["lease"]
    options["lease"] = DeviceLease(search.pool.parent / "pool-leases")
    options["devices"] = {**DEVICES, "A": devices}
    marker = root / "calibration/pending.json"
    target = marker
    if len(devices) == 2:
        _box_plan(root, leases)
        monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(leases.directory))
        target = leases.directory / "cpu-a-2.quarantined"

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        _interrupt_unlink(patch, target)
        run_search(search, [], limits=calibration(search.sessions)["limits"], **options)
    control = json.loads(marker.read_text())
    assert set(control["launches"]) == {"a1", "a2"}
    leases = DeviceLease(leases.directory)
    reopened = PairedSearch(search.pool, search.sessions, run=native)

    def blocked():
        with pytest.raises(LeaseError, match="unconfirmed"):
            run_search(reopened, [], **options)
        assert marker.exists()
        if len(devices) == 2:
            with pytest.raises(LeaseError, match="quarantined"):
                leases.acquire("cpu-a-2")

    with leases.acquire("cpu-a"):
        blocked()
    other = {"calibration": "other"}
    with leases.acquire("cpu-a") as held:
        held.protect(other)
    blocked()
    with leases.recover("cpu-a", other):
        pass
    stop = root / control["path"] / "a2/execution/stop/result.json"
    original = stop.read_bytes()
    stop.unlink()
    blocked()
    stop.write_bytes(original)
    owner = root / control["path"] / "a2/service/owner.json"
    receipt = owner.read_bytes()
    owner.write_text(json.dumps({**json.loads(receipt), "domain_empty": False}))
    blocked()
    owner.write_bytes(receipt)
    marker.write_text(json.dumps({**control, "launches": {"a1": control["launches"]["a1"]}}))
    blocked()
    marker.write_text(json.dumps(control))
    record = root / control["path"] / "control.json"
    saved = record.read_bytes()
    record.unlink()
    blocked()
    record.write_bytes(saved)
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        _interrupt_unlink(patch, marker)
        run_search(reopened, [], **options)
    assert marker.exists()
    for device in devices:
        with leases.acquire(device):
            pass
    assert run_search(reopened, [], **options)["phase"] == "closed"
    assert not marker.exists()
    assert stop.read_bytes() == original


@pytest.mark.parametrize("shared", [False, True])
def test_box_calibration_reopens_original_group(driver, monkeypatch, shared):
    from inferrsi.harness.manager import _service_stages

    search, options = driver
    leases = options["lease"]
    if not shared:
        options["lease"] = DeviceLease(search.pool.parent / "pool-leases")
    options["devices"] = {**DEVICES, "A": ["cpu-a", "cpu-a-2"]}
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(leases.directory))
    root = search.sessions["A"]
    _box_plan(root, leases)
    run = _service_stages.paired_baseline

    def interrupt(*args):
        assert run(*args)["cleanup_verified"] is True
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_service_stages, "paired_baseline", interrupt)
        run_search(search, [], limits=calibration(search.sessions)["limits"], **options)
    marker = root / "calibration/pending.json"
    directory = root / json.loads(marker.read_text())["path"]
    stop = directory / "a2/execution/stop/result.json"
    data = stop.read_bytes()
    stop.unlink()
    reopened = PairedSearch(search.pool, search.sessions, run=native)
    with pytest.raises(LeaseError, match="unconfirmed"):
        run_search(reopened, [], **options)
    assert marker.exists()
    for device in options["devices"]["A"]:
        with pytest.raises(LeaseError, match="quarantined"):
            leases.acquire(device)
    stop.write_bytes(data)
    second = leases.directory / "cpu-a-2.quarantined"
    owner = second.read_bytes()
    second.write_text('{"calibration":"unrelated"}')
    with pytest.raises(LeaseError, match="unconfirmed"):
        run_search(reopened, [], **options)
    assert marker.exists()
    with pytest.raises(LeaseError, match="quarantined"):
        leases.acquire("cpu-a")
    second.write_bytes(owner)
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        _interrupt_unlink(patch, leases.directory / "cpu-a.quarantined")
        run_search(reopened, [], **options)
    assert marker.exists()
    with leases.acquire("cpu-a-2"), pytest.raises(LeaseError, match="quarantined"):
        leases.acquire("cpu-a")
    assert run_search(reopened, [], **options)["phase"] == "closed"
    assert not marker.exists()
    with leases.acquire("cpu-a"), leases.acquire("cpu-a-2"):
        pass


@pytest.mark.parametrize("pair,devices", [
    (None, ["cpu-a", "cpu-a-2"]), ("cold", ["cpu-a"]),
], indirect=["pair"])
@pytest.mark.parametrize("damage", [
    "a1", "attempt_id", "run_id", "service_id", "flag_only", "failed", "missing_receipt",
    "missing_directory", "request", "owner", "stop", "owner_pid", "stop_process",
])
def test_calibration_recovers_only_confirmed_launch_cleanup(driver, monkeypatch, damage, devices):
    from inferrsi.harness.manager import _service_stages

    search, options = driver
    root = search.sessions["A"]
    options["devices"] = {**DEVICES, "A": devices}
    run = _service_stages.paired_baseline

    def interrupt(session, *args):
        result = run(session, *args)
        if session == root:
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_service_stages, "paired_baseline", interrupt)
        run_search(search, [], limits=calibration(search.sessions)["limits"], **options)
    directory, = (root / "calibration").glob("attempt-*")
    a2 = directory / "a2"
    path = a2 / {"request": "request.json", "owner": "service/owner.json",
                 "owner_pid": "service/owner.json", "stop": "execution/stop/result.json",
                 "stop_process": "execution/stop/execution.json"}.get(
                     damage, "execution/execution.json")
    data = path.read_text()
    changed = json.loads(data)
    if damage == "a1":
        path.write_text((directory / "execution/a1.json").read_text())
    elif damage == "missing_directory":
        directory.rename(directory.with_name("removed"))
    elif damage in ("missing_receipt", "stop_process"):
        path.unlink()
    else:
        if damage in ("flag_only", "failed"):
            changed = {"cleanup_verified": damage == "flag_only"}
        elif damage == "request":
            changed["run_id"] = "other"
        elif damage == "owner":
            changed["domain_empty"] = False
        elif damage == "owner_pid":
            changed["pid"] += 1
        elif damage == "stop":
            changed["cleanup_complete"] = False
        else:
            changed["binding"][damage] = "other"
        path.write_text(json.dumps(changed))
    lease = options["lease"] = DeviceLease(options["lease"].directory)
    search = PairedSearch(search.pool, search.sessions, run=native)
    with pytest.raises(LeaseError, match="unconfirmed"):
        run_search(search, [], **options)
    marker = directory.parent / "pending.json"
    assert marker.is_file()
    with lease.acquire("cpu-b"):
        for device in devices:
            with pytest.raises(LeaseError, match="quarantined"):
                lease.acquire(device)
    if damage == "missing_directory":
        directory.with_name("removed").rename(directory)
    path.write_text(data)
    assert run_search(search, [], **options)["phase"] == "closed"
    assert not marker.exists()
    for device in devices:
        with lease.acquire(device):
            pass


@pytest.mark.parametrize("pair,devices", [
    (None, ("cpu-a", "cpu-a-2")), ("cold", ("cpu-a",)),
], indirect=["pair"])
@pytest.mark.parametrize("after_first", [False, True])
def test_calibration_interrupted_before_launch_releases_group(
    driver, monkeypatch, after_first, devices,
):
    from inferrsi.harness.manager import _service_stages

    search, options = driver
    root = search.sessions["A"]
    lease = options["lease"]
    execute = _service_stages.execute_attempt

    def interrupt(root, directory, *args, **kwargs):
        if not after_first or directory.name == "a2":
            raise KeyboardInterrupt
        return execute(root, directory, *args, **kwargs)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_service_stages, "execute_attempt", interrupt)
        manager.measure_service_control(root, devices, lease)
    with pytest.raises(LeaseError, match="quarantined"):
        lease.acquire("cpu-a")
    manager.recover_service_control(root, DeviceLease(lease.directory))
    assert not (root / "calibration/pending.json").exists()
    for device in devices:
        with lease.acquire(device):
            pass


@pytest.mark.parametrize("pair", ["parallel"], indirect=True)
@pytest.mark.parametrize("reopen", [False, True])
def test_box_fallback_and_final_hold_the_cold_group(driver, monkeypatch, reopen):
    from inferrsi.harness.manager import _service_search

    search, options = driver
    lease = options["lease"]
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    for root in search.sessions.values():
        _box_plan(root, lease)

    batch = {"A": request_for(search, "A", 1, 75)}
    with lease.acquire("cpu-a"), pytest.raises(LeaseError, match="busy"):
        run_search(search, [batch], calibration=calibration(search.sessions), **options)
    assert not journal(search)["operations"]
    if reopen:
        group = ("cpu-a",)
        job = search.submit("A", **batch["A"], acquire=lambda slot: group, defer_screening=True)
        search.resume_round(job, group)
        resident = lease.acquire("cpu-a")

        def retire(root):
            nonlocal resident
            if root == search.sessions["A"] and resident:
                resident.release()
                resident = None
            return True

        monkeypatch.setattr(_service_search, "retire_idle_resident", retire)
        search = PairedSearch(search.pool, search.sessions, run=native)
    assert run_search(search, [batch], **options)["final"]["verdict"] == "PASS"
    root = search.sessions["A"]
    rows = [a for a in manager.observe_service_records(root)[1]["attempts"]
            if a["kind"] in ("round", "final")]
    assert [a["kind"] for a in rows] == ["round", "final"]
    for row in rows:
        assert row["execution"]["evaluation_path"] == "cold"
        assert (root / row["path"] / "group.txt").read_text() == "cpu-a"
    with lease.acquire("cpu-a"):
        pass


def test_busy_serial_control_falls_back_without_quarantining_peer(driver):
    search, options = driver
    with options["lease"].acquire("cpu-a"):
        closed = run_search(search, [{"A": request_for(search, "A", 1, 75)}],
                            limits=calibration(search.sessions)["limits"], **options)
    assert closed["final"]["slot_id"] == "B"
    with options["lease"].acquire("cpu-a"), options["lease"].acquire("cpu-b"):
        pass
