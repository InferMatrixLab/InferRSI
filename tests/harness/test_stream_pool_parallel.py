"""CPU service processes with synthetic measurements and S2 probe results."""

import json

import pytest

from inferrsi.harness import manager
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.manager import _state
from inferrsi.harness.manager.stream_pool import comparison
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
    with lease.acquire("cpu-a"):
        closed = run_search(reopened, [batch], devices=DEVICES, lease=lease)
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


def test_undelivered_peer_does_not_hide_completed_attempt(driver):
    search, options = driver

    def run(request):
        if (isinstance(request, manager.EvaluateSessionRound)
                and request.session == search.sessions["B"]):
            raise TimeoutError("not delivered")
        return native(request)

    search.run = run
    batch = {s: request_for(search, s, i, 80) for i, s in enumerate(DEVICES, 1)}
    with pytest.raises(TimeoutError, match="not delivered"):
        run_search(search, [batch], calibration=calibration(search.sessions), **options)
    jobs = journal(search)["operations"]
    assert jobs["A-1"]["verdict"] == "PASS"
    assert "attempt_id" not in jobs["B-2"]
    with pytest.raises(ValueError, match="unbound_round"):
        run_search(search, [], **options)
    assert not native(manager.SessionStatus(session=search.sessions["B"]))["allocated_rounds"]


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
    search.start(devices=DEVICES, calibration=calibration(search.sessions))
    with search._operation() as (record, save):
        record.pop("devices", None)
        save(record)
    closed = run_search(search, [{"A": request_for(search, "A", 1, 74)}], **options)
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


def test_calibration_recovers_only_confirmed_launch_cleanup(driver, monkeypatch):
    from inferrsi.harness.manager import _service_stages

    search, options = driver
    run = _service_stages.paired_baseline

    def interrupt(*args):
        run(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(_service_stages, "paired_baseline", interrupt)
        run_search(search, [], limits=calibration(search.sessions)["limits"], **options)
    directory = search.sessions["A"] / "calibration"
    receipt, = directory.glob("attempt-*/a2/execution/execution.json")
    data = receipt.read_text()
    receipt.write_text(json.dumps({"cleanup_verified": False}))
    with pytest.raises(LeaseError, match="unconfirmed"):
        run_search(search, [], **options)
    with options["lease"].acquire("cpu-b"), pytest.raises(LeaseError, match="quarantined"):
        options["lease"].acquire("cpu-a")
    receipt.write_text(data)
    assert run_search(search, [], **options)["phase"] == "closed"
    with options["lease"].acquire("cpu-a"):
        pass


@pytest.mark.parametrize("pair", ["parallel"], indirect=True)
def test_box_fallback_and_final_hold_the_cold_group(driver, monkeypatch):
    search, options = driver
    lease = options["lease"]
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    for root in search.sessions.values():
        for name in ("plan.json", "campaign.json"):
            path = root / name
            data = json.loads(path.read_text())
            data["box_round"] = {"registration": "cpu-fixture", "lease_dir": str(lease.directory)}
            path.write_text(json.dumps(data))

    batch = {"A": request_for(search, "A", 1, 75)}
    with lease.acquire("cpu-a"), pytest.raises(LeaseError, match="busy"):
        run_search(search, [batch], calibration=calibration(search.sessions), **options)
    assert not journal(search)["operations"]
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
