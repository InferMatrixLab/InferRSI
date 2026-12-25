import hashlib
import multiprocessing
import os
import shutil
import tempfile
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from inferrsi.harness.executor import device_lease
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.serving import comparison
from inferrsi.harness.executor.serving.comparison import (
    COMPARISON_SLOTS,
    ComparisonError,
    observation_time,
)
from inferrsi.harness.manager import _service_comparison as manager
from inferrsi.harness.manager._service_comparison import (
    comparison_status,
    recover_service_comparison,
    run_service_comparison,
)
from inferrsi.harness.records.artifact_primitives import file_lock
from tests.fixtures.serving_comparison import (
    InterruptAfterB2,
    create_plan,
    observe_cleanup,
    read,
    write,
)


@pytest.fixture(autouse=True)
def leases(tmp_path, monkeypatch):
    # Even an unconfirmed cleanup must leave its marker inside this test's namespace.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return DeviceLease(tmp_path / "inferrsi-service-comparison-leases")


def _assert_quarantined(leases, device):
    with pytest.raises(LeaseError, match="quarantined"):
        leases.acquire(device).release()


def _progress(root):
    return read(root / "execution" / "progress.json")


def _snapshot(root):
    return {
        path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize(("mode", "starts"), [("hot", 3), ("cold", 4)])
def test_single_device_lifecycle(tmp_path, mode, starts, leases):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture", mode=mode)
    state = run_service_comparison(root, plan)
    assert state["pending"] is None
    attempt = state["attempts"][0]
    assert attempt["verdict"] == "PASS"
    assert state["budget"]["attempts_debited"] == 1
    with leases.acquire(plan["device_id"]):
        assert comparison_status(root) == state

    progress = _progress(root)
    services = progress["services"]
    samples = progress["samples"]
    assert len(services) == starts
    assert [sample["slot"] for sample in samples] == list(COMPARISON_SLOTS)
    assert len({sample["sample_id"] for sample in samples}) == 4
    assert len({sample["raw"] for sample in samples}) == 4
    assert {sample["service_id"] for sample in samples} == {
        service["service_id"] for service in services
    }
    assert len({sample["workload_sha256"] for sample in samples}) == 1
    previous_cleaned_at = None
    for service in services:
        owner_path = root / service["owner"]
        owner = read(owner_path)
        assert owner["pid"] > 0 and owner["domain_empty"] is True
        assert service["cleaned"] is True
        directory = owner_path.parent.parent
        cleanup = read(directory / "cleanup" / "result.json")
        assert cleanup["device_empty"] is True
        assert cleanup["binding"]["device_id"] == plan["device_id"]
        assert (directory / "stop" / "result.json").is_file()
        assert observation_time(owner["ended_at"]) <= observation_time(cleanup["started_at"])
        if previous_cleaned_at:
            assert previous_cleaned_at <= observation_time(owner["started_at"])
        previous_cleaned_at = observation_time(cleanup["ended_at"])

    previous_end = None
    for sample in samples:
        raw_path = root / sample["raw"]
        assert sample["raw_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
        raw = read(raw_path)
        warmup = read(raw_path.parents[1] / "warmup" / "result.json")
        expected = plan["variants"][sample["slot"][0]]
        assert raw["binding"] == warmup["binding"]
        assert raw["binding"]["attempt_id"] == attempt["attempt_id"]
        assert raw["binding"]["revision"] == expected["revision"]
        assert raw["binding"]["effective_config"] == expected["config"]
        assert raw["binding"]["device_id"] == plan["device_id"]
        assert warmup["completed_requests"] == plan["warmup_requests"]
        assert warmup["observations"][0]["cache_hit"] is False
        assert observation_time(warmup["ended_at"]) <= observation_time(raw["started_at"])
        if previous_end:
            assert previous_end <= observation_time(raw["started_at"])
        previous_end = observation_time(raw["ended_at"])

    b1, b2 = samples[1:3]
    reset_files = list(root.glob("execution/*/*/reset/result.json"))
    if mode == "hot":
        for key in ("service_id", "pid", "started_at", "revision", "effective_config"):
            assert b1[key] == b2[key]
        assert len(reset_files) == 1
        reset = read(reset_files[0])
        assert reset["binding"]["sample_id"] == b2["sample_id"]
        assert reset["binding"]["pid"] == b1["pid"]
        assert reset["observation"]["cache_before"] is True
        assert reset["observation"]["cache_after"] is False
        assert reset["queued"] == reset["in_flight"] == 0
        b1_raw, b2_warmup = read(root / b1["raw"]), read(
            (root / b2["raw"]).parents[1] / "warmup" / "result.json"
        )
        assert (
            observation_time(b1_raw["ended_at"]) <= observation_time(reset["started_at"])
            <= observation_time(reset["ended_at"]) <= observation_time(b2_warmup["started_at"])
        )
    else:
        assert b1["service_id"] != b2["service_id"]
        assert reset_files == []


@pytest.mark.parametrize("fault", ["fail_reset", "wrong_binding", "unclean"])
def test_backend_evidence_failure_never_advances_to_another_service(tmp_path, fault, leases):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture", fault=fault)
    if fault == "unclean":
        with pytest.raises(ComparisonError, match="cleanup is unconfirmed"):
            run_service_comparison(root, plan)
        assert comparison_status(root)["pending"]
        _assert_quarantined(leases, plan["device_id"])
    else:
        state = run_service_comparison(root, plan)
        with leases.acquire(plan["device_id"]):
            assert state["attempts"][0]["verdict"] == "INCONCLUSIVE"
    progress = _progress(root)
    assert len(progress["services"]) == 2
    assert all(item["slot"] != "A2" for item in progress["samples"])
    if fault != "unclean":
        assert all(item["slot"] != "B2" for item in progress["samples"])


@pytest.mark.parametrize("interrupt_at", ["raw", "progress"])
@pytest.mark.parametrize("unconfirmed_adapter", [False, True])
def test_interrupt_then_recover_original_attempt_once(
    tmp_path, monkeypatch, unconfirmed_adapter, interrupt_at, leases,
):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture")
    cancellation = InterruptAfterB2(root)
    if interrupt_at == "raw":
        stage = comparison._Comparison.stage

        def interrupt_after_raw(self, name, directory, binding, **options):
            result = stage(self, name, directory, binding, **options)
            # The real stage has synced the file. Interrupt before sample() can append
            # B2: interrupt handling saves the in-memory samples again.
            if name == "measure" and binding["slot"] == "B2":
                raise InterruptedError("B2 raw result synced")
            return result

        monkeypatch.setattr(comparison._Comparison, "stage", interrupt_after_raw)
        cancellation = None

    if unconfirmed_adapter:
        execute_trial = comparison.execute_trial

        def withhold_stop_cleanup(*args, **options):
            execution = execute_trial(*args, **options)
            request = read(Path(options["environment"][comparison.REQUEST_PATH]))
            if (
                request["stage"] == "stop"
                and request["binding"]["effective_config"]["variant"] == "B"
            ):
                assert execution["cleanup_verified"] is True
                execution["cleanup_verified"] = False
            return execution

        monkeypatch.setattr(comparison, "execute_trial", withhold_stop_cleanup)
    expected = ComparisonError if unconfirmed_adapter else InterruptedError
    with pytest.raises(expected):
        run_service_comparison(root, plan, cancellation=cancellation)
    pending = comparison_status(root)
    progress = _progress(root)
    expected_slots = ["A1", "B1"] if interrupt_at == "raw" else ["A1", "B1", "B2"]
    samples = progress["samples"]
    assert [sample["slot"] for sample in samples] == expected_slots
    service_a, service_b = progress["services"]
    assert samples[0]["service_id"] == service_a["service_id"]
    assert samples[1]["service_id"] == service_b["service_id"]
    raw = root / "execution" / service_b["service_id"] / "B2" / "measure" / "result.json"
    binding = read(raw)["binding"]
    assert binding["slot"] == "B2"
    assert binding["sample_id"] != samples[1]["sample_id"]
    for key in ("attempt_id", "service_id", "device_id", "pid", "started_at"):
        assert binding[key] == samples[1][key]
    assert binding["attempt_id"] == pending["pending"]["attempt_id"]
    assert binding["device_id"] == plan["device_id"]
    if interrupt_at == "progress":
        assert samples[2]["sample_id"] == binding["sample_id"]
        assert root / samples[2]["raw"] == raw
        assert samples[2]["raw_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert all(service["cleaned"] for service in progress["services"])
    assert "interrupted_at" in progress
    assert pending["pending"]["attempt_id"] == progress["attempt_id"]
    assert pending["attempts"] == []
    device = plan["device_id"]
    _assert_quarantined(leases, device)
    with leases.acquire("other"):
        with pytest.raises(LeaseError, match="quarantined"):
            run_service_comparison(tmp_path / "other", plan)
    assert not (tmp_path / "other").exists()
    before = _snapshot(root)

    # Recovery must inspect the original evidence without launching another
    # service or running a measurement adapter, even for rejected proofs.
    def forbid_launch(*args, **kwargs):
        pytest.fail("Recovery launched a service")

    def forbid_trial(*args, **kwargs):
        pytest.fail("Recovery ran a new adapter trial")

    monkeypatch.setattr(comparison, "supervised_service", forbid_launch)
    monkeypatch.setattr(comparison, "execute_trial", forbid_trial)
    writes = Mock(wraps=manager.durable_write_json)
    monkeypatch.setattr(manager, "durable_write_json", writes)
    assert comparison_status(root) == pending
    with pytest.raises(ComparisonError, match="proof is required"):
        recover_service_comparison(root)
    _assert_quarantined(leases, device)
    assert _snapshot(root) == before

    proof = observe_cleanup(root)
    assert proof["cleanup_complete"] is True
    proof_path = tmp_path / "proof.json"
    for wrong_proof in (
        {**proof, "attempt_id": "other"},
        {**proof, "device_id": "other"},
        {**proof, "observed_at": "2000-01-01T00:00:00+00:00"},
        {**proof, "services": {}},
    ):
        write(proof_path, wrong_proof)
        with pytest.raises(ComparisonError):
            recover_service_comparison(root, proof_path)
        _assert_quarantined(leases, device)
        assert _snapshot(root) == before
    service_id = service_b["service_id"]
    observation = proof["services"][service_id]
    write(proof_path, {
        **proof, "services": {**proof["services"], service_id: {**observation, "pid": 1}},
    })
    with pytest.raises(ComparisonError, match="original service process"):
        recover_service_comparison(root, proof_path)
    assert _snapshot(root) == before

    if unconfirmed_adapter:
        record_path, = progress["unconfirmed_adapters"]
        assert record_path == f"execution/{service_id}/stop/execution.json"
        record = read(root / record_path)
        assert record["cleanup_verified"] is False
        adapter = proof["adapters"][record_path]
        for wrong_adapters in (
            {},
            {"execution/other/stop/execution.json": adapter},
            {record_path: {**adapter, "pid": 1}},
            {record_path: {**adapter, "started_at": proof["observed_at"]}},
            {record_path: {**adapter, "process_group_id": 1}},
            {record_path: {**adapter, "domain_empty": False}},
        ):
            write(proof_path, {**proof, "adapters": wrong_adapters})
            with pytest.raises(ComparisonError, match="adapter process"):
                recover_service_comparison(root, proof_path)
            assert _snapshot(root) == before
        # The interruption precedes the stop adapter's end.
        write(proof_path, {**proof, "observed_at": progress["interrupted_at"]})
        with pytest.raises(ComparisonError, match="predates the original adapter process"):
            recover_service_comparison(root, proof_path)
    else:
        assert progress["unconfirmed_adapters"] == []
        assert "adapters" not in proof
    assert _snapshot(root) == before

    writes.assert_not_called()
    write(proof_path, proof)
    _assert_quarantined(leases, device)
    recovered = recover_service_comparison(root, proof_path)
    writes.assert_called_once_with(root.resolve() / "state.json", recovered)
    assert recovered["pending"] is None
    assert len(recovered["attempts"]) == 1
    assert recovered["budget"]["attempts_debited"] == 1
    assert recovered["attempts"][0]["attempt_id"] == pending["pending"]["attempt_id"]
    assert recovered["attempts"][0]["verdict"] == "INCONCLUSIVE"
    assert recovered["attempts"][0]["cleanup_proof"] == proof
    assert recovered["budget"] == pending["budget"]
    assert recovered["ledger"][:-1] == pending["ledger"]
    assert recovered["ledger"][-1]["attempt_debit"] == 0
    after = _snapshot(root)
    assert {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)} == {
        Path("state.json")
    }
    with leases.guard(device) as next_owner:
        assert recover_service_comparison(root, proof_path) == recovered
        next_owner.confirm_cleanup()
    writes.assert_called_once()
    assert _snapshot(root) == after
    with pytest.raises(FileExistsError):
        run_service_comparison(root, plan)
    assert _snapshot(root) == after


@pytest.mark.parametrize("failure", ["marker", "progress", "permission"])
def test_recover_unfinished_admission_without_dispatch(tmp_path, monkeypatch, leases, failure):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture")
    device = plan["device_id"]
    commit = manager.durable_write_json

    def fail(*args, **kwargs):
        raise OSError("admission failed")

    def fail_permission(path, state):
        if state["pending"].get("dispatch_permitted"):
            fail()
        commit(path, state)

    monkeypatch.setattr(comparison._Comparison, "stage", lambda *a, **k: pytest.fail("dispatch"))
    with monkeypatch.context() as mp:
        if failure == "marker":
            mp.setattr(device_lease, "durable_write_json", fail)
        elif failure == "progress":
            mp.setattr(comparison, "_write_receipt", fail)
        else:
            mp.setattr(manager, "durable_write_json", fail_permission)
        with pytest.raises(OSError, match="admission failed"):
            run_service_comparison(root, plan)
    pending = comparison_status(root)
    assert pending["pending"]["dispatch_permitted"] is False
    assert (root / "execution" / "progress.json").exists() == (failure == "permission")
    with pytest.raises(ComparisonError, match="proof is required"):
        recover_service_comparison(root)
    proof = tmp_path / "proof.json"
    observation = observe_cleanup(root)
    write(proof, {**observation, "services": {"unexpected": {}}})
    with pytest.raises(ComparisonError):
        recover_service_comparison(root, proof)
    write(proof, observation)
    if failure == "permission":
        progress_path = root / "execution" / "progress.json"
        original = read(progress_path)
        write(progress_path, {**original, "services": [{"service_id": "unexpected"}]})
        with pytest.raises(ComparisonError, match="contradicts non-dispatch"):
            recover_service_comparison(root, proof)
        write(progress_path, original)
    if failure == "marker":
        with leases.guard(device) as later:
            with pytest.raises(LeaseError, match="device busy"):
                recover_service_comparison(root, proof)
            later.confirm_cleanup()
    else:
        _assert_quarantined(leases, device)
    assert comparison_status(root) == pending
    settled = recover_service_comparison(root, proof)
    attempt, = settled["attempts"]
    assert attempt["attempt_id"] == pending["pending"]["attempt_id"]
    assert attempt["verdict"] == "INCONCLUSIVE"
    assert settled["budget"] == pending["budget"]
    assert [event["attempt_debit"] for event in settled["ledger"]] == [1, 0]
    with leases.acquire(device):
        leases.quarantine(device, "later owner")
    before = _snapshot(root)
    assert recover_service_comparison(root, proof) == settled
    assert _snapshot(root) == before
    _assert_quarantined(leases, device)


def _exit_before_preflight(root, plan):
    class Crash:
        def is_set(self):
            os._exit(73)

    tempfile.tempdir = str(root.parent)
    run_service_comparison(root, plan, cancellation=Crash())


def test_manager_exit_leaves_device_quarantined_before_first_launch(tmp_path, leases):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture")
    child = multiprocessing.get_context("spawn").Process(
        target=_exit_before_preflight, args=(root, plan),
    )
    child.start()
    try:
        child.join(30)
        assert child.exitcode == 73
    finally:
        if child.is_alive():
            child.kill()
            child.join()

    assert _progress(root)["services"] == []
    _assert_quarantined(leases, plan["device_id"])
    proof = tmp_path / "proof.json"
    write(proof, observe_cleanup(root))
    # Once dispatch is permitted, missing progress can never prove non-dispatch.
    progress = root / "execution" / "progress.json"
    saved = progress.read_bytes()
    progress.unlink()
    with pytest.raises(ComparisonError, match="progress.json"):
        recover_service_comparison(root, proof)
    _assert_quarantined(leases, plan["device_id"])
    progress.write_bytes(saved)
    assert recover_service_comparison(root, proof)["pending"] is None
    with leases.acquire(plan["device_id"]):
        assert comparison_status(root)["budget"]["attempts_debited"] == 1


def test_only_original_run_can_finish_recovery_across_commit_failures(
    tmp_path, leases, monkeypatch,
):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture")
    device = plan["device_id"]
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        run_service_comparison(root, plan, cancellation=cancel)
    pending = comparison_status(root)
    proof = tmp_path / "proof.json"
    write(proof, observe_cleanup(root))

    copy = shutil.copytree(root, tmp_path / "copy")
    with pytest.raises(LeaseError, match="does not match"):
        recover_service_comparison(copy, proof)
    assert comparison_status(copy) == pending
    _assert_quarantined(leases, device)

    with file_lock(leases.directory / device):
        with pytest.raises(LeaseError, match="device busy"):
            recover_service_comparison(root, proof)
    assert comparison_status(root) == pending
    _assert_quarantined(leases, device)

    marker = leases._marker(device)
    original = marker.read_bytes()
    for foreign in (b"another quarantine", b'{"attempt_id":"other"}'):
        marker.write_bytes(foreign)
        with pytest.raises(LeaseError, match="does not match"):
            recover_service_comparison(root, proof)
        assert marker.read_bytes() == foreign
        assert comparison_status(root) == pending
    marker.write_bytes(original)

    commit = manager.durable_write_json

    def fail_before_commit(path, state):
        raise OSError("commit failed")

    def fail_after_commit(path, state):
        commit(path, state)
        raise InterruptedError("committed but still locked")

    monkeypatch.setattr(manager, "durable_write_json", fail_before_commit)
    with pytest.raises(OSError, match="commit failed"):
        recover_service_comparison(root, proof)
    assert comparison_status(root) == pending
    _assert_quarantined(leases, device)
    monkeypatch.setattr(manager, "durable_write_json", fail_after_commit)
    with pytest.raises(InterruptedError, match="committed"):
        recover_service_comparison(root, proof)
    settled = comparison_status(root)
    assert settled["pending"] is None
    _assert_quarantined(leases, device)

    # The same proof finishes just the unlink. No new state commit or debit.
    assert recover_service_comparison(root, proof) == settled
    with leases.acquire(device):
        leases.quarantine(device, "later owner")
    before = _snapshot(leases.directory)
    assert recover_service_comparison(root, proof) == settled
    assert _snapshot(leases.directory) == before
    _assert_quarantined(leases, device)


def test_pending_comparisons_from_before_persistent_leases(tmp_path, leases, monkeypatch):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture")
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        run_service_comparison(root, plan, cancellation=cancel)
    proof = tmp_path / "proof.json"
    write(proof, observe_cleanup(root))
    pending = comparison_status(root)

    # A new run must not silently settle in an empty lease namespace.
    other = tmp_path / "other"
    monkeypatch.setattr(tempfile, "tempdir", str(other))
    with pytest.raises(LeaseError, match="does not match"):
        recover_service_comparison(root, proof)
    assert comparison_status(root) == pending
    _assert_quarantined(leases, plan["device_id"])

    # A pre-upgrade run has neither a binding in Manager state nor a marker.
    pending.pop("lease_binding_sha256", None)
    pending["pending"].pop("dispatch_permitted", None)
    write(root / "state.json", pending)
    other_leases = DeviceLease(other / leases.directory.name)
    with other_leases.acquire(plan["device_id"]):
        with pytest.raises(LeaseError, match="device busy"):
            recover_service_comparison(root, proof)
    settled = recover_service_comparison(root, proof)
    assert settled["pending"] is None
    assert settled["budget"] == pending["budget"]
    assert recover_service_comparison(root, proof) == settled
    _assert_quarantined(leases, plan["device_id"])


def test_exit_after_clean_settlement_can_finish_release_with_proof(tmp_path, leases, monkeypatch):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture")
    commit = manager.durable_write_json

    def fail_after_settlement(path, state):
        commit(path, state)
        if state["pending"] is None:
            raise InterruptedError("committed before release")

    monkeypatch.setattr(manager, "durable_write_json", fail_after_settlement)
    with pytest.raises(InterruptedError, match="committed before release"):
        run_service_comparison(root, plan)
    settled = comparison_status(root)
    assert settled["attempts"][0]["verdict"] == "PASS"
    _assert_quarantined(leases, plan["device_id"])
    proof = tmp_path / "proof.json"
    observation = observe_cleanup(root)
    write(proof, {**observation, "services": {}})
    with pytest.raises(ComparisonError):
        recover_service_comparison(root, proof)
    _assert_quarantined(leases, plan["device_id"])
    write(proof, observation)
    assert recover_service_comparison(root, proof) == settled
    with leases.acquire(plan["device_id"]):
        assert recover_service_comparison(root, proof) == settled
        assert comparison_status(root) == settled
