import hashlib
from pathlib import Path

import pytest

from inferrsi.harness.executor.serving import comparison
from inferrsi.harness.executor.serving.comparison import (
    COMPARISON_SLOTS,
    ComparisonError,
    observation_time,
)
from inferrsi.harness.manager._service_comparison import (
    comparison_status,
    recover_service_comparison,
    run_service_comparison,
)
from tests.fixtures.serving_comparison import (
    InterruptAfterB2,
    create_plan,
    observe_cleanup,
    read,
    write,
)


def _progress(root):
    return read(root / "execution" / "progress.json")


def _snapshot(root):
    return {
        path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize(("mode", "starts"), [("hot", 3), ("cold", 4)])
def test_single_device_lifecycle(tmp_path, mode, starts):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture", mode=mode)
    state = run_service_comparison(root, plan)
    assert state["pending"] is None
    attempt = state["attempts"][0]
    assert attempt["verdict"] == "PASS"
    assert state["budget"]["attempts_debited"] == 1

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
def test_backend_evidence_failure_never_advances_to_another_service(tmp_path, fault):
    root = tmp_path / "run"
    plan = create_plan(tmp_path / "fixture", fault=fault)
    if fault == "unclean":
        with pytest.raises(ComparisonError, match="cleanup is unconfirmed"):
            run_service_comparison(root, plan)
        assert comparison_status(root)["pending"]
    else:
        state = run_service_comparison(root, plan)
        assert state["attempts"][0]["verdict"] == "INCONCLUSIVE"
    progress = _progress(root)
    assert len(progress["services"]) == 2
    assert all(item["slot"] != "A2" for item in progress["samples"])
    if fault != "unclean":
        assert all(item["slot"] != "B2" for item in progress["samples"])


@pytest.mark.parametrize("interrupt_at", ["raw", "progress"])
@pytest.mark.parametrize("unconfirmed_adapter", [False, True])
def test_interrupt_then_recover_original_attempt_once(
    tmp_path, monkeypatch, unconfirmed_adapter, interrupt_at,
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
    before = _snapshot(root)
    assert comparison_status(root) == pending
    with pytest.raises(ComparisonError, match="proof is required"):
        recover_service_comparison(root)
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

    write(proof_path, proof)
    recovered = recover_service_comparison(root, proof_path)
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
    assert recover_service_comparison(root, proof_path) == recovered
    assert _snapshot(root) == after
    with pytest.raises(FileExistsError):
        run_service_comparison(root, plan)
    assert _snapshot(root) == after
