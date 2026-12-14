import json
from dataclasses import asdict, replace
from threading import Event
from uuid import uuid4

import pytest

from inferrsi.box.control import Box
from inferrsi.box.protocol import (
    BoxError,
    Command,
    Identity,
    LateReceipt,
    encode,
    pack_failure_diagnostics,
    receipt,
    validate_receipt_header,
)
from inferrsi.harness.manager import _attempt_recovery, _state
from inferrsi.harness.records import atomic_json, box_transactions
from inferrsi.harness.records.box_transactions import AttemptTransactions


def _diagnostic(command):
    return {
        "phase": "commit", "role": "worker", "rank": 1,
        "operation_id": command.operation_id, "transaction_id": command.transaction_id,
        "code": "conflict", "reason": "field_mismatch", "mismatched_fields": ["identity"],
        "identity": asdict(command.expected),
    }


def test_failure_diagnostic_bounds_and_association():
    identity = Identity("你" * 256, "lease", "worker", 0, "active")
    command = Command("reset_state", "op", "transaction", 100, identity, {})
    entry = _diagnostic(command)
    diagnostics = pack_failure_diagnostics([entry] * 40)
    assert diagnostics["omitted_count"] == 40 - len(diagnostics["entries"])
    assert 0 < len(diagnostics["entries"]) < 32
    assert len(encode(diagnostics)) <= 16384
    doc = receipt(command, identity, "in_doubt", phase="in_doubt")
    validate_receipt_header(command, encode(doc))  # Older v1 receipt.
    doc["details"]["failure_diagnostics"] = diagnostics
    validate_receipt_header(command, encode(doc))
    for invalid in (
        {"entries": [entry] * 33, "omitted_count": 0},
        {"entries": [entry] * 32, "omitted_count": 0},
        pack_failure_diagnostics([{**entry, "transaction_id": "other"}]),
        pack_failure_diagnostics([{**entry, "mismatched_fields": ["/private/path"]}]),
    ):
        doc["details"]["failure_diagnostics"] = invalid
        with pytest.raises(BoxError, match="invalid receipt failure diagnostics"):
            validate_receipt_header(command, encode(doc))


def test_late_diagnostics_stay_with_the_original_attempt(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    class Lab:
        reset_items = ()
        command = None

        def start(self, deadline):
            return Identity(uuid4().hex, "lease", "worker", 0, uuid4().hex)

        def cleanup(self, deadline):
            return True

        def exchange(self, data, deadline, cancellation):
            command = Command.parse(data)
            if self.command is None:
                # This runs inside the RPC and verifies that its binding is already durable.
                refs, uncertain = AttemptTransactions(tmp_path, "first", "1").snapshot()
                assert uncertain and [ref["event"] for ref in refs] == ["dispatch"]
                self.command = command
                raise BoxError("in_doubt", "participant missing")
            return encode(receipt(command, command.expected, "cancelled"))

    lab = Lab()
    box = Box(lab)
    box.transaction_recorder = AttemptTransactions(tmp_path, "first", "1")
    original = box.reset(operation_id="original")
    assert original["code"] == "in_doubt"
    box.transaction_recorder = AttemptTransactions(tmp_path, "second", "2")
    assert box.reset("respawn")["details"]["old_domain_empty"]
    assert box.reset(operation_id="next")["code"] == "cancelled"
    current = box.identity
    second_refs, uncertain = box.transaction_recorder.snapshot()
    assert not uncertain

    command = lab.command
    late = receipt(command, command.expected, "in_doubt", phase="in_doubt", details={
        "failure_diagnostics": pack_failure_diagnostics([_diagnostic(command)]),
    })
    box.record_late_receipt(encode({**late, "transaction_id": "unrelated"}))
    box.record_late_receipt(encode(late))
    box.record_late_receipt(encode(late))
    assert box.identity == current and not box.isolated
    assert box.reset(operation_id="original") == original
    assert box.transaction_recorder.snapshot() == (second_refs, False)

    reopened = AttemptTransactions(tmp_path, "first", "1")
    refs, uncertain = reopened.snapshot()
    assert uncertain and [ref["event"] for ref in refs] == ["dispatch", "late", "settled"]
    reopened.verify(refs)
    with pytest.raises(ValueError, match="missing or unreadable"):
        box.transaction_recorder.verify(refs)
    (tmp_path / refs[1]["path"]).unlink()
    with pytest.raises(ValueError, match="missing or unreadable"):
        reopened.verify(refs)


def test_retry_publishes_original_settlement_before_returning_success(tmp_path):
    (tmp_path / "attempt").mkdir()
    transactions = AttemptTransactions(tmp_path, "attempt", "attempt-id")
    dispatched = []
    writable = False

    class Lab:
        reset_items = ()

        def start(self, deadline):
            return Identity("instance", "lease", "worker", 0, "parent")

        def exchange(self, data, deadline, cancellation):
            command = Command.parse(data)
            dispatched.append(command.transaction_id)
            current = replace(command.expected, generation=1, activation_id=command.transaction_id)
            return encode(receipt(command, current, "ok", phase="committed", details={
                "elapsed_seconds": 0.0, "bindings": {}, "source_hashes": {},
                "patch_stack": [], "reset_items": [],
            }))

    def recorder(event, command, result):
        if event == "settled" and not writable:
            raise OSError("settlement write failed")
        transactions(event, command, result)

    box = Box(Lab())
    box.transaction_recorder = recorder
    for operation_id in ("original", "original", "other"):
        with pytest.raises(OSError, match="settlement write failed"):
            box.reset(operation_id=operation_id)
    assert len(dispatched) == 1 and box.isolated
    refs, uncertain = transactions.snapshot()
    assert uncertain and [ref["event"] for ref in refs] == ["dispatch"]

    box.transaction_recorder = None
    writable = True
    result = box.reset(operation_id="original")
    assert result["code"] == "ok" and dispatched == [result["transaction_id"]]
    assert not box.isolated
    refs, uncertain = transactions.snapshot()
    assert not uncertain and [ref["event"] for ref in refs] == ["dispatch", "settled"]


def test_retry_syncs_existing_settlement_after_directory_sync_failure(tmp_path, monkeypatch):
    (tmp_path / "attempt").mkdir()
    transactions = AttemptTransactions(tmp_path, "attempt", "attempt-id")
    command = Command("reset_state", "op", uuid4().hex, 100,
                      Identity("instance", "lease", "worker", 0, "parent"), {})
    transactions("dispatch", command, None)
    result = receipt(command, command.expected, "cancelled")
    sync_directory = atomic_json.sync_directory
    writable = False

    def sync(path):
        if not writable:
            raise OSError("directory sync failed")
        sync_directory(path)

    monkeypatch.setattr(atomic_json, "sync_directory", sync)
    monkeypatch.setattr(box_transactions, "sync_directory", sync)
    with pytest.raises(OSError, match="directory sync failed"):
        transactions("settled", command, result)
    assert len(list(transactions.directory.glob("*-settled.json"))) == 1
    with pytest.raises(OSError, match="directory sync failed"):
        transactions("settled", command, result)

    writable = True
    transactions("settled", command, result)
    refs, uncertain = transactions.snapshot()
    assert not uncertain and [ref["event"] for ref in refs] == ["dispatch", "settled"]


@pytest.mark.parametrize("delivery", ["expired_result", "late_rpc", "large_utf8"])
def test_retry_archives_late_evidence_before_settling(tmp_path, delivery):
    (tmp_path / "attempt").mkdir()
    transactions = AttemptTransactions(tmp_path, "attempt", "attempt-id")
    cancellation = Event()
    dispatched = []
    writable = False

    class Lab:
        reset_items = ()

        def start(self, deadline):
            return Identity("instance", "lease", "worker", 0, "parent")

        def exchange(self, data, deadline, cancel):
            command = Command.parse(data)
            dispatched.append(command.transaction_id)
            diagnostic = pack_failure_diagnostics([_diagnostic(command)])
            result = receipt(command, command.expected, "in_doubt", phase="in_doubt")
            result["details"]["failure_diagnostics"] = diagnostic
            if delivery == "late_rpc":
                raise LateReceipt("late rollback", encode(result))
            cancel.set()
            if delivery == "large_utf8":
                result["details"]["opaque_extension"] = "界" * 400_000
                return json.dumps(result, ensure_ascii=False).encode("utf-8")
            return encode(result)

    def recorder(event, command, result):
        if event == "late" and not writable:
            raise OSError("late receipt write failed")
        transactions(event, command, result)

    box = Box(Lab())
    box.transaction_recorder = recorder
    for _ in range(2):
        with pytest.raises(OSError, match="late receipt write failed"):
            box.reset(operation_id="retry-late", cancellation=cancellation)
    refs, uncertain = transactions.snapshot()
    assert uncertain and [ref["event"] for ref in refs] == ["dispatch"]
    assert box.isolated and box.identity.generation == 0

    writable = True
    result = box.reset(operation_id="retry-late", cancellation=cancellation)
    assert result["code"] == result["phase"] == "in_doubt"
    assert dispatched == [result["transaction_id"]]
    refs, uncertain = transactions.snapshot()
    assert uncertain and [ref["event"] for ref in refs] == ["dispatch", "late", "settled"]
    archive = json.loads((tmp_path / refs[1]["path"]).read_bytes())
    assert archive["failure_diagnostics"] == result["details"]["failure_diagnostics"]
    assert archive["failure_diagnostics"]["entries"][0]["rank"] == 1
    assert "opaque_extension" not in archive


@pytest.mark.parametrize("damage", ["changed", "missing"])
def test_replay_verifies_recovery_reference_before_publishing_state(tmp_path, monkeypatch, damage):
    attempt = {"path": "rounds/attempt", "attempt_id": "attempt-id", "kind": "round",
               "round_number": 1}
    directory = tmp_path / attempt["path"]
    (directory / "execution").mkdir(parents=True)
    transactions = AttemptTransactions(tmp_path, attempt["path"], attempt["attempt_id"])
    identity = Identity("instance", "lease", "worker", 0, "parent")
    command = Command("reset_state", "op", uuid4().hex, 100, identity, {})
    transactions("dispatch", command, None)
    transactions("settled", command, receipt(command, identity, "cancelled"))
    refs, _ = transactions.snapshot()
    recovery = _attempt_recovery.capture_box(tmp_path, attempt, refs)
    assessment = {"verdict": "INCONCLUSIVE", "reason": "fixture"}
    execution = {"assessment": assessment}
    observation = {**attempt, "execution": execution, "assessment": assessment,
                   "box_recovery": recovery}
    (directory / "observation.json").write_text(json.dumps(observation), encoding="utf-8")
    execution_path = directory / "execution/execution.json"
    execution_path.write_text(json.dumps(execution), encoding="utf-8")
    state = {"pending": attempt, "attempts": [], "best": None, "rounds": [{"attempt_ids": []}]}
    state_path = tmp_path / "state.json"
    original_state = json.dumps(state)
    state_path.write_text(original_state, encoding="utf-8")
    settled = tmp_path / next(ref["path"] for ref in refs if ref["event"] == "settled")
    if damage == "changed":
        result = json.loads(settled.read_bytes())
        settled.write_text(json.dumps({**result, "code": "restart_required"}), encoding="utf-8")
    else:
        settled.unlink()
    monkeypatch.setattr(_state, "_service_summary", lambda *_: {})
    monkeypatch.setattr(_state, "_service_command_result", lambda *_: {})

    with pytest.raises(ValueError, match="evidence changed|missing or unreadable"):
        _state._service_settle(tmp_path, {}, state, attempt, execution)
    assert json.loads(state_path.read_bytes()) == state == json.loads(original_state)
    assert json.loads(execution_path.read_bytes()) == {"assessment": assessment}
