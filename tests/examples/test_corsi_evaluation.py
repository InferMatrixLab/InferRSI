import json
import os
from hashlib import sha256

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.integrations.corsi import cpu as bridge
from inferrsi.apps.integrations.corsi import evaluator
from inferrsi.contracts.json_v1 import decode
from inferrsi.harness.records import RunStoreReader

JOB = {"snapshot_id": "first", "task_id": "cpu", "content_id": "v1", "repetition": 0}


def run_cpu(directory, identity, answer):
    root = directory / identity["snapshot_id"]
    return bridge.evaluate(root, identity, answer, timeout=120, resume=root.exists())


@pytest.mark.parametrize(("answer", "verdict", "exit_code"), [
    (b"2921\n", "PASS", 0), (b"0\n", "FAIL", 8), (b"wrong\n", "FAIL", 8),
    (b"\xff\n", "FAIL", 8),
])
def test_cli_returns_independent_p1_verdict(tmp_path, answer, verdict, exit_code):
    result = run_cpu(tmp_path, JOB, answer)
    assert result["status"] == "completed"
    out = result["output"]
    assert {key: out[key] for key in JOB} == JOB
    assert out["candidate_sha256"] == sha256(answer).hexdigest()
    assert out["execute_exit"] == 0 and out["assess_exit"] == exit_code
    assert out["claims"]["C"]["verdict"] == verdict
    reasons = out["claims"]["C"]["reasons"]
    assert reasons == ([] if verdict == "PASS" else ["response_mismatch"])
    assert out["eligibility"][0]["status"] == ("eligible" if verdict == "PASS" else "ineligible")
    assert out["record_ref"]["attempt_id"] and out["assessment_ref"]["artifact"]
    assert out["primary_scope"] == "p1" and out["primary_claim_id"] == "C"
    assert bridge.score(out) == int(verdict == "PASS")


def test_recovery_never_blindly_redispatches(tmp_path, monkeypatch):
    calls = []
    original = bridge.invoke

    def lose_request(root, operation, *args, **kwargs):
        calls.append(operation)
        if operation == "execute":
            raise TimeoutError
        return original(root, operation, *args, **kwargs)

    monkeypatch.setattr(bridge, "invoke", lose_request)
    for _ in range(2):
        with pytest.raises(bridge.Unconfirmed):
            run_cpu(tmp_path, JOB, b"0\n")
    assert calls == ["prepare", "execute"]
    root, = tmp_path.iterdir()
    request = decode((root / "execute.json").read_bytes())
    assert request["attempt"]["attempt_id"]


def test_rejected_request_and_interrupted_setup_preserve_workspace(tmp_path, monkeypatch):
    calls = []

    def reject(command, **kwargs):
        calls.append(command)
        return bridge.subprocess.CompletedProcess(command, 2)

    monkeypatch.setattr(bridge.subprocess, "run", reject)
    with pytest.raises(bridge.Unconfirmed, match="prepare exit 2: request rejected"):
        run_cpu(tmp_path, JOB, b"0\n")
    with pytest.raises(bridge.Unconfirmed, match="execute.json"):
        run_cpu(tmp_path, JOB, b"0\n")
    assert len(calls) == 1


def test_lost_receipt_uses_only_original_committed_attempt(tmp_path, monkeypatch):
    original = bridge.subprocess.run
    receipts = []
    ids = []

    def lose_reply(command, **kwargs):
        result = original(command, **kwargs)
        if "execute" in command:
            ids.append(command[command.index("--output-id") + 1])
            receipts.append(decode(result.stdout.strip()))
            if len(ids) == 1:
                result.returncode = 6
                result.stdout = b""
        return result

    monkeypatch.setattr(bridge.subprocess, "run", lose_reply)
    with pytest.raises(bridge.Unconfirmed, match="execute exit 6"):
        run_cpu(tmp_path, JOB, b"2921\n")
    root, = tmp_path.iterdir()
    request = (root / "execute.json").read_bytes()
    ref = receipts[0]["record_ref"]
    reader = RunStoreReader(root / "store", "cpu")
    before = reader.committed(ref["attempt_id"])
    out = run_cpu(tmp_path, JOB, b"2921\n")["output"]
    assert len(ids) == 2 and ids[0] != ids[1]
    assert out["record_ref"] == ref
    assert (root / "execute.json").read_bytes() == request
    assert reader.committed(ref["attempt_id"]) == before
    with pytest.raises(bridge.Unconfirmed):
        run_cpu(tmp_path, JOB, b"0\n")


@pytest.mark.skipif(os.environ.get("RUN_CORSI") != "1", reason="optional CO-RSI installation")
def test_real_evaluator_consumes_snapshot_results(tmp_path):
    for answer, verdict, value in [(b"2921\n", "PASS", 1), (b"0\n", "FAIL", 0),
                                   (b"\xff\n", "FAIL", 0)]:
        receipt = evaluator.run(tmp_path / sha256(answer).hexdigest(), answer, context="first")
        assert receipt["stages"] == ["execute", "grade"]
        assert receipt["runtime"]["corsi"]["version"] == "0.0.1"
        assert "site-packages/inferrsi/" in receipt["runtime"]["inferrsi"]["module"]
        assert receipt["output"]["claims"]["C"]["verdict"] == verdict
        assert receipt["score"] == value
        assert receipt["output"]["candidate_sha256"] == sha256(answer).hexdigest()


def test_two_snapshots_cannot_exchange_receipts_even_for_identical_bytes(tmp_path):
    answer = b"2921\n"
    jobs = [JOB, dict(JOB, snapshot_id="other")]
    first, second = [run_cpu(tmp_path, job, answer)["output"] for job in jobs]
    digest = sha256(answer).hexdigest()
    assert first["candidate_sha256"] == second["candidate_sha256"] == digest
    assert first["attempt_id"] != second["attempt_id"]
    for job, local, foreign in [(JOB, first, second), (jobs[1], second, first)]:
        for swapped in (foreign, {**foreign, **job}, {**local, "record_ref": foreign["record_ref"]},
                        {**local, "assessment_ref": foreign["assessment_ref"]}):
            with pytest.raises((ValueError, bridge.PublicError)):
                bridge.verify(tmp_path / job["snapshot_id"], job, digest, swapped)
    for key, bad in (("task_id", ""), ("repetition", False), ("content_id", "x")):
        with pytest.raises(ValueError):
            bridge.verify(tmp_path / JOB["snapshot_id"], JOB, digest, {**first, key: bad})


@pytest.mark.parametrize(("execute_exit", "outcome"), [
    (3, "not_started"), (7, "execution_failed"),
])
def test_failed_terminal_recovery(tmp_path, monkeypatch, execute_exit, outcome):
    if execute_exit == 7:
        monkeypatch.setattr(bridge.cpu_smoke, "worker_source", lambda: b"raise SystemExit(17)\n")
    invoke = bridge.invoke
    refs = []

    def lose_reply(root, operation, deadline):
        if operation == "execute" and execute_exit == 3:
            (root / "controller/answer.txt").unlink()
        result = invoke(root, operation, deadline)
        if operation == "execute":
            refs.append(result["record_ref"])
            raise bridge.Unconfirmed("publication lost")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(bridge, "invoke", lose_reply)
        with pytest.raises(bridge.Unconfirmed):
            run_cpu(tmp_path, JOB, b"0\n")
    result = run_cpu(tmp_path, JOB, b"0\n")
    assert result["status"] == "failed"
    out = result["output"]
    assert refs == [out["record_ref"]]
    assert (out["execute_exit"], out["execute_outcome"]) == (execute_exit, outcome)
    assert out["claims"]["C"]["verdict"] == "INCONCLUSIVE" and out["assess_exit"] == 9
    assert "required_evidence_missing" in out["claims"]["C"]["reasons"]
    assert out["eligibility"][0]["status"] == "unknown"
    assert "incomplete_evidence" in out["eligibility"][0]["reasons"]
    with pytest.raises(ValueError):
        bridge.score(out)


def test_conflicting_proofs_at_the_adapter_boundary():
    binding = {"attempt_id": "a", "prepared_ref": {"prepared_id": "p"}, "candidate_sha256": "d"}
    record = {"bound_inputs": [{"role": "candidate", "expected_sha256": "d",
                               "actual_sha256": "d", "identity_status": "matched"}],
              "process_outcome": "exited"}
    ref = {"attempt_id": "a"}
    executed = {"exit_code": 0, "outcome": "success", "record_ref": ref, "execution": record}
    conflict = {"claim_id": "C", "validation_scope": "p1", "verdict": "INCONCLUSIVE",
                "reasons": ["conflicting_evidence"]}
    eligibility = [{"validation_scope": "p1", "status": "ineligible",
                    "reasons": ["conflicting_evidence"]}]
    assessed = {**binding, "record_ref": ref, "assessment_ref": {}, "primary_scope": "p1",
                "primary_claim_id": "C", "exit_code": 9, "outcome": "inconclusive",
                "assessment": {"claims": [conflict], "eligibility": eligibility}}
    out = bridge.receipt(binding, executed, assessed)["output"]
    assert out["assess_exit"] == 9
    assert out["claims"]["C"]["reasons"] == ["conflicting_evidence"]
    assert out["eligibility"] == eligibility
    with pytest.raises(ValueError):
        bridge.score(out)


def test_in_flight_or_unverifiable_never_reissues(tmp_path, monkeypatch):
    original = run_cpu(tmp_path, JOB, b"0\n")["output"]
    root = tmp_path / JOB["snapshot_id"]
    reader = RunStoreReader(root / "store", "cpu")
    saved = reader.committed(original["attempt_id"])
    monkeypatch.setattr(bridge, "invoke", lambda *_: pytest.fail("cannot submit or replay"))
    for phase, unknown in [("running", False), ("recovery_required", True), ("finished", True)]:
        saved.payload.update(phase=phase, side_effect_unknown=unknown)
        with monkeypatch.context() as patch:
            patch.setattr(RunStoreReader, "committed", lambda *_: saved)
            with pytest.raises(bridge.Unconfirmed):
                run_cpu(tmp_path, JOB, b"0\n")
    for name in ("binding.json", "execute.json", "storage.json"):
        path = root / name
        data = path.read_bytes()
        path.write_bytes(b"{")
        with pytest.raises(bridge.Unconfirmed):
            run_cpu(tmp_path, JOB, b"0\n")
        path.write_bytes(data)
    assert reader.committed(original["attempt_id"]).record_ref == original["record_ref"]


def changed_receipts(out):
    for key, value in (
        ("process_outcome", "timed_out"), ("execute_outcome", "execution_failed"),
        ("execute_exit", 7), ("execute_exit", False), ("assess_exit", 8),
        ("assess_exit", False), ("assess_outcome", "fail"),
    ):
        yield {**out, key: value}


def test_consumer_reconstructs_execution_and_assessment(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(tmp_path)
    answer = b"2921\n"
    original = run_cpu(tmp_path, JOB, answer)["output"]
    for changed in changed_receipts(original):
        with pytest.raises(ValueError):
            bridge.verify(tmp_path / JOB["snapshot_id"], JOB, sha256(answer).hexdigest(), changed)
        with pytest.raises(ValueError):
            bridge.score(changed)


@pytest.mark.skipif(os.environ.get("RUN_CORSI") != "1", reason="optional CO-RSI installation")
def test_real_evaluator_rejects_swaps_and_propagates_uncertainty(tmp_path, monkeypatch):
    from corsi.substrate.evaluation.evaluator import ExecutionUncertain

    answer = b"2921\n"
    evaluated = [evaluator.run(tmp_path / name, answer, context=name) for name in ("a", "b")]
    first, second = [r["output"] for r in evaluated]
    assert first["snapshot_id"] != second["snapshot_id"]
    assert first["candidate_sha256"] == second["candidate_sha256"]
    assert first["attempt_id"] != second["attempt_id"]
    scored = []
    graded = []
    check = bridge.verify

    def verified(*args):
        graded.append(args[-1])
        return check(*args)

    monkeypatch.setattr(bridge, "verify", verified)
    monkeypatch.setattr(bridge, "score", lambda out: scored.append(out) or 1)
    invalid = [("a", second), ("b", first),
               ("a", {**first, "assessment_ref": second["assessment_ref"]}),
               ("a", {**first, "schema_version": 2}),
               ("a", {k: v for k, v in first.items() if k != "candidate_sha256"}),
               *(("a", changed) for changed in changed_receipts(first))]
    for context, other in invalid:
        graded.clear()
        def swapped(*args, **kwargs):
            return {"output": other, "status": "completed"}

        monkeypatch.setattr(bridge, "evaluate", swapped)
        with pytest.raises(ValueError, match="did not consume"):
            evaluator.run(tmp_path / context, answer, context=context)

        # Recovery verifies its own prior receipt. Only grade sees the swapped one.
        assert graded[-1] == other
    assert not scored

    def uncertain(*args, **kwargs):
        raise bridge.Unconfirmed("attempt retained")

    monkeypatch.setattr(bridge, "evaluate", uncertain)
    with pytest.raises(ExecutionUncertain, match="attempt retained"):
        evaluator.run(tmp_path / "c", answer, context="c")


@pytest.mark.skipif(os.environ.get("RUN_CORSI") != "1", reason="optional CO-RSI installation")
@pytest.mark.parametrize("exit_code", [0, 3, 7])
def test_real_evaluator_recovers_only_a_committed_attempt(tmp_path, monkeypatch, capsys, exit_code):
    state = tmp_path / "state"
    answer = b"2921\n"
    candidate = tmp_path / "answer"
    candidate.write_bytes(answer)
    original = bridge.invoke
    refs = []

    def lose(root, operation, deadline):
        assert (state / "expected.json").exists()
        if operation == "execute" and exit_code == 3:
            (root / "controller/answer.txt").unlink()
        result = original(root, operation, deadline)
        if operation == "execute":
            refs.append(result["record_ref"])
            raise bridge.Unconfirmed("missing publication")
        return result

    with monkeypatch.context() as patch:
        if exit_code == 7:
            patch.setattr(bridge.cpu_smoke, "worker_source", lambda: b"raise SystemExit(17)\n")
        patch.setattr(bridge, "invoke", lose)
        assert main(["corsi", "evaluate", "--state", str(state),
                     "--answer", str(candidate), "--context", "one"]) == 4
    captured = capsys.readouterr()
    lost = json.loads(captured.out)
    assert lost["status"] == "unconfirmed" and "score" not in lost
    assert "missing publication" in captured.err and "pip check" not in captured.err
    assert refs == [lost["record_ref"]]
    assert not (state / "receipt.json").exists()
    request = state / "host" / "execute.json"
    initial = request.read_bytes()
    restored = evaluator.run(state, answer, context="one")
    assert request.read_bytes() == initial
    for key in ("attempt_id", "prepared_ref", "request_digest", "namespace", "record_ref"):
        assert lost[key] == restored["output"][key]
    assert refs == [restored["output"]["record_ref"]]
    assert restored["output"]["execute_exit"] == exit_code
    if exit_code:
        assert restored["status"] == "failed" and "score" not in restored
        assert restored["output"]["assess_exit"] == 9
    else:
        assert restored["score"] == 1
    monkeypatch.setattr(bridge, "invoke", lambda *_: pytest.fail("already published"))
    again = evaluator.run(state, answer, context="one")
    assert again == restored
