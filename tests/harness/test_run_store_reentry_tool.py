import json

import pytest

from inferrsi.harness.records.artifact_primitives import file_lock
from tools import check_run_store_reentry as checker


@pytest.fixture
def receipt_paths(tmp_path):
    jar = tmp_path / "tlc.jar"
    jar.write_bytes(b"test input")
    output = tmp_path / "receipt.json"
    return output, ["--tlc-jar", str(jar), "--output", str(output)]


def read_receipt(output):
    return json.loads(output.read_text(encoding="utf-8"))


def test_failed_run_replaces_a_previous_success(receipt_paths, monkeypatch):
    output, args = receipt_paths
    output.write_text(
        '{"run_id":"previous","property_result":"PASS","receipt_valid":true}', encoding="utf-8",
    )
    launched = {}

    def fail_tlc(*_):
        launched.update(read_receipt(output))
        assert (launched["status"], launched["receipt_valid"]) == ("running", False)
        assert launched["run_id"] != "previous"
        raise RuntimeError("TLC failed")

    monkeypatch.setattr(checker, "evaluate", fail_tlc)
    assert checker.main(args) == 2
    receipt = read_receipt(output)
    assert receipt["run_id"] == launched["run_id"]
    assert (receipt["status"], receipt["receipt_valid"]) == ("error", False)
    assert receipt["property_result"] == "INCONCLUSIVE"
    assert receipt["error"] == {"stage": "evaluation", "type": "RuntimeError"}


@pytest.mark.parametrize(("unmatched", "exit_code", "result"), [
    ([], 0, "PASS"),
    (["hold"], 1, "FAIL"),
])
def test_complete_receipt_reports_the_trace_result(
    receipt_paths, monkeypatch, unmatched, exit_code, result,
):
    output, args = receipt_paths
    monkeypatch.setattr(checker, "evaluate", lambda *_: {
        "traces": {"hold": ["held", "released"]}, "unmatched_traces": unmatched,
    })
    assert checker.main(args) == exit_code
    receipt = read_receipt(output)
    assert (receipt["status"], receipt["receipt_valid"], receipt["property_result"]) == (
        "complete", True, result,
    )
    assert receipt["unmatched_traces"] == unmatched


def test_competing_writer_cannot_replace_receipt(receipt_paths):
    output, args = receipt_paths
    original = b'{"run_id":"other-writer","status":"running"}'
    output.write_bytes(original)
    with file_lock(output.with_name(f"{output.name}.lock")):
        assert checker.main(args) == 2
    assert output.read_bytes() == original


def test_evaluator_checks_the_reversed_release_as_a_negative_control(tmp_path, monkeypatch):
    held, released = {"lock": "held"}, {"lock": "free"}
    monkeypatch.setattr(checker.model, "run_model", lambda *_: {})
    monkeypatch.setattr(checker, "capture", lambda _: {
        "hold-finished": {"held": held, "released": released},
    })

    def witness_both_orders(root, jar, sequences):
        assert sequences == [[held, released], [released, held]]
        return {}, {1, 2}

    monkeypatch.setattr(checker.model, "check_traces", witness_both_orders)
    with pytest.raises(ValueError, match="reversed release"):
        checker.evaluate(tmp_path, tmp_path / "tlc.jar")
