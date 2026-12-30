import sys
import time
from dataclasses import asdict

import pytest

from inferrsi.apps.workflows.search_roles import Snapshot
from inferrsi.harness.manager.search import search_tree
from inferrsi.harness.manager.search.search_adapter import (
    ArtifactAdapter,
    CommandEvaluator,
    Edit,
    IndependentNumeric,
)
from inferrsi.harness.manager.search.search_campaign import FinalAcceptance, finalize, qualify_root
from inferrsi.harness.manager.search.search_records import decode
from inferrsi.harness.manager.search.vats import Search, Settings
from inferrsi.harness.manager.search.work_control import WorkControl
from inferrsi.harness.records import RunStore
from inferrsi.harness.records.artifact_primitives import digest, sha256
from tests.fixtures.speculative_search import contract

GRADER = """import json, runpy, sys
from pathlib import Path
source, check, output, observed_check = sys.argv[1:]
compute = runpy.run_path(str(Path(source) / "op.py"))["compute"]
inputs = json.loads(Path(__file__).with_name("inputs.json").read_bytes())
values = compute(inputs)
ok = values == compute(inputs) and sum(values) == 20
doc = {"verdict": "PASS" if ok else "FAIL", "independent_numeric": True}
if check == "objective":
    doc["objective"] = 1 if "x + x" in (Path(source) / "op.py").read_text() else 2
if check == observed_check or doc.get("objective") == 1:
    doc["observed"] = values
Path(output).write_text(json.dumps(doc))
"""


def start_search(tmp_path, *, reverse=False, require=True, emit=True, numeric_check="vector"):
    validator = tmp_path / "validator"
    validator.mkdir()
    grader = validator / "grade.py"
    inputs, reference = validator / "inputs.json", validator / "expected.json"
    grader.write_text(GRADER)
    inputs.write_text("[-3, 0, 2, 5]")
    reference.write_text("[-3, 3, 7, 13]")
    checks = {"quality": 6000, "objective": 6000, "vector": 6000}
    numeric = IndependentNumeric(numeric_check, reference) if require else None
    observed_check = numeric_check if emit else "none"
    commands = {
        k: (sys.executable, "-I", "-B", str(grader), "{candidate}", k, "{result}", observed_check)
        for k in checks
    }
    evaluator = CommandEvaluator(commands, [grader, inputs], independent_numeric=numeric)
    source = tmp_path / "source"
    source.mkdir()
    base = "return [x + x + 1 + 2 for x in xs]"
    (source / "op.py").write_text("def compute(xs):\n    " + base)
    child = "return [2*x + 3 for x in xs" + ("[::-1]" if reverse else "") + "]"
    adapter = ArtifactAdapter(tmp_path / "artifacts", [Edit("edit", "op.py", base, child)],
                              checks, evaluator, domain="cpu")
    snapshot = Snapshot((1.0,), (-1.0, 3.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.0,) * 8, "fixed")
    settings = Settings(5, 1, 1, 2, 40, 50, 3000, 3000, 40000)
    control = WorkControl(RunStore(tmp_path / "store", "cpu-test"))
    control.create(
        "case", {"adapter": adapter.identity, "settings": asdict(settings)},
        {"searches": {}, "checkpoint": snapshot.document()},
        cap_ms=120000, final_reserve_ms=18000, deadline=time.time() + 120,
    )
    sid = digest(snapshot.document())
    root = adapter.import_root(source, snapshot=sid, context={})
    spec = contract(improver_snapshot=sid, max_candidates=2, max_depth=1, max_attempts=5)
    initial = qualify_root(control, "case", adapter, root, spec)
    search = Search(control, "case", spec.search_id, snapshot, settings, adapter)
    search.start(initial, seed=2, collect=False)
    return search, reference


def deploy(tmp_path, **options):
    search, reference = start_search(tmp_path, **options)
    state = decode(search.run()["tree"])
    selected = search_tree.accept(state)
    assert selected.parent_id == state.root_id
    return search.control, search.adapter, selected, reference


@pytest.mark.parametrize("reverse, emit, verdict, score", [
    (False, True, "PASS", 2), (True, True, "FAIL", None), (False, False, "INCONCLUSIVE", None),
])
def test_development_numeric_objective(tmp_path, reverse, emit, verdict, score):
    search, _ = start_search(tmp_path, reverse=reverse, emit=emit, numeric_check="objective")
    search.run()
    doc, record, state = search.read()
    child = [r for r in state.receipts if r.attempt.check_id == "objective"
             and r.attempt.candidate_id != state.root_id]
    assert child and record["pending"] is None
    assert record["selected"] == (state.root_id if score is None else child[0].attempt.candidate_id)
    for receipt in child:
        saved = doc["operations"][receipt.attempt.attempt_id]["receipt"]
        assert saved["verdict"] == receipt.verdict.value == verdict
        assert saved["objective"] == receipt.objective == score


def interrupt_settlement(monkeypatch, control, verdict):
    settle = control.settle

    def stop(campaign, operation, receipt, **kwargs):
        if receipt.get("verdict") == verdict:
            raise InterruptedError("before settlement")
        return settle(campaign, operation, receipt, **kwargs)

    monkeypatch.setattr(control, "settle", stop)


@pytest.mark.parametrize("emit, verdict", [(True, "FAIL"), (False, "INCONCLUSIVE")])
def test_recover_saved_nonpass_numeric_score(tmp_path, monkeypatch, emit, verdict):
    search, _ = start_search(tmp_path, reverse=True, emit=emit, numeric_check="objective")
    evaluate = search.adapter.evaluator.evaluate

    def legacy(*args):
        result = evaluate(*args)
        return result | {"objective": 2} if result["verdict"] == verdict else result

    with monkeypatch.context() as patch:
        patch.setattr(search.adapter.evaluator, "evaluate", legacy)
        interrupt_settlement(patch, search.control, verdict)
        with pytest.raises(InterruptedError, match="before settlement"):
            search.run()
    pending = search.read()[1]["pending"]
    operation = pending["operation"]
    saved = search.adapter.recover(operation, pending)
    assert saved["verdict"] == verdict and saved["objective"] == 2
    monkeypatch.setattr(search.adapter, "verify", lambda *a: pytest.fail("Replayed a paid check"))
    search.control = WorkControl(RunStore(tmp_path / "store", "cpu-test"))
    search.recover()
    doc, record, state = search.read()
    assert record["pending"] is None and record["selected"] == state.root_id
    assert doc["operations"][operation]["status"] == "settled"
    assert doc["operations"][operation]["receipt"] == saved
    receipt = next(r for r in state.receipts if r.attempt.attempt_id == operation)
    assert receipt.verdict.value == verdict and receipt.objective is None
    assert receipt.evidence_digest == saved["evidence_digest"]
    search.recover()
    assert search.read()[0] == doc


@pytest.mark.parametrize("reverse", [False, True], ids=["correct", "reordered"])
@pytest.mark.parametrize("require", [False, True], ids=["self-replay", "independent"])
def test_final_independent_numeric(tmp_path, reverse, require):
    control, adapter, selected, reference = deploy(tmp_path, reverse=reverse, require=require)
    result = finalize(control, "case", adapter, selected, holdout_scope="cpu",
                      acceptance=FinalAcceptance(2))
    expected = "FAIL" if reverse and require else "PASS"
    assert result["verdict"] == expected
    assert result["promoted"] == ("stable" in control.read("case")["state"]) == (expected == "PASS")
    receipts = dict(zip(adapter.checks, result["results"], strict=True))
    assert receipts["quality"]["verdict"] == "PASS"
    assert receipts["objective"]["objective"] == 2
    assert not FinalAcceptance(3).accepts(receipts, "objective")
    assert receipts["vector"]["verdict"] == expected
    if require:
        binding = control.read("case")["final_claim"]["binding"]
        proof = receipts["vector"]["independent_numeric"]
        assert proof == binding["independent_numeric"]
        assert proof["reference_sha256"] == sha256(reference)
    else:
        assert "independent_numeric" not in receipts["vector"]


@pytest.mark.parametrize("missing", ["check", "reference", "changed", "observed"])
def test_final_requires_frozen_numeric_evidence(tmp_path, missing):
    control, adapter, selected, reference = deploy(tmp_path, emit=missing != "observed")
    if missing == "check":
        del adapter.checks["vector"]
        with pytest.raises(ValueError, match="numeric"):
            finalize(control, "case", adapter, selected, holdout_scope="cpu",
                     acceptance=FinalAcceptance(2))
        assert control.read("case")["final_claim"] is None
        return
    if missing == "reference":
        reference.unlink()
    elif missing == "changed":
        reference.write_text("[-3,3,7,13]")
    result = finalize(control, "case", adapter, selected, holdout_scope="cpu",
                      acceptance=FinalAcceptance(2))
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    assert "stable" not in control.read("case")["state"]
    assert finalize(control, "case", adapter, selected, holdout_scope="cpu") == result


def test_final_reference_loop_recovers_without_repeating_check(tmp_path, monkeypatch):
    control, adapter, selected, reference = deploy(tmp_path)
    reference.unlink()
    try:
        reference.symlink_to(reference.name)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        pytest.skip("Creating symlinks requires Windows privileges")
    interrupt_settlement(monkeypatch, control, "INCONCLUSIVE")
    with pytest.raises(InterruptedError, match="before settlement"):
        finalize(control, "case", adapter, selected, holdout_scope="cpu",
                 acceptance=FinalAcceptance(2))
    ops = control.read("case")["operations"]
    operation, = [key for key, op in ops.items() if op["status"] == "launched"]
    assert ops[operation]["binding"]["check"] == "vector"
    monkeypatch.setattr(adapter, "verify", lambda *a: pytest.fail("Replayed a paid check"))
    reopened = WorkControl(RunStore(tmp_path / "store", "cpu-test"))
    result = finalize(reopened, "case", adapter, selected, holdout_scope="cpu")
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    doc = reopened.read("case")
    assert "stable" not in doc["state"]
    assert doc["operations"][operation]["status"] == "settled"
    assert doc["operations"][operation]["receipt"]["verdict"] == "INCONCLUSIVE"
    assert finalize(reopened, "case", adapter, selected, holdout_scope="cpu") == result
    assert reopened.read("case") == doc


def test_recovery_cannot_promote_a_plain_pass_for_a_numeric_claim(tmp_path, monkeypatch):
    control, adapter, selected, _ = deploy(tmp_path, reverse=True)

    def interrupt(*args, **kwargs):
        raise RuntimeError("Stopped before final publication")

    with monkeypatch.context() as patch:
        patch.setattr(adapter.evaluator, "independent_numeric", None)
        patch.setattr(control, "finish_final", interrupt)
        with pytest.raises(RuntimeError, match="Stopped before final publication"):
            finalize(control, "case", adapter, selected, holdout_scope="cpu",
                     acceptance=FinalAcceptance(2))
    monkeypatch.setattr(adapter, "verify", lambda *a: pytest.fail("Replayed a paid check"))
    reopened = WorkControl(RunStore(tmp_path / "store", "cpu-test"))
    result = finalize(reopened, "case", adapter, selected, holdout_scope="cpu")
    assert all(r["verdict"] == "PASS" for r in result["results"])
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    assert "stable" not in reopened.read("case")["state"]


@pytest.mark.parametrize("observed", [None, [], [True], ["1"], [float("inf")], [float("nan")]])
def test_numeric_requires_finite_values_and_external_reference(tmp_path, observed):
    reference = tmp_path / "expected.json"
    reference.write_text("[1]")
    numeric = IndependentNumeric("vector", reference)
    assert numeric.compare(tmp_path / "source", observed).value == "INCONCLUSIVE"
    assert numeric.compare(tmp_path, [1]).value == "INCONCLUSIVE"
