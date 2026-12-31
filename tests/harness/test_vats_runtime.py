import json
import multiprocessing
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inferrsi.apps.workflows.search_roles import Snapshot
from inferrsi.harness.manager.search import search_tree as tree
from inferrsi.harness.manager.search.gvo import examples, train_group
from inferrsi.harness.manager.search.search_adapter import ArtifactAdapter, CommandEvaluator, Edit
from inferrsi.harness.manager.search.search_campaign import (
    FinalAcceptance,
    collect_group,
    finalize,
    import_qualified_root,
    qualify_root,
)
from inferrsi.harness.manager.search.search_records import decode
from inferrsi.harness.manager.search.vats import Search, Settings
from inferrsi.harness.manager.search.work_control import WorkControl
from inferrsi.harness.records import RunStore
from inferrsi.harness.records.artifact_primitives import digest
from tests.fixtures.speculative_search import contract


@pytest.fixture
def runtime(tmp_path):
    grader = tmp_path / "grader.py"
    grader.write_text("""import json, pathlib, sys
value = int((pathlib.Path(sys.argv[1]) / "candidate.txt").read_text())
check = sys.argv[2]
out = {"verdict": "PASS" if value > 0 else "FAIL"}
if value > 0 and check == "objective":
    out["objective"] = value
pathlib.Path(sys.argv[3]).write_text(json.dumps(out))
""")
    source = tmp_path / "baseline"
    source.mkdir()
    (source / "candidate.txt").write_text("1")
    evaluator = CommandEvaluator(
        {
            check: (sys.executable, str(grader), "{candidate}", check, "{result}")
            for check in ("quality", "objective")
        },
        [grader],
    )
    adapter = ArtifactAdapter(
        tmp_path / "artifacts",
        (
            Edit("improve", "candidate.txt", "1", "3"),
            Edit("break", "candidate.txt", "1", "-1"),
            Edit("repair", "candidate.txt", "-1", "4"),
        ),
        # Include interpreter startup and cleanup on shared CI runners.
        {"quality": 6000, "objective": 6000},
        evaluator,
        domain="cpu-tests",
    )
    snapshot = Snapshot(
        (1.0, 0.0, 0.0),
        (-1.0, 3.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0,) * 8,
        "test-initial-checkpoint",
    )
    settings = Settings(5, 1, 2, 2, 40, 50, 3000, 3000, 40000)
    control = WorkControl(RunStore(tmp_path / "store", "search-test"))
    control.create(
        "campaign",
        {"adapter": adapter.identity, "settings": asdict(settings)},
        {"searches": {}, "checkpoint": snapshot.document()},
        cap_ms=120000,
        final_reserve_ms=12000,
        deadline=time.time() + 120,
    )
    root = adapter.import_root(source, snapshot=digest(snapshot.document()), context={})
    initial = qualify_root(
        control, "campaign", adapter, root, contract(improver_snapshot=digest(snapshot.document()))
    )
    return control, adapter, snapshot, settings, initial


def expire_at_settlement(control, monkeypatch):
    from inferrsi.harness.manager.search import gvo, vats, work_control

    settle = control.settle

    def expire(campaign, operation, receipt, **kwargs):
        deadline = control.read(campaign)["operations"][operation]["deadline"]
        clock = SimpleNamespace(time=lambda: deadline, monotonic=time.monotonic)
        for module in (work_control, vats, gvo):
            monkeypatch.setattr(module, "time", clock)
        return settle(campaign, operation, receipt, **kwargs)

    monkeypatch.setattr(control, "settle", expire)


def test_expired_preparation_retains_paid_decision(runtime, monkeypatch):
    control, *_ = runtime
    search = start_search_for_final(runtime)
    expire_at_settlement(control, monkeypatch)
    with pytest.raises(ValueError, match="Preparation deadline exceeded"):
        search.run()
    doc, record, _ = search.read()
    ticket, = (op for op in doc["operations"].values() if op["category"] == "preparation")
    assert ticket["status"] == "settled" and ticket["expired"] and not doc["blocked"]
    assert record["spent_ms"] == ticket["actual_ms"] > 0
    step, = record["trace"]
    assert step["menu"] == ticket["receipt"]["menu"]
    assert record["active_action"]["action"] == step["action"]


def test_expired_training_retains_paid_checkpoint(runtime, monkeypatch):
    control, adapter, snapshot, settings, root = runtime
    records = collect_group(
        control, "campaign", adapter, root, snapshot, settings, group_id="first", size=2, seed=12
    )
    expire_at_settlement(control, monkeypatch)
    with pytest.raises(ValueError, match="Training exceeded its frozen budget"):
        train_group(
            control, "campaign", records, snapshot, snapshot, cap_ms=5000, learning_rate=0.01
        )
    doc = control.read("campaign")
    entry, = doc["state"]["training"]
    ticket = doc["operations"][entry["operation"]]
    assert ticket["status"] == "settled" and ticket["expired"] and not doc["blocked"]
    checkpoint = ticket["receipt"]["checkpoint"]
    assert doc["state"]["checkpoint"] == checkpoint != snapshot.document()
    assert entry["checkpoint"] == digest(checkpoint)


def test_real_process_search_group_training_checkpoint_and_fresh_search(runtime):
    control, adapter, snapshot, settings, root = runtime
    records = collect_group(
        control, "campaign", adapter, root, snapshot, settings, group_id="first", size=2, seed=12
    )
    assert all(record["status"] == "complete" for record in records)
    assert all(tree.accept(decode(record["tree"])) for record in records)
    assert any(len(record["tree"]["candidates"]) > 1 for record in records)
    actors, values, group = examples(records)
    assert actors and values and len(group["advantages"]) == 2
    trained = train_group(
        control, "campaign", records, snapshot, snapshot, cap_ms=5000, learning_rate=0.01
    )
    assert trained.document() == control.read("campaign")["state"]["checkpoint"]
    assert trained.scorer != snapshot.scorer
    next_records = collect_group(
        control, "campaign", adapter, root, trained, settings, group_id="next", size=2, seed=42
    )
    assert all(record["snapshot"] == digest(trained.document()) for record in next_records)
    assert control.read("campaign")["spent_ms"] > 0


def start_search_for_final(runtime, name="deploy", *, collect=False, forced=False, root_only=False):
    control, adapter, snapshot, settings, root = runtime
    configuration = replace(root.contract, search_id=name)
    if root_only:
        configuration = replace(configuration, max_attempts=len(root.attempts))
    initial = import_qualified_root(root, configuration)
    search = Search(control, "campaign", name, snapshot, settings, adapter)
    search.start(initial, seed=2, collect=collect, forced=forced)
    return search


@pytest.mark.parametrize("detach_parent", [False, True])
def test_final_access_is_frozen_and_export_retry_does_not_execute(runtime, detach_parent):
    control, adapter, _, _, _ = runtime
    search = start_search_for_final(runtime)
    selected = tree.accept(decode(search.run()["tree"]))
    assert selected.parent_id is not None
    if detach_parent:
        selected = replace(selected, parent_id=None)
    result = finalize(
        control,
        "campaign",
        adapter,
        selected,
        holdout_scope="test-final",
        acceptance=FinalAcceptance(),
    )
    before = len(list((adapter.root / "executions").iterdir()))
    (adapter.path(selected) / "candidate.txt").unlink()
    assert (
        finalize(
            control,
            "campaign",
            adapter,
            selected,
            holdout_scope="test-final",
            acceptance=FinalAcceptance(minimum_objective=100),
        )
        == result
    )
    assert len(list((adapter.root / "executions").iterdir())) == before
    assert control.read("campaign")["state"]["stable"]["candidate_id"] == selected.candidate_id


@pytest.mark.parametrize(
    ("timing", "remaining"),
    [("before", ("objective",)), ("after", ()), ("after", ("objective",))],
    ids=["missing-at-claim", "empty-after-claim", "partial-after-claim"],
)
def test_final_requires_every_deployment_check_across_holdout_claim(
    runtime, monkeypatch, timing, remaining
):
    control, adapter, _, _, root = runtime
    start_search_for_final(runtime, root_only=True).run()
    original_checks = dict(adapter.checks)
    replacement = {name: original_checks[name] for name in remaining}
    selected = tree.accept(root)
    kwargs = dict(holdout_scope="held", acceptance=FinalAcceptance())
    if timing == "before":
        before = control.read("campaign")
        monkeypatch.setattr(adapter, "checks", replacement)
        with pytest.raises(ValueError):
            finalize(control, "campaign", adapter, selected, **kwargs)
        assert control.read("campaign") == before
        return

    claim_final = control.claim_final

    def replace_checks_after_commit(*args, **kwargs):
        doc = claim_final(*args, **kwargs)
        assert doc["final_claim"]["binding"]["checks"] == original_checks
        monkeypatch.setattr(adapter, "checks", replacement)
        return doc

    monkeypatch.setattr(control, "claim_final", replace_checks_after_commit)
    result = finalize(control, "campaign", adapter, selected, **kwargs)
    doc = control.read("campaign")
    physical = {
        op["binding"]["check"]: (operation, op) for operation, op in doc["operations"].items()
        if op["category"] == "final"
    }
    assert set(physical) == {"quality", "objective"}
    for operation, op in physical.values():
        assert (adapter.root / "executions" / operation / "execution.json").is_file()
        assert op["status"] == "settled" and op["receipt"]["verdict"] == "PASS"
    assert len(result["results"]) == 2 and result["promoted"]


@pytest.mark.parametrize(("minimum", "verdict"), [(2, "FAIL"), (1, "PASS"), (2**53 + 1, "FAIL")])
def test_final_recovery_uses_frozen_minimum_after_all_receipts_settle(
    runtime, monkeypatch, minimum, verdict
):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    start_search_for_final(runtime, root_only=True).run()
    scope = "threshold-held"

    def crash_before_commit(campaign, binding, result, **kwargs):
        assert result["verdict"] == verdict
        assert [receipt["objective"] for receipt in result["results"]] == [None, 1]
        assert all(r["verdict"] == "PASS" and r["cleanup_verified"] for r in result["results"])
        raise RuntimeError("stopped before committing final result")

    monkeypatch.setattr(control, "finish_final", crash_before_commit)
    with pytest.raises(RuntimeError, match="before committing"):
        finalize(control, "campaign", adapter, selected, holdout_scope=scope,
                 acceptance=FinalAcceptance(minimum_objective=minimum))
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    before = reopened.read("campaign")
    assert before["final_claim"]["binding"]["acceptance"] == {
        "version": 1, "minimum_objective": minimum,
    }
    assert before["final_claim"]["binding"]["objective_check"] == root.contract.objective_check
    assert before["final_result"] is None and "stable" not in before["state"]
    assert all(op["status"] == "settled" for op in before["operations"].values())

    def no_new_execution(*args):
        pytest.fail("All final receipts are already settled")

    monkeypatch.setattr(adapter, "verify", no_new_execution)
    monkeypatch.setattr(adapter, "recover", no_new_execution)
    monkeypatch.setattr(adapter, "recover_accounting", no_new_execution)
    for substitute in (FinalAcceptance(), FinalAcceptance(minimum_objective=minimum - 1)):
        with pytest.raises(ValueError):
            finalize(reopened, "campaign", adapter, selected, holdout_scope=scope,
                     acceptance=substitute)
        assert reopened.read("campaign") == before
    # Equivalent adapters can enumerate their checks in a different order after a restart.
    monkeypatch.setattr(adapter, "checks", dict(reversed(adapter.checks.items())))
    result = finalize(reopened, "campaign", adapter, selected, holdout_scope=scope)
    assert result["verdict"] == verdict and result["promoted"] == (verdict == "PASS")
    after = reopened.read("campaign")
    assert ("stable" in after["state"]) == (verdict == "PASS")
    assert after["operations"] == before["operations"] and after["spent_ms"] == before["spent_ms"]
    exported = finalize(reopened, "campaign", adapter, selected, holdout_scope=scope,
                        acceptance=FinalAcceptance(minimum_objective=0))
    assert exported == result and reopened.read("campaign") == after


@pytest.mark.parametrize("supplied", [{}, {"accept_result": bool}, {"acceptance": bool}])
def test_final_requires_a_durable_acceptance_rule_before_any_claim(runtime, supplied):
    control, adapter, _, _, root = runtime
    start_search_for_final(runtime, root_only=True).run()
    before = control.read("campaign")
    with pytest.raises((TypeError, ValueError)):
        finalize(control, "campaign", adapter, tree.accept(root), holdout_scope="held", **supplied)
    assert control.read("campaign") == before


@pytest.mark.parametrize("stage", ["root-only", "active", "collecting", "forced"])
def test_final_requires_completed_unforced_deployment_before_claim(runtime, monkeypatch, stage):
    control, adapter, _, _, root = runtime
    if stage != "root-only":
        search = start_search_for_final(
            runtime, collect=stage == "collecting", forced=stage == "forced", root_only=True
        )
        if stage != "active":
            search.run()
    before = control.read("campaign")
    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Unexpected final dispatch"))
    with pytest.raises(ValueError):
        finalize(control, "campaign", adapter, tree.accept(root), holdout_scope="held",
                 acceptance=FinalAcceptance())
    assert control.read("campaign") == before


@pytest.mark.parametrize("substitution", ["losing-root", "producer", "bytes"])
def test_final_authenticates_winner_before_claim(runtime, monkeypatch, substitution):
    control, adapter, _, _, root = runtime
    search = start_search_for_final(runtime)
    selected = tree.accept(decode(search.run()["tree"]))
    assert selected.candidate_id != root.root_id
    if substitution == "losing-root":
        selected = tree.accept(root)
    elif substitution == "producer":
        selected = replace(selected, producer=replace(selected.producer, revision="another"))
    else:
        (adapter.path(selected) / "candidate.txt").write_text("999")
    before = control.read("campaign")
    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Unexpected final dispatch"))
    with pytest.raises(ValueError):
        finalize(control, "campaign", adapter, selected, holdout_scope="held",
                 acceptance=FinalAcceptance())
    assert control.read("campaign") == before


def _wait_before_final_reservation(store_root, namespace, adapter, selected, check, ready, resume):
    control = WorkControl(RunStore(store_root, namespace))
    claim = control.claim

    def wait(campaign, revision, operation, **options):
        if options["category"] == "final" and options["binding"]["check"] == check:
            ready.set()
            if not resume.wait(30):
                raise TimeoutError("Final writer was not released by the test")
        return claim(campaign, revision, operation, **options)

    control.claim = wait
    finalize(control, "campaign", adapter, selected, holdout_scope="held",
             acceptance=FinalAcceptance())


@contextmanager
def paused_final_writer(control, adapter, selected, check):
    ctx = multiprocessing.get_context("spawn")
    ready, resume = ctx.Event(), ctx.Event()
    writer = ctx.Process(
        target=_wait_before_final_reservation,
        args=(control.store.root, control.store.namespace, adapter, selected, check, ready, resume),
    )
    writer.start()
    try:
        assert ready.wait(15), "Writer did not reach the check reservation"
        yield writer, resume
    finally:
        if writer.is_alive():
            writer.terminate()
        writer.join(timeout=15)
        assert not writer.is_alive()
        writer.close()


def unreserved_final_result(check):
    return {
        "check": check, "verdict": "INCONCLUSIVE", "not_started": "unreserved",
        "elapsed_ms": 0, "cleanup_verified": True, "objective": None,
    }


@pytest.mark.parametrize("gap", ["quality", "objective"])
def test_final_recovery_after_process_death_before_check_reservation(runtime, monkeypatch, gap):
    control, adapter, _, _, root = runtime
    stable = asdict(tree.accept(root))
    selected = tree.accept(decode(start_search_for_final(runtime).run()["tree"]))
    assert selected.candidate_id != stable["candidate_id"]
    before = control.read("campaign")
    before = control.update(
        "campaign", before["revision"], lambda state: state | {"stable": stable}
    )
    with paused_final_writer(control, adapter, selected, gap) as (writer, _):
        interrupted = control.read("campaign")
        assert interrupted["final_claim"]["scope"] == "held" and interrupted["final_result"] is None
        writer.terminate()  # Simulate process death without running the finalizer's cleanup.
        writer.join(timeout=15)
        assert writer.exitcode not in (None, 0)

    physical = {
        op["binding"]["check"]: op for op in interrupted["operations"].values()
        if op["category"] == "final"
    }
    assert list(physical) == ([] if gap == "quality" else ["quality"])
    assert all(op["status"] == "settled" and op["actual_ms"] > 0 for op in physical.values())
    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Final recovery redispatched"))
    monkeypatch.setattr(adapter, "recover", lambda *args: pytest.fail("No unsettled receipts"))
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    result = finalize(reopened, "campaign", adapter, selected, holdout_scope="held")
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    assert result["results"] == [
        physical[name]["receipt"] if name in physical else unreserved_final_result(name)
        for name in adapter.checks
    ]
    after = reopened.read("campaign")
    assert after["operations"] == interrupted["operations"]
    physical_cost = sum(op["actual_ms"] for op in physical.values())
    assert after["spent_ms"] == before["spent_ms"] + physical_cost
    assert after["state"] == before["state"] and after["final_claim"] == interrupted["final_claim"]
    reopened.create("other", {}, {}, cap_ms=100, final_reserve_ms=10, deadline=time.time() + 60)
    with pytest.raises(ValueError, match="consumed"):
        reopened.claim_final("other", 0, "held", {})
    assert finalize(reopened, "campaign", adapter, selected, holdout_scope="held") == result
    assert reopened.read("campaign") == after


@pytest.mark.parametrize("has_acceptance", [True, False])
def test_unreserved_legacy_final_waits_for_campaign_deadline(runtime, monkeypatch, has_acceptance):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    start_search_for_final(runtime, root_only=True).run()
    # A deployment using the previous writer protocol may still reserve either check.
    scope = "legacy-held"
    binding = {
        "candidate": asdict(selected), "adapter": adapter.identity, "checks": adapter.checks,
        "scope": scope, "deployment_search": "deploy",
    }
    if has_acceptance:
        binding["acceptance"] = FinalAcceptance().document()
    revision = control.read("campaign")["revision"]
    interrupted = control.claim_final("campaign", revision, scope, binding)
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Legacy final redispatched"))
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, selected, holdout_scope=scope)
    assert reopened.read("campaign") == interrupted
    monkeypatch.setattr(time, "time", lambda: interrupted["deadline"] + 1)
    result = finalize(reopened, "campaign", adapter, selected, holdout_scope=scope)
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    assert result["results"] == [unreserved_final_result(name) for name in adapter.checks]
    after = reopened.read("campaign")
    assert after["final_claim"] == interrupted["final_claim"] and "stable" not in after["state"]
    assert after["operations"] == interrupted["operations"]
    assert after["spent_ms"] == interrupted["spent_ms"]


def test_live_final_writer_can_finish_after_another_controller_attempts_recovery(runtime):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    start_search_for_final(runtime, root_only=True).run()
    with paused_final_writer(control, adapter, selected, "objective") as (writer, resume):
        observer = WorkControl(RunStore(control.store.root, control.store.namespace))
        before = observer.read("campaign")
        assert before["final_result"] is None
        with pytest.raises((ValueError, BlockingIOError)):
            finalize(observer, "campaign", adapter, selected, holdout_scope="held")
        assert observer.read("campaign") == before
        resume.set()
        writer.join(timeout=15)
        assert writer.exitcode == 0
    doc = control.read("campaign")
    assert doc["final_result"]["verdict"] == "PASS" and doc["final_result"]["promoted"]
    assert len([op for op in doc["operations"].values() if op["category"] == "final"]) == 2


def test_missing_next_final_reservation_waits_for_started_check_cleanup(runtime, monkeypatch):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    start_search_for_final(runtime, root_only=True).run()

    def interrupt(*args, **kwargs):
        raise RuntimeError("Stopped after physical receipt and before settlement")

    monkeypatch.setattr(control, "settle", interrupt)
    with pytest.raises(RuntimeError, match="before settlement"):
        finalize(control, "campaign", adapter, selected, holdout_scope="held",
                 acceptance=FinalAcceptance())
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    before = reopened.read("campaign")
    (operation,) = [key for key, op in before["operations"].items() if op["category"] == "final"]
    assert before["operations"][operation]["status"] == "launched"
    path = adapter.root / "receipts" / (operation + ".json")
    receipt = json.loads(path.read_text())["result"]
    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Recovery redispatched"))
    for observation in (None, receipt | {"cleanup_verified": False}):
        with monkeypatch.context() as partial:
            partial.setattr(adapter, "recover", lambda *args: observation)
            with pytest.raises(ValueError):
                finalize(reopened, "campaign", adapter, selected, holdout_scope="held")
        pending = reopened.read("campaign")
        assert pending["final_result"] is None and pending["spent_ms"] == before["spent_ms"]
        assert pending["operations"][operation]["status"] in ("launched", "unknown")
        with reopened.store._connection() as db:
            lease = db.execute(
                "SELECT 1 FROM work_domains WHERE operation=?", (operation,)
            ).fetchone()
            assert lease is not None
    result = finalize(reopened, "campaign", adapter, selected, holdout_scope="held")
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    assert result["results"] == [receipt, unreserved_final_result("objective")]
    after = reopened.read("campaign")
    assert after["spent_ms"] == before["spent_ms"] + receipt["elapsed_ms"]
    assert after["operations"][operation]["status"] == "settled"
    assert set(after["operations"]) == set(before["operations"])
    with reopened.store._connection() as db:
        lease = db.execute("SELECT 1 FROM work_domains WHERE operation=?", (operation,)).fetchone()
        assert lease is None
    assert finalize(reopened, "campaign", adapter, selected, holdout_scope="held") == result
    assert reopened.read("campaign") == after


def interrupt_after_last_final_receipt(control, adapter, monkeypatch):
    settle = control.settle

    def crash_after_last_receipt(campaign, operation, receipt, **options):
        op = control.read(campaign)["operations"][operation]
        if op["binding"]["check"] == tuple(adapter.checks)[-1]:
            raise RuntimeError("crash after final receipt")
        return settle(campaign, operation, receipt, **options)

    monkeypatch.setattr(control, "settle", crash_after_last_receipt)


def test_final_recovery_uses_receipt_and_frozen_deployment_with_identical_winners(
    runtime, monkeypatch
):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    for name in ("deploy-a", "deploy-b"):
        record = start_search_for_final(runtime, name, root_only=True).run()
        assert record["selected"] == selected.candidate_id
    kwargs = dict(holdout_scope="held", acceptance=FinalAcceptance())
    before = control.read("campaign")
    with pytest.raises(ValueError):
        finalize(control, "campaign", adapter, selected, **kwargs)
    assert control.read("campaign") == before

    interrupt_after_last_final_receipt(control, adapter, monkeypatch)
    with pytest.raises(RuntimeError, match="crash after final receipt"):
        finalize(control, "campaign", adapter, selected, deployment_search="deploy-a", **kwargs)
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    before = reopened.read("campaign")
    assert before["final_claim"]["binding"]["deployment_search"] == "deploy-a"
    assert before["final_result"] is None
    waiting = [key for key, op in before["operations"].items() if op["status"] == "launched"]
    assert len(waiting) == 1
    recoveries = []
    recover = adapter.recover

    def read_receipt(operation, pending):
        recoveries.append(operation)
        return recover(operation, pending)

    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Final must not relaunch"))
    monkeypatch.setattr(adapter, "recover", read_receipt)
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, selected, deployment_search="deploy-b", **kwargs)
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, selected, **(kwargs | {"holdout_scope": "changed"}))
    different = replace(selected, producer=replace(selected.producer, revision="changed"))
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, different, **kwargs)
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, selected,
                 **(kwargs | {"acceptance": FinalAcceptance(minimum_objective=1)}))
    assert reopened.read("campaign") == before and not recoveries
    result = finalize(reopened, "campaign", adapter, selected, **kwargs)
    assert result["promoted"] and result["verdict"] == "PASS"
    assert finalize(reopened, "campaign", adapter, selected, **kwargs) == result
    assert recoveries == waiting


@pytest.mark.parametrize(
    ("has_deployment", "archived_rule"),
    [(False, None), (True, None), (True, {"version": 2, "minimum_objective": 0}),
     (True, {"version": 1, "minimum_objective": "0"})],
    ids=["no-selection", "verified-winner", "unknown-rule-version", "invalid-threshold"],
)
def test_historical_final_handles_missing_malformed_and_future_acceptance(
    runtime, monkeypatch, has_deployment, archived_rule
):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    if has_deployment:
        record = start_search_for_final(runtime, root_only=True).run()
        assert record["selected"] == selected.candidate_id
    # The last final receipt exists on disk but its transaction never settled.
    scope = "legacy-held"
    binding = {
        "candidate": asdict(selected),
        "adapter": adapter.identity,
        "checks": adapter.checks,
        "scope": scope,
    }
    if has_deployment:
        binding["deployment_search"] = "deploy"
    if archived_rule is not None:
        binding["acceptance"] = archived_rule
    doc = control.claim_final("campaign", control.read("campaign")["revision"], scope, binding)
    for check, cap in adapter.checks.items():
        operation = "final-" + digest({"campaign": "campaign", "binding": binding, "check": check})
        control.claim(
            "campaign", doc["revision"], operation, category="final", final=True, cap_ms=cap,
            domains=(adapter.domain,), binding=binding | {"check": check},
        )
        claim = control.launch("campaign", operation)
        receipt = adapter.verify(selected, check, operation, claim["deadline"])
        assert receipt["verdict"] == "PASS"
        if check == tuple(adapter.checks)[-1]:
            break
        doc = control.settle(
            "campaign", operation, receipt, actual_ms=receipt["elapsed_ms"],
            cleanup_verified=receipt["cleanup_verified"],
        )
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    before = reopened.read("campaign")
    assert before["operations"][operation]["status"] == "launched"

    def assert_reservation_held():
        assert reopened.read("campaign") == before
        with reopened.store._connection() as db:
            lease = db.execute(
                "SELECT 1 FROM work_domains WHERE operation=?", (operation,)
            ).fetchone()
            assert lease is not None

    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Legacy final must not rerun"))
    kwargs = dict(holdout_scope=scope)
    if archived_rule is not None and archived_rule["version"] > 1:
        def no_receipt_read(*args):
            pytest.fail("An older reader must preserve the pending claim for a compatible version")

        monkeypatch.setattr(adapter, "recover", no_receipt_read)
        monkeypatch.setattr(adapter, "recover_accounting", no_receipt_read)
        for retry in ({}, {"acceptance": FinalAcceptance()}):
            with pytest.raises(ValueError, match="(?i)(future|newer|unsupported)"):
                finalize(reopened, "campaign", adapter, selected, **kwargs, **retry)
            assert_reservation_held()
        return
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, selected, acceptance=FinalAcceptance(), **kwargs)
    assert_reservation_held()
    path = adapter.root / "receipts" / (operation + ".json")
    delayed = path.rename(path.with_suffix(".delayed"))
    with pytest.raises(ValueError, match="Unknown final"):
        finalize(reopened, "campaign", adapter, selected, **kwargs)
    assert_reservation_held()
    # A root and a final check really ran for the same bundle under the same evaluator.
    root_op = next(
        key for key, op in before["operations"].items()
        if op["category"] == "root" and op["binding"]["check"] == check
    )
    misplaced = json.loads((path.parent / (root_op + ".json")).read_text())
    genuine = json.loads(delayed.read_text())

    def historical(document):
        binding = {k: v for k, v in document["binding"].items() if k != "operation"}
        payload = {"binding": binding, "result": document["result"]}
        return {**payload, "digest": digest(payload)}

    old_misplaced, old_genuine = historical(misplaced), historical(genuine)
    assert old_misplaced["binding"] == old_genuine["binding"]
    assert misplaced["result"]["execution_sha256"] != genuine["result"]["execution_sha256"]
    for wrong in (misplaced, old_misplaced):
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError):
            finalize(reopened, "campaign", adapter, selected, **kwargs)
        assert_reservation_held()
    assert misplaced["binding"]["operation"] == root_op
    assert genuine["binding"]["operation"] == operation

    # Matching a digest is insufficient if the archived transcript came from the root operation.
    execution = adapter.root / "executions" / operation / "execution.json"
    saved_execution = execution.rename(execution.with_suffix(".delayed"))
    source_execution = adapter.root / "executions" / root_op / "execution.json"
    execution.write_bytes(source_execution.read_bytes())
    path.write_text(json.dumps(old_misplaced))
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, selected, **kwargs)
    assert_reservation_held()

    # The genuine historical receipt likewise needs its own retained execution transcript.
    execution.unlink()
    path.write_text(json.dumps(old_genuine))
    with pytest.raises(ValueError):
        finalize(reopened, "campaign", adapter, selected, **kwargs)
    assert_reservation_held()
    saved_execution.rename(execution)
    result = finalize(reopened, "campaign", adapter, selected, **kwargs)
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    assert result["acceptance_error"]
    after = reopened.read("campaign")
    assert "stable" not in after["state"]
    assert after["operations"][operation]["status"] == "settled"
    assert after["operations"][operation]["actual_ms"] == receipt["elapsed_ms"]
    assert after["spent_ms"] == before["spent_ms"] + receipt["elapsed_ms"]
    with reopened.store._connection() as db:
        lease = db.execute("SELECT 1 FROM work_domains WHERE operation=?", (operation,)).fetchone()
        assert lease is None
    assert finalize(reopened, "campaign", adapter, selected, **kwargs) == result
    assert reopened.read("campaign") == after


@pytest.mark.parametrize("last_receipt_settled", [False, True])
def test_final_reconciles_without_promoting_changed_winner_bytes(
    runtime, monkeypatch, last_receipt_settled
):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    start_search_for_final(runtime, root_only=True).run()

    def interrupt(*args, **kwargs):
        raise RuntimeError("crash before final promotion")

    if last_receipt_settled:
        monkeypatch.setattr(control, "finish_final", interrupt)
    else:
        interrupt_after_last_final_receipt(control, adapter, monkeypatch)
    kwargs = dict(holdout_scope="held", acceptance=FinalAcceptance())
    with pytest.raises(RuntimeError, match="crash"):
        finalize(control, "campaign", adapter, selected, **kwargs)
    before = control.read("campaign")
    held = [key for key, op in before["operations"].items() if op["status"] == "launched"]
    assert len(held) == (0 if last_receipt_settled else 1)
    (adapter.path(selected) / "candidate.txt").write_text("999")
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    monkeypatch.setattr(adapter, "verify", lambda *args: pytest.fail("Final must not rerun"))
    if held:
        # The other check's genuine receipt cannot release this operation's lease.
        receipts = adapter.root / "receipts"
        pending_receipt = receipts / (held[0] + ".json")
        original = pending_receipt.read_bytes()
        settled = next(
            key for key, op in before["operations"].items()
            if op["category"] == "final" and op["status"] == "settled"
        )
        pending_receipt.write_bytes((receipts / (settled + ".json")).read_bytes())
        with pytest.raises(ValueError):
            finalize(reopened, "campaign", adapter, selected, **kwargs)
        assert reopened.read("campaign") == before
        pending_receipt.write_bytes(original)
    result = finalize(reopened, "campaign", adapter, selected, **kwargs)
    assert result["verdict"] == "INCONCLUSIVE" and not result["promoted"]
    after = reopened.read("campaign")
    assert "stable" not in after["state"]
    assert all(op["status"] == "settled" for op in after["operations"].values())
    assert after["spent_ms"] == before["spent_ms"] + sum(
        after["operations"][key]["actual_ms"] for key in held
    )
    assert finalize(reopened, "campaign", adapter, selected, **kwargs) == result


@pytest.mark.parametrize("stage", ["root", "final"])
def test_qualification_recovers_expired_claim_without_adapter_access(runtime, monkeypatch, stage):
    control, adapter, _, _, root = runtime
    selected = tree.accept(root)
    campaign = "interrupted" if stage == "root" else "campaign"
    if stage == "root":
        control.create(
            campaign, {}, {}, cap_ms=20000, final_reserve_ms=8000, deadline=time.time() + 120
        )
    else:
        start_search_for_final(runtime, root_only=True).run()

    def qualify(authority):
        if stage == "root":
            return qualify_root(authority, campaign, adapter, selected, root.contract)
        return finalize(authority, campaign, adapter, selected, holdout_scope="held",
                        acceptance=FinalAcceptance())

    launch = control.launch
    interrupted = {}

    def crash(campaign, operation):
        op = control.read(campaign)["operations"][operation]
        if stage == "root" or op["binding"]["check"] == tuple(adapter.checks)[-1]:
            interrupted.update(operation=operation, deadline=op["deadline"])
            raise RuntimeError("interrupted before launch")
        return launch(campaign, operation)

    monkeypatch.setattr(control, "launch", crash)
    with pytest.raises(RuntimeError, match="interrupted"):
        qualify(control)
    calls = len(list((adapter.root / "executions").iterdir()))

    def no_adapter_access(*args):
        pytest.fail("An unlaunched check cannot have an adapter receipt")

    monkeypatch.setattr(adapter, "recover", no_adapter_access)
    monkeypatch.setattr(adapter, "verify", no_adapter_access)
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    with pytest.raises(ValueError, match="awaits launch"):
        qualify(reopened)
    monkeypatch.setattr(
        "inferrsi.harness.manager.search.work_control.time.time",
        lambda: interrupted["deadline"] + 0.01,
    )
    if stage == "root":
        with pytest.raises(ValueError, match="did not start"):
            qualify(reopened)
    else:
        before = reopened.read(campaign)
        with pytest.raises(ValueError):
            finalize(reopened, campaign, adapter, selected, holdout_scope="held",
                     acceptance=FinalAcceptance(minimum_objective=1))
        assert reopened.read(campaign) == before
        with reopened.store._connection() as db:
            held = db.execute(
                "SELECT 1 FROM work_domains WHERE operation=?", (interrupted["operation"],)
            ).fetchone()
        assert held is not None
        final = qualify(reopened)
        assert final["verdict"] == "INCONCLUSIVE" and not final["promoted"]
        assert final["results"][-1]["not_started"] == "deadline"
        assert qualify(reopened) == final
    doc = reopened.read(campaign)
    op = doc["operations"][interrupted["operation"]]
    assert op["status"] == "settled" and op["actual_ms"] == 0
    assert op["receipt"] == {"not_started": "deadline"}
    assert len(list((adapter.root / "executions").iterdir())) == calls


def test_resume_after_receipt_before_state_commit_never_executes_twice(runtime, monkeypatch):
    control, adapter, snapshot, settings, root = runtime
    search = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
    search.start(root, seed=2, collect=False)
    original = control.settle
    failed = False

    def crash(campaign, operation, receipt, **kwargs):
        nonlocal failed
        if receipt.get("candidate") and not failed:
            failed = True
            raise RuntimeError("crash before commit")
        return original(campaign, operation, receipt, **kwargs)

    monkeypatch.setattr(control, "settle", crash)
    with pytest.raises(RuntimeError, match="crash"):
        search.run()
    assert search.read()[1]["pending"] is not None
    monkeypatch.setattr(control, "settle", original)
    before = len(list((adapter.root / "candidates").iterdir()))
    search.recover()
    assert search.read()[1]["pending"] is None
    assert len(list((adapter.root / "candidates").iterdir())) == before


@pytest.mark.parametrize(
    "delivery", ["normal", "recovery", "overrun", "late-return", "late-recovery", "late-unknown"]
)
def test_first_quality_receipt_and_replay(runtime, monkeypatch, delivery):
    from inferrsi.harness.manager.search import vats, work_control

    control, adapter, snapshot, settings, root = runtime
    settings = replace(settings, max_steps=2)
    search = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
    search.start(root, seed=2, collect=False)
    verify = Mock(wraps=adapter.verify)
    save = adapter._save
    before = None

    def advance_past_deadline(deadline):
        clock = SimpleNamespace(time=lambda: deadline + 0.25, monotonic=time.monotonic)
        monkeypatch.setattr(work_control, "time", clock)
        monkeypatch.setattr(vats, "time", clock)

    def save_and_deliver(operation, binding, result):
        nonlocal before
        if binding.get("check") != "quality":
            return save(operation, binding, result)
        doc, record, current = search.read()
        ticket = doc["operations"][operation]
        child = binding["candidate"]["candidate_id"]
        deadline = ticket["deadline"]
        assert ticket["status"] == "launched"
        assert record["selected"] == root.root_id
        assert tree.evidence(current, child)["objective"].objective == 3
        assert result["verdict"] == "PASS" and result["cleanup_verified"]
        if delivery == "overrun":
            result = result | {"elapsed_ms": ticket["cap_ms"] + 1}
        result = save(operation, binding, result)
        before = doc, current, operation, child, result
        assert time.time() < deadline
        assert deadline + 0.25 < doc["deadline"]
        if delivery.startswith("late-"):
            advance_past_deadline(deadline)
        if delivery == "late-unknown":
            return result | {"cleanup_verified": False}
        if delivery.endswith("recovery"):
            raise ConnectionError("lost quality response")
        return result

    monkeypatch.setattr(adapter, "verify", verify)
    monkeypatch.setattr(adapter, "_save", save_and_deliver)
    if delivery.endswith("recovery") or delivery == "late-unknown":
        if delivery == "late-unknown":
            with pytest.raises(ValueError, match="cleanup remains unknown"):
                search.run()
            original, previous, operation, _, _ = before
            retained, pending, current = search.read()
            assert retained["operations"][operation]["status"] == "unknown"
            assert retained["spent_ms"] == original["spent_ms"]
            assert control.available(retained) == control.available(original)
            assert pending["pending"]["operation"] == operation
            assert pending["selected"] == root.root_id and current == previous
        else:
            with pytest.raises(ConnectionError, match="lost quality response"):
                search.run()
            retained = before[0]
        control = WorkControl(RunStore(control.store.root, control.store.namespace))
        search = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
        assert search.read()[0] == retained
        search.recover()
    elif delivery == "overrun":
        with pytest.raises(ValueError, match="cleanup remains unknown"):
            search.run()
        search.recover()
    else:
        search.run()

    assert before is not None
    original, previous, operation, child, result = before
    after, record, current = search.read()
    ticket = after["operations"][operation]
    assert ticket["status"] == "settled" and record["pending"] is None
    assert after["deadline"] == original["deadline"]
    assert ticket["deadline"] == original["operations"][operation]["deadline"]
    assert ticket["receipt"] == result
    assert ticket["actual_ms"] == result["elapsed_ms"] > 0
    assert after["spent_ms"] - original["spent_ms"] == ticket["actual_ms"]
    old_record = original["state"]["searches"][root.contract.search_id]
    assert record["spent_ms"] - old_record["spent_ms"] == ticket["actual_ms"]
    release, = (
        event for event in after["events"]
        if event["operation"] == operation and event["kind"] == "released"
    )
    assert current.receipts[:len(previous.receipts)] == previous.receipts
    assert sum(r.attempt.attempt_id == operation for r in current.receipts) <= 1
    assert tree.evidence(current, root.root_id) == tree.evidence(previous, root.root_id)
    evidence = tree.evidence(current, child)
    if delivery in ("normal", "recovery"):
        assert release["at"] < ticket["deadline"]
        assert evidence["quality"].attempt.attempt_id == operation
        assert record["selected"] == child
        advance_past_deadline(ticket["deadline"])
    elif delivery == "overrun":
        assert after["blocked"] and evidence == tree.evidence(previous, child)
        assert record["selected"] == root.root_id
    else:
        assert ticket["actual_ms"] <= (ticket["deadline"] - ticket["started_at"]) * 1000
        assert ticket["deadline"] < release["at"] < after["deadline"]
        assert record["selected"] == tree.accept(current).candidate_id

    usage = dict(actual_ms=result["elapsed_ms"], cleanup_verified=True)
    assert control.settle("campaign", operation, result, **usage) == after
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        control.settle("campaign", operation, result | {"verdict": "FAIL"}, **usage)
    assert control.read("campaign") == after
    search.recover()
    assert search.read()[0] == after
    assert [call.args[1] for call in verify.call_args_list] == ["objective", "quality"]
    assert verify.call_args.args[2] == operation
    if delivery.startswith("late-"):
        assert ("quality" in evidence, record["selected"] == child) == (False, False)
        assert not after["blocked"]
        assert evidence == tree.evidence(previous, child)
        assert record["selected"] == root.root_id
        assert tree.accept(current).candidate_id == root.root_id
        assert [r.verdict.value for r in current.receipts if r.attempt.attempt_id == operation] == [
            "INCONCLUSIVE"
        ]


def test_durable_accept_recovers_without_another_policy_decision(runtime, monkeypatch):
    control, adapter, snapshot, settings, root = runtime
    snapshot = replace(snapshot, policy=(0.0,) * 8)
    root = replace(root, contract=replace(
        root.contract, improver_snapshot=digest(snapshot.document())))
    search = Search(control, "campaign", "search", snapshot, settings, adapter)
    # This seed selects ACCEPT first, but would select DRAFT on a second decision.
    search.start(root, seed=7, collect=True)

    def crash(reason):
        assert reason == "accept"
        raise RuntimeError("crash after durable ACCEPT")

    monkeypatch.setattr(search, "finish", crash)
    with pytest.raises(RuntimeError, match="durable ACCEPT"):
        search.run()
    before = control.read("campaign")
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    resumed = Search(reopened, "campaign", "search", snapshot, settings, adapter)
    record = resumed.run()
    assert record["status"] == "complete" and record["stop_reason"] == "accept"
    assert record["selected"] == root.root_id
    assert record["trace"] == before["state"]["searches"]["search"]["trace"]
    assert reopened.read("campaign")["operations"] == before["operations"]
    assert reopened.read("campaign")["spent_ms"] == before["spent_ms"]
    after = reopened.read("campaign")
    assert resumed.run() == record
    assert reopened.read("campaign") == after


@pytest.mark.parametrize("kind", ["draft", "verify"])
@pytest.mark.parametrize("expire_campaign", [False, True])
@pytest.mark.parametrize("crash_before_launch", [False, True])
def test_expired_launch_recovers_unstarted_block_and_resumes(
    runtime, monkeypatch, kind, expire_campaign, crash_before_launch
):
    control, adapter, snapshot, settings, root = runtime
    search = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
    search.start(root, seed=2, collect=False)
    launch = control.launch
    interrupted = {}

    def expire(campaign, operation):
        doc = control.read(campaign)
        if not interrupted and doc["operations"][operation]["category"] == kind:
            interrupted.update(operation=operation, spent_ms=doc["spent_ms"])
            deadline = (
                doc["deadline"] if expire_campaign else doc["operations"][operation]["deadline"]
            )
            monkeypatch.setattr(
                "inferrsi.harness.manager.search.work_control.time.time", lambda: deadline + 0.001
            )
            if crash_before_launch:
                raise RuntimeError("interrupted before launch")
        return launch(campaign, operation)

    monkeypatch.setattr(control, "launch", expire)
    with pytest.raises(RuntimeError if crash_before_launch else ValueError, match="before launch"):
        search.run()
    assert interrupted
    operation = interrupted["operation"]
    op = control.read("campaign")["operations"][operation]
    if crash_before_launch:
        assert op["status"] == "claimed" and op["receipt"] is None
    else:
        assert op["receipt"] == {"not_started": "deadline"}
    assert not (adapter.root / "executions" / operation).exists()

    def no_adapter_recovery(*args):
        pytest.fail("Conclusive no-launch recovery must use the durable control record")

    monkeypatch.setattr(adapter, "recover", no_adapter_recovery)
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    resumed = Search(reopened, "campaign", root.contract.search_id, snapshot, settings, adapter)
    resumed.recover()
    after = reopened.read("campaign")
    assert after["operations"][operation]["receipt"] == {"not_started": "deadline"}
    assert after["operations"][operation]["actual_ms"] == 0
    resumed.recover()
    assert reopened.read("campaign") == after
    if kind == "verify":
        state = decode(after["state"]["searches"][root.contract.search_id]["tree"])
        receipt = next(r for r in state.receipts if r.attempt.attempt_id == operation)
        assert receipt.verdict.value == "INCONCLUSIVE" and receipt.objective is None
        assert receipt.attempt.check_id in tree.missing_checks(state, receipt.attempt.candidate_id)
    record = resumed.run()
    assert record["status"] == "complete"
    if expire_campaign:
        assert record["stop_reason"] == "limit" and record["selected"] == root.root_id
        assert reopened.read("campaign")["spent_ms"] == interrupted["spent_ms"]
    else:
        assert len(reopened.read("campaign")["operations"]) > len(after["operations"])
        assert reopened.read("campaign")["spent_ms"] > interrupted["spent_ms"]
    assert record["pending"] is None and record["active_action"] is None
    assert record["block_stop_reason"] == "launch_deadline"
    with reopened.store._connection() as db:
        lease = db.execute("SELECT 1 FROM work_domains WHERE operation=?", (operation,)).fetchone()
        assert lease is None


@pytest.mark.parametrize("kind", ["draft", "verify"])
@pytest.mark.parametrize("cleanup_before_reopen", [False, True])
def test_overrun_cleanup_recovery_archives_work_without_adopting_output(
    runtime, monkeypatch, kind, cleanup_before_reopen
):
    control, adapter, snapshot, settings, root = runtime
    search = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
    search.start(root, seed=2, collect=False)
    settle = control.settle
    interrupted = {}

    def overrun(campaign, operation, receipt, **kwargs):
        doc = control.read(campaign)
        op = doc["operations"][operation]
        if op["category"] == kind:
            receipt = {**receipt, "elapsed_ms": op["cap_ms"] + 1, "cleanup_verified": False}
            interrupted.update(operation=operation, receipt=receipt)
            kwargs.update(actual_ms=receipt["elapsed_ms"], cleanup_verified=False)
        return settle(campaign, operation, receipt, **kwargs)

    monkeypatch.setattr(control, "settle", overrun)
    with pytest.raises(ValueError, match="cleanup remains unknown"):
        search.run()
    before, record, current = search.read()
    operation = interrupted["operation"]
    receipt = {**interrupted["receipt"], "cleanup_verified": True}
    assert before["blocked"] and before["operations"][operation]["status"] == "unknown"
    assert record["pending"]["operation"] == operation
    recoveries = []

    def recover(*args):
        recoveries.append(args)
        assert not cleanup_before_reopen
        return receipt

    monkeypatch.setattr(adapter, "recover", recover)
    if cleanup_before_reopen:
        settle("campaign", operation, receipt, actual_ms=receipt["elapsed_ms"],
               cleanup_verified=True,
               transition=lambda state: pytest.fail("Blocked work must not adopt output"))
    reopened = WorkControl(RunStore(control.store.root, control.store.namespace))
    resumed = Search(reopened, "campaign", root.contract.search_id, snapshot, settings, adapter)
    resumed.recover()
    after, archived, recovered = resumed.read()
    assert after["blocked"] and after["operations"][operation]["status"] == "settled"
    assert after["spent_ms"] == before["spent_ms"] + receipt["elapsed_ms"]
    assert archived["spent_ms"] == record["spent_ms"] + receipt["elapsed_ms"]
    assert archived["pending"] is None and archived["active_action"] is None
    assert archived["discarded_operations"] == [operation]
    assert archived["selected"] == record["selected"]
    assert recovered.candidates == current.candidates
    assert tree.accept(recovered) == tree.accept(current)
    if kind == "verify":
        rejected = next(r for r in recovered.receipts if r.attempt.attempt_id == operation)
        assert rejected.verdict.value == "INCONCLUSIVE" and rejected.objective is None
    assert len(recoveries) == (0 if cleanup_before_reopen else 1)
    with reopened.store._connection() as db:
        lease = db.execute("SELECT 1 FROM work_domains WHERE operation=?", (operation,)).fetchone()
        assert lease is None
    resumed.recover()
    with pytest.raises(ValueError, match="Campaign blocked"):
        resumed.run()
    assert reopened.read("campaign") == after
    with pytest.raises(ValueError, match="blocked"):
        reopened.claim("campaign", after["revision"], "another", category="verify", cap_ms=1,
                       domains=("other-device",), binding={})


@pytest.mark.parametrize("kind", ["draft", "verify"])
def test_unknown_launch_is_not_treated_as_conclusively_unstarted(runtime, monkeypatch, kind):
    control, adapter, snapshot, settings, root = runtime
    search = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
    search.start(root, seed=2, collect=False)
    launch = control.launch

    def crash_after_intent(campaign, operation):
        result = launch(campaign, operation)
        if result["category"] == kind:
            raise RuntimeError("lost after launch intent")
        return result

    monkeypatch.setattr(control, "launch", crash_after_intent)
    with pytest.raises(RuntimeError, match="lost after launch intent"):
        search.run()
    before = control.read("campaign")
    monkeypatch.setattr(
        "inferrsi.harness.manager.search.work_control.time.time", lambda: before["deadline"] + 1
    )
    with pytest.raises(ValueError, match="Unknown execution"):
        search.recover()
    assert control.read("campaign") == before
    assert search.read()[1]["pending"] is not None
    with pytest.raises(ValueError, match="unsettled"):
        search.finish("limit")


def test_gvo_rejects_shared_tree_leaves_forced_and_changed_start_conditions(runtime):
    control, adapter, snapshot, settings, root = runtime
    records = collect_group(
        control, "campaign", adapter, root, snapshot, settings, group_id="group", size=2, seed=2
    )
    with pytest.raises(ValueError, match="distinct"):
        examples((records[0], records[0]))
    with pytest.raises(ValueError, match="Forced"):
        examples((records[0] | {"forced": True}, records[1]))
    with pytest.raises(ValueError, match="identical"):
        examples((records[0] | {"settings": "other"}, records[1]))
    with pytest.raises(ValueError, match="identical"):
        examples((records[0] | {"initial_conditions": "different-root-proof"}, records[1]))
    legacy = {k: v for k, v in records[0].items() if k != "initial_conditions"}
    with pytest.raises(ValueError, match="Legacy search"):
        examples((legacy, records[1]))


def test_legacy_search_can_be_exported_but_cannot_resume_without_initial_evidence(runtime):
    control, adapter, snapshot, settings, root = runtime
    search = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
    search.start(root, seed=0)

    def legacy(state):
        state["searches"][search.search_id].pop("initial_conditions")
        return state

    before = control.update("campaign", control.read("campaign")["revision"], legacy)
    with pytest.raises(ValueError, match="Legacy search"):
        search.run()
    assert control.read("campaign") == before


@pytest.mark.parametrize("change", ["receipt", "execution", "epoch"])
def test_initial_evidence_digest_ignores_only_receiving_ids(runtime, change):
    from inferrsi.harness.manager.search.search_campaign import import_qualified_root

    control, adapter, snapshot, settings, root = runtime
    first = Search(control, "campaign", root.contract.search_id, snapshot, settings, adapter)
    first.start(root, seed=0)
    imported = import_qualified_root(root, replace(root.contract, search_id="same-proof"))
    second = Search(control, "campaign", "same-proof", snapshot, settings, adapter)
    second.start(imported, seed=1)
    assert first.read()[1]["initial_conditions"] == second.read()[1]["initial_conditions"]
    assert examples((first.finish("test"), second.finish("test")))[2]["returns"] == [0, 0]

    changed = import_qualified_root(root, replace(root.contract, search_id="changed-proof"))
    receipt = changed.receipts[0]
    if change == "receipt":
        receipt = replace(receipt, evidence_digest=digest("different real observation"))
    elif change == "execution":
        receipt = replace(receipt, attempt=replace(receipt.attempt, execution_key="another-run"))
    else:
        dependency = tree.Dependency("proof-epoch", 1)
        receipt = replace(receipt, attempt=replace(receipt.attempt, dependencies=(dependency,)))
        changed = replace(changed, dependencies=(dependency,))
    changed = replace(
        changed,
        receipts=(receipt, *changed.receipts[1:]),
        attempts=tuple(
            receipt.attempt if a.attempt_id == receipt.attempt.attempt_id else a
            for a in changed.attempts
        ),
    )
    third = Search(control, "campaign", "changed-proof", snapshot, settings, adapter)
    third.start(changed, seed=2)
    changed_root = tree.candidate(changed, changed.root_id)
    assert changed_root.artifact_digest == root.candidates[0].artifact_digest
    assert third.read()[1]["initial_conditions"] != first.read()[1]["initial_conditions"]
    with pytest.raises(ValueError, match="identical"):
        examples((first.read()[1], third.finish("test")))


def test_snapshot_change_on_resume_is_rejected(runtime):
    control, adapter, snapshot, settings, root = runtime
    Search(control, "campaign", "search", snapshot, settings, adapter).start(root, seed=0)
    changed = replace(snapshot, policy=(2.0,) * 8)
    with pytest.raises(ValueError, match="Frozen"):
        Search(control, "campaign", "search", changed, settings, adapter).run()


def test_persisted_search_has_only_real_check_results(runtime):
    control, adapter, snapshot, settings, root = runtime
    records = collect_group(
        control, "campaign", adapter, root, snapshot, settings, group_id="group", size=2, seed=5
    )
    serialized = json.dumps(control.read("campaign"), allow_nan=False)
    assert serialized
    for record in records:
        state = decode(record["tree"])
        for node in tree.complete_candidates(state):
            assert all(
                r.verdict.value == "PASS" for r in tree.evidence(state, node.candidate_id).values()
            )


def test_paid_continuations_are_metered_matched_and_excluded_from_actors(runtime):
    from inferrsi.harness.manager.search.search_continuations import continue_from, paired_targets
    from inferrsi.harness.manager.search.vats import Action

    control, adapter, snapshot, settings, root = runtime
    records = collect_group(
        control, "campaign", adapter, root, snapshot, settings, group_id="natural", size=2, seed=12
    )
    source = Search(control, "campaign", "natural-0", snapshot, settings, adapter)
    menu = [Action(**a) for a in records[0]["trace"][0]["menu"]]
    accept = next(a for a in menu if a.kind == "accept")
    draft = next(a for a in menu if a.kind == "draft")
    before = control.read("campaign")["spent_ms"]
    suffixes = [
        continue_from(source, 0, a.key, f"suffix-{i}", copy_cap_ms=3000, seed=91)
        for i, a in enumerate((accept, draft))
    ]
    assert control.read("campaign")["spent_ms"] > before
    assert all(s["forced"] and s["status"] == "complete" for s in suffixes)
    pair = paired_targets(suffixes, expense_weight=0.1, elapsed_weight=0)
    assert len(pair) == 3
    assert any(
        op["category"] == "continuation_copy"
        for op in control.read("campaign")["operations"].values()
    )
    with pytest.raises(ValueError, match="Forced"):
        examples(suffixes)
    trained = train_group(
        control,
        "campaign",
        records,
        snapshot,
        snapshot,
        cap_ms=5000,
        learning_rate=0.01,
        scorer_continuations=suffixes,
        scorer_pairs=(suffixes,),
    )
    assert trained.scorer != snapshot.scorer


def test_late_continuation_preserves_the_consumed_step_budget(runtime):
    from inferrsi.harness.manager.search.gvo import suffix_examples
    from inferrsi.harness.manager.search.search_continuations import continue_from
    from inferrsi.harness.manager.search.vats import Action

    control, adapter, snapshot, settings, root = runtime
    settings = replace(settings, max_steps=2)
    source = Search(control, "campaign", "search", snapshot, settings, adapter)
    source.start(root, seed=12, collect=False)
    original = source.run()
    assert [s["action"]["kind"] for s in original["trace"]] == ["draft", "verify"]
    action = next(Action(**raw) for raw in original["trace"][1]["menu"]
                  if raw["kind"] == "draft")
    args = (source, 1, action.key, "late-suffix")
    record = continue_from(*args, copy_cap_ms=3000, seed=91)
    assert record["continuation"]["step"] == 1
    assert [s["action"]["kind"] for s in record["trace"]] == ["draft"]
    assert record["stop_reason"] == "limit" and record["selected"] == root.root_id
    assert record["gain"] == record["initial_gain"] == 0
    assert suffix_examples(record, expense_weight=0, elapsed_weight=0)[0][1] == 0
    before = control.read("campaign")
    assert continue_from(*args, copy_cap_ms=3000, seed=91) == record
    assert control.read("campaign") == before


@pytest.mark.parametrize("expired", [False, True])
def test_forced_accept_recovers_after_copy_without_dispatch(runtime, monkeypatch, expired):
    from inferrsi.harness.manager.search.search_continuations import continue_from
    from inferrsi.harness.manager.search.vats import Action

    control, adapter, snapshot, settings, root = runtime
    source = Search(control, "campaign", "search", snapshot, settings, adapter)
    source.start(root, seed=12, collect=False)
    original = source.run()
    action = next(Action(**raw) for raw in original["trace"][0]["menu"]
                  if raw["kind"] == "accept")
    args = (source, 0, action.key, "accept-suffix")
    with monkeypatch.context() as patch:
        def crash(*args):
            raise RuntimeError("crash after continuation copy")

        patch.setattr(Search, "finish", crash)
        if expired:
            expire_at_settlement(control, patch)
        with pytest.raises(RuntimeError, match="continuation copy"):
            continue_from(*args, copy_cap_ms=3000, seed=91)
    before = control.read("campaign")
    ticket = before["operations"]["copy-accept-suffix"]
    assert ticket.get("expired", False) is expired
    assert before["state"]["searches"]["accept-suffix"] == ticket["receipt"]["record"]
    record = continue_from(*args, copy_cap_ms=3000, seed=91)
    assert record["stop_reason"] == "forced_accept" and record["selected"] == root.root_id
    assert len(record["trace"]) == 1
    assert control.read("campaign")["operations"] == before["operations"]
    assert control.read("campaign")["spent_ms"] == before["spent_ms"]


def test_root_invalidation_is_persisted_and_cannot_return_an_invalid_root(runtime):
    control, adapter, snapshot, settings, root = runtime
    dependency = tree.Dependency("environment", 0)
    nodes = tuple(replace(n, dependencies=(dependency,)) for n in root.candidates)
    attempts = tuple(replace(a, dependencies=(dependency,)) for a in root.attempts)
    by_id = {a.attempt_id: a for a in attempts}
    receipts = tuple(replace(r, attempt=by_id[r.attempt.attempt_id]) for r in root.receipts)
    initial = replace(
        root, candidates=nodes, attempts=attempts, receipts=receipts, dependencies=(dependency,)
    )
    search = Search(control, "campaign", "search", snapshot, settings, adapter)
    search.start(initial, seed=1)
    search.invalidate("environment")
    assert search.read()[1]["selected"] is None
    assert search.read()[1]["status"] == "blocked"
    with pytest.raises(ValueError, match="root evidence"):
        search.run()


def test_late_draft_after_root_receipt_invalidation_is_charged_without_admission(
    runtime, monkeypatch
):
    control, adapter, snapshot, settings, root = runtime
    dependency = tree.Dependency("root-proof", 0)
    attempts = tuple(replace(a, dependencies=(dependency,)) for a in root.attempts)
    by_id = {a.attempt_id: a for a in attempts}
    initial = replace(
        root,
        attempts=attempts,
        dependencies=(dependency,),
        receipts=tuple(replace(r, attempt=by_id[r.attempt.attempt_id]) for r in root.receipts),
    )
    search = Search(control, "campaign", "search", snapshot, settings, adapter)
    search.start(initial, seed=2, collect=False)
    original = control.settle
    injected = False

    def invalidate_first(campaign, operation, receipt, **kwargs):
        nonlocal injected
        if receipt.get("candidate") and not injected:
            injected = True
            search.invalidate("root-proof")
        return original(campaign, operation, receipt, **kwargs)

    monkeypatch.setattr(control, "settle", invalidate_first)
    with pytest.raises(ValueError, match="root evidence"):
        search.run()
    assert injected
    doc, record, state = search.read()
    assert record["pending"] is None and record["selected"] is None
    assert len(state.candidates) == 1
    assert all(op["status"] == "settled" for op in doc["operations"].values())
    assert record["rejected_drafts"] and record["spent_ms"] > 0


def test_training_rejects_unretained_search_labels(runtime):
    control, adapter, snapshot, settings, root = runtime
    records = collect_group(
        control, "campaign", adapter, root, snapshot, settings, group_id="natural", size=2, seed=12
    )
    altered = (records[0] | {"gain": 999}, records[1])
    with pytest.raises(ValueError, match="retained"):
        train_group(
            control, "campaign", altered, snapshot, snapshot, cap_ms=5000, learning_rate=0.01
        )


@pytest.mark.parametrize("mode", ["reset", "carry"])
def test_outer_loop_resume_reuses_trained_checkpoints_and_frozen_roots(runtime, mode):
    from inferrsi.harness.manager.search.search_campaign import learn

    control, adapter, snapshot, settings, root = runtime
    # Leave room for both real checks and the draft that precedes them.
    settings = replace(settings, search_ms=sum(adapter.checks.values()) + 4000, max_steps=3)
    args = dict(rounds=2, group_size=2, training_cap_ms=5000, learning_rate=0.01, seed=8, mode=mode)
    trained = learn(control, "campaign", adapter, root, snapshot, settings, **args)
    before = control.read("campaign")
    resumed = learn(control, "campaign", adapter, root, snapshot, settings, **args)
    assert resumed == trained
    assert control.read("campaign") == before
    with pytest.raises(ValueError, match="starting conditions"):
        learn(control, "campaign", adapter, root, snapshot, settings, **(args | {"seed": 9}))


def test_unbundled_menu_enforces_attempts_candidate_validity_and_plan_cap():
    from inferrsi.contracts.claim import Verdict
    from inferrsi.harness.manager.search.vats import Action, menu
    from inferrsi.harness.manager.search.verification_plans import Job

    digest_hex = "a" * 64
    ctx = tree.Context("task", "target", "env", "proto", "eval", "cfg", "qref")
    prod = tree.Producer(digest_hex, digest_hex, digest_hex, digest_hex)

    def root_receipts(search_id, root):
        a1 = tree.Attempt(
            "r-c1", "ek1", "res1", "l1", search_id, root.candidate_id, root.artifact_digest,
            "c1", ctx,
        )
        a2 = tree.Attempt(
            "r-c2", "ek2", "res2", "l2", search_id, root.candidate_id, root.artifact_digest,
            "c2", ctx,
        )
        return (
            tree.Receipt(a1, Verdict.PASS, digest_hex, None),
            tree.Receipt(a2, Verdict.PASS, digest_hex, 1.0),
        )

    snap = Snapshot(drafter=(0.0,), policy=(0.0,) * 8, scorer=(0.0,), origin="test")
    base_kw = dict(
        search_ms=100, preparation_ms=1, draft_ms=1, max_steps=4, max_parents=1,
        draft_depth=1, max_targets=2, max_jobs=8, max_plans=4,
    )
    bundled = Settings(**base_kw, bundled=True)
    unbundled = Settings(**base_kw, bundled=False)

    exhausted_contract = tree.Contract(
        "s1", ctx, digest_hex, ("c1", "c2"), "c2", "maximize", 4, 3, 3
    )
    root1 = tree.Candidate("root", digest_hex, None, prod)
    s_exhausted = tree.initialize(exhausted_contract, root1, root_receipts("s1", root1))
    s_exhausted = tree.add_candidate(
        s_exhausted, tree.Candidate("cand1", "b" * 64, "root", prod),
        expected_revision=s_exhausted.revision,
    )
    att1 = tree.Attempt("a1", "eka1", "resa1", "la1", "s1", "cand1", "b" * 64, "c1", ctx)
    s_exhausted = tree.register_attempt(s_exhausted, att1, expected_revision=s_exhausted.revision)
    s_exhausted = tree.record_receipt(
        s_exhausted, tree.Receipt(att1, Verdict.PASS, digest_hex, None),
        expected_revision=s_exhausted.revision,
    )
    j1 = (Job("cand1:c2", 10, "cand1", "c2"),)
    assert [a for a in menu(s_exhausted, j1, 100, unbundled, snap) if a.kind == "verify"] == []

    dep = tree.Dependency("dep-a", 1)
    inv_contract = tree.Contract("s2", ctx, digest_hex, ("c1", "c2"), "c2", "maximize", 5, 3, 10)
    root2 = tree.Candidate("root", digest_hex, None, prod)
    s_inv = tree.initialize(inv_contract, root2, root_receipts("s2", root2), dependencies=(dep,))
    s_inv = tree.add_candidate(
        s_inv, tree.Candidate("failed_cand", "b" * 64, "root", prod),
        expected_revision=s_inv.revision,
    )
    s_inv = tree.add_candidate(
        s_inv, tree.Candidate("stale_cand", "c" * 64, "root", prod, dependencies=(dep,)),
        expected_revision=s_inv.revision,
    )
    s_inv = tree.add_candidate(
        s_inv, tree.Candidate("valid_cand", "d" * 64, "root", prod),
        expected_revision=s_inv.revision,
    )
    att2 = tree.Attempt("a2", "eka2", "resa2", "la2", "s2", "failed_cand", "b" * 64, "c1", ctx)
    s_inv = tree.register_attempt(s_inv, att2, expected_revision=s_inv.revision)
    s_inv = tree.record_receipt(
        s_inv, tree.Receipt(att2, Verdict.FAIL, digest_hex, None),
        expected_revision=s_inv.revision,
    )
    s_inv = tree.invalidate(s_inv, "dep-a", expected_revision=s_inv.revision)
    j2 = (
        Job("failed_cand:c2", 10, "failed_cand", "c2"),
        Job("stale_cand:c1", 10, "stale_cand", "c1"),
        Job("stale_cand:c2", 10, "stale_cand", "c2"),
        Job("valid_cand:c1", 10, "valid_cand", "c1"),
    )
    assert [a.jobs for a in menu(s_inv, j2, 100, unbundled, snap) if a.kind == "verify"] == [
        ("valid_cand:c1",),
    ]

    cap_contract = tree.Contract("s3", ctx, digest_hex, ("c1", "c2"), "c2", "maximize", 4, 3, 10)
    root3 = tree.Candidate("root", digest_hex, None, prod)
    s_cap = tree.initialize(cap_contract, root3, root_receipts("s3", root3))
    s_cap = tree.add_candidate(
        s_cap, tree.Candidate("cand1", "b" * 64, "root", prod),
        expected_revision=s_cap.revision,
    )
    s_cap = tree.add_candidate(
        s_cap, tree.Candidate("cand2", "c" * 64, "root", prod),
        expected_revision=s_cap.revision,
    )
    j3 = (
        Job("cand2:c2", 30, "cand2", "c2"),
        Job("cand1:c2", 20, "cand1", "c2"),
        Job("cand2:c1", 10, "cand2", "c1"),
        Job("cand1:c1", 10, "cand1", "c1"),
    )
    assert len(menu(s_cap, j3, 100, bundled, snap)) == 4
    unbundled_actions = menu(s_cap, j3, 100, unbundled, snap)
    assert len(unbundled_actions) == 4
    assert unbundled_actions[0] == Action("accept")
    assert [a.jobs for a in unbundled_actions if a.kind == "verify"] == [
        ("cand1:c1",),
        ("cand2:c1",),
        ("cand1:c2",),
    ]
    assert menu(s_cap, j3, 100, replace(unbundled, max_plans=1), snap) == (Action("accept"),)


def test_forced_accept_run_records_forced_accept_stop_reason(runtime):
    from inferrsi.harness.manager.search.vats import Action

    _, _, _, _, root = runtime
    search = start_search_for_final(runtime, name="forced-accept", forced=True)
    record = search.run(forced_action=Action("accept").key)
    assert record["status"] == "complete"
    assert record["stop_reason"] == "forced_accept"
    assert record["selected"] == root.root_id
    assert len(record["trace"]) == 1
    assert record["trace"][0]["forced"] is True
