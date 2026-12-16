"""CPU checks for the shared resident path without importing a benchmark or CUDA."""

from contextlib import nullcontext
from threading import Event

import pytest

from inferrsi.harness.executor.gpu_queue import GPUQueue, serve_jobs
from inferrsi.harness.executor.variant_box import activate
from inferrsi.harness.manager.resident import ResidentStudy, paired_sweep
from inferrsi.harness.records.verified_results import VerifiedResults

DIGEST = "d" * 64
SCOPE = {"epoch": "a" * 32, "binding": "b" * 64}


def request(job, **options):
    return dict(SCOPE, sha256=DIGEST, job=job, **options)


def test_host_prepares_while_running_and_slots_return_on_cancel_and_failure():
    started, release = Event(), Event()
    order = []

    def first():
        started.set()
        assert release.wait(5)
        order.append("failed")
        raise ValueError("GPU job failed")

    with GPUQueue(capacity=2) as jobs:
        running = jobs.submit(first)
        try:
            assert started.wait(5)
            order.append("prepared")
            pending = jobs.submit(order.append, "cancelled")
            assert not jobs._slots.acquire(blocking=False)
            assert pending.cancel()
            assert jobs._slots.acquire(blocking=False)
            jobs._slots.release()
            last = jobs.submit(order.append, "last")
            assert not last.done()
        finally:
            release.set()
        with pytest.raises(ValueError, match="GPU job failed"):
            running.result(timeout=5)
    assert last.done() and order == ["prepared", "failed", "last"]
    with pytest.raises(RuntimeError):
        jobs.submit(int)
    assert all(jobs._slots.acquire(blocking=False) for _ in range(2))


@pytest.mark.parametrize("bad", [None, "epoch", "binding", "job"])
def test_service_admits_serial_snapshots_and_only_rank_zero_publishes(tmp_path, bad):
    names = [f"{i}-" + "c" * 32 for i in (1, 2)]
    for name in [*reversed(names), "." + names[0]]:
        (tmp_path / name).mkdir()
    messages, calls, replies = [], [], []

    def read(folder):
        data = request(folder.name)
        if bad:
            data.pop(bad)
        return data

    def publish(folder, response):
        assert response["events"][-1]["event"] == "resident_job"
        replies.append(folder.name)
        if replies == names:
            (tmp_path / "stop").touch()

    def run(rank):
        def broadcast(message, src):
            assert src == 0
            if rank == 0:
                messages.append(message[0])
            else:
                message[0] = messages.pop(0)

        def evaluate(folder, data):
            assert calls[-1] == ("validate", folder.name)
            calls.append(("run", data["job"]))
            return {"events": []}

        serve_jobs(tmp_path, rank=rank, idle=1, **SCOPE, broadcast=broadcast,
                   check_directory=lambda p: p.stat(), read_request=read,
                   validate=lambda p, _: calls.append(("validate", p.name)),
                   evaluate=evaluate, publish=publish)

    if bad:
        with pytest.raises(RuntimeError, match="stale"):
            run(0)
        assert not calls and not replies
        return
    run(0)
    assert messages == [*names, None]
    run(1)
    assert not messages and replies == names
    assert [name for stage, name in calls if stage == "run"] == names * 2


def test_reuse_is_bound_to_epoch_protocol_source_and_distinct_public_jobs():
    ledger = VerifiedResults(**SCOPE)
    req = request("first")
    with pytest.raises(ValueError):
        ledger.retain(req, [], dict(candidate_sha256=DIGEST))
    with pytest.raises(ValueError):
        ledger.retain(req, [{"event": "rollback"}], dict(candidate_sha256="a" * 64))
    ledger.retain(req, [{"event": "rollback"}], dict(candidate_sha256=DIGEST))
    assert ledger.lookup(dict(request("other"), sha256="a" * 64)) is None
    for bad in [req, request("second", final=True), dict(req, job="next", epoch="stale"),
                dict(req, job="next", binding="wrong"), {"job": "next", "sha256": DIGEST}]:
        with pytest.raises(ValueError):
            ledger.lookup(bad)
    with pytest.raises(ValueError):
        VerifiedResults(epoch="", binding=SCOPE["binding"])


def _study(size=2, other=True):
    return ResidentStudy(**SCOPE, activate=activate, rank=0, world_size=size,
                         gather=lambda restored: [restored, other])


def _run(study, req, value, *, digest=DIGEST):
    def screen(variant, emit):
        result = variant.check(lambda fn: fn())
        emit("probe", witness=variant.witness)
        return (None if result > 0 else "rejected"), [result]

    return study.run(req, check_state=lambda: None, load=lambda: nullcontext(lambda: value),
                     screen=screen, report=lambda rows: dict(candidate_sha256=digest, rows=rows))


def test_study_retains_detached_success_and_fresh_bypasses_both_reads_and_writes():
    study = _study()
    assert _run(study, request("bad"), 0)["reason"] == "rejected"
    assert _run(study, request("fresh", fresh=True), 1)["report"]["rows"] == [1]
    assert not len(study.results)
    first = _run(study, request("first"), 2)
    first["request"]["job"] = "edited"
    first["events"].clear()
    first["report"]["rows"].clear()
    forced = _run(study, request("independent", fresh=True), 3)
    assert forced["report"]["rows"] == [3] and "origin" not in forced
    reused = _run(study, request("hit"), 0)
    assert reused["events"] == [{"event": "result_reused", "origin": "first"}]
    assert reused["origin"]["events"][0]["witness"]["hit"] is True
    assert reused["origin"]["events"][-1] == {"event": "rollback", "ranks": [True, True]}
    assert reused["report"]["rows"] == [2]
    reused["origin"]["report"]["rows"].clear()
    assert _run(study, request("again"), 0)["report"]["rows"] == [2]


def test_bad_scope_or_incomplete_rollback_never_enters_reuse():
    with pytest.raises(ValueError):
        _study(size=0)
    study = _study(other=False)
    with pytest.raises(RuntimeError, match="restore"):
        _run(study, request("first"), 2)
    assert len(study.results) == 0
    for req in [request("job", fresh=1), request("job", fresh=True, final=True),
                dict(request("job", fresh=True), epoch="stale")]:
        with pytest.raises(ValueError):
            _run(study, req, 2)
    with pytest.raises(ValueError):
        _run(_study(), request("job", fresh=True), 2, digest="e" * 64)


@pytest.mark.parametrize("fail", [True, False])
def test_paired_sweep_balances_seeds_and_never_returns_partial_results(fail):
    warm, measured, events = [], [], []

    def measure(fn, n, seed):
        measured.append((fn, seed))
        return seed, 4 if fn == "A" else 2

    def compare(n, trial, a, b):
        assert a == b == 100 + n + trial
        return not (fail and n == 16), {"same": True}

    reason, rows = paired_sweep(
        "A", "B", sizes=[8, 16], pairs=2, seed=100,
        warmup=lambda fn, n, seed: warm.append((fn, seed)),
        measure=measure, compare=compare, emit=lambda event, **kw: events.append((event, kw)),
    )
    assert warm == [("A", 107), ("B", 107), ("A", 115), ("B", 115)]
    assert measured[:4] == [("A", 108), ("B", 108), ("B", 109), ("A", 109)]
    if fail:
        assert reason == "numerical_gate" and not rows and len(measured) == 6
        assert events[-1] == (reason, {"size": 16, "trial": 0})
    else:
        assert reason is None and len(measured) == 8
        assert [r["order"] for r in rows] == ["AB", "BA"] * 2
        assert [r["seed"] for r in rows] == [108, 109, 116, 117]
        assert all(r["baseline_ms"] == 4 and r["candidate_ms"] == 2 and r["same"] for r in rows)
        assert events == [("sweep_size", {"size": n, "pairs": 2}) for n in (8, 16)]


@pytest.mark.parametrize("overlap", [True, False])
def test_iteration_feedback_only_contains_settled_trials(overlap):
    from threading import Event

    from inferrsi.harness.manager.ab import iterate

    started, generated = Event(), Event()
    seen = []

    def propose(step, history):
        seen.append(history)
        if step == 2 and overlap:
            assert started.wait(5)
            generated.set()
        return step

    def evaluate(step, proposal):
        assert step == proposal
        if step == 1 and overlap:
            started.set()
            assert generated.wait(5)
        return step

    assert iterate(3, propose, evaluate, overlap=overlap) == [1, 2, 3]
    assert seen == [(), () if overlap else (1,), (1, 2)]
