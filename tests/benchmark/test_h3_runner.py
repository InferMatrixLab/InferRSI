"""CPU checks of the real H3 queue and rank-local variant lifecycle."""

import json
import os
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from inferrsi.apps.workflows.benchmark_worker import _worker_tools
from inferrsi.harness.executor import gpu_queue
from tests.benchmark.engineering_task_support import load_task_module

TASK = "minimax-h3-dit-cuda"


@pytest.fixture
def runner():
    return load_task_module(TASK, "runner")


@pytest.fixture
def worker(monkeypatch, runner):
    # Import the real worker without importing any accelerator packages.
    torch = ModuleType("torch")
    torch.distributed = ModuleType("torch.distributed")
    torch.cuda = SimpleNamespace(synchronize=lambda: None, get_device_name=lambda: "fixture")
    torch.__version__ = "test"
    torch.version = SimpleNamespace(cuda="test")
    torch.equal = lambda a, b: a == b
    for name, module in {
        "runner": runner,
        "torch": torch,
        "torch.distributed": torch.distributed,
        "golden": SimpleNamespace(errors=lambda *_: {"rel_l2": 0.0}),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    module = load_task_module(TASK, "worker")
    monkeypatch.setattr(module, "gather", lambda value: [value, value])
    return module


@pytest.fixture
def settings(tmp_path):
    if not hasattr(os, "getuid"):
        pytest.skip("H3 queue requires POSIX ownership checks")
    out = tmp_path / "trial"
    out.mkdir()
    return SimpleNamespace(
        queue=tmp_path / "queue",
        out=out,
        omni=tmp_path / "checkout",
        model=tmp_path / "model",
        gpus="0,1",
        timeout=10,
        idle=5,
        profile=True,
    )


@pytest.fixture
def queued(settings, runner):
    settings.queue.mkdir(mode=0o700)
    runner.write(
        settings.queue / "ready.json", {"binding": runner.binding(settings), "epoch": "epoch"}
    )
    src = settings.out / "candidate.py"
    src.write_bytes(b"candidate")
    return settings, src


def test_source_manifest_rejects_edits_and_link_substitution(tmp_path, runner, monkeypatch):
    original = tmp_path / "file.py"
    original.write_bytes(b"trusted")
    monkeypatch.setattr(runner, "FROZEN", {original.name: runner.digest(original)})
    runner.verify_source(tmp_path)
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        runner.verify_source(tmp_path)
    if sys.platform != "win32":
        target = tmp_path / "copy.py"
        target.write_bytes(b"trusted")
        original.unlink()
        original.symlink_to(target)
        with pytest.raises(ValueError, match="changed"):
            runner.verify_source(tmp_path)


def _client(settings, candidate):
    return [
        "--mode",
        "resident",
        "--model",
        str(settings.model),
        "--omni",
        str(settings.omni),
        "--gpus",
        settings.gpus,
        "--queue",
        str(settings.queue),
        "--out",
        str(settings.out),
        "--candidate",
        str(candidate),
    ]


@pytest.mark.parametrize("flags", [["--final", "--seed", "123456"], ["--profile"], ["--seed", "4"]])
def test_resident_client_cannot_override_frozen_settings(runner, settings, flags):
    with pytest.raises(SystemExit):
        runner.main([*_client(settings, "unused"), *flags])
    assert not settings.queue.exists()


def test_static_rejection_never_queues_a_candidate(runner, settings, monkeypatch):
    candidate = settings.out.parent / "bad.py"
    candidate.write_bytes(b"not valid Python")
    lint = Mock(side_effect=SyntaxError("fixture"))
    monkeypatch.setitem(
        sys.modules, "omni_rsi_bench", SimpleNamespace(host=SimpleNamespace(lint=lint))
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(runner, "FROZEN", {})
    rc = runner.main(_client(settings, candidate))
    assert rc == 2 and lint.call_count == 1
    assert not settings.queue.exists()
    assert runner.read(settings.out / "rejection.json") == {
        "reason": "static_rejection",
        "candidate_sha256": runner.digest(candidate),
    }
    assert not (settings.out / "report.json").exists()


@pytest.mark.parametrize("field", ["model", "omni", "gpus"])
def test_mismatched_startup_binding_prevents_enqueue(runner, queued, field):
    args, src = queued
    setattr(args, field, "1,2" if field == "gpus" else args.out)
    with pytest.raises(ValueError, match="mismatch"):
        runner.submit(args, src)
    assert list(args.queue.iterdir()) == [args.queue / "ready.json"]


def test_refuses_shared_queue_and_ignores_staging_directories(worker, runner, queued):
    args, src = queued
    args.queue.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        runner.submit(args, src)
    args.queue.chmod(0o700)
    name = "123-" + "b" * 32
    (args.queue / ("." + name)).mkdir(mode=0o700)
    (args.queue / "unrelated").mkdir(mode=0o700)
    (args.queue / name).mkdir(mode=0o700)
    assert gpu_queue.next_job(args.queue, set(), 1, runner.private_queue) == name
    (args.queue / "stop").touch()
    assert gpu_queue.next_job(args.queue, set(), 1, runner.private_queue) is None


@pytest.mark.parametrize(
    "change", ["epoch", "job", "binding", "sha256", "snapshot", "report", "gone"]
)
def test_bad_reply_never_publishes_measurement(runner, queued, monkeypatch, change):
    args, src = queued

    def respond(_):
        (target,) = [p for p in args.queue.iterdir() if p.is_dir()]
        assert not target.name.startswith(".")
        req = runner.read(target / "request.json")
        assert req["job"] == target.name
        assert (target / "candidate.py").read_bytes() == src.read_bytes()
        if change == "gone":
            (args.queue / "ready.json").unlink()
            return
        report = {"candidate_sha256": req["sha256"]}
        if change == "snapshot":
            (target / "candidate.py").write_bytes(b"changed")
        elif change == "report":
            report["candidate_sha256"] = "wrong"
        else:
            req[change] = "stale"
        runner.write(target / "reply.json", {"request": req, "events": [], "report": report})

    monkeypatch.setattr(runner.time, "sleep", respond)
    with pytest.raises(TimeoutError if change == "gone" else ValueError):
        runner.submit(args, src)
    assert not (args.out / "report.json").exists()


def test_server_cleanup_after_failed_launch(runner, settings):
    def execute(cmd, log, timeout, *, env, cwd):
        assert env["CUDA_VISIBLE_DEVICES"] == settings.gpus
        assert cmd[cmd.index("--binding") + 1] == runner.binding(settings)
        assert "--profile" in cmd
        (settings.queue / "ready.json").touch()
        raise RuntimeError("fixture")

    host = SimpleNamespace(idle_pair=lambda *_: nullcontext(settings.gpus), execute=execute)
    with pytest.raises(RuntimeError, match="fixture"):
        runner.serve(settings, host)
    assert not (settings.queue / "ready.json").exists()


@pytest.fixture
def engine(worker, runner, settings):
    result = worker.Engine.__new__(worker.Engine)
    result.rank = 0
    result.tools = _worker_tools()
    result.diagnostic = None
    result.study = result.tools.study(
        epoch="epoch",
        binding=runner.binding(settings),
        activate=result.tools.activate,
        rank=0,
        gather=worker.gather,
        world_size=2,
    )
    result.backend = "fixture"
    result.layers = [SimpleNamespace(parameters=lambda: [])]
    result.guard = []
    result.probe = (SimpleNamespace(clone=lambda: 1),)
    result.probe_ref = result.gold = 1
    result.loader = SimpleNamespace(inputs=lambda n, seed: (1,))
    result.ref = lambda x, layer: x
    result.expected = {(1024, 0): 1, (1024, 1): 1}
    result.ev = SimpleNamespace(
        SIZES=[1024],
        REVISION="fixture",
        module=Mock(return_value=SimpleNamespace(block=lambda x, layer: x)),
        forward=lambda fn, inputs, layers: fn(*inputs, layers[0]),
        measure=lambda fn, inputs, layers: (fn(*inputs, layers[0]), 1.0),
        error=lambda ref, out: (abs(ref - out), 1.0),
        score=lambda rows, repeats: {"score": 1.0},
    )
    return result


def test_real_box_probe_rollback_and_reuse_preserve_job_binding(engine, runner, queued):
    args, src = queued
    request = dict(
        job="first", sha256=runner.digest(src), epoch="epoch", binding=runner.binding(args)
    )
    first = engine.evaluate(args.out, request)
    assert first["reason"] is None
    events = {row["event"]: row for row in first["events"]}
    assert events["block_gate"]["witnesses"][0]["hit"]
    assert events["rollback"]["ranks"] == [True, True]
    assert [r["order"] for r in first["report"]["rows"]] == ["AB", "BA"]
    second = engine.evaluate(args.out, dict(request, job="second"))
    assert second["request"]["job"] == "second"
    assert second["events"] == [{"event": "result_reused", "origin": "first"}]
    assert second["report"] == first["report"]
    assert engine.ev.module.call_count == 1
    src.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="binding"):
        engine.evaluate(args.out, request)


def test_fast_rejection_restores_dispatch_but_never_caches(engine, runner, queued):
    args, src = queued
    engine.ev.module.return_value.block = lambda *_: 0
    engine.ev.measure = Mock(side_effect=AssertionError("measured rejected candidate"))
    result = engine.evaluate(
        args.out,
        dict(job="reject", sha256=runner.digest(src), epoch="epoch", binding=runner.binding(args)),
    )
    assert result["reason"] == "block_gate"
    assert "report" not in result
    assert result["events"][-1] == {"event": "rollback", "ranks": [True, True]}
    assert not engine.study.results


def test_changed_reference_stops_measurement_before_caching(engine, runner, queued):
    args, src = queued
    engine.expected[1024, 0] = 99
    with pytest.raises(RuntimeError, match="reference changed"):
        engine.evaluate(
            args.out,
            dict(
                job="polluted",
                sha256=runner.digest(src),
                epoch="epoch",
                binding=runner.binding(args),
            ),
        )
    assert not engine.study.results


def test_successful_submit_preserves_stage_order_and_job_identity(
    runner, queued, monkeypatch, engine
):
    args, src = queued

    def respond(_):
        (folder,) = [x for x in args.queue.iterdir() if x.is_dir()]
        req = runner.read(folder / "request.json")
        response = engine.evaluate(folder, req)
        runner.write(folder / "reply.json", response)

    monkeypatch.setattr(runner.time, "sleep", respond)
    assert runner.submit(args, src) is None
    events = [json.loads(s) for s in (args.out / "trace.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["queued", "block_gate", "sweep_size", "rollback"]
    assert events[0]["epoch"] == "epoch"
    assert events[0]["sha256"] == runner.read(args.out / "report.json")["candidate_sha256"]
    assert events[0]["binding"] == runner.binding(args)


def test_full_gate_rejects_wrong_output_after_passing_probe(engine, runner, queued):
    args, src = queued
    engine.ev.measure = lambda fn, *_: (1 if fn is engine.ref else 0, 1.0)
    result = engine.evaluate(
        args.out,
        dict(job="reject", sha256=runner.digest(src), epoch="epoch", binding=runner.binding(args)),
    )
    assert result["reason"] == "numerical_gate"
    assert result["events"][-2] == {"event": "numerical_gate", "size": 1024, "trial": 0}
    assert result["events"][-1] == {"event": "rollback", "ranks": [True, True]}
    assert not engine.study.results and "report" not in result


@pytest.mark.parametrize("outcome", ["job", "timeout", "stop"])
def test_idle_heartbeats_bound_collective_waits(worker, queued, monkeypatch, outcome):
    args, _ = queued
    job = "123-" + "a" * 32
    sent = []
    now = 0

    def advance(seconds):
        nonlocal now
        now += seconds
        if now >= 7 and outcome == "job":
            (args.queue / job).mkdir(mode=0o700, exist_ok=True)
        if now >= 7 and outcome == "stop":
            (args.queue / "stop").touch()

    def broadcast(message, src):
        assert src == 0
        sent.append((now, message[0]))

    monkeypatch.setattr(gpu_queue, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    result = gpu_queue.wait_for_job(args.queue, set(), 12, 0, broadcast, worker.private_queue)
    assert result == (job if outcome == "job" else None)
    assert [item for _, item in sent] == [""] * (2 if outcome == "timeout" else 1) + [result]
    assert now == pytest.approx(12 if outcome == "timeout" else 7, abs=0.1)
    assert all(t - p <= 5.1 for (t, _), (p, _) in zip(sent, [(0, None)] + sent))

    def receive(message, src):
        message[0] = sent.pop(0)[1]

    assert gpu_queue.wait_for_job(None, set(), 12, 1, receive, worker.private_queue) == result
    assert not sent


def test_block_only_is_independent_and_never_reuses_a_full_score(engine, queued, runner):
    args, src = queued
    request = dict(
        job="first", sha256=runner.digest(src), epoch="epoch", binding=runner.binding(args)
    )
    engine.evaluate(args.out, request)
    engine.ev.measure = Mock(side_effect=AssertionError("full model measured during block replay"))
    engine.args = SimpleNamespace(block_layer=2)
    engine.diagnostic = True
    engine.diagnostics = lambda _: dict(layer=2, timing=dict(ok=True, baseline_ms=1.2))
    result = engine.evaluate(args.out, dict(request, job="block", block_only=True))
    assert result["diagnostic"]["layer"] == 2 and "report" not in result
    assert [e["event"] for e in result["events"]] == ["block_gate", "rollback"]
    assert len(engine.study.results) == 1
    engine.diagnostics = lambda _: dict(layer=2, timing=dict(ok=False))
    result = engine.evaluate(args.out, dict(request, job="invalid", block_only=True))
    assert result["reason"] == "block_validation"
    assert "report" not in result and len(engine.study.results) == 1


def test_client_retains_original_dispatch_for_offline_reuse(runner, queued, engine, monkeypatch):
    args, src = queued
    original_job = None

    def respond(_):
        nonlocal original_job
        (folder,) = [
            p for p in args.queue.iterdir() if p.is_dir() and not (p / "reply.json").exists()
        ]
        req = runner.read(folder / "request.json")
        if original_job is None:
            original_job = req["job"]
        runner.write(folder / "reply.json", engine.evaluate(folder, req))

    monkeypatch.setattr(runner.time, "sleep", respond)
    assert runner.submit(args, src) is None
    args.out = args.out.parent / "repeat"
    args.out.mkdir()
    assert runner.submit(args, src) is None
    proof = runner.read(args.out / "reuse-origin.json")
    assert proof["request"]["job"] == original_job
    assert proof["report"] == runner.read(args.out / "report.json")
    assert proof["events"][-1]["event"] == "rollback"
