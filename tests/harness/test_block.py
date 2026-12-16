"""Exercise worker-side block diagnostics without importing any device stack."""

import json

import pytest

from inferrsi.harness.evaluator.block import block_bench, fast_gate


def test_fast_gate_runs_only_needed_stages_on_every_rank():
    called = []

    def check(stage):
        called.append(stage)
        return True

    stages = [(s, lambda name=s: check(name)) for s in ("probe", "block", "sweep")]
    peer = iter([True, False])
    assert fast_gate(stages, gather=lambda ok: [ok, next(peer)], world_size=2) == "block"
    assert called == ["probe", "block"]
    called.clear()
    assert fast_gate(stages) is None
    assert called == ["probe", "block", "sweep"]
    assert fast_gate([("stop", lambda: False)]) == "stop"


@pytest.mark.parametrize(
    "stages",
    [
        [],
        [("", bool)],
        [("probe", True)],
        [("x", bool), ("x", bool)],
        [("x", lambda: 1)],
    ],
)
def test_bad_stage_never_admitted(stages):
    with pytest.raises(ValueError):
        fast_gate(stages)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"world_size": 0},
        {"world_size": True},
        {"world_size": 2},
        {"world_size": 2, "gather": lambda ok: [ok]},
        {"world_size": 2, "gather": lambda ok: [ok, 1]},
    ],
)
def test_bad_rank_group_never_admitted(kwargs):
    with pytest.raises(ValueError):
        fast_gate([("probe", lambda: True)], **kwargs)


class _Device:
    """Fake device events recording only work issued between the two stamps."""

    def __init__(self, times=(4.0, 1.0, 6.0, 2.0)):
        self.times = iter(times)
        self.active = False
        self.log = []

    def synchronize(self):
        assert not self.active
        self.log.append("sync")

    def Event(self, *, enable_timing):
        assert enable_timing
        device = self

        class Event:
            ready = False

            def record(self):
                device.active = not device.active
                device.log.append("start" if device.active else "stop")

            def synchronize(self):
                assert not device.active
                self.ready = True
                device.log.append("wait")

            def elapsed_time(self, end):
                assert end.ready
                return next(device.times)

        return Event()


def test_block_restores_and_checks_every_invocation_then_reduces_each_trial():
    device = _Device()
    seen = []
    remote = iter([2.0, 5.0, 3.0, 8.0])

    def prepare():
        assert not device.active
        seen.append([11])
        return (seen[-1],)

    def block(name, data):
        device.log.append(name)
        return data.pop()

    def check(output):
        assert not device.active
        device.log.append("check")
        return output == 11

    def gather(value):
        assert not device.active
        return [value, True if type(value) is bool else next(remote)]

    result = block_bench(
        lambda data: block("A", data),
        lambda data: block("B", data),
        prepare=prepare,
        check=check,
        device=device,
        warmups=2,
        pairs=2,
        barrier=lambda: device.log.append("barrier"),
        gather=gather,
        world_size=2,
    )
    assert result["ok"] and "score" not in result
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert len({id(x) for x in seen}) == 8
    assert device.log[:12] == ["A", "sync", "check", "B", "sync", "check"] * 2
    assert device.log[12:] == [
        item
        for side in "ABBA"
        for item in ("sync", "barrier", "sync", "start", side, "stop", "wait", "check")
    ]
    first, second = result["rows"]
    assert (first["trial"], first["order"], second["trial"], second["order"]) == (0, "AB", 1, "BA")
    assert first["baseline_rank_ms"] == [4.0, 2.0]
    assert first["candidate_rank_ms"] == [1.0, 5.0]
    assert second["baseline_rank_ms"] == [2.0, 8.0]
    assert second["candidate_rank_ms"] == [6.0, 3.0]
    assert result["baseline_ms"] == 6.0
    assert result["candidate_ms"] == 5.5


def _run(**options):
    args = dict(
        reference=lambda: 1,
        candidate=lambda: 1,
        prepare=tuple,
        check=lambda output: output == 1,
        device=_Device(),
    )
    return block_bench(**{**args, **options})


def test_block_reports_only_complete_pairs_on_late_invalid_output():
    outputs = iter((1, 1, 0))
    result = _run(candidate=lambda: next(outputs))
    assert not result["ok"]
    assert (result["phase"], result["trial"]) == ("timing", 1)
    assert len(result["rows"]) == 1
    assert result["baseline_ms"] is result["candidate_ms"] is None
    assert "score" not in result


def test_peer_rejects_candidate_during_warmup():
    device = _Device()
    peer = iter([True, False])
    result = _run(device=device, gather=lambda value: [value, next(peer)], world_size=2)
    assert not result["ok"] and result["phase"] == "warmup" and result["rows"] == []
    assert "start" not in device.log


def test_invalid_reference_cannot_fail_the_candidate():
    with pytest.raises(RuntimeError, match="reference"):
        _run(reference=lambda: 0)


def test_guard_detects_prohibited_input_writes():
    def corrupt(arg):
        arg.append(1)
        return 1

    result = _run(
        prepare=lambda: ([],),
        reference=lambda arg: 1,
        candidate=corrupt,
        guard=lambda args: tuple(args[0]),
    )
    assert not result["ok"] and result["phase"] == "warmup"


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf"), -1, True])
def test_invalid_peer_duration_cannot_hide_behind_slower_local_rank(bad):
    def gather(value):
        return [value, bad if type(value) is float else value]

    with pytest.raises(ValueError, match="device timing"):
        _run(gather=gather, world_size=2)


@pytest.mark.parametrize("kwargs", [{"warmups": 0}, {"warmups": True}, {"pairs": 3}, {"pairs": 0}])
def test_reject_unbalanced_sampling_before_work(kwargs):
    with pytest.raises(ValueError):
        _run(prepare=lambda: pytest.fail("no work scheduled"), **kwargs)
