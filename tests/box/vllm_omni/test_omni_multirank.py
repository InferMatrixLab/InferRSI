"""Multi-rank participant-set contract for the vLLM-Omni Box host."""

from __future__ import annotations

import os
import subprocess
from time import monotonic
from types import SimpleNamespace

import pytest

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_omni.host import DiffusionParticipants

pytestmark = pytest.mark.skipif(os.name != "posix", reason="process-group ownership needs POSIX")

MODEL = "MiniMaxAI/MiniMax-H3"
IDENTITY = {
    "instance_id": "instance-1",
    "lease_id": "lease-1",
    "participant": "diffusion",
    "generation": 0,
    "activation_id": "activation-0",
}


class _FakeEngine:
    def __init__(self, frames: dict, *, num_gpus: int):
        self.frames = frames
        self.od_config = SimpleNamespace(num_gpus=num_gpus, stage_id=0)

    def collective_rpc(self, method, *, timeout, args=(), kwargs=None, unique_reply_rank=None):
        return self.frames[(unique_reply_rank, method)]


def _raw(num_gpus: int) -> dict:
    return {
        "identity": dict(IDENTITY),
        "config": {"model": MODEL, "engine_args": {"num_gpus": num_gpus}},
        "deadline": monotonic() + 10,
    }


def _boot_frame(rank: int, pid: int, device: str) -> dict:
    return {
        "identity": dict(IDENTITY),
        "pid": pid,
        "stage_id": 0,
        "rank": rank,
        "device": device,
    }


@pytest.fixture
def sleepers():
    processes = [subprocess.Popen(["sleep", "60"]) for _ in range(2)]
    try:
        yield [process.pid for process in processes]
    finally:
        for process in processes:
            process.kill()
            process.wait()


def test_two_rank_stage_boots_every_rank(sleepers):
    engine = _FakeEngine(
        {
            (0, "box_boot"): _boot_frame(0, sleepers[0], "npu:0"),
            (1, "box_boot"): _boot_frame(1, sleepers[1], "npu:1"),
        },
        num_gpus=2,
    )
    participants = DiffusionParticipants(engine, _raw(2))
    assert participants.ranks == frozenset({0, 1})
    assert sorted(participants.boot) == [0, 1]
    assert {value["device"] for value in participants.boot.values()} == {"npu:0", "npu:1"}


def test_shared_device_is_refused(sleepers):
    engine = _FakeEngine(
        {
            (0, "box_boot"): _boot_frame(0, sleepers[0], "npu:0"),
            (1, "box_boot"): _boot_frame(1, sleepers[1], "npu:0"),
        },
        num_gpus=2,
    )
    with pytest.raises(BoxError) as exc_info:
        DiffusionParticipants(engine, _raw(2))
    assert exc_info.value.code == "in_doubt"
    assert "share one device" in str(exc_info.value)


def test_shared_pid_is_refused(sleepers):
    engine = _FakeEngine(
        {
            (0, "box_boot"): _boot_frame(0, sleepers[0], "npu:0"),
            (1, "box_boot"): _boot_frame(1, sleepers[0], "npu:1"),
        },
        num_gpus=2,
    )
    with pytest.raises(BoxError) as exc_info:
        DiffusionParticipants(engine, _raw(2))
    assert exc_info.value.code == "in_doubt"
    assert "share one PID" in str(exc_info.value)


def test_multi_rank_stage_cannot_host_a_worker_inline(sleepers):
    engine = _FakeEngine(
        {
            (0, "box_boot"): _boot_frame(0, os.getpid(), "npu:0"),
            (1, "box_boot"): _boot_frame(1, sleepers[0], "npu:1"),
        },
        num_gpus=2,
    )
    with pytest.raises(BoxError) as exc_info:
        DiffusionParticipants(engine, _raw(2))
    assert exc_info.value.code == "in_doubt"
    assert "cannot host a worker in the engine process" in str(exc_info.value)


def test_single_rank_stage_may_host_its_worker_inline():
    engine = _FakeEngine(
        {(0, "box_boot"): _boot_frame(0, os.getpid(), "npu:0")},
        num_gpus=1,
    )
    participants = DiffusionParticipants(engine, _raw(1))
    assert participants.ranks == frozenset({0})
    assert participants.boot[0]["device"] == "npu:0"


def test_zero_world_size_is_refused():
    with pytest.raises(BoxError) as exc_info:
        DiffusionParticipants(_FakeEngine({}, num_gpus=1), _raw(0))
    assert exc_info.value.code == "restart_required"
    assert "not a positive world size" in str(exc_info.value)


def test_engine_topology_mismatch_is_refused():
    with pytest.raises(BoxError) as exc_info:
        DiffusionParticipants(_FakeEngine({}, num_gpus=4), _raw(2))
    assert exc_info.value.code == "restart_required"
    assert "engine num_gpus 4" in str(exc_info.value)


def test_wait_engine_idle_synchronizes_every_rank(sleepers, tmp_path):
    from inferrsi.box.repos.vllm_omni.host import DiffusionEngineHost

    synced_ranks: list[int] = []

    class _SyncEngine(_FakeEngine):
        def collective_rpc(self, method, *, timeout, args=(), kwargs=None, unique_reply_rank=None):
            if method == "synchronize_device":
                synced_ranks.append(unique_reply_rank)
                return None
            return super().collective_rpc(
                method,
                timeout=timeout,
                args=args,
                kwargs=kwargs,
                unique_reply_rank=unique_reply_rank,
            )

    engine = _SyncEngine(
        {
            (0, "box_boot"): _boot_frame(0, sleepers[0], "npu:0"),
            (1, "box_boot"): _boot_frame(1, sleepers[1], "npu:1"),
        },
        num_gpus=2,
    )
    host = DiffusionEngineHost(engine, tmp_path / "box.sock")
    host.participants = DiffusionParticipants(engine, _raw(2))
    host._wait_engine_idle(monotonic() + 10)
    assert synced_ranks == [0, 1]
