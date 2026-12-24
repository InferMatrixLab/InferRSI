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


def _boot_frame(rank: int, pid: int, device: str, *, hsdp_groups: list[int] | None = None) -> dict:
    return {
        "identity": dict(IDENTITY),
        "pid": pid,
        "stage_id": 0,
        "rank": rank,
        "device": device,
        "hsdp_groups": hsdp_groups,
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


def test_boot_must_report_its_own_hsdp_group_identity(sleepers):
    """A worker that omits the field is refused: the receipt would have nothing to bind."""
    frame = _boot_frame(0, sleepers[0], "npu:0")
    del frame["hsdp_groups"]
    engine = _FakeEngine({(0, "box_boot"): frame}, num_gpus=1)
    with pytest.raises(BoxError) as exc_info:
        DiffusionParticipants(engine, _raw(1))
    assert exc_info.value.code == "in_doubt"
    assert "HSDP group identity" in str(exc_info.value)


def test_boot_must_report_a_well_formed_hsdp_group_identity(sleepers):
    engine = _FakeEngine(
        {(0, "box_boot"): _boot_frame(0, sleepers[0], "npu:0", hsdp_groups=[0])},
        num_gpus=1,
    )
    with pytest.raises(BoxError) as exc_info:
        DiffusionParticipants(engine, _raw(1))
    assert "malformed HSDP group identity" in str(exc_info.value)


def test_participant_evidence_carries_each_rank_hsdp_groups(sleepers):
    engine = _FakeEngine(
        {
            (0, "box_boot"): _boot_frame(0, sleepers[0], "npu:0", hsdp_groups=[0, 0]),
            (1, "box_boot"): _boot_frame(1, sleepers[1], "npu:1", hsdp_groups=[0, 1]),
        },
        num_gpus=2,
    )
    participants = DiffusionParticipants(engine, _raw(2))
    frames = {
        f"stage0/rank{rank}": {
            "stage_id": 0,
            "rank": rank,
            "pid": sleepers[rank],
            "role": "worker",
            "device": f"npu:{rank}",
            "operation_id": "op-1",
            "transaction_id": "tx-1",
            "identity": dict(IDENTITY),
            "error": None,
            "phase": "finish",
        }
        for rank in (0, 1)
    }
    evidence = participants._evidence(frames, {})
    assert evidence["stage0/rank0"]["hsdp_groups"] == [0, 0]
    assert evidence["stage0/rank1"]["hsdp_groups"] == [0, 1]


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


def test_wait_engine_idle_synchronizes_every_rank_once(sleepers, tmp_path):
    """Verify _wait_engine_idle executes synchronize_device once per rank under
    the pinned vLLM-Omni 06a28821 collective_rpc contract
    (multiproc_executor.py:799-826, diffusion_worker.py:2108-2126).
    """
    from inferrsi.box.repos.vllm_omni.host import DiffusionEngineHost

    executions = {0: 0, 1: 0}

    class _SyncEngine(_FakeEngine):
        def collective_rpc(
            self,
            method,
            *,
            timeout,
            args=(),
            kwargs=None,
            unique_reply_rank=None,
            exec_all_ranks=False,
        ):
            if method == "synchronize_device":
                # Mirror MultiprocDiffusionExecutor.collective_rpc & DiffusionWorker._execute_rpc
                execute_all = unique_reply_rank is None or exec_all_ranks
                targets = sorted(executions) if execute_all else [unique_reply_rank]
                for rank in targets:
                    executions[rank] += 1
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
    synced = host._wait_engine_idle(monotonic() + 10)
    assert synced == [0, 1]
    assert executions == {0: 1, 1: 1}
