"""Replay Stage 6 on the pinned engine image without launching a device or weights."""

import argparse
import json
import os
import platform
import sys
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from ascend_config_cpu import CpuConfigLab

from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.repos.vllm_ascend import SCHEDULER_SETTING, ConfigProfile, SchedulerConfigPatch


def replay(model):
    # Use only the local model config and bind tiny synthetic caches to CPU.
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from tests.v1.core import utils as fixture
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.executor.abstract import Executor
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.request import RequestStatus
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm_ascend.worker.worker import NPUWorker

    # Verify the imported bodies against their source on the target Python
    # without constructing a native EngineCore, executor, or accelerator worker.
    methods = (
        Scheduler.schedule,
        Scheduler.reset_encoder_cache,
        EngineCore.reset_encoder_cache,
        Executor.reset_encoder_cache,
        MultiprocExecutor.collective_rpc,
        NPUWorker.reset_encoder_cache,
        GPUModelRunner.reset_encoder_cache,
        EncoderCache.reset_encoder_cache,
        EncoderCacheManager.reset,
    )
    native_sources = {}
    for method in methods:
        module = sys.modules[method.__module__]
        source_path = Path(module.__file__).resolve()
        root = source_path.parents[method.__module__.count(".")]
        proof = ManagedModule(root, module, {method.__qualname__: ()})
        proof.verify()
        native_sources[method.__qualname__] = sha256(proof.path.read_bytes()).hexdigest()

    fixture.VllmConfig = partial(VllmConfig, device_config=DeviceConfig("cpu"))

    def build(profile):
        scheduler = fixture.create_scheduler(
            model=str(model),
            skip_tokenizer_init=True,
            max_num_seqs=profile.runner_slots,
            max_num_active_seqs=profile.initial_active_reqs,
            max_num_batched_tokens=128,
            max_model_len=128,
            num_blocks=128,
            async_scheduling=False,
            use_v2_model_runner=True,
        )
        assert type(scheduler) is Scheduler
        # The local text-only reference does not initialize an encoder. Supply
        # the actual native manager so its methods can be exercised separately.
        if profile.encoder_cache_capacity is not None:
            scheduler.encoder_cache_manager = EncoderCacheManager(profile.encoder_cache_capacity)
        return scheduler

    def observe(scheduler):
        assert not scheduler.has_requests()
        requests = fixture.create_requests(num_requests=6, num_tokens=10, max_tokens=2)
        for request in requests:
            scheduler.add_request(request)
        output = scheduler.schedule()
        result = {
            "admitted": [request.req_id for request in output.scheduled_new_reqs],
            "running": len(scheduler.running),
            "waiting": len(scheduler.waiting),
            "tokens_scheduled": output.total_num_scheduled_tokens,
            "runner_slots": scheduler.max_num_running_reqs,
        }
        for request in requests:
            scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        for _ in range(3):
            if not scheduler.has_requests():
                break
            scheduler.schedule()
        assert not scheduler.has_requests()
        return result

    def build_lab(start, *, encoder=True):
        return CpuConfigLab(
            ConfigProfile(8, start, 16 if encoder else None),
            build,
            EncoderCache,
            observe,
            EngineCore.reset_encoder_cache,
            Executor.reset_encoder_cache,
            NPUWorker.reset_encoder_cache,
            EngineCore.reset_prefix_cache,
            runner_reset=GPUModelRunner.reset_encoder_cache,
            timeout=120,
        )

    def seed(lab, *, release=True):
        (request,) = fixture.create_requests(
            num_requests=1,
            mm_hashes_list=[["owned-encoder-output"]],
            mm_positions=[[PlaceholderRange(offset=2, length=4)]],
        )
        manager = lab.core.scheduler.encoder_cache_manager
        manager.allocate(request, 0)
        if release:
            manager.free(request)
        for worker in lab.workers:
            cache = worker.model_runner.encoder_cache
            cache.encoder_outputs["owned-encoder-output"] = torch.ones((4, 2), device="cpu")

    def patch(box, old, value, *, key=SCHEDULER_SETTING):
        return SchedulerConfigPatch("active-cap", key, box.identity, old, value)

    def check(box):
        receipt = box.check("admission")
        assert receipt["code"] == "ok", receipt
        assert box.accept_evidence(receipt)
        return receipt["details"]["output"]

    def contents(lab):
        scheduler = lab.core.scheduler
        manager = scheduler.encoder_cache_manager
        return {
            "capacity": manager.cache_size,
            "free_slots": manager.num_free_slots,
            "scheduler_outputs": len(manager.cached),
            "rank_outputs": [
                len(worker.model_runner.encoder_cache.encoder_outputs) for worker in lab.workers
            ],
        }

    lab = build_lab(3)
    hot = lab.box()
    cold_lab = build_lab(1)
    cold = cold_lab.box()
    try:
        assert hot.source(SCHEDULER_SETTING)["details"]["effective_value"] == 3
        baseline = check(hot)
        seed(lab)
        before = contents(lab)
        assert before == {
            "capacity": 16,
            "free_slots": 12,
            "scheduler_outputs": 1,
            "rank_outputs": [1, 1],
        }
        assert hot.install(patch(hot, 2, 1))["code"] == "base_mismatch"
        assert hot.install(patch(hot, 3, True))["code"] == "invalid_request"
        assert hot.install(patch(hot, 3, 9))["code"] == "invalid_request"
        for key in ("ParallelConfig.tensor_parallel_size", "EncoderCache.mm_features"):
            assert hot.install(patch(hot, 3, 1, key=key))["code"] == "restart_required"
        assert lab.native_resets == 0 and contents(lab) == before
        assert hot.install(patch(hot, 3, 1))["code"] == "ok"
        candidate = check(hot)
        independent = check(cold)
        assert candidate == independent
        assert candidate["admitted"] == ["0"]
        assert baseline["admitted"] == ["0", "1", "2"]
        assert lab.core.scheduler is not cold_lab.core.scheduler

        scheduler = lab.core.scheduler
        manager = scheduler.encoder_cache_manager
        caches = [worker.model_runner.encoder_cache for worker in lab.workers]
        slots = [worker.model_runner.req_states for worker in lab.workers]
        seed(lab)
        reset = hot.reset("encoder_cache")
        assert reset["code"] == "ok", reset
        after = contents(lab)
        assert after == {
            "capacity": 16,
            "free_slots": 16,
            "scheduler_outputs": 0,
            "rank_outputs": [0, 0],
        }
        assert hot.source(SCHEDULER_SETTING)["details"]["effective_value"] == 1
        seed(lab)
        assert hot.uninstall()["code"] == "ok"
        restored = check(hot)
        assert restored == baseline
        assert contents(lab) == after
        assert lab.core.scheduler is scheduler and scheduler.encoder_cache_manager is manager
        assert scheduler.max_num_running_reqs == 8
        for worker, cache, state in zip(lab.workers, caches, slots, strict=True):
            assert worker.model_runner.encoder_cache is cache
            assert worker.model_runner.req_states is state
        assert lab.native_resets == 3 and lab.rank_resets == [3, 3]
        assert lab.core.reset_prefix_calls == 3
    finally:
        assert hot.close() and cold.close()

    faults = {}
    for fault in (
        "live-request",
        "live-encoder-reference",
        "unknown-connector",
        "missing-prewrite-rank",
        "stale-prewrite-receipt",
        "partial-native-reset",
        "apply-failed",
    ):
        fault_lab = build_lab(3)
        box = fault_lab.box()
        try:
            seed(fault_lab, release=fault != "live-encoder-reference")
            fault_lab.fault = fault
            if fault == "live-request":
                (request,) = fixture.create_requests(num_requests=1, num_tokens=10, max_tokens=2)
                fault_lab.core.scheduler.add_request(request)
            elif fault == "unknown-connector":
                fault_lab.core.scheduler.ec_connector = object()
            result = box.install(patch(box, 3, 1))
            if fault == "apply-failed":
                assert result["code"] == "rolled_back", result
                assert check(box) == baseline and fault_lab.native_resets == 2
                assert contents(fault_lab) == after
            else:
                assert result["code"] == "in_doubt", result
                assert box.isolated and fault_lab.paused and not fault_lab.resume_count
                if fault != "partial-native-reset":
                    assert fault_lab.native_resets == 0
                    assert contents(fault_lab) == before
                else:
                    assert fault_lab.native_resets == 1 and fault_lab.rank_resets == [1, 0]
            faults[fault] = {
                "code": result["code"],
                "native_resets": fault_lab.native_resets,
                "rank_resets": fault_lab.rank_resets,
            }
        finally:
            assert box.close() and fault_lab.closed

    return {
        "python": platform.python_version(),
        "versions": {
            package: version(package) for package in ("vllm", "vllm-ascend", "torch", "torch-npu")
        },
        "native_sources": native_sources,
        "scheduler": {
            "baseline": baseline,
            "hot": candidate,
            "independent": independent,
            "restored": restored,
        },
        "encoder_cache": {"before": before, "after": after, "rank_resets": lab.rank_resets},
        "faults": faults,
        "transport": "controlled CPU participants",
        "model_config_only": True,
        "engine_process_launched": False,
        "device_launched": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-config", type=Path, required=True, help="Local model config folder"
    )
    args = parser.parse_args()
    if not (args.model_config / "config.json").is_file():
        parser.error("--model-config must be a local directory with config.json")
    print(json.dumps(replay(args.model_config.resolve()), sort_keys=True))
