"""Box controller and native wiring checks against controlled CPU participants."""

import sys
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import pytest
from ascend_config_cpu import CpuConfigLab, corrupt_layout, populate_outputs

from inferrsi.box.protocol import BoxError, source_hash
from inferrsi.box.repos.vllm_ascend import SCHEDULER_SETTING, ConfigProfile, SchedulerConfigPatch
from inferrsi.box.repos.vllm_ascend.config_state import NativeMethods


def wrapper(function):
    @wraps(function)
    def call(owner):
        return function(owner)

    return call


class DirectFixture:
    def run(self):
        return 1


class WrappedFixture:
    @wrapper
    def run(self):
        return 1


class OtherReceiver(DirectFixture):
    def run(self):
        return 2


def test_native_methods_prove_source_body_and_receiver():
    file = Path(__file__).resolve()
    module = sys.modules[__name__]
    pins = {__name__: source_hash(file.read_text(encoding="utf-8"))}
    native = NativeMethods(DirectFixture(), module, ("DirectFixture.run",), file.parent, pins)
    native.verify()
    assert native.owner.run() == 1

    with pytest.raises(BoxError, match="loaded code differs from source definition"):
        NativeMethods(WrappedFixture(), module, ("WrappedFixture.run",), file.parent, pins)
    with pytest.raises(BoxError, match="receiver differs from enrollment"):
        NativeMethods(OtherReceiver(), module, ("DirectFixture.run",), file.parent, pins)
    with pytest.raises(BoxError, match="source differs from boot enrollment"):
        NativeMethods(DirectFixture(), module, ("DirectFixture.run",), file.parent, {})


class Scheduler:
    def __init__(self, profile):
        self.scheduler_config = SimpleNamespace(
            max_num_seqs=profile.runner_slots,
            max_num_active_seqs=profile.initial_active_reqs,
            async_scheduling=False,
        )
        self.max_num_running_reqs = profile.runner_slots
        self.max_num_active_reqs = profile.initial_active_reqs
        self.is_encoder_decoder = False
        self.connector = self.ec_connector = self.aux_output_connector = None
        self.num_waiting_for_streaming_input = 0
        self.kv_cache_manager = SimpleNamespace(block_pool=SimpleNamespace(num_gpu_blocks=128))
        capacity = profile.encoder_cache_capacity or 0
        self.encoder_cache_manager = SimpleNamespace(
            cache_size=capacity,
            num_free_slots=capacity,
            num_freeable_slots=capacity,
            cached={},
            freeable={},
            request_cached_ids={},
            request_hash_refs={},
            freed=[],
        )
        self.requests = {}
        self.running = []
        self.waiting = []
        self.kv_holding_waiting = []
        self.async_kv_waiting = []
        self.deferred_waiting = set()
        self.finished_req_ids = set()
        self.finished_recving_kv_req_ids = set()
        self.failed_recving_kv_req_ids = set()
        self.reset_preempted_req_ids = set()

    def has_requests(self):
        return bool(self.requests)


def reset_core(core):
    cache = core.scheduler.encoder_cache_manager
    cache.cached.clear()
    cache.freeable.clear()
    cache.num_free_slots = cache.num_freeable_slots = cache.cache_size
    core.model_executor.reset_encoder_cache()


def reset_executor(executor):
    executor.collective_rpc("reset_encoder_cache")


def reset_worker(worker):
    worker.model_runner.encoder_cache.encoder_outputs.clear()


@pytest.fixture
def lab_factory():
    boxes = []

    def build(profile=ConfigProfile(8, 3, 16)):
        lab = CpuConfigLab(
            profile,
            Scheduler,
            lambda: SimpleNamespace(encoder_outputs={}, mm_features={}),
            lambda scheduler: list(range(min(6, scheduler.max_num_active_reqs))),
            reset_core,
            reset_executor,
            reset_worker,
            lambda core: True,
        )
        box = lab.box()
        boxes.append(box)
        return lab, box

    yield build
    for box in boxes:
        box.close()


def patch_for(box, old, new, *, key=SCHEDULER_SETTING, patch_id="scheduler-cap"):
    return SchedulerConfigPatch(patch_id, key, box.identity, old, new)


def check(box, expected):
    proof = box.check("admission")
    assert proof["code"] == "ok", proof
    assert proof["details"]["output"] == list(range(expected))
    assert box.accept_evidence(proof)
    return proof


def test_config_and_encoder_reset_use_all_five_operations(lab_factory):
    lab, box = lab_factory()
    core = lab.core
    before = box.source(SCHEDULER_SETTING)
    assert before["details"]["effective_value"] == 3
    assert before["details"]["source_hashes"] == lab.sources
    assert len(before["details"]["participants"]) == 3
    parent = check(box, 3)
    scheduler_cache = core.scheduler.encoder_cache_manager
    worker_caches = [worker.model_runner.encoder_cache for worker in lab.workers]
    worker_slots = [worker.model_runner.req_states for worker in lab.workers]

    populate_outputs(lab)
    patch = patch_for(box, 3, 1)
    installed = box.install(patch, operation_id="install")
    assert installed["code"] == "ok", installed
    assert installed == box.install(patch, operation_id="install")
    assert lab.native_resets == 1 and lab.rank_resets == [1, 1]
    assert not box.accept_evidence(parent)
    hot = check(box, 1)
    assert not box.isolated
    cold_lab, cold = lab_factory(ConfigProfile(8, 1, 16))
    assert cold_lab.core is not core
    assert check(cold, 1)["details"]["output"] == hot["details"]["output"]

    populate_outputs(lab, "rebuilt")
    reset = box.reset("encoder_cache")
    assert reset["code"] == "ok", reset
    assert reset["details"]["patch_stack"] == ["scheduler-cap"]
    assert lab.native_resets == 2 and lab.rank_resets == [2, 2]
    assert not box.accept_evidence(hot)
    assert box.source(SCHEDULER_SETTING)["details"]["effective_value"] == 1

    populate_outputs(lab, "late-rebuild")
    removed = box.uninstall()
    assert removed["code"] == "ok", removed
    assert removed["details"]["patch_stack"] == []
    assert lab.native_resets == 3 and lab.rank_resets == [3, 3]
    assert core.reset_prefix_calls == 3
    assert box.source(SCHEDULER_SETTING)["details"]["effective_value"] == 3
    assert check(box, 3)["details"]["output"] == parent["details"]["output"]
    assert core.scheduler.encoder_cache_manager is scheduler_cache
    assert scheduler_cache.cache_size == scheduler_cache.num_free_slots == 16
    assert not scheduler_cache.cached
    for worker, slots, cache in zip(lab.workers, worker_slots, worker_caches, strict=True):
        assert worker.model_runner.max_num_reqs == 8
        assert worker.model_runner.req_states is slots
        assert worker.model_runner.encoder_cache is cache
        assert not cache.encoder_outputs
    assert box.install(patch)["code"] == "stale_instance"
    assert box.close() and lab.closed and lab.cleanup_count == 1


@pytest.mark.parametrize("value", [False, 0, -1, 9, 1.0, "1", [1]])
def test_strict_positive_integer_bound_rejects_before_drain(lab_factory, value):
    lab, box = lab_factory()
    assert box.install(patch_for(box, 3, value))["code"] == "invalid_request"
    assert not box.isolated and not lab.paused and not lab.native_resets


def test_stale_old_value_unregistered_config_and_request_data(lab_factory):
    lab, box = lab_factory()
    populate_outputs(lab)
    old_identity = box.identity
    assert box.install(patch_for(box, 2, 1))["code"] == "base_mismatch"
    assert box.install(patch_for(box, 2, 2))["code"] == "base_mismatch"
    assert box.install(patch_for(box, 3, 3))["code"] == "no_change"
    for key in ["ParallelConfig.tensor_parallel_size", "EncoderCache.mm_features"]:
        assert box.install(patch_for(box, 3, 1, key=key))["code"] == "restart_required"
    assert box.reset("topology")["code"] == "invalid_request"
    assert box.identity == old_identity
    assert not lab.native_resets and not lab.paused
    assert lab.core.scheduler.encoder_cache_manager.cached
    assert all(worker.model_runner.encoder_cache.encoder_outputs for worker in lab.workers)


def test_uninstall_restores_a_prior_value_through_the_stack(lab_factory):
    lab, box = lab_factory()
    assert box.install(patch_for(box, 3, 1, patch_id="one"))["code"] == "ok"
    assert box.install(patch_for(box, 1, 8, patch_id="max"))["code"] == "ok"
    assert box.uninstall("missing")["code"] == "unknown_patch"
    assert box.uninstall("one")["code"] == "ok"
    assert box.source(SCHEDULER_SETTING)["details"]["effective_value"] == 3
    assert box.uninstall()["code"] == "unknown_patch"
    assert lab.native_resets == 3


@pytest.mark.parametrize(
    "fault",
    [
        "live-request",
        "streaming",
        "unknown-core-connector",
        "worker-reference",
        "unknown-worker-connector",
        "topology",
        "layout",
        "encoder-graph",
        "out-of-band-config",
    ],
)
def test_unproven_dependency_or_live_state_blocks_before_native_reset(lab_factory, fault):
    lab, box = lab_factory()
    populate_outputs(lab)
    scheduler = lab.core.scheduler
    worker = lab.workers[1].model_runner
    if fault == "live-request":
        scheduler.requests["still-live"] = object()
    elif fault == "streaming":
        scheduler.num_waiting_for_streaming_input = 1
    elif fault == "unknown-core-connector":
        scheduler.ec_connector = object()
    elif fault == "worker-reference":
        worker.encoder_cache.mm_features["still-live"] = []
    elif fault == "unknown-worker-connector":
        worker.ec_connector = object()
    elif fault == "topology":
        lab.group_ids = (lab.group_ids[0], object())
    elif fault == "layout":
        corrupt_layout(lab)
    elif fault == "encoder-graph":
        worker.model_state.encoder_runner.cudagraph_manager = object()
    else:
        scheduler.max_num_active_reqs = 2
    receipt = box.reset("encoder_cache")
    assert receipt["code"] == "in_doubt", receipt
    assert box.isolated and lab.paused and not lab.resume_count
    assert lab.native_resets == 0 and lab.rank_resets == [0, 0]
    assert scheduler.encoder_cache_manager.cached
    assert worker.encoder_cache.encoder_outputs


@pytest.mark.parametrize(
    "fault", ["missing-prewrite-rank", "wrong-prewrite-rank", "stale-prewrite-receipt"]
)
def test_untrusted_rank_evidence_never_reaches_native_reset(lab_factory, fault):
    lab, box = lab_factory()
    populate_outputs(lab)
    lab.fault = fault
    result = box.reset("encoder_cache")
    assert result["code"] == "in_doubt"
    assert box.isolated and lab.paused and not lab.resume_count
    assert not lab.native_resets and lab.rank_resets == [0, 0]
    assert lab.core.scheduler.encoder_cache_manager.cached


@pytest.mark.parametrize("fault", ["partial-native-reset", "missing-commit-rank"])
def test_partial_reset_or_commit_never_reopens_admission(lab_factory, fault):
    lab, box = lab_factory()
    populate_outputs(lab)
    lab.fault = fault
    previous = box.identity
    result = box.reset("encoder_cache")
    assert result["code"] == "in_doubt"
    assert box.isolated and lab.paused and not lab.resume_count
    assert box.check("admission")["code"] == "in_doubt"
    assert not lab.core.scheduler.encoder_cache_manager.cached
    assert lab.rank_resets == ([1, 0] if fault == "partial-native-reset" else [1, 1])
    assert box.identity == previous

    lab.fault = "unverified-cleanup"
    assert box.reset("respawn")["code"] == "in_doubt"
    assert lab.start_count == 1
    lab.fault = None
    assert box.reset("respawn")["code"] == "ok"
    assert box.identity.instance_id != previous.instance_id
    assert check(box, 3)


def test_partial_config_apply_rolls_back_with_fresh_clean_caches(lab_factory):
    lab, box = lab_factory()
    populate_outputs(lab)
    lab.fault = "apply-failed"
    previous = box.identity
    receipt = box.install(patch_for(box, 3, 1))
    assert receipt["code"] == "rolled_back", receipt
    assert receipt["identity"]["activation_id"] != previous.activation_id
    assert lab.native_resets == 2 and lab.rank_resets == [2, 2]
    assert lab.resume_count == 1 and not lab.paused
    assert not lab.core.scheduler.encoder_cache_manager.cached
    assert all(not worker.model_runner.encoder_cache.encoder_outputs for worker in lab.workers)
    assert check(box, 3)


def test_config_only_scope_keeps_the_group_prefix_reset(lab_factory):
    lab, box = lab_factory(ConfigProfile(8, 3))
    assert box.reset("encoder_cache")["code"] == "restart_required"
    assert box.reset()["code"] == "ok"
    assert box.install(patch_for(box, 3, 1))["code"] == "ok"
    assert lab.native_resets == 0 and lab.core.reset_prefix_calls == 2
    assert check(box, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"runner_slots": 1},
        {"runner_slots": True},
        {"initial_active_reqs": True},
        {"initial_active_reqs": 9},
        {"encoder_cache_capacity": 0},
    ],
)
def test_boot_profile_requires_independent_positive_bounds(kwargs):
    with pytest.raises(BoxError):
        ConfigProfile(**({"runner_slots": 8, "initial_active_reqs": 3} | kwargs))
