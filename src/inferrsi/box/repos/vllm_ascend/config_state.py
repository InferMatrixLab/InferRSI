"""Runtime ownership and reset proofs for the enrolled scheduler and encoder caches."""

from inspect import getattr_static
from pathlib import Path
from types import MethodType

from ...kernel.swap import ManagedModule
from ...protocol import BoxError, source_hash
from .config_profile import SCHEDULER_SETTING


class NativeMethods:
    """Prove fixed source, direct class definitions and their active receivers."""

    def __init__(self, owner, module, targets, root, sources):
        root = Path(root).resolve()
        path = root.joinpath(*module.__name__.split(".")).with_suffix(".py").resolve()
        self.owner = owner
        self.proof = ManagedModule(root, module, dict.fromkeys(targets, ()))
        if self.proof.path != path or source_hash(self.proof.base_source) != sources.get(
            module.__name__
        ):
            raise BoxError("binding_mismatch", "native config source differs from boot enrollment")
        self.verify()

    def verify(self):
        self.proof.verify()
        for target, binding in self.proof.bindings.items():
            name = target.rsplit(".", 1)[1]
            method = getattr(self.owner, name, None)
            if (
                getattr_static(self.owner, name, None) is not binding.function
                or not isinstance(method, MethodType)
                or method.__self__ is not self.owner
                or method.__func__ is not binding.function
            ):
                raise BoxError("binding_mismatch", "native config receiver differs from enrollment")


def _prove_identity(actual, expected):
    if any(current is not original for current, original in zip(actual, expected, strict=True)):
        raise BoxError("in_doubt", "enrolled config owner or allocated state changed")


class CoreConfigState:
    def __init__(self, core, profile, methods=()):
        self.core = core
        self.profile = profile
        self.methods = methods
        self.owners = self._owners()
        self.kv_blocks = core.scheduler.kv_cache_manager.block_pool.num_gpu_blocks

    @classmethod
    def native(cls, core, profile, sources):
        from vllm.v1.core import encoder_cache_manager
        from vllm.v1.core.sched import scheduler as scheduling
        from vllm.v1.engine import core as engine_core
        from vllm.v1.executor import abstract, multiproc_executor

        scheduler, executor = core.scheduler, core.model_executor
        manager = scheduler.encoder_cache_manager
        if (
            type(scheduler) is not scheduling.Scheduler
            or type(executor) is not multiproc_executor.MultiprocExecutor
            or type(manager) is not encoder_cache_manager.EncoderCacheManager
        ):
            raise BoxError("restart_required", "unregistered scheduler, executor or cache manager")
        methods = (
            (scheduler, scheduling, ("Scheduler.schedule", "Scheduler.reset_encoder_cache")),
            (manager, encoder_cache_manager, ("EncoderCacheManager.reset",)),
            (core, engine_core, ("EngineCore.reset_encoder_cache",)),
            (executor, abstract, ("Executor.reset_encoder_cache",)),
            (executor, multiproc_executor, ("MultiprocExecutor.collective_rpc",)),
        )
        return cls(
            core,
            profile.controlled_config,
            tuple(
                NativeMethods(owner, module, targets, profile.vllm_root, sources)
                for owner, module, targets in methods
            ),
        )

    def _owners(self):
        scheduler = self.core.scheduler
        return (
            scheduler,
            scheduler.scheduler_config,
            scheduler.encoder_cache_manager,
            scheduler.kv_cache_manager,
            scheduler.kv_cache_manager.block_pool,
            self.core.model_executor,
        )

    def view(self, *, quiescent=False):
        for method in self.methods:
            method.verify()
        _prove_identity(self._owners(), self.owners)
        core, scheduler = self.core, self.core.scheduler
        manager = scheduler.encoder_cache_manager
        self.profile.validate_scheduler_config(scheduler.scheduler_config)
        capacity = self.profile.encoder_cache_capacity
        if (
            core.vllm_config.scheduler_config is not scheduler.scheduler_config
            or scheduler.max_num_running_reqs != self.profile.runner_slots
            or core.batch_queue is not None
            or core.mm_receiver_cache is not None
            or core.model_executor.is_failed
            or core.model_executor.kv_output_aggregator is not None
            or core.model_executor.ec_output_aggregator is not None
            or scheduler.kv_cache_manager.block_pool.num_gpu_blocks != self.kv_blocks
            or scheduler.connector is not None
            or scheduler.ec_connector is not None
            or scheduler.aux_output_connector is not None
            or scheduler.is_encoder_decoder
            or manager.cache_size != (capacity or 0)
        ):
            raise BoxError("in_doubt", "unregistered EngineCore dependency or allocation")
        cap = scheduler.max_num_active_reqs
        self.profile.validate_value(cap)
        requests = len(scheduler.requests)
        references = (
            len(manager.request_cached_ids)
            + len(manager.request_hash_refs)
            + sum(map(len, manager.cached.values()))
        )
        if quiescent and (
            requests
            or references
            or scheduler.running
            or scheduler.waiting
            or scheduler.kv_holding_waiting
            or scheduler.async_kv_waiting
            or scheduler.deferred_waiting
            or scheduler.num_waiting_for_streaming_input
            or scheduler.finished_req_ids
            or scheduler.finished_recving_kv_req_ids
            or scheduler.failed_recving_kv_req_ids
            or scheduler.reset_preempted_req_ids
            or manager.freed
            or core._deferred_inputs
            or core.model_executor.futures_queue
            or not core.input_queue.empty()
            or not core.aborts_queue.empty()
        ):
            raise BoxError("in_doubt", "EngineCore still owns request or connector data")
        return {
            "key": SCHEDULER_SETTING,
            "effective_value": cap,
            "runner_slots": scheduler.max_num_running_reqs,
            "boot_value": scheduler.scheduler_config.max_num_active_seqs,
            "kv_blocks": self.kv_blocks,
            "encoder_cache": {
                "capacity": manager.cache_size,
                "entries": len(manager.cached),
                "free_slots": manager.num_free_slots,
                "reclaimable_slots": manager.num_freeable_slots,
                "request_references": references,
            },
            "request_count": requests,
        }

    def change(self, allowed, target):
        current = self.view(quiescent=True)["effective_value"]
        if current not in allowed:
            raise BoxError("in_doubt", "live scheduler value changed since preparation")
        if current != target:
            self.core.scheduler.max_num_active_reqs = target

    def clean(self, view):
        cache = view["encoder_cache"]
        return (
            not cache["entries"]
            and not cache["request_references"]
            and cache["free_slots"] == cache["reclaimable_slots"] == cache["capacity"]
            and not self.core.scheduler.encoder_cache_manager.freeable
        )


class WorkerConfigState:
    def __init__(self, worker, profile, kv_connector, ec_connector, methods=(), topology=tuple):
        self.worker = worker
        self.profile = profile
        self.kv_connector = kv_connector
        self.ec_connector = ec_connector
        self.topology = topology
        self.methods = methods
        self.owners = self._owners()
        self.kv_blocks = worker.model_runner.kv_cache_config.num_blocks

    @classmethod
    def native(cls, worker, profile, sources):
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_pp_group,
            get_tp_group,
            get_world_group,
        )
        from vllm.v1.worker.gpu import model_runner
        from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR
        from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
        from vllm.v1.worker.gpu.mm import encoder_cache
        from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
        from vllm_ascend.worker import worker as ascend_worker

        runner = worker.model_runner
        cache = runner.encoder_cache
        enabled = profile.controlled_config.encoder_cache_capacity is not None
        encoder = getattr(runner.model_state, "encoder_runner", None)
        if (
            enabled
            and (
                type(cache) is not encoder_cache.EncoderCache or type(encoder) is not EncoderRunner
            )
        ) or (not enabled and (cache is not None or encoder is not None)):
            raise BoxError("restart_required", "worker encoder cache is outside its enrollment")
        methods = [
            NativeMethods(
                worker,
                ascend_worker,
                ("NPUWorker.reset_encoder_cache",),
                profile.ascend_root,
                sources,
            ),
            NativeMethods(
                runner,
                model_runner,
                ("GPUModelRunner.reset_encoder_cache",),
                profile.vllm_root,
                sources,
            ),
        ]
        if enabled:
            methods.append(
                NativeMethods(
                    cache,
                    encoder_cache,
                    ("EncoderCache.reset_encoder_cache",),
                    profile.vllm_root,
                    sources,
                )
            )

        def topology():
            groups = get_world_group(), get_tp_group(), get_pp_group(), get_dp_group()
            return (*groups, *(group.device_group for group in groups))

        return cls(
            worker,
            profile.controlled_config,
            NO_OP_KV_CONNECTOR,
            NO_OP_EC_CONNECTOR,
            methods,
            topology,
        )

    def _owners(self):
        runner = self.worker.model_runner
        encoder = getattr(runner.model_state, "encoder_runner", None)
        return (
            runner,
            runner.model_state,
            encoder,
            getattr(encoder, "inputs_embeds", None),
            runner.scheduler_config,
            runner.req_states,
            runner.input_buffers,
            runner.block_tables,
            runner.kv_cache_config,
            runner.kv_caches,
            runner.encoder_cache,
            *self.topology(),
        )

    def view(self, *, quiescent=False):
        for method in self.methods:
            method.verify()
        _prove_identity(self._owners(), self.owners)
        runner = self.worker.model_runner
        self.profile.validate_scheduler_config(runner.scheduler_config)
        cache = runner.encoder_cache
        encoder = getattr(runner.model_state, "encoder_runner", None)
        if (
            runner.max_num_reqs != self.profile.runner_slots
            or runner.vllm_config.scheduler_config is not runner.scheduler_config
            or runner.kv_cache_config.num_blocks != self.kv_blocks
            or runner.kv_connector is not self.kv_connector
            or runner.ec_connector is not self.ec_connector
            or runner.aux_output_connector is not None
            or runner.pooling_runner is not None
            or getattr(getattr(runner, "cudagraph_manager", None), "graphs", None)
            or getattr(encoder, "cudagraph_manager", None) is not None
            or (cache is None) != (self.profile.encoder_cache_capacity is None)
            or (cache is None) != (encoder is None)
            or (encoder is not None and encoder.encoder_cache is not cache)
        ):
            raise BoxError("in_doubt", "worker has an unregistered connector, graph or allocation")
        states = runner.req_states
        requests = len(states.req_id_to_index)
        refs = len(cache.mm_features) if cache is not None else 0
        if quiescent and (
            requests
            or states.index_to_req_id
            or refs
            or getattr(encoder, "encoder_timing_registry", None)
            or runner.execute_model_state is not None
            or len(states.free_indices) != runner.max_num_reqs
            or set(states.free_indices) != set(range(runner.max_num_reqs))
        ):
            raise BoxError("in_doubt", "worker still owns request state or encoder inputs")
        return {
            "key": SCHEDULER_SETTING,
            "effective_value": None,
            "runner_slots": runner.max_num_reqs,
            "boot_value": runner.scheduler_config.max_num_active_seqs,
            "kv_blocks": self.kv_blocks,
            "encoder_cache": {
                "present": cache is not None,
                "entries": len(cache.encoder_outputs) if cache is not None else 0,
                "request_references": refs,
            },
            "request_count": requests,
        }

    def change(self, allowed, target):
        # Only the Core owner can write the active scheduler value.
        self.view(quiescent=True)

    @staticmethod
    def clean(view):
        cache = view["encoder_cache"]
        return not cache["entries"] and not cache["request_references"]
