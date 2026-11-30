"""Worker-local ownership, release, capture and replay for the enrolled HY4 graph."""

from dataclasses import replace
from functools import wraps
from types import SimpleNamespace
from uuid import uuid4
from weakref import ref

from ...protocol import BoxError, fields
from .aclgraph_profile import BUCKET, CANDIDATES, MOE_PATH, MOE_WITNESS
from .group_witness import external_id, matches_request

REPLAY_NOT_PROVEN = "request did not prove the enrolled native graph replay"


class NativeGraph:
    def __init__(self, worker, api):
        self.worker = worker
        self.api = api
        self.runner = runner = worker.model_runner
        self.manager = manager = runner.cudagraph_manager
        self.model_state = runner.model_state
        self.graph_params = api.graph_params()
        self.model = worker.get_model()
        if type(manager) is not api.manager or type(self.model) is not api.model:
            raise BoxError("restart_required", "worker does not own a HY4 target graph manager")
        try:
            self.layer = self.model.get_submodule(MOE_PATH)
        except AttributeError as exc:
            raise BoxError("restart_required", "HY4 MoE path does not resolve") from exc
        self.generation = 0
        self.pool = self.graph_id = self.graph_ref = None
        self.startup_pool = manager.pool
        self.used_pools = set()
        self.recorded = False
        self.capture_visits = self.capture_launches = self.python_launches = 0
        self.capture_active = False
        self.observation = self.request_ids = self.transition = None
        self.decode_step = False
        self.step_replays = 0
        self.candidate = None
        self.descriptor = self._scope()
        if manager.graphs or manager._graphs_captured:
            raise BoxError(
                "restart_required", "HY4 target graph was captured before private ownership"
            )

        with api.npu.device(worker.device):
            self.marker = api.zeros((), device=worker.device, dtype=api.int32)
            self.candidate_marker = api.zeros((), device=worker.device, dtype=api.int32)
        self._hook = self.layer.register_forward_hook(self._record_capture)
        execute = runner.execute_model
        gather = runner.gather_batch_req_state

        @wraps(gather)
        def observe_batch(scheduler_output, dummy_run):
            batch, uniform = gather(scheduler_output, dummy_run)
            active = self.observation
            if active is not None and not dummy_run:
                if (
                    batch is None
                    or len(batch.req_ids) != 1
                    or tuple(batch.req_ids) != self.request_ids
                    or not matches_request(active.command, batch.req_ids[0])
                ):
                    active.invalid = True
                elif not batch.has_prefill:
                    self.decode_step = True
                    active.decode_steps += 1
                    if not (
                        uniform == 1
                        and batch.num_tokens == 1
                        and batch.num_scheduled_tokens[0] == 1
                    ):
                        active.invalid = True
            return batch, uniform

        @wraps(execute)
        def observe_execution(scheduler_output, *args, **kwargs):
            if self.observation is None:
                return execute(scheduler_output, *args, **kwargs)
            self.request_ids = tuple(scheduler_output.num_scheduled_tokens)
            self.decode_step = False
            self.step_replays = 0
            try:
                return execute(scheduler_output, *args, **kwargs)
            finally:
                if self.decode_step and self.step_replays != 1:
                    self.observation.invalid = True
                self.request_ids = None
                self.decode_step = False

        self.execute = runner.execute_model = observe_execution
        self.gather = runner.gather_batch_req_state = observe_batch
        self.capture_model = runner.capture_model

    def _scope(self):
        api, runner, manager = self.api, self.runner, self.manager
        model_state = runner.model_state
        encoder = getattr(model_state, "encoder_runner", None)
        params = api.graph_params()
        captured = manager._capture_descs
        candidates = captured.get(api.full, ())
        if (
            self.worker.model_runner is not runner
            or runner.cudagraph_manager is not manager
            or type(manager) is not api.manager
            or model_state is not self.model_state
            or type(model_state) is not api.model_state
            or self.worker.get_model() is not self.model
            or type(self.model) is not api.model
            or self.model.get_submodule(MOE_PATH) is not self.layer
            or type(self.layer) is not api.moe
            or manager.model_runner is not runner
            or manager.cudagraph_mode is not api.full_decode
            or list(manager.capture_sizes) != [1]
            or set(captured) != {api.full}
            or len(candidates) != 1
            or manager.breakable_cg_runner is not None
            or manager.use_breakable_cg
            or manager.ubatch_runner is not None
            or manager.varlen_decode
            or runner.speculator is not None
            or runner.adaptive_verification is not None
            or runner.pcp_manager is not None
            or runner.use_aux_hidden_state_outputs
            or (encoder is not None and encoder.has_cudagraph())
            or getattr(model_state.capture_inner_cudagraphs, "__func__", None) is not api.inner_stub
            or any(api.graph_wrapper_registries)
            or api.has_compiled_submodule(self.model)
            or api.draft_params() is not None
            or api.draft_prefill_params() is not None
            or params is None
            or params is not self.graph_params
            or set(vars(params)) != {"events", "workspaces", "handles", "attn_params"}
            or any(set(mapping) != {1} for mapping in vars(params).values())
        ):
            raise BoxError("restart_required", "HY4 graph domain is unknown or shared")
        desc = candidates[0]
        if (
            desc.cg_mode is not api.full
            or [desc.num_reqs, desc.num_tokens] != BUCKET
            or desc.uniform_token_count != 1
            or desc.max_query_len is not None
            or desc.num_active_loras != 0
            or desc.num_ubatches != 1
        ):
            raise BoxError("restart_required", "HY4 graph has an unregistered decode descriptor")
        return desc

    def synchronize(self):
        with self.api.npu.device(self.worker.device):
            if self.api.npu.current_device() != self.worker.device.index:
                raise BoxError("in_doubt", "graph worker lost its enrolled NPU context")
            self.worker.synchronize_device()
            if self.api.npu.is_current_stream_capturing():
                raise BoxError("in_doubt", "ACLGraph capture is still active on the worker stream")

    def _record_capture(self, _layer, _args, _output):
        if self.capture_active and self.api.npu.is_current_stream_capturing():
            self.capture_visits += 1
            self.marker.fill_(self.generation)
        elif self.observation is not None and self.decode_step:
            self.observation.eager_decode_forwards += 1

    def candidate_forward(self, candidate, output):
        if not self.capture_active:
            if self.observation is not None and self.decode_step:
                self.python_launches += 1
            return output
        self.python_launches += 1
        if self.api.npu.is_current_stream_capturing():
            self.capture_launches += 1
        self.candidate_marker.fill_(CANDIDATES[candidate])
        if candidate == "clone":
            return output.clone()
        return output.contiguous().clone()

    def _empty(self):
        return not self.manager.graphs and not self.manager._graphs_captured

    def _fresh_pool(self):
        pool = self.api.npu.graph_pool_handle()
        if (
            not isinstance(pool, tuple)
            or len(pool) != 2
            or any(type(item) is not int or item < 0 for item in pool)
            or pool == self.startup_pool
            or pool == self.manager.pool
            or pool in self.used_pools
        ):
            raise BoxError("in_doubt", "allocator did not provide a fresh private ACLGraph pool")
        self.used_pools.add(pool)
        self.pool = self.manager.pool = pool

    def startup(self, candidate=None):
        with self.api.npu.device(self.worker.device):
            self._fresh_pool()
            return self._capture(candidate)

    def inventory(self):
        self._verify_owner()
        graph = self.manager.graphs.get(self.descriptor)
        if (
            not self.recorded
            or not self.manager._graphs_captured
            or set(self.manager.graphs) != {self.descriptor}
            or self.manager.dispatch(1, 1, 1, 0) != self.descriptor
            or self.graph_ref is None
            or self.graph_ref() is not graph
            or getattr(graph, "replay", None) is not self.replay
            or graph.pool() != self.pool
            or self.manager.pool != self.pool
        ):
            raise BoxError("in_doubt", "live decode graph differs from the owned graph generation")
        return {
            "bucket": list(BUCKET),
            "mode": "FULL",
            "pool": list(self.pool),
            "graph_id": self.graph_id,
            "generation": self.generation,
            "capture_visits": self.capture_visits,
            "capture_candidate_launches": self.capture_launches,
            "candidate": self.candidate,
        }

    def _verify_owner(self):
        if (
            self._scope() != self.descriptor
            or self.runner.execute_model is not self.execute
            or self.runner.gather_batch_req_state is not self.gather
            or self.runner.capture_model != self.capture_model
        ):
            raise BoxError("in_doubt", "worker lost the registered graph execution path")

    def release(self, command):
        self._verify_owner()
        self.synchronize()
        if self.observation is not None or self.capture_active:
            raise BoxError("in_doubt", "graph worker is still executing")
        if self.recorded:
            self.inventory()
            old = self.graph_ref
            params = self.api.graph_params()
            with self.api.npu.device(self.worker.device):
                self.api.cleanup.clear_attention_workspaces(params)
                self.api.cleanup.reset_graph_params(params)
                self.manager.release_graphs()
            if old() is not None:
                raise BoxError("in_doubt", "the released ACLGraph still has another owner")
        elif command.phase != "rollback" or self.transition is None:
            raise BoxError("in_doubt", "worker cannot prove the prior ACLGraph release")
        if not self._empty():
            raise BoxError("in_doubt", "target ACLGraph release did not complete")
        self.recorded = False
        self.graph_ref = self.graph_id = None
        with self.api.npu.device(self.worker.device):
            self._fresh_pool()
        self.transition = command

    def capture(self, command, candidate, *, before_publish=None):
        if command != self.transition or not self._empty() or self.recorded:
            raise BoxError("in_doubt", "capture lacks a verified target release")
        with self.api.npu.device(self.worker.device):
            self._capture(candidate, before_publish=before_publish)
        return self.inventory()

    def _capture(self, candidate, *, before_publish=None):
        self._verify_owner()
        self.generation += 1
        self.capture_visits = self.capture_launches = 0
        self.capture_active = True
        try:
            with self.api.current_config(self.worker.vllm_config):
                result = self.capture_model()
        finally:
            self.capture_active = False
        self.synchronize()
        graph = self.manager.graphs.get(self.descriptor)
        if (
            type(graph) is not self.api.graph
            or graph.pool() != self.pool
            or graph.capture_token is not None
            or self.capture_visits != 1
            or self.capture_launches != (0 if candidate is None else 1)
        ):
            raise BoxError("in_doubt", "native capture did not prove the enrolled HY4 forward")
        if before_publish is not None:
            before_publish()
        self.graph_ref = ref(graph)
        self.graph_id = uuid4().hex
        self.candidate = candidate
        graph_ref = self.graph_ref
        replay = type(graph).replay

        def observe_replay():
            owned = graph_ref()
            if owned is None or graph_ref is not self.graph_ref:
                raise BoxError("in_doubt", "native replay used an old HY4 graph")
            result = replay(owned)
            active = self.observation
            if active is not None:
                if not self.decode_step or self.request_ids is None or len(self.request_ids) != 1:
                    active.invalid = True
                else:
                    request_id = self.request_ids[0]
                    if not matches_request(active.command, request_id):
                        active.invalid = True
                    else:
                        self.step_replays += 1
                        active.calls[request_id] = active.calls.get(request_id, 0) + 1
            return result

        self.replay = graph.replay = observe_replay
        self.recorded = True
        self.inventory()
        return result

    def arm(self, command, targets):
        if self.observation is not None:
            raise BoxError("in_doubt", "graph replay observation already armed")
        inventory = self.inventory()
        with self.api.npu.device(self.worker.device):
            self.synchronize()
            self.marker.zero_()
            self.candidate_marker.zero_()
            self.synchronize()
            if self.marker.item() != 0 or self.candidate_marker.item() != 0:
                raise BoxError("in_doubt", "device replay markers could not be cleared")
        self.observation = SimpleNamespace(
            command=command,
            inventory=inventory,
            bindings={name: binding.describe() for name, binding in targets.items()},
            launches=self.python_launches,
            calls={},
            decode_steps=0,
            eager_decode_forwards=0,
            invalid=False,
        )
        return {"request_id": command.operation_id, "external_id": external_id(command)}

    def finish(self, command, targets, output):
        active, self.observation = self.observation, None
        self.synchronize()
        output = fields(
            output, {"external_id", "internal_id", "token_ids", "text", "weight_versions"}
        )
        request_id = output["internal_id"]
        launches = self.python_launches - active.launches if active is not None else None
        proved = self.inventory()
        with self.api.npu.device(self.worker.device):
            stamp, candidate = self.marker.item(), self.candidate_marker.item()
        if (
            active is None
            or replace(active.command, phase=command.phase) != command
            or active.invalid
            or active.inventory != proved
            or active.bindings != {name: binding.describe() for name, binding in targets.items()}
            or output["external_id"] != external_id(command)
            or not matches_request(command, request_id)
            or not isinstance(output["text"], str)
            or not isinstance(output["token_ids"], list)
            or len(output["token_ids"]) != 2
            or any(type(token) is not int or token < 0 for token in output["token_ids"])
            or active.calls != {request_id: 1}
            or active.decode_steps != 1
            or active.eager_decode_forwards != 0
            or stamp != self.generation
            or candidate != CANDIDATES.get(self.candidate, 0)
            or launches != 0
        ):
            raise BoxError("in_doubt", REPLAY_NOT_PROVEN)
        calls = active.calls[request_id]
        return {
            "request_id": command.operation_id,
            "internal_id": request_id,
            "output": output,
            "completed": True,
            "witnesses": {
                MOE_WITNESS: {**active.bindings[MOE_WITNESS], "hit": True, "calls": calls}
            },
            "graph": {
                **proved,
                "native_replays": calls,
                "decode_steps": active.decode_steps,
                "eager_decode_forwards": active.eager_decode_forwards,
                "device_marker": stamp,
                "candidate_marker": candidate,
                "candidate_python_launches": launches,
            },
        }


def register_startup_capture(worker, *, trace=None, select=None):
    """Reserve owner-local pool and markers before the normal MRV2 capture."""
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.config import CUDAGraphMode, set_current_vllm_config
    from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule
    from vllm.v1.worker.gpu.model_states.interface import ModelState
    from vllm_ascend.compilation import acl_graph
    from vllm_ascend.compilation.updatable_graph import UpdatableGraph
    from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager
    from vllm_ascend.models.hy_v4_flash.aclgraph import FlashAclGraphManager
    from vllm_ascend.models.hy_v4_flash.model_state import FlashModelState
    from vllm_ascend.models.hy_v4_flash.moe import AscendFlashMoE
    from vllm_ascend.models.hy_v4_flash.vl_model import HYV4FlashVLForConditionalGeneration

    api = SimpleNamespace(
        npu=torch.npu,
        zeros=torch.zeros,
        current_config=set_current_vllm_config,
        int32=torch.int32,
        manager=FlashAclGraphManager,
        model_state=FlashModelState,
        model=HYV4FlashVLForConditionalGeneration,
        moe=AscendFlashMoE,
        graph=UpdatableGraph,
        full=CUDAGraphMode.FULL,
        eager=CUDAGraphMode.NONE,
        full_decode=CUDAGraphMode.FULL_DECODE_ONLY,
        graph_params=acl_graph.get_graph_params,
        graph_wrapper_registries=(
            acl_graph._acl_graph_wrappers,
            CUDAGraphWrapper._all_instances,
            BreakableCUDAGraphWrapper._all_instances,
        ),
        has_compiled_submodule=has_compiled_submodule,
        draft_params=acl_graph.get_draft_graph_params,
        draft_prefill_params=acl_graph.get_draft_graph_prefill_params,
        inner_stub=ModelState.capture_inner_cudagraphs,
        cleanup=AclGraphSleepWakeupManager,
    )
    _install_startup_capture(worker, api, trace=trace, select=select)


def _install_startup_capture(worker, api, *, trace=None, select=None):
    if trace is not None and select is not None:
        raise BoxError("restart_required", "HY4 capture has conflicting startup owners")
    runner = worker.model_runner
    original = runner.capture_model

    @wraps(original)
    def first_capture(*, profile_only=False):
        if profile_only:
            return original(profile_only=True)
        if "capture_model" in vars(runner):
            del runner.capture_model
        graph = NativeGraph(worker, api)
        worker.inferrsi_box_aclgraph = graph
        if select is not None:
            return graph.startup(select(graph))
        if trace is not None:
            with trace(graph):
                return graph.startup()
        return graph.startup()

    if "capture_model" in vars(runner):
        raise BoxError("restart_required", "MRV2 capture entry is already overridden")
    runner.capture_model = first_capture
