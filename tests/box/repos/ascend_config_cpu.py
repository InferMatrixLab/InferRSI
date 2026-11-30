"""CPU transport for exercising the real Box group with either scheduler implementation."""

import sys
from dataclasses import replace
from pathlib import Path
from queue import Queue
from types import MethodType, SimpleNamespace
from uuid import uuid4

from inferrsi.box.group_protocol import GROUP_SCHEMA_VERSION, GroupCommand, Member
from inferrsi.box.kernel.swap import ManagedModule
from inferrsi.box.protocol import Identity, decode, encode, source_hash
from inferrsi.box.repos.vllm_ascend.config_group import ConfigBox, ConfigEndpoint
from inferrsi.box.repos.vllm_ascend.config_state import CoreConfigState, WorkerConfigState
from inferrsi.box.repos.vllm_ascend.group_engine import _config_enrollment, _CoreService, _CoreState
from inferrsi.box.repos.vllm_ascend.group_profile import WORKER_RESET_ITEMS

MEMBERS = {"core": "core", "worker-0": "worker", "worker-1": "worker"}


def expose_scheduler_output(admission):
    return admission


class CpuWorkerState:
    reset_items = WORKER_RESET_ITEMS

    def __init__(self, lab, rank):
        self.lab = lab
        self.rank = rank

    def snapshot(self):
        assert self.lab.paused
        return self.reset_items

    def reset(self):
        if self.rank == 1 and self.lab.fault == "apply-failed":
            self.lab.fault = None
            raise RuntimeError("controlled apply failure on worker rank 1")
        return self.snapshot()

    def restore(self, snapshot):
        assert snapshot == self.snapshot()


class CpuExecutor:
    is_failed = False
    kv_output_aggregator = ec_output_aggregator = None
    futures_queue = ()

    def __init__(self, lab):
        self.lab = lab

    def reset_encoder_cache(self):
        self.lab.reset_executor(self)

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        assert kwargs is None
        return self.lab.worker_rpc(method, timeout, args)


class CpuCore:
    batch_queue = mm_receiver_cache = None
    engines_running = False

    def __init__(self, lab, scheduler):
        self.lab = lab
        self.scheduler = scheduler
        self.vllm_config = SimpleNamespace(scheduler_config=scheduler.scheduler_config)
        self.model_executor = CpuExecutor(lab)
        self.input_queue = Queue()
        self.aborts_queue = Queue()
        self._deferred_inputs = []
        self.reset_prefix_calls = 0

    @property
    def reject_new_requests(self):
        return self.lab.paused

    def is_scheduler_paused(self):
        return self.lab.paused

    def is_running(self):
        return True

    def has_work(self):
        return self.scheduler.has_requests()

    def reset_prefix_cache(self):
        self.reset_prefix_calls += 1
        return self.lab.reset_prefix(self)

    def reset_encoder_cache(self):
        self.lab.native_resets += 1
        self.lab.reset_core(self)

    def collective_rpc(self, method, timeout, args):
        return self.model_executor.collective_rpc(method, timeout, args)


class CpuConfigLab:
    """Three independent endpoints with a deterministic, CPU-only transport."""

    def __init__(
        self,
        profile,
        build_scheduler,
        build_cache,
        observe,
        reset_core,
        reset_executor,
        reset_worker,
        reset_prefix,
        *,
        runner_reset=None,
        timeout=5,
    ):
        self.profile = SimpleNamespace(controlled_config=profile)
        self.build_scheduler = build_scheduler
        self.build_cache = build_cache
        self.observe = observe
        self.reset_core = reset_core
        self.reset_executor = reset_executor
        self.reset_worker = reset_worker
        self.reset_prefix = reset_prefix
        self.runner_reset = runner_reset
        self.timeout = timeout
        self.sources = {"fixture": source_hash(Path(__file__).read_text(encoding="utf-8"))}
        self.start_count = self.native_resets = self.resume_count = self.cleanup_count = 0
        self.paused = self.closed = False
        self.fault = None
        self.group_ids = (object(), object())

    def box(self):
        return ConfigBox(self, MEMBERS, timeout=self.timeout)

    def _endpoint(self, identity, key, rank, state, control):
        role = MEMBERS[key]
        registered = _config_enrollment(control, self.sources)

        def enroll():
            return Member(
                key,
                role,
                {
                    "process": 100 + self.start_count * 10 + rank,
                    "rank": rank,
                    "layout": f"cpu-rank-{rank}",
                    "reset_items": list(state.reset_items),
                    **registered,
                },
            )

        def observe(command, targets, output):
            return {
                "request_id": command.operation_id,
                "internal_id": f"{command.operation_id}-cpu",
                "completed": True,
                "output": expose_scheduler_output(output),
                "witnesses": {
                    name: {**binding.describe(), "calls": 1, "hit": True}
                    for name, binding in targets.items()
                },
            }

        module = ManagedModule(
            Path(__file__).parent,
            sys.modules[__name__],
            {
                "expose_scheduler_output": (),
            },
        )
        return ConfigEndpoint(
            identity, enroll, {__name__: module}, state, state.snapshot, observe, control=control
        )

    def start(self, deadline):
        self.start_count += 1
        self.paused = self.closed = False
        identity = Identity(uuid4().hex, "cpu-lease", "cpu-stage6", 0, uuid4().hex)
        profile = self.profile.controlled_config
        self.core = CpuCore(self, self.build_scheduler(profile))
        core_control = CoreConfigState(self.core, profile)
        core_endpoint = self._endpoint(identity, "core", -1, _CoreState(self.core), core_control)
        self.workers = []
        self.endpoints = {}
        self.rank_resets = [0, 0]
        for rank, key in enumerate(("worker-0", "worker-1")):
            cfg = self.core.scheduler.scheduler_config
            kv_connector, ec_connector = object(), object()
            runner = SimpleNamespace(
                scheduler_config=cfg,
                vllm_config=SimpleNamespace(scheduler_config=cfg),
                req_states=SimpleNamespace(
                    req_id_to_index={},
                    index_to_req_id={},
                    free_indices=list(range(profile.runner_slots)),
                ),
                input_buffers=object(),
                block_tables=object(),
                kv_cache_config=SimpleNamespace(num_blocks=128),
                kv_caches=[],
                encoder_cache=self.build_cache() if profile.encoder_cache_capacity else None,
                max_num_reqs=profile.runner_slots,
                kv_connector=kv_connector,
                ec_connector=ec_connector,
                aux_output_connector=None,
                pooling_runner=None,
                execute_model_state=None,
                model_state=SimpleNamespace(),
            )
            if runner.encoder_cache is not None:
                runner.model_state.encoder_runner = SimpleNamespace(
                    encoder_cache=runner.encoder_cache,
                    inputs_embeds=object(),
                    cudagraph_manager=None,
                )
            if self.runner_reset is not None:
                runner.reset_encoder_cache = MethodType(self.runner_reset, runner)
            worker = SimpleNamespace(model_runner=runner)
            control = WorkerConfigState(
                worker, profile, kv_connector, ec_connector, topology=lambda: self.group_ids
            )
            self.workers.append(worker)
            self.endpoints[key] = self._endpoint(
                identity, key, rank, CpuWorkerState(self, rank), control
            )
        self.service = object.__new__(_CoreService)
        self.service.core = self.core
        self.service.endpoint = core_endpoint
        self.service.cold = False
        self.service.graph = self.service.triton_profile = None
        self.service.witness = SimpleNamespace(command=None)
        self.service.control = core_control
        self.service.workers = {key: endpoint.member for key, endpoint in self.endpoints.items()}
        return identity, [core_endpoint.member, *self.service.workers.values()]

    def cleanup(self, deadline):
        self.cleanup_count += 1
        self.closed = self.fault != "unverified-cleanup"
        return self.closed

    def exchange(self, data, deadline, cancellation):
        command = GroupCommand.parse(data)
        if command.phase == "prepare":
            self.paused = True
        output = None
        if command.operation == "check":
            assert not self.paused and not self.closed
            output = self.observe(self.core.scheduler)
        return self.service.exchange(data, output)

    def worker_rpc(self, method, timeout, args):
        if method == "reset_encoder_cache":
            for rank, worker in enumerate(self.workers):
                if rank == 1 and self.fault == "partial-native-reset":
                    continue
                self.reset_worker(worker)
                self.rank_resets[rank] += 1
            return [None, None]
        command = GroupCommand.parse(args[0])
        if method == "inferrsi_box_config_before_encoder_reset":
            rows = [endpoint.before_native_reset(command) for endpoint in self.endpoints.values()]
            if self.fault == "missing-prewrite-rank":
                return rows[:1]
            if self.fault in {"wrong-prewrite-rank", "stale-prewrite-receipt"}:
                row = decode(rows[-1], schema_version=GROUP_SCHEMA_VERSION)
                if self.fault == "wrong-prewrite-rank":
                    row["member"]["proof"]["rank"] = 7
                else:
                    row["transaction_id"] = "previous-transaction"
                rows[-1] = encode(row)
            return rows
        assert method == "inferrsi_box_group_exchange"
        rows = [endpoint.handle(*args) for endpoint in self.endpoints.values()]
        if self.fault == "missing-commit-rank" and command.phase == "commit":
            return rows[:1]
        return rows

    def resume(self, command, cancellation):
        assert self.paused and not self.closed
        self.paused = False
        self.resume_count += 1


def populate_outputs(lab, key="cpu-cache-entry", output=None):
    manager = lab.core.scheduler.encoder_cache_manager
    manager.cached[key] = set()
    manager.freeable[key] = 4
    manager.num_free_slots -= 4
    for worker in lab.workers:
        worker.model_runner.encoder_cache.encoder_outputs[key] = output


def corrupt_layout(lab):
    endpoint = lab.endpoints["worker-1"]
    original = endpoint._enrollment
    endpoint._enrollment = lambda: replace(
        original(), proof={**original().proof, "layout": "different-layout"}
    )
