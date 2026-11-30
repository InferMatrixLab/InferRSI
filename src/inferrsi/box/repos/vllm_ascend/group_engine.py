"""The private EngineCore utility and its native NPUWorker delegates."""

import os
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from ...group_endpoint import GroupEndpoint
from ...group_protocol import GROUP_SCHEMA_VERSION, GroupCommand, Member
from ...kernel.swap import ManagedModule
from ...protocol import BoxError, Identity, decode, encode, fields, source_hash
from .group_profile import (
    CORE_MODULE,
    CORE_RESET_ITEMS,
    CORE_TARGET,
    WORKER_MODULE,
    WORKER_RESET_ITEMS,
    WORKER_TARGET,
    GroupProfile,
)
from .group_witness import GroupWitness, request_ids_from_core, request_ids_from_worker

OPT_IN = "INFERRSI_BOX_ASCEND_GROUP"
UTILITY = "inferrsi_box_ascend_group_utility"
WORKER_EXTENSION = f"{__name__}.AscendGroupWorkerExtension"


def _managed(root, module, target, owner, expected):
    bound = getattr(owner, target.rsplit(".", 1)[1])
    managed = ManagedModule(Path(root), module, {target: ()})
    if (
        getattr(bound, "__self__", None) is not owner
        or getattr(bound, "__func__", None) is not managed.bindings[target].function
        or source_hash(managed.base_source) != expected
    ):
        raise BoxError("binding_mismatch", "actual process binding differs from the fixed source")
    return {module.__name__: managed}


def _versioned(**value):
    return encode({"schema_version": GROUP_SCHEMA_VERSION, **value})


def _read_boot(data):
    value = decode(data, schema_version=GROUP_SCHEMA_VERSION)
    fields(value, {"schema_version", "identity", "profile", "sources"})
    identity = Identity.parse(value["identity"])
    if identity.generation != 0 or os.environ.get(OPT_IN) != identity.instance_id:
        raise BoxError("stale_instance", "group startup is outside its owned launch")
    profile = GroupProfile(**value["profile"])
    profile.check_imports()
    if profile.expected_sources() != value["sources"]:
        raise BoxError("binding_mismatch", "group source differs from the expected startup bytes")
    return identity, profile, value["sources"]


class _CoreState:
    reset_items = CORE_RESET_ITEMS

    def __init__(self, core):
        self.core = core

    def snapshot(self):
        if (
            not self.core.is_running()
            or not self.core.is_scheduler_paused()
            or not self.core.reject_new_requests
            or self.core.has_work()
        ):
            raise BoxError("in_doubt", "EngineCore has unproven quiescence")
        return self.reset_items

    def reset(self):
        self.snapshot()
        if self.core.reset_prefix_cache() is not True:
            raise BoxError("in_doubt", "EngineCore could not prove prefix cache invalidation")
        return self.reset_items

    def restore(self, snapshot):
        if self.reset() != snapshot:
            raise BoxError("in_doubt", "EngineCore could not prove a clean rollback boundary")


class _WorkerState:
    reset_items = WORKER_RESET_ITEMS

    def __init__(self, worker):
        self.worker = worker

    def snapshot(self):
        if self.worker.model_runner.execute_model_state is not None:
            raise BoxError("in_doubt", "worker has deferred model execution")
        return self.reset_items

    def synchronize(self):
        import torch

        self.snapshot()
        with torch.npu.device(self.worker.device):
            if torch.npu.current_device() != self.worker.device.index:
                raise BoxError("in_doubt", "worker could not bind its enrolled NPU")
            self.worker.synchronize_device()

    def reset(self):
        self.synchronize()
        return self.reset_items

    def restore(self, snapshot):
        if self.reset() != snapshot:
            raise BoxError("in_doubt", "worker could not prove a clean rollback boundary")


class _CoreService:
    def __init__(self, core, boot):
        from vllm.v1.engine import core as engine_core

        identity, profile, sources = _read_boot(boot)
        if type(core) is not engine_core.EngineCoreProc or core.engine_index != 0:
            raise BoxError("restart_required", "group requires one concrete EngineCoreProc")
        profile.validate_config(core.vllm_config)
        self.core = core
        self.profile = profile
        self.state = _CoreState(core)
        self.witness = GroupWitness(core, request_ids_from_core)
        modules = _managed(
            profile.vllm_root,
            engine_core,
            CORE_TARGET,
            core,
            sources[CORE_MODULE],
        )

        def enrollment():
            profile.validate_config(core.vllm_config)
            return Member(
                "core",
                "core",
                {
                    "process": os.getpid(),
                    "engine_index": core.engine_index,
                    "executor": type(core.model_executor).__name__,
                    "reset_items": list(self.state.reset_items),
                    "source_hash": sources[CORE_MODULE],
                },
            )

        self.endpoint = GroupEndpoint(
            identity,
            enrollment,
            modules,
            self.state,
            self.state.snapshot,
            self.witness.finish,
            self.witness.arm,
        )

    def boot_workers(self, boot):
        rows = self.core.collective_rpc("inferrsi_box_group_boot", timeout=60, args=(boot,))
        return [
            _versioned(
                member=asdict(self.endpoint.member), identity=asdict(self.endpoint.identity)
            ),
            *rows,
        ]

    def exchange(self, data, output):
        command = GroupCommand.parse(data)
        if command.phase not in {"arm", "observe"} and self.witness.command is not None:
            raise BoxError("in_doubt", "EngineCore request observation is still armed")
        row = self.endpoint.handle(data, output)
        command.require_live()
        rows = self.core.collective_rpc(
            "inferrsi_box_group_exchange",
            timeout=command.deadline - monotonic(),
            args=(data, output),
        )
        return [row, *rows]


class AscendGroupWorkerExtension:
    """Opt-in vLLM extension loaded by qualified class name on every worker."""

    def inferrsi_box_group_boot(self, boot):
        from vllm_ascend.worker import worker
        from vllm_ascend.worker.v2 import model_runner

        identity, profile, sources = _read_boot(boot)
        if (
            type(self) is not worker.NPUWorker
            or type(self.model_runner) is not model_runner.NPUModelRunner
            or hasattr(self, "inferrsi_box_group_endpoint")
        ):
            raise BoxError("restart_required", "group requires an unenrolled native MRv2 NPUWorker")
        state = _WorkerState(self)
        state.synchronize()
        witness = GroupWitness(self.model_runner, request_ids_from_worker)
        modules = _managed(
            profile.ascend_root,
            model_runner,
            WORKER_TARGET,
            self.model_runner,
            sources[WORKER_MODULE],
        )

        def enrollment():
            proof = profile.worker_proof(self)
            return Member(
                f"worker-{proof['rank']}",
                "worker",
                {
                    **proof,
                    "process": os.getpid(),
                    "reset_items": list(state.reset_items),
                    "source_hash": sources[WORKER_MODULE],
                },
            )

        def finish(command, targets, output):
            state.synchronize()
            return witness.finish(command, targets, output)

        self.inferrsi_box_group_endpoint = GroupEndpoint(
            identity,
            enrollment,
            modules,
            state,
            state.synchronize,
            finish,
            witness.arm,
        )
        endpoint = self.inferrsi_box_group_endpoint
        return _versioned(member=asdict(endpoint.member), identity=asdict(endpoint.identity))

    def inferrsi_box_group_exchange(self, data, output):
        return self.inferrsi_box_group_endpoint.handle(data, output)


def _utility(core, frame):
    value = decode(frame, schema_version=GROUP_SCHEMA_VERSION)
    fields(value, {"schema_version", "instance_id", "action", "data", "output"})
    if os.environ.get(OPT_IN) != value["instance_id"]:
        raise BoxError("stale_instance", "group utility is outside the owned launch")
    action, data = value["action"], value["data"].encode("ascii")
    if action == "boot" and not hasattr(core, "_inferrsi_box_group_service"):
        service = _CoreService(core, data)
        rows = service.boot_workers(data)
        core._inferrsi_box_group_service = service
        return rows
    if action == "exchange" and hasattr(core, "_inferrsi_box_group_service"):
        return core._inferrsi_box_group_service.exchange(data, value["output"])
    raise BoxError("invalid_request", "unregistered group utility action")


def load_ascend_group():
    """Register one utility only in the environment inherited from an owned launch."""
    if not os.environ.get(OPT_IN):
        return

    from vllm.v1.engine.core import EngineCoreProc

    existing = getattr(EngineCoreProc, UTILITY, None)
    if existing is not None and existing is not _utility:
        raise RuntimeError("EngineCore has a different Box group utility")
    setattr(EngineCoreProc, UTILITY, _utility)
