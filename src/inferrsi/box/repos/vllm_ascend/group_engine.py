"""The private EngineCore utility and its native NPUWorker delegates."""

import os
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from ...group_endpoint import GroupEndpoint
from ...group_protocol import (
    GROUP_SCHEMA_VERSION,
    CompoundPatch,
    GroupCommand,
    Member,
    collect,
    group_receipt,
)
from ...kernel.swap import ManagedModule
from ...protocol import BoxError, Identity, decode, encode, fields, source_hash
from .aclgraph_group import GRAPH_OPT_IN, GraphCoordinator, GraphWorker, graph_write
from .aclgraph_hot_qualification import read_hot_qualification
from .aclgraph_profile import MOE_MODULE, validate_patch
from .admission_qualification import (
    ARM,
    FINISH,
    QUEUED,
    AdmissionWitness,
    core_admission,
    participant_admission,
)
from .config_group import ConfigEndpoint, reset_encoder_group
from .config_state import CoreConfigState, WorkerConfigState
from .encoder_qualification import EncoderWitness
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
from .triton_group import IHC_BOOT, TritonWitness, eager_probe, enroll_triton, validate_triton_patch
from .triton_profile import IHC_MODULE, TritonProfile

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
    expected = {"schema_version", "identity", "profile", "sources"}
    cold = value.get("cold", False)
    cold_source = value.get("cold_source")
    fields(value, expected | ({"cold", "cold_source"} if cold is True else set()))
    identity = Identity.parse(value["identity"])
    if identity.generation != 0 or os.environ.get(OPT_IN) != identity.instance_id:
        raise BoxError("stale_instance", "group startup is outside its owned launch")
    profile = GroupProfile(**value["profile"])
    profile.check_imports()
    if cold:
        if profile.triton is None:
            raise BoxError("restart_required", "independent launch has no registered iHC profile")
        profile.triton.cold_artifact(cold_source)
    if profile.expected_sources() != value["sources"]:
        raise BoxError("binding_mismatch", "group source differs from the expected startup bytes")
    return identity, profile, value["sources"], cold, cold_source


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

    def __init__(self, worker, *, check_slots=False):
        self.worker = worker
        self.check_slots = check_slots

    def snapshot(self):
        runner = self.worker.model_runner
        if runner.execute_model_state is not None or (
            self.check_slots and runner.req_states.req_id_to_index
        ):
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


def _config_enrollment(control, sources):
    return {
        "controlled_config": {
            "profile": asdict(control.profile),
            "sources": sources,
            "boot": control.view(quiescent=True),
        }
    }


class _CoreService:
    triton_profile = None
    control = None
    admission = None
    cold = False

    def __init__(self, core, boot):
        from vllm.v1.engine import core as engine_core

        identity, profile, sources, self.cold, _ = _read_boot(boot)
        if type(core) is not engine_core.EngineCoreProc or core.engine_index != 0:
            raise BoxError("restart_required", "group requires one concrete EngineCoreProc")
        profile.validate_config(core.vllm_config)
        self.core = core
        self.profile = profile
        self.triton_profile = profile.triton
        self.state = _CoreState(core)
        if profile.controlled_config is not None:
            self.control = CoreConfigState.native(core, profile, sources)
            controlled = _config_enrollment(self.control, sources)
            if profile.qualify_admission:
                scheduler = core.scheduler
                self.admission = AdmissionWitness(scheduler, scheduler.schedule.__func__, "core")
        if profile.qualify_encoder is not None:
            self.witness = EncoderWitness.core(
                core, request_ids_from_core, self.control, profile, sources
            )
        else:
            self.witness = GroupWitness(core, request_ids_from_core)
        self.graph = None
        self.workers = {}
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
                    **(controlled if self.control is not None else {}),
                },
            )

        endpoint = ConfigEndpoint if self.control is not None else GroupEndpoint
        self.endpoint = endpoint(
            identity,
            enrollment,
            modules,
            self.state,
            self.state.snapshot,
            self.witness.finish,
            self.witness.arm,
            **({"control": self.control} if self.control is not None else {}),
        )

    def boot_workers(self, boot):
        rows = self.core.collective_rpc("inferrsi_box_group_boot", timeout=60, args=(boot,))
        if self.profile.aclgraph or self.profile.triton is not None or self.control is not None:
            workers = {}
            for data in rows:
                proof = decode(data, schema_version=GROUP_SCHEMA_VERSION)
                member = Member.parse(proof["member"])
                if (
                    member.participant in workers
                    or member.role != "worker"
                    or Identity.parse(proof["identity"]) != self.endpoint.identity
                ):
                    raise BoxError("in_doubt", "worker readiness disagreed with EngineCore")
                workers[member.participant] = member
            if workers.keys() != self.profile.expected_members().keys() - {"core"}:
                raise BoxError("in_doubt", "startup did not prove the complete rank group")
            self.workers = workers
            if self.profile.aclgraph:
                qualification = read_hot_qualification(
                    self.profile, self.endpoint.identity, self.core.vllm_config
                )
                self.graph = GraphCoordinator(
                    self.core, workers, self.state, qualification=qualification
                )
        return [
            _versioned(
                member=asdict(self.endpoint.member), identity=asdict(self.endpoint.identity)
            ),
            *rows,
        ]

    def exchange(self, data, output):
        command = GroupCommand.parse(data)
        if self.admission is not None and self.admission.command is not None:
            raise BoxError("in_doubt", "Core has an active admission qualification")
        if self.cold and command.operation not in {"source", "check"}:
            raise BoxError(
                "invalid_request", "independent iHC launch admits reference requests only"
            )
        if command.phase not in {"arm", "observe"} and self.witness.command is not None:
            raise BoxError("in_doubt", "EngineCore request observation is still armed")
        if command.operation == "install" and command.phase == "prepare":
            if self.triton_profile is not None:
                validate_triton_patch(self.triton_profile, command)
            elif self.graph is not None:
                validate_patch(CompoundPatch.parse(command.payload))
        if (
            self.control is not None
            and self.control.profile.encoder_cache_capacity is not None
            and command.phase in {"apply", "rollback"}
        ):
            reset_encoder_group(self.core, self.endpoint, self.workers, command)
        write_graph = self.graph is not None and graph_write(command)
        if write_graph:
            self.endpoint.require_prepared(command)
            self.graph.release(command)
        row = self.endpoint.handle(data, output)
        command.require_live()
        rows = self.core.collective_rpc(
            "inferrsi_box_group_exchange",
            timeout=command.deadline - monotonic(),
            args=(data, output),
        )
        if write_graph:
            workers = collect(command, self.graph.workers, rows)
            core = collect(command, {"core": self.endpoint.member}, [row])["core"]
            if all(proof["code"] == "ok" for proof in [core, *workers.values()]):
                self.graph.capture(command)
        return [row, *rows]


class AscendGroupWorkerExtension:
    """Opt-in vLLM extension loaded by qualified class name on every worker."""

    def init_worker_extension(self):
        if os.environ.get(GRAPH_OPT_IN) == os.environ.get(OPT_IN) and os.environ.get(OPT_IN):
            from .aclgraph import register_startup_capture

            trace = None
            if data := os.environ.get(IHC_BOOT):
                boot = fields(
                    decode(data.encode("ascii"), schema_version=GROUP_SCHEMA_VERSION),
                    {
                        "schema_version",
                        "instance_id",
                        "ascend_root",
                        "triton",
                        "cold",
                        "cold_source",
                    },
                )
                if boot["instance_id"] != os.environ[OPT_IN]:
                    raise BoxError("stale_instance", "iHC startup capture has a different owner")

                def trace(graph):
                    profile = TritonProfile.parse(boot["triton"])
                    triton = enroll_triton(
                        self,
                        boot["ascend_root"],
                        profile,
                        graph,
                        cold_source=boot["cold_source"],
                    )
                    self.inferrsi_box_triton_startup = triton
                    return triton.trace_capture()

            register_startup_capture(self, **({"trace": trace} if trace is not None else {}))

    def inferrsi_box_group_boot(self, boot):
        from vllm_ascend.worker import worker
        from vllm_ascend.worker.v2 import model_runner

        identity, profile, sources, cold, cold_source = _read_boot(boot)
        if (
            type(self) is not worker.NPUWorker
            or type(self.model_runner) is not model_runner.NPUModelRunner
            or hasattr(self, "inferrsi_box_group_endpoint")
        ):
            raise BoxError("restart_required", "group requires an unenrolled native MRv2 NPUWorker")
        state = _WorkerState(self, check_slots=profile.aclgraph)
        state.synchronize()
        control = None
        if profile.controlled_config is not None:
            control = WorkerConfigState.native(self, profile, sources)
            controlled = _config_enrollment(control, sources)
        graph = GraphWorker(self, profile, sources, state) if profile.aclgraph else None
        if graph is not None:
            graph.qualification = read_hot_qualification(profile, identity, self.vllm_config)
        self.inferrsi_box_group_graph_service = graph
        if graph is None:
            witness = GroupWitness(self.model_runner, request_ids_from_worker)
            modules = _managed(
                profile.ascend_root,
                model_runner,
                WORKER_TARGET,
                self.model_runner,
                sources[WORKER_MODULE],
            )
        else:
            witness = graph
            modules = {MOE_MODULE: graph.module}
        if profile.qualify_encoder is not None:
            witness = EncoderWitness.worker(
                self, request_ids_from_worker, control, profile, sources
            )
        triton = None
        if profile.triton is not None:
            if graph is None:
                ihc = enroll_triton(
                    self,
                    profile.ascend_root,
                    profile.triton,
                    cold_source=cold_source,
                )
                triton = witness = TritonWitness(ihc, witness)
            else:
                ihc = getattr(self, "inferrsi_box_triton_startup", None)
                if ihc is None or ihc.profile != profile.triton or ihc.graph is not graph.graph:
                    raise BoxError("in_doubt", "initial ACLGraph lacks its matching iHC capture")
                triton = TritonWitness(ihc, graph.graph)
                graph.register_triton(triton)
            expected = (
                profile.triton.cold_artifact(cold_source).source_sha256
                if cold
                else sources[IHC_MODULE]
            )
            if ihc.describe()["source_hash"] != expected:
                raise BoxError(
                    "binding_mismatch", "worker did not enroll the registered iHC source"
                )
            modules[IHC_MODULE] = ihc
        self.inferrsi_box_group_triton_service = triton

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
                    **(controlled if control is not None else {}),
                    **({"aclgraph": graph.enrolled} if graph is not None else {}),
                    **({"triton_runtime": asdict(ihc.runtime.runtime)} if triton else {}),
                },
            )

        def finish(command, targets, output):
            if graph is None:
                state.synchronize()
            return witness.finish(command, targets, output)

        endpoint_type = ConfigEndpoint if control is not None else GroupEndpoint
        self.inferrsi_box_group_endpoint = endpoint_type(
            identity,
            enrollment,
            modules,
            state,
            state.synchronize,
            finish,
            witness.arm,
            **({"control": control} if control is not None else {}),
        )
        endpoint = self.inferrsi_box_group_endpoint
        if profile.qualify_admission:
            function = modules[WORKER_MODULE].bindings[WORKER_TARGET].function
            self.inferrsi_box_admission_witness = AdmissionWitness(
                self.model_runner, function, "worker"
            )
        return _versioned(member=asdict(endpoint.member), identity=asdict(endpoint.identity))

    def inferrsi_box_config_before_encoder_reset(self, data):
        endpoint = self.inferrsi_box_group_endpoint
        if not isinstance(endpoint, ConfigEndpoint):
            raise BoxError("restart_required", "rank has no enrolled encoder cache scope")
        return endpoint.before_native_reset(GroupCommand.parse(data))

    def inferrsi_box_admission(self, data, stage, output):
        witness = getattr(self, "inferrsi_box_admission_witness", None)
        if witness is None:
            raise BoxError("restart_required", "rank has no admission qualification profile")
        return participant_admission(
            self.inferrsi_box_group_endpoint,
            witness,
            GroupCommand.parse(data),
            stage,
            output,
        )

    def inferrsi_box_group_exchange(self, data, output):
        witness = getattr(self, "inferrsi_box_admission_witness", None)
        if witness is not None and witness.command is not None:
            raise BoxError("in_doubt", "rank has an active admission qualification")
        endpoint = self.inferrsi_box_group_endpoint
        graph = self.inferrsi_box_group_graph_service
        triton = getattr(self, "inferrsi_box_group_triton_service", None)
        if graph is None and triton is None:
            return endpoint.handle(data, output)
        command = GroupCommand.parse(data)
        if triton is not None and triton.retirement_failed:
            return group_receipt(
                command,
                endpoint.member,
                "in_doubt",
                {"reason": "rank did not prove retired iHC resource release"},
            )
        if graph is not None and command.phase in {
            "prepare",
            "arm",
            "observe",
            "discard",
            "commit",
        }:
            graph.inventory()
        row = endpoint.handle(data, output)
        result = decode(row, schema_version=GROUP_SCHEMA_VERSION)
        if result["code"] == "ok":
            if graph is not None and graph_write(command):
                graph.last_write = command
            if triton is not None:
                if graph_write(command):
                    triton.last_write = command
                if command.phase in {"discard", "commit", "rollback"}:
                    try:
                        triton.module.retire_unreferenced(endpoint.retained_codes(triton.module))
                        command.require_live()
                    except Exception:
                        triton.retirement_failed = True
                        return group_receipt(
                            command,
                            endpoint.member,
                            "in_doubt",
                            {"reason": "rank did not prove retired iHC resource release"},
                        )
        return row

    def inferrsi_box_group_graph(self, data, action, output):
        graph = self.inferrsi_box_group_graph_service
        if graph is None:
            raise BoxError("restart_required", "worker has no enrolled ACLGraph")
        return graph.auxiliary(
            self.inferrsi_box_group_endpoint, GroupCommand.parse(data), action, output
        )

    def inferrsi_box_group_triton(self, data, action, output):
        service = self.inferrsi_box_group_triton_service
        if service is None or service.module.graph is not None:
            raise BoxError("restart_required", "worker has no enrolled eager iHC launch")
        return service.eager_probe(
            self.inferrsi_box_group_endpoint,
            GroupCommand.parse(data),
            action,
            output,
        )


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
    service = getattr(core, "_inferrsi_box_group_service", None)
    if service is not None and action == "exchange":
        return service.exchange(data, value["output"])
    if service is not None and action in (ARM, QUEUED, FINISH):
        return core_admission(service, GroupCommand.parse(data), action, value["output"])
    if service is not None and service.graph is not None:
        if action in {"graph_arm", "graph_finish"}:
            return service.graph.probe(GroupCommand.parse(data), action, value["output"])
    if (
        service is not None
        and service.triton_profile is not None
        and service.graph is None
        and action in {"triton_arm", "triton_finish"}
    ):
        return eager_probe(
            core,
            service.workers,
            GroupCommand.parse(data),
            action,
            value["output"],
        )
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
