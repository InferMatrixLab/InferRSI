"""Native NPUWorker extension for mutations and request-scoped observations."""

import os
import sys
from dataclasses import asdict
from pathlib import Path
from threading import get_ident
from time import monotonic
from uuid import uuid4

from ...endpoint import Endpoint
from ...kernel.swap import ManagedModule
from ...patch import PatchSpec
from ...protocol import MUTATIONS, BoxError, Command, Identity, encode, fields, receipt, source_hash
from .profile import (
    MISS_TARGET,
    RESET_ITEMS,
    RUNNER_MODULE,
    TARGET,
    WORKLOADS,
    RuntimeProfile,
    validate_worker,
    workload,
)


class _RequestState:
    reset_items = RESET_ITEMS

    def __init__(self, service):
        self.service = service
        self.drained = False

    def snapshot(self):
        if not self.drained or self.service.runner.execute_model_state is not None:
            raise BoxError("unsafe_point", "worker request state was not cleared by the frontend")
        return self.reset_items

    def reset(self):
        self.service.synchronize()
        return self.snapshot()

    def restore(self, snapshot):
        # The request state entering the transaction was already empty.
        self.service.synchronize()
        if self.snapshot() != snapshot:
            raise BoxError("in_doubt", "empty request state could not be reverified")


class _Observation:
    def __init__(self, command, runner, bindings):
        self.command = command
        self.external_id = f"box-{uuid4().hex}"
        self.runner = runner
        self.codes = {
            id(binding.function.__code__): (name, binding.function.__globals__)
            for name, binding in bindings.items()
        }
        self.bindings = {name: binding.describe() for name, binding in bindings.items()}
        self.thread = get_ident()
        self.previous = sys.getprofile()
        self.started = monotonic()
        self.calls = {name: {} for name in bindings}
        self.invalid_batch = False
        self.profile = self._profile
        sys.setprofile(self.profile)

    def matches(self, request_id):
        if not isinstance(request_id, str):
            return False
        prefix = self.external_id + "-"
        suffix = request_id[len(prefix) :]
        return (
            request_id.startswith(prefix)
            and len(suffix) == 8
            and suffix.isascii()
            and suffix.isalnum()
        )

    def _profile(self, frame, event, arg):
        binding = self.codes.get(id(frame.f_code))
        if event == "call" and binding is not None and frame.f_globals is binding[1]:
            frame_locals = frame.f_locals
            if frame_locals.get("self") is self.runner:
                self._record_call(binding[0], frame_locals)
        if self.previous is not None:
            self.previous(frame, event, arg)

    def _record_call(self, name, frame_locals):
        if name == MISS_TARGET:
            # An uncorrelated pool entry must not appear as a credible miss.
            batch = getattr(self.runner.execute_model_state, "input_batch", None)
        else:
            batch = frame_locals["input_batch"]
        request_ids = getattr(batch, "req_ids", ())
        matches = [request_id for request_id in request_ids if self.matches(request_id)]
        if (name == MISS_TARGET and len(matches) != 1) or (matches and len(request_ids) != 1):
            self.invalid_batch = True
        for request_id in matches:
            calls = self.calls[name]
            calls[request_id] = calls.get(request_id, 0) + 1

    def close(self):
        if get_ident() != self.thread or sys.getprofile() is not self.profile:
            raise BoxError("in_doubt", "request observation lost its worker execution thread")
        sys.setprofile(self.previous)


class _WorkerService:
    def __init__(self, worker, npu, module, profile, identity, baseline, verify_profile):
        self.worker = worker
        self.npu = npu
        self.verify_profile = verify_profile
        self.sync_sequence = 0
        self.runner = worker.model_runner
        self.functions = {
            name: getattr(module.NPUModelRunner, name.split(".")[-1])
            for name in (TARGET, MISS_TARGET)
        }
        self.managed = ManagedModule(
            Path(profile.ascend_root), module, dict.fromkeys(self.functions, ())
        )
        if source_hash(self.managed.base_source) != baseline:
            raise BoxError("binding_mismatch", "worker did not load the requested source content")
        self.state = _RequestState(self)
        self.observation = None
        self.output = None
        self.prepared = None
        self.endpoint = Endpoint(
            identity,
            {RUNNER_MODULE: self.managed},
            dict.fromkeys(WORKLOADS),
            self.state,
            observe_check=self._observed,
        )

    def verify_target(self):
        self.verify_profile()
        runner = self.worker.model_runner
        for name, function in self.functions.items():
            target = getattr(runner, name.split(".")[-1])
            if (
                runner is not self.runner
                or getattr(target, "__self__", None) is not runner
                or getattr(target, "__func__", None) is not function
            ):
                raise BoxError(
                    "binding_mismatch", "worker no longer dispatches the registered method"
                )
        self.managed.verify()

    def synchronize(self):
        with self.npu.device(self.worker.device):
            if self.npu.current_device() != self.worker.device.index:
                raise BoxError("in_doubt", "worker did not bind the intended NPU device")
            self.worker.synchronize_device()
            self.sync_sequence += 1

    def exchange(self, data, cache_cleared):
        command = Command.parse(data)
        if self.observation is not None or command.operation == "check":
            raise BoxError("in_doubt", "worker command bypassed the admitted check lifecycle")
        self.verify_target()
        if command.operation in MUTATIONS:
            if self.prepared != command or cache_cleared is not True:
                raise BoxError("in_doubt", "mutation did not prove preflight and cache reset")
            self.prepared = None
            self.state.drained = True
        elif self.prepared is not None:
            raise BoxError("in_doubt", "worker has a pending mutation")
        try:
            return self.endpoint.handle(data)
        finally:
            self.state.drained = False

    def prepare(self, data):
        command = Command.parse(data)
        if self.prepared is not None or self.observation is not None:
            raise BoxError("in_doubt", "worker cannot prepare overlapping work")
        try:
            self.verify_target()
            if self.runner.execute_model_state is not None:
                raise BoxError("unsafe_point", "worker has pending model execution")
            if command.operation == "install" and PatchSpec.parse(command.payload).targets != (
                TARGET,
            ):
                raise BoxError(
                    "restart_required", "only the registered sampler body may be changed"
                )
            self.endpoint.preflight_mutation(command)
            self.synchronize()
        except BoxError as exc:
            phase = "in_doubt" if exc.code == "in_doubt" else "rejected"
            return {
                "rejection": encode(
                    receipt(
                        command,
                        self.endpoint.identity,
                        exc.code,
                        phase=phase,
                        details={"reason": str(exc)},
                    )
                )
            }
        self.prepared = command
        return {"authorized": command.transaction_id}

    def arm(self, data):
        command = Command.parse(data)
        if (
            self.observation is not None
            or self.prepared is not None
            or command.operation != "check"
        ):
            raise BoxError("in_doubt", "worker cannot arm an overlapping check")
        try:
            if command.expected != self.endpoint.identity:
                raise BoxError("stale_instance", "check has the wrong activation")
            if monotonic() >= command.deadline:
                raise BoxError("deadline_exceeded", "check expired before dispatch")
            workload(command)
            self.verify_target()
        except BoxError as exc:
            return {"rejection": encode(receipt(command, self.endpoint.identity, exc.code))}
        self.observation = _Observation(command, self.runner, self.managed.bindings)
        return {"external_id": self.observation.external_id}

    def finish(self, data, output):
        active = self.observation
        if active is None:
            raise BoxError("in_doubt", "worker has no corresponding observation")
        try:
            active.close()
            if active.command != Command.parse(data):
                raise BoxError("in_doubt", "request completion refers to a different operation")
            self.synchronize()
            self.verify_target()
            self.output = output
            return self.endpoint.handle(data)
        finally:
            self.observation = self.output = None

    def _observed(self, command, targets):
        active = self.observation
        try:
            output = fields(self.output, {"external_id", "internal_id", "token_ids", "text"})
        except BoxError as exc:
            raise BoxError("in_doubt", "worker received a malformed request completion") from exc
        name, _, selected_target = workload(command)
        internal_id = output["internal_id"]
        verified = {name: targets[f"{RUNNER_MODULE}:{name}"].describe() for name in self.functions}
        if (
            output["external_id"] != active.external_id
            or not isinstance(output["text"], str)
            or not isinstance(output["token_ids"], list)
            or any(type(token) is not int or token < 0 for token in output["token_ids"])
            or (name == "generate" and not active.matches(internal_id))
            or (name == "tokenize" and internal_id is not None)
            or (name == "generate" and len(output["token_ids"]) != 1)
            or active.invalid_batch
            or any(counts.keys() - {internal_id} for counts in active.calls.values())
            or active.bindings != verified
        ):
            raise BoxError("in_doubt", "request completion and worker observation disagree")
        witnesses = {}
        for target, counts in active.calls.items():
            calls = counts.get(internal_id, 0)
            witnesses[f"{RUNNER_MODULE}:{target}"] = {
                **verified[target],
                "hit": calls > 0,
                "calls": calls,
                "pid": os.getpid(),
                "rank": self.worker.rank,
                "device": str(self.worker.device),
                "device_sync_sequence": self.sync_sequence,
                "internal_id": internal_id,
            }
        return {
            "output": output,
            "elapsed_seconds": monotonic() - active.started,
            "selected_target": selected_target,
            "source_hash": source_hash(self.managed.source),
            "witnesses": witnesses,
        }


class AscendEagerWorkerExtension:
    """Mixin loaded by vLLM's worker-extension dispatch."""

    def box_eager_boot(self, identity, profile_values, baseline):
        try:
            return self.box_eager_verify_boot(identity, profile_values, baseline)
        except BoxError as exc:
            return {"error": {"code": exc.code, "reason": str(exc)}}

    def box_eager_verify_boot(self, identity, profile_values, baseline):
        import torch
        import vllm
        import vllm_ascend
        from vllm.config import CompilationMode, CUDAGraphMode
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.worker import worker
        from vllm_ascend.worker.v2 import model_runner

        profile = RuntimeProfile(**profile_values)
        profile.check_versions()
        profile.check_package("vLLM", vllm, profile.vllm_root)
        profile.check_package("vLLM-Ascend", vllm_ascend, profile.ascend_root)
        if (
            type(self) is not worker.NPUWorker
            or type(self.model_runner) is not model_runner.NPUModelRunner
        ):
            raise BoxError(
                "restart_required", "worker or runner class differs from the registered one"
            )
        if torch.npu.device_count() != 1:
            raise BoxError("restart_required", "worker requires exactly one visible NPU")
        expected = Identity.parse(identity)

        def verify_profile():
            ascend = get_ascend_config()
            validate_worker(
                self,
                none_compilation=CompilationMode.NONE,
                none_graph=CUDAGraphMode.NONE,
                xlite_enabled=ascend.xlite_graph_config.enabled,
                npugraph_enabled=ascend.ascend_compilation_config.enable_npugraph_ex,
            )

        verify_profile()
        self.box_eager_service = _WorkerService(
            self,
            torch.npu,
            model_runner,
            profile,
            expected,
            baseline,
            verify_profile,
        )
        self.box_eager_service.verify_target()
        self.box_eager_service.synchronize()
        return {
            "identity": asdict(expected),
            "pid": os.getpid(),
            "rank": self.rank,
            "device": str(self.device),
            "device_sync_sequence": self.box_eager_service.sync_sequence,
            "worker": type(self).__name__,
            "runner": type(self.model_runner).__name__,
            "source_hash": baseline,
            "versions": profile.versions,
        }

    def box_eager_exchange(self, data, cache_cleared):
        return self.box_eager_service.exchange(data, cache_cleared)

    def box_eager_prepare(self, data):
        return self.box_eager_service.prepare(data)

    def box_eager_arm(self, data):
        return self.box_eager_service.arm(data)

    def box_eager_finish(self, data, output):
        return self.box_eager_service.finish(data, output)
