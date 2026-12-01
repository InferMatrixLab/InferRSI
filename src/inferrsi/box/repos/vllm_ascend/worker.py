"""Unified NPUWorker extension for dynamic module management and AST witness counting."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from ...endpoint import Endpoint
from ...kernel.swap import ManagedModule, discover_targets
from ...kernel.witness import WitnessWindow
from ...patch import PatchSpec
from ...protocol import (
    MUTATIONS,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    fields,
    receipt,
    source_hash,
)
from .config import (
    WORKLOADS,
    VllmAscendConfig,
    parse_qualified_target,
    parse_workload,
)
from .graphs import validate_eager_worker


class _RequestState:
    def __init__(self, service: _WorkerService, *, reset_items: tuple[str, ...]):
        self.service = service
        self.reset_items = reset_items
        self.drained = False

    def snapshot(self) -> tuple[str, ...]:
        if (
            not self.drained
            or getattr(self.service.runner, "execute_model_state", None) is not None
        ):
            raise BoxError("unsafe_point", "worker request state was not cleared by the frontend")
        return self.reset_items

    def reset(self) -> tuple[str, ...]:
        self.service.synchronize()
        return self.snapshot()

    def restore(self, snapshot: object) -> None:
        self.service.synchronize()
        if self.snapshot() != snapshot:
            raise BoxError("in_doubt", "empty request state could not be reverified")


class _Observation:
    def __init__(
        self,
        command: Command,
        external_ids: tuple[str, ...],
        window: WitnessWindow,
        bindings: dict[str, dict],
        observe_targets: tuple[str, ...],
    ):
        self.command = command
        self.external_ids = external_ids
        self.window = window
        self.bindings = bindings
        self.observe_targets = observe_targets


class _WorkerService:
    """Manage dynamically registered modules and AST-counted check windows inside one worker."""

    def __init__(
        self,
        worker: Any,
        npu: Any,
        config: VllmAscendConfig,
        identity: Identity,
        verify_profile: Callable[[], None],
        *,
        prefix_cache_enabled: bool,
        observed_versions: dict[str, str | None] | None = None,
        observed_paths: dict[str, str | None] | None = None,
    ):
        self.worker = worker
        self.npu = npu
        self.config = config
        self.verify_profile = verify_profile
        self.prefix_cache_enabled = bool(prefix_cache_enabled)
        self.sync_sequence = 0
        self.runner = worker.model_runner
        self.observed_versions = dict(observed_versions or {})
        self.observed_paths = dict(observed_paths or {})
        reset_items = ("requests", "prefix_cache") if self.prefix_cache_enabled else ("requests",)
        self.state = _RequestState(self, reset_items=reset_items)
        self.observation: _Observation | None = None
        self.output: Any = None
        self._window_result: tuple[float, dict[str, dict[str, object]]] | None = None
        self.prepared: Command | None = None

        initial_modules = self._initial_modules()

        self.endpoint = Endpoint(
            identity,
            initial_modules,
            dict.fromkeys(WORKLOADS),
            self.state,
            module_resolver=self._resolve_module,
            observe_check=self._observed,
        )

    def _boot_fallback_module_names(self) -> list[str]:
        names: list[str] = []
        for entry in self.config.allowed_targets or ():
            if ":" in entry:
                mod_name = entry.partition(":")[0]
                if mod_name and mod_name not in names:
                    names.append(mod_name)
        for mod_name in self.config.allowed_modules or ():
            if mod_name not in names:
                names.append(mod_name)
        return names

    def _try_resolve_boot_module(self, module_name: str) -> ManagedModule | None:
        if not self.config.module_may_have_allowed_targets(module_name):
            return None
        module = sys.modules.get(module_name)
        if module is None:
            return None
        source_root = self._source_root_for(module_name, module, record_observed=False)
        targets = discover_targets(
            source_root,
            module,
            allow_target=lambda target: self.config.is_target_allowed(module_name, target),
        )
        if not targets:
            return None
        self._source_root_for(module_name, module, record_observed=True)
        return ManagedModule(source_root, module, targets, instrument=True)

    def _initial_modules(self) -> dict[str, ManagedModule]:
        modules: dict[str, ManagedModule] = {}
        for module_name in self.config.preload_modules:
            if module_name not in modules:
                modules[module_name] = self._resolve_module(module_name, instrument=True)
        runner_module = type(self.runner).__module__
        if (
            runner_module not in modules
            and runner_module in sys.modules
            and self.config.is_module_allowed(runner_module)
        ):
            candidate = self._try_resolve_boot_module(runner_module)
            if candidate is not None:
                modules[runner_module] = candidate
        if not modules:
            for module_name in self._boot_fallback_module_names():
                if module_name in modules or module_name not in sys.modules:
                    continue
                if not self.config.is_module_allowed(module_name):
                    continue
                candidate = self._try_resolve_boot_module(module_name)
                if candidate is not None:
                    modules[module_name] = candidate
                    break
        return modules

    def _source_root_for(
        self,
        module_name: str,
        module: Any,
        *,
        record_observed: bool = True,
    ) -> Path:
        top_pkg = module_name.split(".", 1)[0]
        if self.config.source_roots is not None:
            configured = self.config.source_roots.get(module_name) or self.config.source_roots.get(
                top_pkg
            )
            if configured is None:
                raise BoxError(
                    "binding_mismatch",
                    f"no configured source root covers module {module_name!r}",
                )
            try:
                root = Path(configured).resolve(strict=True)
            except OSError as exc:
                raise BoxError(
                    "binding_mismatch",
                    f"configured source root for {module_name!r} does not exist",
                ) from exc
            if record_observed:
                self.observed_paths[top_pkg] = str(root)
            return root

        top_module = sys.modules.get(top_pkg)
        top_file = getattr(top_module, "__file__", None) if top_module is not None else None
        mod_file = getattr(module, "__file__", None)
        chosen = top_file or mod_file
        if not isinstance(chosen, str) or not chosen:
            raise BoxError("binding_mismatch", f"module {module_name!r} has no source file")
        try:
            root = Path(chosen).resolve(strict=True).parent
        except OSError as exc:
            raise BoxError(
                "binding_mismatch",
                f"source file for {module_name!r} cannot be resolved",
            ) from exc
        if record_observed:
            self.observed_paths[top_pkg] = str(root)
        return root

    def _resolve_module(
        self,
        module_name: str,
        *,
        instrument: bool = False,
    ) -> ManagedModule:
        if not self.config.is_module_allowed(module_name):
            raise BoxError(
                "restart_required",
                f"module {module_name!r} is outside the configured module policy",
            )
        module = sys.modules.get(module_name)
        if module is None:
            raise BoxError(
                "restart_required",
                f"module {module_name!r} is not loaded in the worker",
            )
        source_root = self._source_root_for(module_name, module, record_observed=instrument)
        targets = discover_targets(
            source_root,
            module,
            allow_target=lambda target: self.config.is_target_allowed(module_name, target),
        )
        if not targets:
            raise BoxError(
                "restart_required",
                f"module {module_name!r} has no allowed patchable synchronous targets",
            )
        return ManagedModule(source_root, module, targets, instrument=instrument)

    def _validate_target_policy(self, command: Command) -> None:
        if command.operation != "install":
            return
        patch = PatchSpec.parse(command.payload)
        if not self.config.is_module_allowed(patch.module):
            raise BoxError(
                "restart_required",
                f"module {patch.module!r} is outside the configured module policy",
            )
        for target in patch.targets:
            if not self.config.is_target_allowed(patch.module, target):
                raise BoxError(
                    "restart_required",
                    f"target '{patch.module}:{target}' is outside allowed_targets",
                )

    def verify_runtime(self) -> None:
        self.verify_profile()
        if self.worker.model_runner is not self.runner:
            raise BoxError("binding_mismatch", "worker model_runner instance changed")
        self.endpoint.log.verify()

    def synchronize(self) -> None:
        with self.npu.device(self.worker.device):
            if self.npu.current_device() != self.worker.device.index:
                raise BoxError("in_doubt", "worker did not bind the intended NPU device")
            self.worker.synchronize_device()
            self.sync_sequence += 1

    def _annotate_mutation_receipt(
        self,
        command: Command,
        raw_reply: bytes,
        cache_cleared: bool,
    ) -> bytes:
        parsed = decode(raw_reply)
        if parsed["code"] in {"ok", "rolled_back"}:
            details = parsed["details"]
            details["prefix_cache_enabled"] = self.prefix_cache_enabled
            details["prefix_cache_reset"] = bool(cache_cleared)
            encoded = encode(parsed)
            request = command.wire()
            self.endpoint._journal[command.operation_id] = (request, encoded)
            return encoded
        return raw_reply

    def exchange(self, data: bytes, cache_cleared: bool) -> bytes:
        command = Command.parse(data)
        if self.observation is not None or command.operation == "check":
            raise BoxError("in_doubt", "worker command bypassed the admitted check lifecycle")
        self.verify_runtime()
        if command.operation in MUTATIONS:
            if self.prepared != command or cache_cleared is not self.prefix_cache_enabled:
                raise BoxError("in_doubt", "mutation did not prove preflight and cache policy")
            self.prepared = None
            self.state.drained = True
        elif self.prepared is not None:
            raise BoxError("in_doubt", "worker has a pending mutation")
        try:
            self._validate_target_policy(command)
            raw = self.endpoint.handle(data)
            if command.operation in MUTATIONS:
                return self._annotate_mutation_receipt(command, raw, cache_cleared)
            return raw
        finally:
            self.state.drained = False

    def prepare(self, data: bytes) -> dict[str, Any]:
        command = Command.parse(data)
        if self.prepared is not None or self.observation is not None:
            raise BoxError("in_doubt", "worker cannot prepare overlapping work")
        try:
            self.verify_runtime()
            if getattr(self.runner, "execute_model_state", None) is not None:
                raise BoxError("unsafe_point", "worker has pending model execution")
            self._validate_target_policy(command)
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

    def cancel_prepare(self, data: bytes) -> bool:
        """Clear an uncommitted preflight authorization after a pre-commit disconnect."""
        command = Command.parse(data)
        if self.prepared == command:
            self.prepared = None
            return True
        return False

    def arm(self, data: bytes) -> dict[str, Any]:
        command = Command.parse(data)
        if (
            self.observation is not None
            or self.prepared is not None
            or command.operation != "check"
        ):
            raise BoxError("in_doubt", "worker cannot arm an overlapping check")
        try:
            if self.endpoint._isolated:
                raise BoxError("in_doubt", "endpoint is isolated")
            if command.expected != self.endpoint.identity:
                raise BoxError("stale_instance", "check has the wrong activation")
            if monotonic() >= command.deadline:
                raise BoxError("deadline_exceeded", "check expired before dispatch")
            _, parsed = parse_workload(command)
            observe_targets: tuple[str, ...] = parsed["observe_targets"]
            pending_modules: dict[str, ManagedModule] = {}
            for qualified in observe_targets:
                module_name, target_name = parse_qualified_target(qualified)
                managed = pending_modules.get(module_name)
                if managed is None:
                    managed = self.endpoint.log.inspect_module(module_name)
                    if module_name not in self.endpoint.log.modules:
                        pending_modules[module_name] = managed
                if target_name not in managed.bindings:
                    raise BoxError(
                        "invalid_request",
                        f"target {qualified!r} is not a witnessable binding",
                    )
            if not self.endpoint.log.modules and not pending_modules:
                raise BoxError(
                    "invalid_request",
                    "no managed module is registered for witness observation",
                )
            self.verify_runtime()
            for managed in pending_modules.values():
                managed.verify()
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
        try:
            for managed in pending_modules.values():
                self.endpoint.log.register_module(managed)
                self._source_root_for(
                    managed.module.__name__, managed.module, record_observed=True
                )
        except BaseException as exc:
            for managed in reversed(list(pending_modules.values())):
                self.endpoint.log.modules.pop(managed.module.__name__, None)
                try:
                    managed.deactivate()
                except BaseException:
                    pass
            self.endpoint._isolated = True
            if not isinstance(exc, Exception):
                raise
            raise BoxError(
                "in_doubt",
                "first-time module registration failed while arming check",
            ) from exc
        bindings = {
            f"{module_name}:{target}": binding.describe()
            for module_name, module in self.endpoint.log.modules.items()
            for target, binding in module.bindings.items()
        }
        window = WitnessWindow(bindings.keys())
        prompts = parsed["prompts"]
        external_ids = tuple(f"box-{uuid4().hex}" for _ in prompts)
        self.observation = _Observation(command, external_ids, window, bindings, observe_targets)
        return {"external_id": external_ids[0], "external_ids": list(external_ids)}

    def abort_arm(self, data: bytes, reason: str) -> bytes:
        """Disarm an active check after a recoverable single-request workload exception."""
        command = Command.parse(data)
        active = self.observation
        if active is None or active.command != command:
            raise BoxError("in_doubt", "worker has no matching armed observation to abort")
        try:
            self.synchronize()
            if getattr(self.runner, "execute_model_state", None) is not None:
                raise BoxError("in_doubt", "worker still has pending model execution after abort")
            self.verify_runtime()
        finally:
            self.observation = None
        reply = encode(
            receipt(
                command,
                self.endpoint.identity,
                "workload_error",
                phase="rejected",
                details={"reason": str(reason)},
            )
        )
        self.endpoint._journal[command.operation_id] = (command.wire(), reply)
        return reply

    def finish(self, data: bytes, output: Any) -> bytes:
        active = self.observation
        if active is None:
            raise BoxError("in_doubt", "worker has no corresponding observation")
        try:
            if active.command != Command.parse(data):
                raise BoxError("in_doubt", "request completion refers to a different operation")
            self.synchronize()
            self.verify_runtime()
            self._window_result = active.window.finish()
            self.output = output
            return self.endpoint.handle(data)
        finally:
            self.observation = None
            self.output = None
            self._window_result = None

    @staticmethod
    def _validate_single_output(item: Any, expected_external_id: str, workload_name: str) -> dict:
        entry = fields(item, {"external_id", "internal_id", "token_ids", "text"})
        if (
            entry["external_id"] != expected_external_id
            or not isinstance(entry["text"], str)
            or not isinstance(entry["token_ids"], list)
            or any(type(token) is not int or token < 0 for token in entry["token_ids"])
            or (workload_name == "tokenize" and entry["internal_id"] is not None)
            or (
                workload_name == "generate"
                and entry["internal_id"] is not None
                and not isinstance(entry["internal_id"], str)
            )
        ):
            raise BoxError("in_doubt", "request completion payload failed validation")
        return entry

    def _observed(self, command: Command, targets: dict) -> dict:
        active = self.observation
        window_result = self._window_result
        if active is None or window_result is None:
            raise BoxError("in_doubt", "worker observation window missing")
        workload_name, parsed = parse_workload(command)
        try:
            if parsed["multi"]:
                envelope = fields(self.output, {"outputs"})
                raw_outputs = envelope["outputs"]
                if not isinstance(raw_outputs, list) or len(raw_outputs) != len(
                    active.external_ids
                ):
                    raise BoxError("in_doubt", "multi-prompt output count mismatch")
                validated_output = {
                    "outputs": [
                        self._validate_single_output(item, expected_id, workload_name)
                        for item, expected_id in zip(raw_outputs, active.external_ids, strict=True)
                    ]
                }
            else:
                validated_output = self._validate_single_output(
                    self.output, active.external_ids[0], workload_name
                )
        except BoxError as exc:
            raise BoxError("in_doubt", "worker received a malformed request completion") from exc

        verified = {name: binding.describe() for name, binding in targets.items()}
        if active.bindings != verified:
            raise BoxError("in_doubt", "managed bindings drifted during request observation")

        elapsed, raw_witnesses = window_result
        witnesses: dict[str, dict[str, Any]] = {}
        for key, proof in verified.items():
            counts = raw_witnesses.get(key, {"hit": False, "calls": 0})
            witnesses[key] = {
                **proof,
                "hit": bool(counts["hit"]),
                "calls": int(counts["calls"]),
                "pid": os.getpid(),
                "rank": self.worker.rank,
                "device": str(self.worker.device),
                "device_sync_sequence": self.sync_sequence,
            }
        details: dict[str, Any] = {
            "output": validated_output,
            "elapsed_seconds": elapsed,
            "source_hashes": {
                module_name: source_hash(module.source)
                for module_name, module in self.endpoint.log.modules.items()
            },
            "witnesses": witnesses,
        }
        if active.observe_targets:
            details["observed_targets"] = list(active.observe_targets)
        return details


class AscendWorkerExtension:
    """Sole vLLM-Ascend worker extension exposing unified mode-agnostic ``box_*`` RPCs."""

    def box_boot(self, identity: dict, config_values: dict) -> dict[str, Any]:
        try:
            return self.box_verify_boot(identity, config_values)
        except BoxError as exc:
            return {"error": {"code": exc.code, "reason": str(exc)}}

    def box_verify_boot(self, identity: dict, config_values: dict) -> dict[str, Any]:
        import torch
        import vllm  # noqa: F401
        import vllm_ascend  # noqa: F401
        from vllm_ascend.ascend_config import get_ascend_config
        from vllm_ascend.worker import worker as ascend_worker

        config = VllmAscendConfig.from_dict(config_values)
        observed_versions = config.check_versions()
        observed_paths = config.check_source_roots(sys.modules)

        if not isinstance(self, ascend_worker.NPUWorker):
            raise BoxError("restart_required", "worker must be an NPUWorker instance or subclass")
        if getattr(self, "model_runner", None) is None:
            raise BoxError("restart_required", "worker has no initialized model_runner")

        expected = Identity.parse(identity)

        def verify_profile() -> None:
            ascend = get_ascend_config()
            validate_eager_worker(
                self,
                ascend_config=ascend,
                visible_device_count=torch.npu.device_count(),
            )

        verify_profile()
        cache_config = getattr(self.vllm_config, "cache_config", None)
        actual_prefix_cache = bool(getattr(cache_config, "enable_prefix_caching", False))
        if actual_prefix_cache != config.prefix_caching_enabled:
            raise BoxError(
                "restart_required",
                "effective enable_prefix_caching differs from configured reset profile",
            )

        self.box_service = _WorkerService(
            self,
            torch.npu,
            config,
            expected,
            verify_profile,
            prefix_cache_enabled=actual_prefix_cache,
            observed_versions=observed_versions,
            observed_paths=observed_paths,
        )
        self.box_service.verify_runtime()
        self.box_service.synchronize()
        return {
            "identity": asdict(expected),
            "pid": os.getpid(),
            "rank": self.rank,
            "device": str(self.device),
            "device_sync_sequence": self.box_service.sync_sequence,
            "worker": type(self).__name__,
            "runner": type(self.model_runner).__name__,
            "runner_module": type(self.model_runner).__module__,
            "prefix_cache_enabled": actual_prefix_cache,
            "managed_modules": sorted(self.box_service.endpoint.log.modules),
            "observed_versions": self.box_service.observed_versions,
            "observed_paths": self.box_service.observed_paths,
        }

    def box_prepare(self, data: bytes) -> dict[str, Any]:
        return self.box_service.prepare(data)

    def box_cancel_prepare(self, data: bytes) -> bool:
        return self.box_service.cancel_prepare(data)

    def box_exchange(self, data: bytes, cache_cleared: bool) -> bytes:
        return self.box_service.exchange(data, cache_cleared)

    def box_arm(self, data: bytes) -> dict[str, Any]:
        return self.box_service.arm(data)

    def box_abort_arm(self, data: bytes, reason: str) -> bytes:
        return self.box_service.abort_arm(data, reason)

    def box_finish(self, data: bytes, output: Any) -> bytes:
        return self.box_service.finish(data, output)
