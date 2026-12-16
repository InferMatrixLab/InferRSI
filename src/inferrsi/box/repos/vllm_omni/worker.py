"""Diffusion worker Box service and worker extension for vLLM-Omni."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from ...endpoint import Endpoint
from ...kernel import syntax
from ...kernel.swap import ManagedModule, discover_targets, has_annotated_target
from ...kernel.transaction import class_witness
from ...kernel.witness import WitnessWindow
from ...patch import install_rebuild, install_specs, uninstall_rebuild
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
from .backend import resolve_diffusion_backend
from .config import WORKLOADS, VllmOmniConfig, parse_omni_workload, parse_qualified_target
from .dit_graph import DitDenoiseGraphController, DitReplayWindowStart
from .graphs import hsdp_rank_groups
from .stage_connector import transport_call
from .stage_state import stage_state


def _command(data: Command | bytes) -> Command:
    return data if isinstance(data, Command) else Command.parse(data)


def rpc_error_code(exc: BaseException) -> str:
    if isinstance(exc, BoxError):
        return exc.code
    return "deadline_exceeded" if isinstance(exc, TimeoutError) else "worker_error"


class _DiffusionRequestState:
    def __init__(self, service: DiffusionWorkerService):
        self.service = service
        self.reset_items = ("requests",)
        self.drained = False

    def snapshot(self) -> tuple[str, ...]:
        if not self.drained:
            raise BoxError("unsafe_point", "diffusion request state was not drained by host")
        return self.reset_items

    def reset(self) -> tuple[str, ...]:
        self.service.synchronize()
        return self.snapshot()

    def restore(self, snapshot: object) -> None:
        self.service.synchronize()
        if self.snapshot() != snapshot:
            raise BoxError("in_doubt", "empty diffusion request state could not be reverified")


@dataclass(frozen=True)
class _Observation:
    command: Command
    external_id: str
    window: WitnessWindow
    bindings: dict[str, dict]
    observe_targets: tuple[str, ...]
    registered: tuple[str, ...]
    dit_window: DitReplayWindowStart | None = None


class DiffusionWorkerService:
    """Manage dynamically registered modules and AST witness windows in one DiffusionWorker."""

    def __init__(
        self,
        worker: Any,
        backend: Any,
        config: VllmOmniConfig,
        identity: Identity,
        *,
        dit_graphs: DitDenoiseGraphController | None = None,
        observed_versions: dict[str, str | None] | None = None,
        observed_paths: dict[str, str | None] | None = None,
    ):
        self.worker = worker
        self.backend = backend
        self.config = config
        self.dit_graphs = dit_graphs
        self.role = "worker"
        self.sync_sequence = 0
        self.runner = worker.model_runner
        self.stage_id = int(
            getattr(worker, "stage_id", getattr(getattr(worker, "od_config", None), "stage_id", 0))
        )
        self.observed_versions = dict(observed_versions or {})
        self.observed_paths = dict(observed_paths or {})
        self.state = _DiffusionRequestState(self)
        self.observation: _Observation | None = None
        self.output: Any = None
        self._window_result: tuple[float, dict[str, dict[str, object]]] | None = None
        self._clear_mutation_state()
        initial_modules = self._initial_modules()
        self.endpoint = Endpoint(
            identity,
            initial_modules,
            dict.fromkeys(WORKLOADS),
            self.state,
            module_resolver=self._resolve_module,
            create_module_policy=self._create_module_path,
            allowed_target=config.is_target_allowed,
            observe_check=self._observed,
        )

    def _boot_candidates(self) -> list[str]:
        targets = self.config.allowed_targets or ()
        raw = [
            *(entry.partition(":")[0] for entry in targets if ":" in entry),
            *(self.config.allowed_modules or ()),
            type(self.runner).__module__,
        ]
        return list(dict.fromkeys(name for name in raw if name and name in sys.modules))

    def _initial_modules(self) -> dict[str, ManagedModule]:
        modules: dict[str, ManagedModule] = {}
        for name in self.config.preload_modules:
            if name not in modules:
                modules[name] = self._resolve_module(name, instrument=True)
        for name in self._boot_candidates():
            if name in modules or not (
                self.config.is_module_allowed(name)
                and self.config.module_may_have_allowed_targets(name)
            ):
                continue
            candidate = self._resolve_module(name, instrument=True, strict=False)
            if candidate is not None and candidate.registered_bindings:
                modules[name] = candidate
                break
        return modules

    def _source_root_for(self, module_name: str, module: Any, *, record_observed: bool = True):
        top_pkg = module_name.split(".", 1)[0]
        if self.config.source_roots is not None:
            configured = self.config.source_roots.get(module_name) or self.config.source_roots.get(
                top_pkg
            )
            if configured is None:
                raise BoxError(
                    "binding_mismatch", f"no configured source root covers module {module_name!r}"
                )
            try:
                root = Path(configured).resolve(strict=True)
            except OSError as exc:
                raise BoxError(
                    "binding_mismatch",
                    f"configured source root for {module_name!r} does not exist",
                ) from exc
        else:
            chosen = getattr(sys.modules.get(top_pkg), "__file__", None) or getattr(
                module, "__file__", None
            )
            if not isinstance(chosen, str) or not chosen:
                raise BoxError("binding_mismatch", f"module {module_name!r} has no source file")
            try:
                root = Path(chosen).resolve(strict=True).parent
            except OSError as exc:
                raise BoxError(
                    "binding_mismatch", f"source file for {module_name!r} cannot be resolved"
                ) from exc
        if record_observed:
            self.observed_paths[top_pkg] = str(root)
        return root

    def _create_module_path(self, name: str) -> Path:
        if not self.config.is_module_allowed(name):
            raise BoxError("restart_required", "new module is outside the configured module policy")
        top, *parts = name.split(".")
        package = sys.modules.get(top)
        source_root = self._source_root_for(name, package, record_observed=False)
        origin = syntax.raw_namespace(package).get("__file__") if package is not None else None
        if origin is None:
            raise BoxError("restart_required", "new module has no loaded source package")
        path = Path(origin).resolve().parent.joinpath(*parts).with_suffix(".py").resolve()
        if not path.is_relative_to(source_root):
            raise BoxError("restart_required", "new module is outside its configured source root")
        return path

    def _resolve_module(
        self, module_name: str, *, instrument: bool = False, strict: bool = True
    ) -> ManagedModule | None:
        if not self.config.is_module_allowed(module_name):
            raise BoxError(
                "restart_required",
                f"module {module_name!r} is outside the configured module policy",
            )
        module = sys.modules.get(module_name)
        if module is None:
            if not strict:
                return None
            raise BoxError(
                "restart_required", f"module {module_name!r} is not loaded in the worker"
            )
        source_root = self._source_root_for(
            module_name, module, record_observed=instrument and strict
        )
        def allowed(target):
            return self.config.is_target_allowed(module_name, target)

        targets = discover_targets(
            source_root,
            module,
            allow_target=allowed,
        )
        if not targets and not has_annotated_target(module, allowed):
            if not strict:
                return None
            raise BoxError(
                "restart_required",
                f"module {module_name!r} has no allowed patchable synchronous targets",
            )
        if instrument and not strict:
            self._source_root_for(module_name, module, record_observed=True)
        return ManagedModule(
            source_root,
            module,
            targets,
            instrument=instrument,
            allow_target=lambda name: self.config.is_target_allowed(module_name, name),
        )

    def _validate_target_policy(self, command: Command) -> None:
        if command.operation == "uninstall":
            rebuild, sizes = uninstall_rebuild(command.payload)
            if self.dit_graphs is None:
                if rebuild:
                    raise BoxError(
                        "restart_required", "eager diffusion pilot does not support rebuild"
                    )
            else:
                if not rebuild:
                    raise BoxError(
                        "restart_required",
                        "DiT graph profile uninstall requires rebuild=['recapture']",
                    )
                if sizes is not None:
                    raise BoxError(
                        "invalid_request",
                        "DiT graph profile uses a single declared bucket; omit sizes",
                    )
            return
        if command.operation != "install":
            return
        rebuild, sizes, release_old = install_rebuild(command.payload)
        if self.dit_graphs is None:
            if rebuild or release_old:
                raise BoxError(
                    "restart_required", "eager diffusion pilot does not support rebuild"
                )
        else:
            if not rebuild:
                raise BoxError(
                    "restart_required",
                    "DiT graph profile edits require rebuild=['recapture']",
                )
            if sizes is not None:
                raise BoxError(
                    "invalid_request",
                    "DiT graph profile uses a single declared bucket; omit sizes",
                )
            if release_old:
                raise BoxError(
                    "invalid_request",
                    "DiT graph profile releases old graphs unconditionally; omit release_old",
                )
        for patch in install_specs(command.payload)[1]:
            if patch.role not in {self.role, "all"}:
                raise BoxError(
                    "restart_required", f"unsupported role {patch.role!r} in diffusion pilot"
                )
            if not self.config.is_module_allowed(patch.module):
                raise BoxError(
                    "restart_required",
                    f"module {patch.module!r} is outside the configured module policy",
                )
            for target_name in patch.targets:
                if not self.config.is_target_allowed(patch.module, target_name):
                    raise BoxError(
                        "restart_required",
                        f"target {patch.module}:{target_name} is outside allowed_targets",
                    )

    def _rejection(self, command: Command, exc: BoxError) -> dict[str, bytes]:
        phase = "in_doubt" if exc.code == "in_doubt" else "rejected"
        body = receipt(
            command, self.endpoint.identity, exc.code, phase=phase, details={"reason": str(exc)}
        )
        return {"rejection": encode(body)}

    def verify_runtime(self) -> None:
        self.backend.validate_worker(self.worker, self.config)
        if self.dit_graphs is not None:
            self.dit_graphs.verify_runtime()
        if self.worker.model_runner is not self.runner:
            raise BoxError("binding_mismatch", "diffusion worker model_runner instance changed")
        self.endpoint.log.verify()

    def synchronize(self) -> None:
        with self.backend.device_context(self.worker):
            self.backend.synchronize(self.worker)
            self.sync_sequence += 1

    def _clear_mutation_state(self) -> None:
        self.prepared: Command | None = None
        self.plan = self.pending_reversal = None

    def source(self, data: Command | bytes) -> bytes:
        command = _command(data)
        if self.observation is not None or self.prepared is not None:
            raise BoxError("in_doubt", "worker has overlapping work during source inspection")
        if command.operation != "source":
            raise BoxError("in_doubt", "worker command bypassed the admitted check lifecycle")
        self.verify_runtime()
        return self.endpoint.handle(command.wire())

    def prepare(self, data: Command | bytes) -> dict[str, Any]:
        command = _command(data)
        if self.prepared is not None or self.observation is not None:
            raise BoxError("in_doubt", "worker cannot prepare overlapping work")
        graph_prep: dict[str, Any] | None = None
        try:
            if self.endpoint._isolated:
                raise BoxError("in_doubt", "endpoint is isolated")
            self.verify_runtime()
            self._validate_target_policy(command)
            plan = self.endpoint.preflight_mutation(command, role=self.role)
            if self.dit_graphs is not None:
                graph_prep = self.dit_graphs.prepare()
            witness = class_witness(plan)
            self.synchronize()
        except BoxError as exc:
            return self._rejection(command, exc)
        self.prepared, self.plan = command, plan
        result: dict[str, Any] = {"authorized": command.transaction_id}
        if witness is not None:
            result["class_witness"] = witness
        if graph_prep is not None:
            result["dit_graph"] = graph_prep
        return result

    def cancel_prepare(self, data: Command | bytes) -> bool:
        if self.prepared == _command(data):
            self._clear_mutation_state()
            return True
        return False

    def _plan_targets(self) -> tuple[str, ...]:
        if self.plan is None:
            return ()
        return tuple(
            f"{change.module.module.__name__}:{target}"
            for change in self.plan[0]
            for target in (*change.plan.codes, *change.plan.additions)
        )

    def group_commit(self, data: Command | bytes) -> bytes:
        command = _command(data)
        if (
            self.observation is not None
            or self.prepared != command
            or self.plan is None
            or self.pending_reversal is not None
        ):
            raise BoxError("in_doubt", "mutation did not prove preflight")
        self.state.drained = True
        try:
            if self.endpoint._isolated:
                raise BoxError("in_doubt", "endpoint is isolated")
            self.verify_runtime()
            checkpoint = self.endpoint.log.checkpoint(self.plan[0])
            self.pending_reversal = (command, checkpoint)
            self.prepared = None
            graph_proof: dict[str, Any] | None = None
            if self.dit_graphs is not None:
                targets = self._plan_targets()

                def _swap() -> bytes:
                    applied = self.endpoint.apply_prepared(
                        command,
                        self.plan,
                        checkpoint=checkpoint,
                    )
                    parsed = decode(applied)
                    if parsed["code"] != "ok":
                        code = (
                            "in_doubt"
                            if parsed["code"] == "in_doubt" or parsed.get("phase") == "in_doubt"
                            else "rebuild_failed"
                        )
                        raise BoxError(
                            code,
                            parsed.get("details", {}).get(
                                "reason",
                                f"patch swap did not commit ({parsed['code']})",
                            ),
                        )
                    return applied

                try:
                    raw, graph_proof = self.dit_graphs.release_and_recapture(
                        targets=targets,
                        swap_code=_swap,
                        reason=f"box_{command.operation}",
                    )
                except BoxError as exc:
                    if exc.code == "in_doubt":
                        self.endpoint._isolated = True
                    raise
            else:
                raw = self.endpoint.apply_prepared(
                    command,
                    self.plan,
                    checkpoint=checkpoint,
                )
            self.synchronize()
            reply = decode(raw)
            if reply["code"] in {"ok", "rolled_back"}:
                details = reply["details"]
                details["stage_id"] = self.stage_id
                if graph_proof is not None:
                    details["dit_graph"] = graph_proof
                encoded = encode(reply)
                self.endpoint._journal[command.operation_id] = (command.wire(), encoded)
                return encoded
            return raw
        finally:
            self.state.drained = False

    def group_rollback(self, data: Command | bytes) -> bytes:
        command = _command(data)
        self.state.drained = True
        try:
            if self.endpoint._isolated:
                raise BoxError("in_doubt", "endpoint is isolated")
            if self.pending_reversal is not None and self.pending_reversal[0] == command:
                checkpoint = self.pending_reversal[1]
            elif self.prepared == command and self.plan is not None:
                self.verify_runtime()
                checkpoint = self.endpoint.log.checkpoint(self.plan[0])
            else:
                raise BoxError("in_doubt", "rollback has no matching preflight")
            if self.dit_graphs is not None:
                details, graph_proof = self.dit_graphs.rollback_after_teardown(
                    targets=self._plan_targets(),
                    restore_code=lambda: self.endpoint.log.reverse(checkpoint),
                    reason=f"box_{command.operation}_rollback",
                )
                details["dit_graph"] = graph_proof
            else:
                details = self.endpoint.log.reverse(checkpoint)
            self.synchronize()
            details["elapsed_seconds"] = 0.0
            return self.endpoint.settle_reversal(command, details)
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.endpoint._isolated = True
            raise
        finally:
            self.state.drained = False
            if self.endpoint._isolated:
                self._clear_mutation_state()
            else:
                self.group_finalize(command)

    def cancel_arm(self, data: Command | bytes) -> bool:
        command = _command(data)
        active = self.observation
        if active is not None:
            if active.command != command:
                raise BoxError("in_doubt", "check cancellation refers to another request")
            for name in reversed(active.registered):
                module = self.endpoint.log.modules.pop(name)
                module.deactivate()
                module.verify()
            self.observation = None
        return True

    def group_finalize(self, data: Command | bytes) -> bool:
        command = _command(data)
        if self.pending_reversal is not None and self.pending_reversal[0] != command:
            raise BoxError("in_doubt", "settlement refers to another transaction")
        if self.dit_graphs is not None:
            self.dit_graphs.finalize()
        self._clear_mutation_state()
        return True

    def arm(self, data: Command | bytes, external_id: str | None = None) -> dict[str, Any]:
        command = _command(data)
        if (
            self.observation is not None
            or self.prepared is not None
            or command.operation != "check"
        ):
            raise BoxError("in_doubt", "worker cannot arm an overlapping check")
        try:
            self.endpoint._require_admission(command, monotonic())
            _, parsed = parse_omni_workload(command)
            observe_targets = parsed["observe_targets"]
            pending: dict[str, ManagedModule] = {}
            for qualified in observe_targets:
                mod_name, target_name = parse_qualified_target(qualified)
                managed = pending.get(mod_name)
                if managed is None:
                    managed = self.endpoint.log.inspect_module(mod_name)
                    if mod_name not in self.endpoint.log.modules:
                        pending[mod_name] = managed
                if target_name not in managed.registered_bindings:
                    raise BoxError(
                        "invalid_request", f"target {qualified!r} is not a witnessable binding"
                    )
            if not self.endpoint.log.modules and not pending:
                raise BoxError(
                    "invalid_request", "no managed module is registered for witness observation"
                )
            self.verify_runtime()
            for managed in pending.values():
                managed.verify()
        except BoxError as exc:
            return self._rejection(command, exc)
        try:
            for managed in pending.values():
                self.endpoint.log.register_module(managed)
                self._source_root_for(managed.module.__name__, managed.module, record_observed=True)
        except BaseException as exc:
            for managed in reversed(list(pending.values())):
                self.endpoint.log.modules.pop(managed.module.__name__, None)
                try:
                    managed.deactivate()
                except BaseException:
                    pass
            self.endpoint._isolated = True
            if not isinstance(exc, Exception):
                raise
            raise BoxError(
                "in_doubt", "first-time module registration failed while arming check"
            ) from exc
        targets = {
            f"{mod}:{target}": binding
            for mod, module in self.endpoint.log.modules.items()
            for target, binding in module.registered_bindings.items()
        }
        bindings = {key: binding.describe() for key, binding in targets.items()}
        window = WitnessWindow(tuple(bindings), track_graphs=self.dit_graphs is not None)
        dit_window = (
            self.dit_graphs.begin_replay_window() if self.dit_graphs is not None else None
        )
        req_id = external_id or f"box-{uuid4().hex}"
        self.observation = _Observation(
            command, req_id, window, bindings, observe_targets, tuple(pending), dit_window
        )
        return {
            "external_id": req_id,
            "observed": sorted(bindings),
            "stage_id": self.stage_id,
        }

    def abort_arm(self, data: Command | bytes, reason: str) -> bytes:
        command = _command(data)
        if self.observation is None or self.observation.command != command:
            raise BoxError("in_doubt", "worker has no matching armed observation to abort")
        try:
            self.synchronize()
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

    def finish(self, data: Command | bytes, output: Any) -> bytes:
        command = _command(data)
        active = self.observation
        if active is None or active.command != command:
            raise BoxError("in_doubt", "worker has no corresponding observation")
        try:
            self.synchronize()
            self.verify_runtime()
            self._window_result = active.window.finish()
            self.output = output
            return self.endpoint.handle(command.wire())
        finally:
            self.observation = self.output = self._window_result = None

    def dispatch(self, action: str, data: Command | bytes, *args: Any) -> Any:
        method = getattr(self, _GROUP_METHODS[action])
        return method(data, *args)

    @staticmethod
    def _validate_output(item: Any, expected_external_id: str, workload_name: str) -> dict:
        if workload_name == "models":
            entry = fields(item, {"external_id", "status", "models"})
            if (
                entry["external_id"] != expected_external_id
                or entry["status"] != 200
                or not isinstance(entry["models"], list)
            ):
                raise BoxError("in_doubt", "models check payload failed validation")
            return entry
        entry = fields(
            item,
            {
                "external_id",
                "status",
                "request_id",
                "content_type",
                "bytes_len",
                "sha256",
                "artifact_path",
                "inference_time_s",
            },
        )
        if (
            entry["external_id"] != expected_external_id
            or entry["status"] != 200
            or type(entry["bytes_len"]) is not int
            or entry["bytes_len"] <= 0
            or not isinstance(entry["sha256"], str)
            or len(entry["sha256"]) != 64
        ):
            raise BoxError("in_doubt", "video_sync check payload failed validation")
        return entry

    def _observed(self, command: Command, targets: dict) -> dict:
        active, window_result = self.observation, self._window_result
        if active is None or window_result is None:
            raise BoxError("in_doubt", "worker observation window missing")
        workload_name, _ = parse_omni_workload(command)
        try:
            validated_output = self._validate_output(self.output, active.external_id, workload_name)
        except BoxError as exc:
            raise BoxError("in_doubt", "worker received malformed diffusion output") from exc

        verified = {name: binding.describe() for name, binding in targets.items()}
        if active.bindings != verified:
            raise BoxError("in_doubt", "managed bindings drifted during request observation")

        elapsed, raw_witnesses = window_result
        witnesses: dict[str, dict[str, Any]] = {}
        for key, proof in verified.items():
            counts = raw_witnesses.get(key, {"hit": False, "calls": 0})
            witnesses[key] = {
                **proof,
                **counts,
                "hit": bool(counts["hit"]),
                "calls": int(counts["calls"]),
                "pid": os.getpid(),
                "stage_id": self.stage_id,
                "rank": self.worker.rank,
                "device": str(self.worker.device),
                "device_sync_sequence": self.sync_sequence,
            }
        details: dict[str, Any] = {
            "output": validated_output,
            "elapsed_seconds": elapsed,
            "source_hashes": {
                mod: source_hash(module.source) for mod, module in self.endpoint.log.modules.items()
            },
            "witnesses": witnesses,
        }
        if active.observe_targets:
            details["observed_targets"] = list(active.observe_targets)
        if self.dit_graphs is not None and active.dit_window is not None:
            dit_witness = self.dit_graphs.finish_replay_window(
                active.dit_window,
                require_replay=workload_name == "video_sync",
            )
            details["dit_graph_witness"] = dit_witness.to_dict()
        return details


_GROUP_METHODS = {
    "prepare": "prepare",
    "cancel_prepare": "cancel_prepare",
    "commit": "group_commit",
    "rollback": "group_rollback",
    "finalize": "group_finalize",
    "source": "source",
    "arm": "arm",
    "finish": "finish",
    "abort_arm": "abort_arm",
    "cancel_arm": "cancel_arm",
}


def group_frame(service: DiffusionWorkerService, action: str, data: bytes, *args: Any) -> dict:
    command = None
    try:
        command = _command(data)
        result = service.dispatch(action, data, *args)
        error = None
    except BaseException as exc:
        result, error = None, rpc_error_code(exc)
    return {
        "role": service.role,
        "stage_id": service.stage_id,
        "rank": service.worker.rank,
        "pid": os.getpid(),
        "device": str(service.worker.device),
        "phase": action,
        "operation_id": command.operation_id if command else None,
        "transaction_id": command.transaction_id if command else None,
        "requested": asdict(command.expected) if command else None,
        "identity": asdict(service.endpoint.identity),
        "result": result,
        "error": error,
    }


class DiffusionWorkerExtension:
    """Base worker_extension_cls mixed into vLLM-Omni DiffusionWorker."""

    box_backend: Any
    box_config_cls = VllmOmniConfig

    def box_boot(self, identity: dict, config_values: dict) -> dict:
        try:
            return self.box_verify_boot(identity, config_values)
        except BaseException as exc:
            return {
                "error": {
                    "code": exc.code if isinstance(exc, BoxError) else "in_doubt",
                    "reason": str(exc) if isinstance(exc, BoxError) else "worker boot failed",
                }
            }

    def _box_hsdp_groups(self) -> list[int] | None:
        """Report this rank's own ``(shard group, replicate group)``, or None without HSDP.

        Derived from the worker's own resolved ``od_config.parallel_config`` rather than
        from a caller-supplied constant, so a receipt proves the mesh position this rank
        actually booted with. ``validate_worker`` has already refused an unresolved HSDP
        world size, so an unresolvable mapping fails boot closed instead of being guessed.
        A rank that genuinely has no HSDP groups reports ``None`` explicitly.
        """
        parallel = getattr(getattr(self, "od_config", None), "parallel_config", None)
        if parallel is None or not bool(getattr(parallel, "use_hsdp", False)):
            return None
        return list(hsdp_rank_groups(parallel, self.rank))

    def box_verify_boot(self, identity: dict, config_values: dict) -> dict:
        config = self.box_config_cls.from_dict(config_values)
        self.box_backend.validate_worker(self, config)
        dit_graphs: DitDenoiseGraphController | None = None
        if config.dit_graph_profile is not None:
            ops_factory = getattr(self.box_backend, "denoise_graph_ops", None)
            if not callable(ops_factory):
                raise BoxError(
                    "restart_required",
                    "backend does not provide denoise_graph_ops for dit_graph_profile",
                )
            recapture_cb, verify_cb = self._resolve_dit_graph_callbacks(config.dit_graph_profile)
            dit_graphs = DitDenoiseGraphController(
                self,
                config.dit_graph_profile,
                ops_factory(),
                recapture_bucket=recapture_cb,
                verify_replay=verify_cb,
                expected_cache_key=getattr(self, "box_dit_cache_key", None),
            )
        observed_versions = config.check_versions()
        observed_paths = config.check_source_roots(sys.modules)
        expected = Identity.parse(identity)
        self.box_service = DiffusionWorkerService(
            self,
            self.box_backend,
            config,
            expected,
            dit_graphs=dit_graphs,
            observed_versions=observed_versions,
            observed_paths=observed_paths,
        )
        self.box_service.verify_runtime()
        self.box_service.synchronize()
        od_config = getattr(self, "od_config", None)
        boot = {
            "identity": asdict(expected),
            "pid": os.getpid(),
            "stage_id": self.box_service.stage_id,
            "rank": self.rank,
            "device": str(self.device),
            "device_prefix": self.box_backend.device_prefix,
            "device_sync_sequence": self.box_service.sync_sequence,
            "worker": type(self).__name__,
            "runner": type(self.model_runner).__name__,
            "runner_module": type(self.model_runner).__module__,
            "enforce_eager": bool(getattr(od_config, "enforce_eager", False)),
            "diffusion_use_graph": bool(getattr(od_config, "diffusion_use_graph", False)),
            "hsdp_groups": self._box_hsdp_groups(),
            "managed_modules": sorted(self.box_service.endpoint.log.modules),
            "observed_versions": self.box_service.observed_versions,
            "observed_paths": self.box_service.observed_paths,
        }
        if dit_graphs is not None:
            boot["dit_graph"] = dit_graphs.describe()
        return boot

    def _resolve_dit_graph_callbacks(
        self, profile: Any
    ) -> tuple[Any, Any]:
        """Resolve recapture and replay-verification hooks before admitting a DiT graph profile."""
        recapture = getattr(self, "box_recapture_dit_bucket", None)
        verify = getattr(self, "box_verify_dit_replay", None)
        pipeline = getattr(getattr(self, "model_runner", None), "pipeline", None)
        if not callable(recapture):
            recapture = getattr(pipeline, "box_recapture_dit_bucket", None)
        if not callable(verify):
            verify = getattr(pipeline, "box_verify_dit_replay", None)
        if not callable(recapture) or not callable(verify):
            raise BoxError(
                "restart_required",
                f"DiT graph profile {profile.pipeline_kind!r} requires callable "
                "box_recapture_dit_bucket and box_verify_dit_replay hooks on the worker or "
                "pipeline before admission",
            )
        return recapture, verify

    def box_group_rpc(self, action: str, data: bytes, *args: Any) -> dict:
        return group_frame(self.box_service, action, data, *args)

    def box_stage_state(self, module: str | None = None) -> dict:
        return stage_state(self.box_service, module)

    def box_stage_connector(self, connector_id: str, action: str, request: dict) -> Any:
        return transport_call(connector_id, action, request)


class AscendDiffusionWorkerExtension(DiffusionWorkerExtension):
    box_backend = resolve_diffusion_backend("npu")
    box_config_cls = VllmOmniConfig


class CudaDiffusionWorkerExtension(DiffusionWorkerExtension):
    box_backend = resolve_diffusion_backend("cuda")
    box_config_cls = VllmOmniConfig


__all__ = [
    "AscendDiffusionWorkerExtension",
    "CudaDiffusionWorkerExtension",
    "DiffusionWorkerExtension",
    "DiffusionWorkerService",
    "MUTATIONS",
    "group_frame",
    "rpc_error_code",
]
