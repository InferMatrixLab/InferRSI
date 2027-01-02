"""Shared vLLM worker service and AST witness RPCs."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from ...endpoint import Endpoint
from ...kernel import jit, syntax
from ...kernel.swap import ManagedModule, discover_targets, has_annotated_target
from ...kernel.transaction import class_witness
from ...kernel.witness import WitnessWindow, capture_snapshot
from ...patch import install_rebuild, install_specs, module_key, module_role, uninstall_rebuild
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
from .backend import DeviceBackend
from .config import WORKLOADS, VllmConfig, parse_qualified_target, parse_workload


def _command(data: Command | bytes) -> Command:
    return data if isinstance(data, Command) else Command.parse(data)


class _RequestState:
    def __init__(self, service: WorkerService, *, reset_items: tuple[str, ...]):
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


@dataclass(frozen=True)
class _Observation:
    command: Command
    external_ids: tuple[str, ...]
    window: WitnessWindow
    bindings: dict[str, dict]
    observe_targets: tuple[str, ...]
    registered: tuple[str, ...]
    replay_buckets: dict[str, int] | None


class WorkerService:
    """Manage dynamically registered modules and AST-counted check windows inside one worker."""

    def __init__(
        self,
        worker: Any,
        backend: DeviceBackend,
        config: VllmConfig,
        identity: Identity,
        *,
        native_http: bool = False,
        role: str = "worker",
        graphs=None,
        prefix_cache_enabled: bool,
        observed_versions: dict[str, str | None] | None = None,
        observed_paths: dict[str, str | None] | None = None,
        create_root: str | None = None,
        allow_buffer_attachments: bool = False,
    ):
        self.worker, self.backend, self.config = worker, backend, config
        self.native_http, self.role, self.graphs = native_http, role, graphs
        self.prefix_cache_enabled = bool(prefix_cache_enabled)
        self.sync_sequence = 0
        self.runner = worker.model_runner
        self.observed_versions = dict(observed_versions or {})
        self.observed_paths = dict(observed_paths or {})
        self._create_root = Path(create_root) if create_root is not None else None
        reset_items = ("requests", "prefix_cache") if self.prefix_cache_enabled else ("requests",)
        self.state = _RequestState(self, reset_items=reset_items)
        self.observation: _Observation | None = None
        self.output: Any = None
        self._window_result: tuple[float, dict[str, dict[str, object]]] | None = None
        self._clear_mutation_state()
        snapshot = getattr(backend, "snapshot_active_branch", None)
        self.branch = snapshot() if snapshot and role == "worker" else None
        snapshot = getattr(backend, "snapshot_class_guard", None)
        self.read_class_guard = snapshot() if snapshot and role == "worker" else None
        initial_modules = self._initial_modules()
        self.endpoint = Endpoint(
            identity,
            initial_modules,
            dict.fromkeys(WORKLOADS),
            self.state,
            module_resolver=self._resolve_module,
            create_module_policy=self._create_module_path,
            allowed_target=self._target_allowed,
            repair_root={
                "model_runner": self.runner,
                "vllm_config": getattr(worker, "vllm_config", None),
            },
            observe_check=self._observed,
            auto_bind_modules=config.auto_bind_modules,
            allow_buffer_attachments=allow_buffer_attachments,
        )
        self.endpoint.log.allowed_created_target = partial(self._target_allowed, created=True)

    def _boot_candidates(self) -> list[str]:
        targets = self.config.allowed_targets or ()
        raw = [
            type(self.runner).__module__,
            *(entry.partition(":")[0] for entry in targets if ":" in entry),
            *(self.config.allowed_modules or ()),
        ]
        return list(dict.fromkeys(name for name in raw if name and name in sys.modules))

    def _initial_modules(self) -> dict[str, ManagedModule]:
        if self.config.auto_bind_modules:
            return {}
        if self.config.preload_core_modules is not None:
            names = (self.config.preload_modules if self.role == "worker"
                     else self.config.preload_core_modules)
            return {name: self._resolve_module(name, instrument=True) for name in names}
        if self.role == "core":
            return {}
        modules: dict[str, ManagedModule] = {}
        for name in self.config.preload_modules:
            if name not in modules:
                modules[name] = self._resolve_module(name, instrument=True)
        runner_module = type(self.runner).__module__
        for name in self._boot_candidates():
            if name in modules or not (
                self.config.is_module_allowed(name)
                and self.config.module_may_have_allowed_targets(name)
            ):
                continue
            candidate = self._resolve_module(name, instrument=True, strict=False)
            if candidate is not None and candidate.registered_bindings:
                modules[name] = candidate
                if name != runner_module:
                    break
            if modules and name == runner_module:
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
                    "binding_mismatch", f"configured source root for {module_name!r} does not exist"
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

    def _policy_key(self, name):
        if self.config.preload_core_modules is None:
            return name
        return module_key(self.role, name)

    def _target_allowed(self, name, target, *, created=False):
        return self.config.is_target_allowed(self._policy_key(name), target, created=created)

    def _create_module_path(self, name):
        if not self.config.is_module_allowed(self._policy_key(name), create=True):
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
        if self._create_root is not None and not path.is_relative_to(self._create_root):
            raise BoxError("restart_required", "new module is outside the enrolled checkout")
        return path

    def _resolve_module(
        self, module_name: str, *, instrument: bool = False, strict: bool = True
    ) -> ManagedModule | None:
        key = self._policy_key(module_name)
        if not self.config.is_module_allowed(key):
            if module_name in sys.modules and self.config.is_module_allowed(key, create=True):
                raise BoxError("binding_mismatch", f"unregistered module {module_name!r} is loaded")
            raise BoxError(
                "restart_required",
                f"module {module_name!r} is outside the configured module policy",
            )
        module = sys.modules.get(module_name)
        if module is None:
            if not strict:
                return None
            enrolled_preload = (
                instrument and self._create_root is not None
                and self.config.preload_core_modules is not None
            )
            code = "binding_mismatch" if enrolled_preload else "restart_required"
            raise BoxError(code, f"module {module_name!r} is not loaded in the worker")
        source_root = self._source_root_for(
            module_name, module, record_observed=instrument and strict
        )
        if self.config.auto_bind_modules:
            package, *parts = module_name.split(".")
            relative = Path(*parts) if parts else Path(package)
            expected = source_root / relative.with_suffix(".py")
            try:
                actual = Path(module.__file__).resolve(strict=True)
            except (AttributeError, TypeError, OSError) as exc:
                raise BoxError("restart_required", "module has no verified Python source") from exc
            if actual != expected or expected.resolve() != expected:
                raise BoxError("restart_required", "loaded module does not match its Git path")
        def allowed(target):
            return self._target_allowed(module_name, target)

        targets = discover_targets(
            source_root,
            module,
            allow_source_deltas=self.config.allow_source_deltas,
            allow_target=allowed,
            branch=self.branch,
            read_class_guard=self.read_class_guard,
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
            allow_source_deltas=self.config.allow_source_deltas,
            allow_frozen_captures=self.config.allow_frozen_captures,
            instrument=instrument,
            allow_target=lambda name: self._target_allowed(module_name, name),
            branch=self.branch,
            read_class_guard=self.read_class_guard,
        )

    def _validate_target_policy(self, command: Command) -> None:
        if command.operation != "install":
            return
        for patch in install_specs(command.payload)[1]:
            if patch.role not in {self.role, "all"}:
                continue
            managed = self.endpoint.log.modules.get(patch.module)
            if managed is None and not self.config.is_module_allowed(
                self._policy_key(patch.module), create=patch.action == "create",
            ):
                raise BoxError(
                    "restart_required",
                    f"module {patch.module!r} is outside the configured module policy",
                )
            for target in patch.targets:
                allowed = (managed.allow_target(target) if managed is not None
                           else self._target_allowed(patch.module, target))
                if not allowed:
                    raise BoxError(
                        "restart_required",
                        f"target '{patch.module}:{target}' is outside allowed_targets",
                    )

    def _rejection(self, command: Command, exc: BoxError) -> dict[str, bytes]:
        phase = "in_doubt" if exc.code == "in_doubt" else "rejected"
        body = receipt(
            command, self.endpoint.identity, exc.code, phase=phase, details={"reason": str(exc)}
        )
        return {"rejection": encode(body)}

    def verify_runtime(self) -> None:
        if self.graphs is None:
            self.backend.validate_worker(self.worker, self.config)
        else:
            self.graphs.engine.verify()
        if self.worker.model_runner is not self.runner:
            raise BoxError("binding_mismatch", "worker model_runner instance changed")
        self.endpoint.log.verify()

    def synchronize(self) -> None:
        with self.backend.device_context(self.worker):
            self.backend.synchronize(self.worker)
            self.sync_sequence += 1

    def _clear_mutation_state(self) -> None:
        self.prepared: Command | None = None
        self.plan = self.pending_reversal = self.graph_checkpoint = self.discarded_graphs = None
        self._grouped_prepare = False
        self.capture_plan = ()
        self.release_old = False
        self._graphs_torn_down = False

    def source(self, data: Command | bytes) -> bytes:
        command = _command(data)
        if self.observation is not None or self.prepared is not None:
            raise BoxError("in_doubt", "worker has overlapping work during source inspection")
        if command.operation != "source":
            raise BoxError("in_doubt", "worker command bypassed the admitted check lifecycle")
        self.verify_runtime()
        raw_module = command.payload.get("module")
        if isinstance(raw_module, str) and raw_module.startswith("core@"):
            command = Command(
                command.operation,
                command.operation_id,
                command.transaction_id,
                command.deadline,
                command.expected,
                {**command.payload, "module": module_role(raw_module)[1]},
            )
        return self.endpoint.handle(command.wire())

    def exchange(self, data: bytes, cache_cleared: bool) -> bytes:
        """Thin world_size=1 adapter over the unified WorkerService lifecycle."""
        command = Command.parse(data)
        if command.operation == "source":
            return self.source(command)
        if command.operation not in MUTATIONS:
            raise BoxError("in_doubt", "worker command bypassed the admitted check lifecycle")
        try:
            return self.group_commit(command, cache_cleared)
        finally:
            if self.pending_reversal is not None and self.pending_reversal[0] == command:
                self.group_finalize(command)

    def prepare(self, data: Command | bytes, *, grouped: bool = False) -> dict[str, Any]:
        command = _command(data)
        if self.prepared is not None or self.observation is not None:
            raise BoxError("in_doubt", "worker cannot prepare overlapping work")
        try:
            self.verify_runtime()
            if getattr(self.runner, "execute_model_state", None) is not None:
                raise BoxError("unsafe_point", "worker has pending model execution")
            self._validate_target_policy(command)
            plan = self.endpoint.preflight_mutation(command, role=self.role if grouped else None)
            self.capture_plan, self.release_old = self._prepare_graphs(command, plan)
            witness = class_witness(plan)
            self.synchronize()
        except BoxError as exc:
            return self._rejection(command, exc)
        self.prepared, self.plan, self._grouped_prepare = command, plan, grouped
        result: dict[str, Any] = {"authorized": command.transaction_id}
        if witness is not None:
            result["class_witness"] = witness
        if self.capture_plan:
            result["capture_plan"] = [repr(descriptor) for descriptor in self.capture_plan]
        if self.release_old:
            result["release_old"] = True
        return result

    def _prepare_graphs(self, command, plan):
        if self.role != "worker":
            return (), False
        if command.operation == "install":
            rebuild, sizes, release_old = install_rebuild(command.payload)
            if not plan[0]:
                return (), False
            if self.graphs is None:
                if rebuild:
                    raise BoxError("restart_required", "this worker has no recapturable graphs")
                return (), False
            if not rebuild:
                raise BoxError(
                    "restart_required", "worker graph edits require rebuild=['recapture']"
                )
            return self.graphs.plan(sizes), release_old
        if command.operation == "uninstall":
            rebuild, sizes = uninstall_rebuild(command.payload)
            if not rebuild:
                return (), False
            if self.graphs is None:
                raise BoxError("restart_required", "this worker has no recapturable graphs")
            removed = self.endpoint.log.stack[len(plan[1]) :]
            if not self._graph_states(removed):
                raise BoxError(
                    "invalid_request", "uninstall rebuild requires a graph-bearing patch"
                )
            return self.graphs.plan(sizes), False
        return (), False

    def cancel_prepare(self, data: Command | bytes) -> bool:
        """Clear an uncommitted preflight authorization after a pre-commit disconnect."""
        if self.prepared == _command(data):
            self._clear_mutation_state()
            return True
        return False

    def arm(
        self, data: Command | bytes, external_ids: tuple[str, ...] | None = None
    ) -> dict[str, Any]:
        command = _command(data)
        if (
            self.observation is not None
            or self.prepared is not None
            or command.operation != "check"
        ):
            raise BoxError("in_doubt", "worker cannot arm an overlapping check")
        try:
            self.endpoint._require_admission(command, monotonic())
            _, parsed = parse_workload(command, native_http=self.native_http)
            observe_targets = parsed["observe_targets"]
            if external_ids is not None:
                observe_targets = tuple(
                    name for role, name in map(module_role, observe_targets) if role == self.role
                )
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
            if external_ids is None and not self.endpoint.log.modules and not pending:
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
        site_keys = tuple(s for binding in targets.values() for s in binding.jit_witness_keys())
        window = WitnessWindow((*bindings, *site_keys), track_graphs=self.graphs is not None)
        if external_ids is None:
            external_ids = tuple(f"box-{uuid4().hex}" for _ in parsed["prompts"])
        self.observation = _Observation(
            command,
            external_ids,
            window,
            bindings,
            observe_targets,
            tuple(pending),
            self.graphs.guard.replay_buckets.copy() if self.graphs is not None else None,
        )
        return {
            "external_id": external_ids[0],
            "external_ids": list(external_ids),
            "observed": bool(bindings),
        }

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

    def group_commit(self, data: Command | bytes, cache_cleared: bool) -> bytes:
        command = _command(data)
        if (
            self.observation is not None
            or self.prepared != command
            or self.plan is None
            or self.pending_reversal is not None
            or cache_cleared is not self.prefix_cache_enabled
        ):
            raise BoxError("in_doubt", "mutation did not prove preflight and cache policy")
        self.state.drained = True
        try:
            self.verify_runtime()
            self.pending_reversal = (command, self.endpoint.log.checkpoint(self.plan[0]))
            if self.graphs is not None:
                self.graph_checkpoint = self.graphs.snapshot()
            restoring_jit = (
                self._jit_mutation_bindings() if command.operation == "uninstall" else {}
            )
            uninstall_target = self._uninstall_graph_target(command)
            uninstall_has_graphs = uninstall_target is not None
            uninstall_released = uninstall_target is not None and uninstall_target.released
            restored_graphs = False
            if uninstall_has_graphs and not uninstall_released and not self.capture_plan:
                self.graphs.restore(uninstall_target)
                restored_graphs = True
            uninstall_target = None
            self.prepared = None
            raw = self.endpoint.apply_prepared(
                command,
                self.plan,
                checkpoint=self.pending_reversal[1],
            )
            reply = decode(raw)
            if reply["code"] in {"ok", "rolled_back"}:
                details = reply["details"]
                if reply["code"] == "ok":
                    if command.operation == "install" and self.capture_plan:
                        self._commit_graphs(command, details)
                    elif command.operation == "uninstall" and uninstall_has_graphs:
                        if self.capture_plan:
                            self._commit_uninstall_recapture(command, details, restoring_jit)
                        elif uninstall_released:
                            self._commit_uninstall_eager(details)
                        elif restored_graphs:
                            details["graphs"] = self.graphs.describe()
                    native = restoring_jit or self._jit_mutation_bindings()
                    if native:
                        details["triton"] = self._jit_mutation_proof(native)
                if self._grouped_prepare:
                    details["abstain"] = not self.plan[0] and command.operation != "reset_state"
                details["prefix_cache_enabled"] = self.prefix_cache_enabled
                details["prefix_cache_reset"] = bool(cache_cleared)
                encoded = encode(reply)
                self.endpoint._journal[command.operation_id] = (command.wire(), encoded)
                return encoded
            return raw
        finally:
            self.state.drained = False

    def _jit_mutation_bindings(self):
        bindings = {}
        for change in self.plan[0]:
            for target in dict.fromkeys((*change.plan.codes, *change.plan.additions)):
                binding = change.module.bindings.get(target)
                if binding is not None and binding.kernel is not None:
                    bindings[binding.witness_key] = (
                        change.module,
                        target,
                        binding,
                        binding.jit_scope,
                    )
        return bindings

    @staticmethod
    def _jit_mutation_proof(bindings, counts=None):
        result = {}
        for key, (module, target, previous, scope) in bindings.items():
            binding = module.bindings.get(target)
            if binding is None:
                retired = jit.JitScope((previous.kernel,), ())
                result[key] = {**jit.compilation_proof(retired, key, {}), "removed": True}
            else:
                result[key] = jit.compilation_proof(binding.jit_scope or scope, key, counts or {})
        return result

    def _uninstall_graph_target(self, command):
        if self.graph_checkpoint is None or command.operation != "uninstall":
            return None
        removed = self.endpoint.log.stack[len(self.plan[1]) :]
        return next(iter(self._graph_states(removed)), None)

    def _collect_and_detach_all_graphs(self, checkpoint=None) -> list[object]:
        extra: list[object] = []
        sentinel = self.graphs.released_state()
        if self.graph_checkpoint is not None:
            extra.extend(self.graph_checkpoint.entries)
            self.graph_checkpoint = sentinel
        stacks = [self.endpoint.log.stack]
        if checkpoint is not None:
            stacks.append(checkpoint.stack)
        elif self.pending_reversal is not None:
            stacks.append(self.pending_reversal[1].stack)
        for stack in stacks:
            for entry in stack:
                state = entry.effects.get("graphs")
                if state is not None and not state.released:
                    extra.extend(state.entries)
                    entry.effects["graphs"] = sentinel
        return extra

    def _collect_discarded_uninstall_graphs(self) -> list[object]:
        retained = self._graph_states(self.endpoint.log.stack)
        discarded = []
        if self.graph_checkpoint is not None:
            discarded.append(self.graph_checkpoint)
            self.graph_checkpoint = None
        if self.pending_reversal is not None:
            popped = self.pending_reversal[1].stack[len(self.endpoint.log.stack) :]
            sentinel = self.graphs.released_state()
            for entry in popped:
                state = entry.effects.get("graphs")
                if state is not None:
                    discarded.append(state)
                    entry.effects["graphs"] = sentinel
        return self.graphs.retire(discarded, retained)

    def _commit_uninstall_eager(self, details):
        extra = self._collect_discarded_uninstall_graphs()
        self._graphs_torn_down = True
        teardown_info = self.graphs.teardown(extra)
        details["graphs"] = {
            **self.graphs.describe(),
            "graphs_released": True,
            **teardown_info,
        }

    def _managed_graph_targets(self) -> tuple[str, ...]:
        targets = dict.fromkeys(
            f"{change.module.module.__name__}:{target}"
            for change in self.plan[0]
            for target in (*change.plan.codes, *change.plan.additions)
        )
        for mod_name, managed in self.endpoint.log.modules.items():
            for target in managed.registered_bindings:
                targets.setdefault(f"{mod_name}:{target}", None)
        return tuple(targets)

    def _commit_uninstall_recapture(self, command, details, restoring_jit=None):
        extra = self._collect_discarded_uninstall_graphs()
        self._graphs_torn_down = True
        targets = self._managed_graph_targets()
        native = restoring_jit or self._jit_mutation_bindings()
        site_keys = tuple(
            site
            for key, (_, _, _, scope) in native.items()
            if scope is not None
            for site in jit.witness_keys(scope, key)
        )
        before = capture_snapshot(site_keys, recorded=True)
        details["graphs"] = self.graphs.rebuild(
            self.capture_plan,
            targets,
            command.deadline,
            release_old=True,
            extra_graphs=extra,
        )
        after = capture_snapshot(site_keys, recorded=True)
        if site_keys:
            counts = {key: {"calls": after[key] - before[key]} for key in site_keys}
            details["graphs"]["triton"] = self._jit_mutation_proof(native, counts)

    def _commit_graphs(self, command, details):
        targets = self._managed_graph_targets()
        native = self._jit_mutation_bindings()
        site_keys = tuple(
            site
            for key, (_, _, _, scope) in native.items()
            if scope is not None
            for site in jit.witness_keys(scope, key)
        )
        before = capture_snapshot(site_keys, recorded=True)
        if self.release_old:
            extra = self._collect_and_detach_all_graphs()
            self._graphs_torn_down = True
            details["graphs"] = self.graphs.rebuild(
                self.capture_plan,
                targets,
                command.deadline,
                release_old=True,
                extra_graphs=extra,
            )
            self.endpoint.log.stack[-1].effects["graphs"] = self.graphs.released_state()
        else:
            details["graphs"] = self.graphs.rebuild(self.capture_plan, targets, command.deadline)
            self.endpoint.log.stack[-1].effects["graphs"] = self.graph_checkpoint
        after = capture_snapshot(site_keys, recorded=True)
        if site_keys:
            counts = {key: {"calls": after[key] - before[key]} for key in site_keys}
            details["graphs"]["triton"] = self._jit_mutation_proof(native, counts)

    @staticmethod
    def _graph_states(stack):
        return tuple(entry.effects["graphs"] for entry in stack if "graphs" in entry.effects)

    def group_rollback(self, data: Command | bytes) -> bytes:
        command = _command(data)
        self.state.drained = True
        try:
            if self.pending_reversal is not None and self.pending_reversal[0] == command:
                checkpoint = self.pending_reversal[1]
            elif self.prepared == command and self.plan is not None:
                self.verify_runtime()
                checkpoint = self.endpoint.log.checkpoint(self.plan[0])
            else:
                raise BoxError("in_doubt", "group reversal has no matching preflight")
            uninstall_released = False
            if (
                self.graphs is not None
                and command.operation == "uninstall"
                and self.plan is not None
            ):
                removed = checkpoint.stack[len(self.plan[1]) :]
                target = next(iter(self._graph_states(removed)), None)
                uninstall_released = target is not None and target.released
            eager_rollback = self.graphs is not None and (
                self.release_old
                or self._graphs_torn_down
                or uninstall_released
                or (command.operation == "uninstall" and bool(self.capture_plan))
            )
            teardown_info = None
            if eager_rollback:
                try:
                    self.graphs.engine.synchronize()
                except BoxError as exc:
                    if exc.code == "in_doubt":
                        self.endpoint._isolated = True
                    raise
                extra = self._collect_and_detach_all_graphs(checkpoint=checkpoint)
                self._graphs_torn_down = True
                self.graph_checkpoint = None
                teardown_info = self.graphs.teardown(extra)
            elif self.graph_checkpoint is not None:
                self.discarded_graphs = self.graphs.snapshot()
                self.graphs.restore(self.graph_checkpoint)
            details = self.endpoint.log.reverse(checkpoint)
            checkpoint = None
            if eager_rollback:
                details["graphs"] = {
                    **self.graphs.describe(),
                    "graphs_released": True,
                    **(teardown_info or {}),
                }
            elif self.graph_checkpoint is not None:
                details["graphs"] = self.graphs.describe()
            details["elapsed_seconds"] = 0.0
            return self.endpoint.settle_reversal(command, details)
        finally:
            self.state.drained = False
            if self.endpoint._isolated:
                self._clear_mutation_state()
            else:
                self.group_finalize(command)

    def group_finalize(self, data: Command | bytes) -> bool:
        command = _command(data)
        if self.pending_reversal is not None and self.pending_reversal[0] != command:
            raise BoxError("in_doubt", "group settlement refers to another transaction")
        retired: list[object] = []
        had_discarded = False
        torn_down = self._graphs_torn_down
        retired_buffers = (
            self.pending_reversal[1].retired_buffers if self.pending_reversal is not None else ()
        )
        if self.graph_checkpoint is not None:
            prior_states = self._graph_states(self.pending_reversal[1].stack)
            discarded = (self.graph_checkpoint, *prior_states)
            if self.discarded_graphs is not None:
                discarded += (self.discarded_graphs,)
            retained = self._graph_states(self.endpoint.log.stack)
            retired = self.graphs.retire(discarded, retained)
            retained_ids = {id(state) for state in retained}
            had_discarded = self.discarded_graphs is not None or any(
                id(state) not in retained_ids for state in prior_states
            )
            del prior_states, discarded, retained, retained_ids
        self._clear_mutation_state()
        try:
            for repair in retired_buffers:
                repair.verify_released()
        except BoxError:
            self.endpoint._isolated = True
            raise
        if retired or (had_discarded and not torn_down):
            self.graphs.engine.release(retired)
        return True

    def abort_arm(self, data: Command | bytes, reason: str) -> bytes:
        """Disarm an active check after a recoverable single-request workload exception."""
        command = _command(data)
        if self.observation is None or self.observation.command != command:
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
        return method(data, *args, grouped=True) if action == "prepare" else method(data, *args)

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
        active, window_result = self.observation, self._window_result
        if active is None or window_result is None:
            raise BoxError("in_doubt", "worker observation window missing")
        workload_name, parsed = parse_workload(command, native_http=self.native_http)
        try:
            if parsed["multi"]:
                raw_outputs = fields(self.output, {"outputs"})["outputs"]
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
                **counts,
                "hit": bool(counts["hit"]),
                "calls": int(counts["calls"]),
                "pid": os.getpid(),
                "rank": self.worker.rank,
                "device": str(self.worker.device),
                "device_sync_sequence": self.sync_sequence,
            }
            if targets[key].jit_scope is not None:
                witnesses[key].update(
                    jit.compilation_proof(targets[key].jit_scope, key, raw_witnesses)
                )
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
        if active.replay_buckets is not None:
            details["replay_buckets"] = {
                size: count - active.replay_buckets.get(size, 0)
                for size, count in self.graphs.guard.replay_buckets.items()
                if count != active.replay_buckets.get(size, 0)
            }
        return details


class WorkerExtension:
    """Shared RPC surface. Backends supply the device contract and policy defaults."""

    box_backend: DeviceBackend
    box_config_cls = VllmConfig

    def box_boot(
        self, identity: dict, config_values: dict, native_http: bool = False,
        create_root: str | None = None,
    ) -> dict:
        try:
            return self.box_verify_boot(identity, config_values, native_http, create_root)
        except BaseException as exc:
            return {
                "error": {
                    "code": exc.code if isinstance(exc, BoxError) else "in_doubt",
                    "reason": str(exc) if isinstance(exc, BoxError) else "worker boot failed",
                }
            }

    def box_verify_boot(
        self, identity: dict, config_values: dict, native_http: bool = False,
        create_root: str | None = None,
    ) -> dict:
        config = self.box_config_cls.from_dict(config_values)
        if native_http:
            parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
            world_size = config.effective_engine_args()["tensor_parallel_size"]
            if parallel is not None and (
                getattr(parallel, "world_size", world_size) != world_size
                or getattr(parallel, "tensor_parallel_size", world_size) != world_size
                or any(
                    getattr(parallel, key, 1) != 1
                    for key in (
                        "data_parallel_size",
                        "pipeline_parallel_size",
                        "prefill_context_parallel_size",
                        "decode_context_parallel_size",
                    )
                )
            ):
                raise BoxError("restart_required", "native Box requires one DP/PP/context group")
        graph_factory = getattr(self.box_backend, "graph_recapture", None)
        graphs = graph_factory(self, config) if native_http and graph_factory is not None else None
        allow_pd_decode_graphs = (
            graphs is not None and getattr(config, "pd_role", None) == "kv_consumer"
        )
        # graph_factory has already checked the actual V2 runner, engine mode,
        # graph managers, update backend and all captured speculator graphs.
        managed_decode = getattr(config, "runtime_graph_binding", False) is True
        if managed_decode and graphs is None:
            raise BoxError("restart_required", "the declared decode graph is absent")
        if config.auto_bind_modules and (
            not native_http or (graphs is not None and not allow_pd_decode_graphs
                                and not managed_decode)
        ):
            raise BoxError("restart_required", "runtime Box binding requires native eager serving")
        if graphs is None:
            self.box_backend.validate_worker(self, config)
        observed_versions = config.check_versions()
        observed_paths = config.check_source_roots(sys.modules)
        expected = Identity.parse(identity)
        actual_prefix_cache = self.vllm_config.cache_config.enable_prefix_caching
        if actual_prefix_cache is not config.prefix_caching_enabled:
            raise BoxError(
                "restart_required",
                "effective enable_prefix_caching differs from configured reset profile",
            )
        self.box_service = WorkerService(
            self,
            self.box_backend,
            config,
            expected,
            native_http=native_http,
            graphs=graphs,
            prefix_cache_enabled=actual_prefix_cache,
            observed_versions=observed_versions,
            observed_paths=observed_paths,
            create_root=create_root,
        )
        self.box_service.verify_runtime()
        self.box_service.synchronize()
        return {
            "identity": asdict(expected),
            "pid": os.getpid(),
            "rank": self.rank,
            "device": str(self.device),
            "device_prefix": self.box_backend.device_prefix,
            "device_sync_sequence": self.box_service.sync_sequence,
            "worker": type(self).__name__,
            "runner": type(self.model_runner).__name__,
            "runner_module": type(self.model_runner).__module__,
            "prefix_cache_enabled": actual_prefix_cache,
            "managed_modules": sorted(self.box_service.endpoint.log.modules),
            "observed_versions": self.box_service.observed_versions,
            "observed_paths": self.box_service.observed_paths,
        }

    def box_prepare(self, data: bytes) -> dict:
        return self.box_service.prepare(data)

    def box_cancel_prepare(self, data: bytes) -> bool:
        return self.box_service.cancel_prepare(data)

    def box_exchange(self, data: bytes, cache_cleared: bool) -> bytes:
        return self.box_service.exchange(data, cache_cleared)

    def box_arm(self, data: bytes) -> dict:
        return self.box_service.arm(data)

    def box_abort_arm(self, data: bytes, reason: str) -> bytes:
        return self.box_service.abort_arm(data, reason)

    def box_finish(self, data: bytes, output: Any) -> bytes:
        return self.box_service.finish(data, output)

    def box_group_rpc(self, action, data, *args):
        return group_frame(self.box_service, action, data, *args)

    def box_boot_json(self, payload_json: str) -> dict:
        """JSON-safe entry point for vLLM's public POST /collective_rpc."""
        try:
            if not isinstance(payload_json, str):
                raise BoxError("invalid_request", "box_boot_json requires a JSON string payload")
            payload = json.loads(payload_json)
            if not isinstance(payload, dict):
                raise BoxError("invalid_request", "box_boot_json payload must be a JSON object")
            allowed = {"identity", "config", "native_http", "create_root"}
            if not {"identity", "config"} <= set(payload) or not set(payload) <= allowed:
                raise BoxError("invalid_request", "box_boot_json payload has invalid fields")
            native_http = payload.get("native_http", True)
            create_root = payload.get("create_root")
            if type(native_http) is not bool:
                raise BoxError("invalid_request", "native_http must be a bool")
            if create_root is not None and not isinstance(create_root, str):
                raise BoxError("invalid_request", "create_root must be a string or null")
            return self.box_boot(payload["identity"], payload["config"], native_http, create_root)
        except BaseException as exc:
            return {
                "error": {
                    "code": exc.code if isinstance(exc, BoxError) else "in_doubt",
                    "reason": str(exc) if isinstance(exc, BoxError) else "worker boot failed",
                }
            }

    def box_set_instrumentation_json(self, payload_json: str) -> dict:
        service = self.box_service
        payload = fields(json.loads(payload_json), {"identity", "enabled"})
        enabled = payload["enabled"]
        if (
            not service.native_http
            or not service.config.auto_bind_modules
            or (
                service.graphs is not None
                and getattr(service.config, "pd_role", None) != "kv_consumer"
                and getattr(service.config, "runtime_graph_binding", False) is not True
            )
            or service.endpoint._isolated
            or service.observation is not None
            or service.prepared is not None
            or service.pending_reversal is not None
            or Identity.parse(payload["identity"]) != service.endpoint.identity
            or type(enabled) is not bool
        ):
            raise BoxError("in_doubt", "instrumentation change lacks a quiescent activation")
        service.state.drained = True
        try:
            reset_items = service.state.reset()
            service.verify_runtime()
            service.endpoint.log.verify(quiescent=True)
            for module in service.endpoint.log.modules.values():
                if enabled:
                    module.activate()
                else:
                    module.deactivate()
            service.verify_runtime()
        finally:
            service.state.drained = False
        return {
            "identity": asdict(service.endpoint.identity),
            "rank": self.rank, "pid": os.getpid(), "enabled": enabled,
            "reset_items": list(reset_items),
        }

    def box_group_rpc_json(self, payload_json: str) -> dict:
        """JSON-safe group RPC entry point for vLLM's public POST /collective_rpc."""
        try:
            if not isinstance(payload_json, str):
                raise BoxError(
                    "invalid_request", "box_group_rpc_json requires a JSON string payload"
                )
            payload = json.loads(payload_json)
            if not isinstance(payload, dict):
                raise BoxError(
                    "invalid_request", "box_group_rpc_json payload must be a JSON object"
                )
            if not {"action", "command"} <= set(payload) or not set(payload) <= {
                "action",
                "command",
                "args",
            }:
                raise BoxError("invalid_request", "box_group_rpc_json payload has invalid fields")
            action = payload["action"]
            command_text = payload["command"]
            raw_args = payload.get("args", [])
            if (
                not isinstance(action, str)
                or not isinstance(command_text, str)
                or not isinstance(raw_args, list)
            ):
                raise BoxError("invalid_request", "invalid box_group_rpc_json argument types")
            args = list(decode_json_rpc_value(raw_args))
            if action == "arm" and args and isinstance(args[0], list):
                args[0] = tuple(args[0])
            frame = self.box_group_rpc(action, command_text.encode("utf-8"), *args)
            return {**frame, "result": encode_json_rpc_value(frame["result"])}
        except BaseException as exc:
            service = getattr(self, "box_service", None)
            return {
                "role": service.role if service is not None else "worker",
                "rank": getattr(self, "rank", None),
                "pid": os.getpid(),
                "device": str(getattr(self, "device", "")),
                "phase": None,
                "operation_id": None,
                "transaction_id": None,
                "requested": None,
                "identity": asdict(service.endpoint.identity) if service is not None else None,
                "result": None,
                "error": rpc_error_code(exc),
            }


_JSON_BYTES_TAG = "__box_json_bytes__"


def encode_json_rpc_value(value: Any) -> Any:
    """Convert Box RPC values (which may contain UTF-8 JSON bytes) into pure JSON types."""
    if isinstance(value, bytes):
        return {_JSON_BYTES_TAG: value.decode("utf-8")}
    if isinstance(value, dict):
        return {k: encode_json_rpc_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_json_rpc_value(item) for item in value]
    return value


def decode_json_rpc_value(value: Any) -> Any:
    """Inverse of ``encode_json_rpc_value`` for JSON-transported Box RPC payloads."""
    if isinstance(value, dict):
        if len(value) == 1 and _JSON_BYTES_TAG in value:
            raw = value[_JSON_BYTES_TAG]
            if not isinstance(raw, str):
                raise BoxError("malformed", "invalid JSON bytes envelope in Box RPC")
            return raw.encode("utf-8")
        return {k: decode_json_rpc_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_json_rpc_value(item) for item in value]
    return value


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


def rpc_error_code(exc: BaseException) -> str:
    if isinstance(exc, BoxError):
        return exc.code
    return "deadline_exceeded" if isinstance(exc, TimeoutError) else "worker_error"


def group_frame(service, action, data, *args):
    """Always settle a vLLM worker response with its original transaction identity."""
    command = None
    try:
        command = _command(data)
        result = service.dispatch(action, data, *args)
        error = None
    except BaseException as exc:
        result, error = None, rpc_error_code(exc)
    return {
        "role": service.role,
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
