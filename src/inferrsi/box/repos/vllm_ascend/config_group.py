"""Use the enrolled group transaction for scheduler configuration and cache reinit."""

from dataclasses import asdict
from time import monotonic

from ...group_control import GroupBox
from ...group_endpoint import GroupEndpoint
from ...group_protocol import collect, group_receipt
from ...protocol import BoxError, fields
from .admission_qualification import admission_request, controller_admission
from .config_profile import SCHEDULER_SETTING, SchedulerConfigPatch
from .encoder_qualification import encoder_request, verify_image_observation


def _check_reset_scope(payload, profile):
    if not payload:
        return
    if fields(payload, {"scope"})["scope"] != "encoder_cache":
        raise BoxError("restart_required", "reset scope is outside the enrolled profile")
    if profile.encoder_cache_capacity is None:
        raise BoxError("restart_required", "encoder cache reinit was not enrolled at boot")


def _transition(command, profile, history, current):
    history = dict(history)
    target = current
    if command.operation == "install":
        patch = SchedulerConfigPatch.parse(command.payload, profile)
        if patch.expected != command.expected:
            raise BoxError("stale_instance", "config patch was built for a different activation")
        if patch.patch_id in history:
            raise BoxError("conflict", "patch ID is already installed")
        if patch.expected_value != current:
            raise BoxError("base_mismatch", "old scheduler cap differs from the live value")
        if patch.value == current:
            raise BoxError("no_change", "scheduler cap already has the requested value")
        history[patch.patch_id] = current
        target = patch.value
    elif command.operation == "uninstall":
        patch_id = command.payload.get("patch_id")
        ids = list(history)
        if not ids or (patch_id is not None and patch_id not in history):
            raise BoxError("unknown_patch", "patch is outside the active config stack")
        restored = patch_id if patch_id is not None else ids[-1]
        target = history[restored]
        for entry in ids[ids.index(restored) :]:
            del history[entry]
    return target, history


def _verify_view(role, profile, kv_blocks, view, value, *, clean=False, drained=True):
    if (
        not isinstance(view, dict)
        or view.get("key") != SCHEDULER_SETTING
        or type(view.get("runner_slots")) is not int
        or view["runner_slots"] != profile.runner_slots
        or type(view.get("boot_value")) is not int
        or view["boot_value"] != profile.initial_active_reqs
        or type(kv_blocks) is not int
        or kv_blocks <= 0
        or type(view.get("kv_blocks")) is not int
        or view["kv_blocks"] != kv_blocks
        or "effective_value" not in view
        or (
            role == "core"
            and (type(view["effective_value"]) is not int or view["effective_value"] != value)
        )
        or (role == "worker" and view["effective_value"] is not None)
    ):
        raise BoxError("in_doubt", "rank proof differs from the active config or boot capacity")
    fields(
        view,
        {
            "key",
            "effective_value",
            "runner_slots",
            "boot_value",
            "kv_blocks",
            "encoder_cache",
            "request_count",
        },
    )
    cache, requests = view.get("encoder_cache"), view.get("request_count")
    if (
        not isinstance(cache, dict)
        or type(requests) is not int
        or requests < 0
        or (drained and requests != 0)
        or type(cache.get("entries")) is not int
        or cache["entries"] < 0
        or type(cache.get("request_references")) is not int
        or cache["request_references"] < 0
        or (drained and cache["request_references"] != 0)
        or (clean and cache["entries"] != 0)
    ):
        raise BoxError("in_doubt", "rank did not prove its encoder owner state")
    capacity = profile.encoder_cache_capacity or 0
    if role == "worker":
        fields(cache, {"present", "entries", "request_references"})
        if cache.get("present") is not bool(capacity):
            raise BoxError("in_doubt", "worker encoder ownership differs from enrollment")
        return
    fields(cache, {"capacity", "entries", "free_slots", "reclaimable_slots", "request_references"})
    if (
        type(cache.get("capacity")) is not int
        or cache["capacity"] != capacity
        or type(cache.get("free_slots")) is not int
        or type(cache.get("reclaimable_slots")) is not int
        or not (0 <= cache["free_slots"] <= cache["reclaimable_slots"] <= capacity)
        or (clean and cache["free_slots"] != capacity)
    ):
        raise BoxError("in_doubt", "scheduler did not prove its encoder capacity")


class ConfigEndpoint(GroupEndpoint):
    def __init__(self, *args, control):
        super().__init__(*args)
        self.control = control
        self.value = control.profile.initial_active_reqs
        self.history = {}
        self.target = self.next_history = self.prepared_view = None
        self._view(self.value, quiescent=False)

    def _view(self, value, *, quiescent=True, clean=False):
        view = self.control.view(quiescent=quiescent)
        if self.member.role == "core" and view["effective_value"] != value:
            raise BoxError("in_doubt", "scheduler did not prove the active configuration")
        if clean and not self.control.clean(view):
            raise BoxError("in_doubt", "encoder output cache did not prove it was cleared")
        return view

    def _plan(self, command):
        if command.operation == "install":
            patch = SchedulerConfigPatch.parse(command.payload, self.control.profile)
            return [], {**self._stack, patch.patch_id: []}
        if command.operation == "reset_state":
            _check_reset_scope(command.payload, self.control.profile)
            return [], dict(self._stack)
        return super()._plan(command)

    def _prepare(self, command):
        result = super()._prepare(command)
        self.prepared_view = self._view(self.value)
        self.target, self.next_history = _transition(
            command, self.control.profile, self.history, self.value
        )
        return {**result, "controlled_config": self.prepared_view}

    def before_native_reset(self, command):
        self.require_prepared(command)
        if self._member_proof() != self.member:
            raise BoxError("in_doubt", "rank identity changed before encoder reset")
        view = self.control.view(quiescent=True)
        if command.phase == "apply" and view != self.prepared_view:
            raise BoxError("in_doubt", "encoder owner state changed since preparation")
        if self.member.role == "core" and view["effective_value"] not in (
            self.value,
            self.target,
        ):
            raise BoxError("in_doubt", "scheduler cap changed before encoder reset")
        return group_receipt(command, self.member, "ok", {"before_encoder_reset": view})

    def _apply(self, command, pending):
        self._view(self.value, clean=True)
        result = super()._apply(command, pending)
        try:
            self.control.change((self.value,), self.target)
        except Exception as exc:
            raise BoxError("apply_failed", "local scheduler config write could not settle") from exc
        return {**result, "controlled_config": self._view(self.target, clean=True)}

    def _rollback(self, command, pending):
        self._safe_point()
        self.control.change((self.value, self.target), self.value)
        return super()._rollback(command, pending)

    def _discard(self):
        view = self._view(self.value)
        result = super()._discard()
        self.target = self.next_history = self.prepared_view = None
        return {**result, "controlled_config": view}

    def _finalize(self, command, stack):
        success = command.phase == "commit"
        effective = self.target if success else self.value
        self._safe_point()
        view = self._view(effective, clean=True)
        result = super()._finalize(command, stack)
        if success:
            self.value, self.history = self.target, self.next_history
        self.target = self.next_history = self.prepared_view = None
        return {**result, "controlled_config": view}

    def _observation(self, command, output):
        if command.operation == "source" and command.payload == {"module": SCHEDULER_SETTING}:
            self._proof()
            return {
                "patch_stack": list(self._stack),
                "controlled_config": self._view(self.value, quiescent=False),
            }
        result = super()._observation(command, output)
        if command.operation == "check" and command.phase == "observe":
            result["controlled_config"] = self._view(self.value, quiescent=False)
        return result


def reset_encoder_group(core, endpoint, workers, command):
    """Require all native owners ready before the Core's all-rank encoder reset."""
    endpoint.before_native_reset(command)
    rows = core.collective_rpc(
        "inferrsi_box_config_before_encoder_reset",
        timeout=command.deadline - monotonic(),
        args=(command.wire(),),
    )
    verified = collect(command, workers, rows)
    for key, row in verified.items():
        if row["code"] != "ok" or set(row["details"]) != {"before_encoder_reset"}:
            raise BoxError("in_doubt", "encoder reset lacks a ready rank")
        _verify_view(
            "worker",
            endpoint.control.profile,
            workers[key].proof["controlled_config"]["boot"]["kv_blocks"],
            row["details"]["before_encoder_reset"],
            None,
        )
    command.require_live()
    # The native method resets the Scheduler manager and calls the workers'
    # native reset handlers through the enrolled MultiprocExecutor collective.
    # Its RPC has no timeout option. The enclosing private ingress deadline
    # closes admission on loss and the owned process domain is then reaped.
    core.reset_encoder_cache()
    command.require_live()


class ConfigBox(GroupBox):
    """Expose the five Box operations for the one enrolled Ascend setting."""

    def _start(self, deadline):
        super()._start(deadline)
        self.profile = self._lab.profile.controlled_config
        self._value = self.profile.initial_active_reqs
        self._sources = dict(self._lab.sources)
        self._history = {}
        self._boot_rows = {}
        for key, member in self._members.items():
            registered = member.proof.get("controlled_config")
            if (
                not isinstance(registered, dict)
                or registered.get("profile") != asdict(self.profile)
                or registered.get("sources") != self._sources
            ):
                raise BoxError("in_doubt", "rank did not enroll the same controlled config")
            boot = registered.get("boot")
            if not isinstance(boot, dict):
                raise BoxError("in_doubt", "missing boot config and capacity proof")
            self._boot_rows[key] = boot
            self._verify_view(key, boot, self._value, clean=True)

    def install(self, patch: SchedulerConfigPatch, **options):
        if isinstance(patch, SchedulerConfigPatch):
            return self._run("install", patch.payload(), **options)
        return self._run("install", {}, **options)

    def reset(self, kind="state", **options):
        if kind == "encoder_cache":
            return self._run("reset_state", {"scope": kind}, **options)
        return super().reset(kind, **options)

    def _validate_request(self, command):
        if encoder_request(command):
            fields(command.payload, {"workload", "input"})
            if command.payload["input"] is not None:
                raise BoxError("invalid_request", "image qualification uses frozen input")
            if getattr(self._lab.profile, "qualify_encoder", None) is None:
                raise BoxError("restart_required", "image qualification is outside enrollment")
        if admission_request(command):
            fields(command.payload, {"workload", "input"})
            if command.payload["input"] is not None:
                raise BoxError("invalid_request", "qualification uses the fixed cohort")
            if not getattr(self._lab.profile, "qualify_admission", False):
                raise BoxError("restart_required", "admission qualification is outside enrollment")
        if command.operation == "install":
            patch = SchedulerConfigPatch.parse(command.payload, self.profile)
            if patch.expected != command.expected:
                raise BoxError(
                    "stale_instance", "config patch was built for a different activation"
                )
            return
        if command.operation == "reset_state":
            _check_reset_scope(command.payload, self.profile)
        super()._validate_request(command)

    def _mutate(self, command, cancellation):
        # The participants read the actual cap and compare the client old
        # value. Keep the controller proposal until their receipts settle.
        try:
            self._target, self._next_history = _transition(
                command, self.profile, self._history, self._value
            )
        except BoxError as exc:
            if exc.code not in {"base_mismatch", "unknown_patch", "conflict", "no_change"}:
                raise
            self._target, self._next_history = self._value, self._history
        return super()._mutate(command, cancellation)

    def _next_stack(self, command, before):
        return {key: before for key in self._next_history}, before

    def _verify_write_plan(self, command, before, prepared):
        if any(
            type(row["details"].get("writes")) is not int or row["details"]["writes"]
            for row in prepared.values()
        ):
            raise BoxError("in_doubt", "controlled config planned undeclared code writes")

    def _verify_phase(self, rows, stack, *, expected=None, restored=False):
        bindings = super()._verify_phase(rows, stack, expected=expected, restored=restored)
        for key, row in rows.items():
            success = row["phase"] in {"apply", "commit"}
            clean = success or row["phase"] == "rollback"
            self._verify_view(
                key,
                row["details"].get("controlled_config"),
                self._target if success else self._value,
                clean=clean,
            )
        return bindings

    def _verify_view(self, key, view, value, *, clean=False, drained=True):
        _verify_view(
            self._members[key].role,
            self.profile,
            self._boot_rows[key]["kv_blocks"],
            view,
            value,
            clean=clean,
            drained=drained,
        )

    def _advance(self, command, code, rows, stack, cancellation, *, applied=None):
        receipt = super()._advance(command, code, rows, stack, cancellation, applied=applied)
        receipt["details"]["controlled_config"] = {
            "key": SCHEDULER_SETTING,
            "prior_effective_value": self._value,
            "target_value": self._target,
            "effective_value": self._target if code == "ok" else self._value,
            "runner_slots": self.profile.runner_slots,
            "encoder_cache_reinitialized": self.profile.encoder_cache_capacity is not None,
        }
        if code == "ok":
            self._value, self._history = self._target, self._next_history
        return receipt

    def _observe(self, command, cancellation):
        if admission_request(command):
            return controller_admission(self, command, cancellation)
        if command.operation == "source" and command.payload["module"] == SCHEDULER_SETTING:
            rows = self._phase(command, "observe", cancellation)
            views = {}
            for key, row in rows.items():
                view = row["details"].get("controlled_config")
                if row["code"] != "ok" or row["details"].get("patch_stack") != list(self._history):
                    raise BoxError(
                        "in_doubt", "config source disagrees with the active patch stack"
                    )
                self._verify_view(key, view, self._value, drained=False)
                views[key] = view
            return self._receipt(
                command,
                "ok",
                "observed",
                {
                    "key": SCHEDULER_SETTING,
                    "effective_value": self._value,
                    "source_hashes": dict(self._sources),
                    "participants": views,
                    "patch_stack": list(self._history),
                },
            )
        result = super()._observe(command, cancellation)
        if command.operation == "check":
            for key, details in result["details"]["participants"].items():
                self._verify_view(key, details.get("controlled_config"), self._value, drained=False)
            if encoder_request(command):
                verify_image_observation(result, self._lab.profile.qualify_encoder)
        return result
