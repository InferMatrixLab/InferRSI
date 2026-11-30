"""Bind the iHC lifecycle to the owned Ascend group and request ingress."""

import sys
from dataclasses import asdict
from inspect import unwrap
from time import monotonic
from types import MethodType

from ...group_control import GroupBox
from ...group_protocol import (
    GROUP_SCHEMA_VERSION,
    CompoundPatch,
    GroupCommand,
    collect,
    group_receipt,
)
from ...patch import PatchSpec
from ...protocol import BoxError, encode, source_hash
from .aclgraph_group import GraphBox, graph_write
from .group_witness import external_id, matches_request
from .triton_ihc import RegisteredIHC
from .triton_profile import (
    CHANNELS,
    HIDDEN,
    IHC_CALL,
    IHC_KERNEL,
    IHC_MODULE,
    IHC_PROMPT,
    TritonArtifact,
    output_hash,
    receipt_hash,
)
from .triton_runtime import NativeTriton

IHC_BOOT = "INFERRSI_BOX_ASCEND_IHC_BOOT"


class EagerRequestGuard:
    def __init__(self, runner):
        execute = runner.execute_model
        if type(execute) is not MethodType or execute.__self__ is not runner:
            raise BoxError("restart_required", "eager iHC request caller is not registered")
        self.runner, self.execute = runner, unwrap(execute.__func__)

    def __call__(self, command):
        frame = sys._getframe(1)
        while frame is not None:
            if (
                frame.f_code is self.execute.__code__
                and frame.f_globals is self.execute.__globals__
                and frame.f_locals.get("self") is self.runner
            ):
                ids = tuple(frame.f_locals["scheduler_output"].num_scheduled_tokens)
                if len(ids) == 1 and matches_request(command, ids[0]):
                    return
            frame = frame.f_back
        raise BoxError("in_doubt", "iHC device launch was outside the admitted eager request")


def enroll_triton(worker, source_root, profile, graph=None, *, cold_source=None):
    import torch
    from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule
    from vllm_ascend.models.hy_v4_flash import ihc
    from vllm_ascend.models.hy_v4_flash.vl_model import HYV4FlashVLForConditionalGeneration

    config = worker.vllm_config.model_config.hf_text_config
    model = worker.get_model()
    owners = [layer for layer in model.modules() if isinstance(layer, ihc.FlashHCLayer)]
    if (
        type(model) is not HYV4FlashVLForConditionalGeneration
        or config.enable_ihc is not True
        or config.hidden_size != HIDDEN
        or config.hc_mult != CHANNELS
        or has_compiled_submodule(model)
        or not owners
        or any(
            type(layer) is not ihc.FlashHCLayer
            or layer.enable_ihc is not True
            or "post" in vars(layer)
            for layer in owners
        )
        or (graph is None) != (profile.mode == "eager")
    ):
        raise BoxError(
            "restart_required", "model iHC caller or compiled graph is outside the profile"
        )
    with torch.npu.device(worker.device):
        runtime = NativeTriton(worker, profile)
        guard = EagerRequestGuard(worker.model_runner) if graph is None else None
        module = RegisteredIHC(source_root, ihc, profile, runtime, graph, guard)
        if cold_source is not None:
            artifact = profile.cold_artifact(cold_source)
            patch = PatchSpec(
                "startup",
                IHC_MODULE,
                "startup",
                0,
                source_hash(module.source),
                (IHC_CALL, IHC_KERNEL),
                cold_source,
                profile.parent.revision,
                artifact.revision,
            )
            module.apply(module.prepare(patch))
            module.source = cold_source
            module.verify(quiescent=True)
        return module


class TritonWitness:
    def __init__(self, module, delegate=None):
        self.module, self.delegate = module, delegate
        self.targets = {f"{IHC_MODULE}:{key}": binding for key, binding in module.bindings.items()}
        self.last_write = None
        self.retirement_failed = False

    def arm(self, command, targets):
        if self.delegate is not None:
            self.delegate.arm(command, self._other_targets(targets))
        self.module.arm(command)
        return {"request_id": command.operation_id, "external_id": external_id(command)}

    def _other_targets(self, targets):
        if self.module.graph is not None:
            return targets
        return {key: binding for key, binding in targets.items() if key not in self.targets}

    def finish(self, command, targets, output):
        if self.delegate is not None:
            result = self.delegate.finish(command, self._other_targets(targets), output)
        else:
            internal_id = output.get("internal_id")
            if output.get("external_id") != external_id(command) or not matches_request(
                command, internal_id
            ):
                raise BoxError("in_doubt", "private iHC probe used an unrelated request output")
            result = {
                "request_id": command.operation_id,
                "internal_id": internal_id,
                "output": output,
                "completed": True,
                "witnesses": {},
            }
        proof = self.module.finish(command, result.get("graph"))
        result["triton"] = proof
        result["witnesses"].update(
            {
                name: {**binding.describe(), "hit": True, "calls": proof["launches"]}
                for name, binding in self.targets.items()
            }
        )
        return result

    def eager_probe(self, endpoint, command, action, output):
        try:
            command.require_live()
            if command != self.last_write or not graph_write(command):
                raise BoxError("in_doubt", "eager iHC probe lacks a matching local transition")
            public = TritonWitness(self.module)
            if action == "triton_arm":
                details = public.arm(command, {})
            elif action == "triton_finish":
                details = public.finish(command, {}, output)
            else:
                raise BoxError("invalid_request", "unknown private iHC probe phase")
            command.require_live()
            return group_receipt(command, endpoint.member, "ok", details)
        except Exception:
            return group_receipt(
                command, endpoint.member, "in_doubt", {"reason": "eager iHC probe failed"}
            )


def eager_probe(core, workers, command, action, output):
    if not graph_write(command):
        raise BoxError("in_doubt", "eager iHC probe lacks a write phase")
    command.require_live()
    rows = core.collective_rpc(
        "inferrsi_box_group_triton",
        timeout=command.deadline - monotonic(),
        args=(command.wire(), action, output),
    )
    proofs = collect(command, workers, rows)
    if any(row["code"] != "ok" for row in proofs.values()):
        raise BoxError("in_doubt", "eager iHC probe requires every rank")
    details = {key: row["details"] for key, row in proofs.items()}
    if action == "triton_arm":
        expected = {"request_id": command.operation_id, "external_id": external_id(command)}
        if any(row != expected for row in details.values()):
            raise BoxError("in_doubt", "workers did not arm the private iHC request")
    elif any(row.get("output") != output for row in details.values()):
        raise BoxError("in_doubt", "worker iHC proof used a different request completion")
    return details


def validate_triton_patch(profile, command):
    patch = CompoundPatch.parse(command.payload)
    if len(patch.parts) != 1 or patch.parts[0].role != "worker":
        raise BoxError(
            "restart_required", "iHC install requires exactly the registered worker part"
        )
    profile.artifact_for(patch.parts[0].patch)


def _artifact(profile, module_proof):
    bindings = module_proof.get("bindings", {})
    if set(bindings) != {IHC_CALL, IHC_KERNEL}:
        raise BoxError("in_doubt", "worker did not prove both iHC call and kernel bindings")
    call, kernel = bindings[IHC_CALL], bindings[IHC_KERNEL]
    artifact = TritonArtifact.parse(call.get("artifact"))
    generation_id = call.get("generation_id")
    if (
        artifact not in (profile.parent, *profile.candidates)
        or call.get("artifact") != kernel.get("artifact")
        or call.get("generation_id") != kernel.get("generation_id")
        or not isinstance(generation_id, str)
        or len(generation_id) != 32
        or any(char not in "0123456789abcdef" for char in generation_id)
        or module_proof.get("source_hash") != artifact.source_sha256
    ):
        raise BoxError("in_doubt", "iHC binding receipt is outside the trusted boot profile")
    return artifact, generation_id


def validate_triton_witness(profile, command, binding, details, *, cold=False):
    artifact, generation_id = _artifact(profile, binding)
    reference = None if cold else profile.reference_for(artifact)
    proof, output = details.get("triton"), details.get("output")
    if not isinstance(proof, dict) or not isinstance(output, dict):
        raise BoxError("in_doubt", "rank did not return a native iHC device and output witness")
    binaries = proof.get("binaries")
    expected_binaries = [asdict(row) for row in artifact.binaries]
    if (
        details.get("request_id") != command.operation_id
        or details.get("completed") is not True
        or output.get("external_id") != external_id(command)
        or output.get("internal_id") != details.get("internal_id")
        or not matches_request(command, output.get("internal_id"))
        or proof.get("request_id") != command.operation_id
        or proof.get("activation_id") != command.activation_id
        or proof.get("mode") != profile.mode
        or proof.get("source_sha256") != artifact.source_sha256
        or proof.get("generation_id") != generation_id
        or proof.get("resident_sha256") != receipt_hash(asdict(artifact))
        or type(proof.get("marker")) is not int
        or proof["marker"] != artifact.marker
        or type(proof.get("stale_launches")) is not int
        or proof["stale_launches"] != 0
        or type(proof.get("launches")) is not int
        or proof["launches"] <= 0
        or type(proof.get("python_launches")) is not int
        or proof["python_launches"] != (0 if profile.mode == "aclgraph" else proof["launches"])
        or not isinstance(binaries, list)
        or not binaries
        or any(row not in expected_binaries for row in binaries)
        or len({row["specialization"] for row in binaries}) != len(binaries)
        or not isinstance(output.get("token_ids"), list)
        or not output["token_ids"]
        or any(type(token) is not int or token < 0 for token in output["token_ids"])
        or not isinstance(output.get("text"), str)
        or reference is not None
        and (
            reference.instance_id == command.expected.instance_id
            or output_hash(output) != reference.output_sha256
        )
    ):
        raise BoxError(
            "in_doubt", "rank did not prove the actual iHC binary and independent output match"
        )


class TritonBox(GroupBox):
    def _start(self, deadline):
        profile = self._lab.profile.triton
        if not self._lab.cold and not profile.references:
            raise BoxError("restart_required", "hot iHC profile requires frozen fresh outputs")
        super()._start(deadline)
        for key, member in self._members.items():
            if member.role != "worker":
                continue
            artifact, _ = _artifact(profile, self._active[key].get(IHC_MODULE, {}))
            if artifact != (
                self._lab.cold_artifact if self._lab.cold else profile.parent
            ) or member.proof.get("triton_runtime") != asdict(profile.runtime):
                raise BoxError("in_doubt", "rank did not enroll the pinned native iHC parent")

    def _validate_request(self, command):
        GroupBox._validate_request(self, command)
        if self._lab.cold and command.operation not in {"source", "check"}:
            raise BoxError(
                "invalid_request", "independent iHC launch admits reference requests only"
            )
        profile = self._lab.profile.triton
        if command.operation == "install":
            validate_triton_patch(profile, command)
        if command.operation == "check" and command.payload != {
            "workload": "generate",
            "input": {"prompt": IHC_PROMPT},
        }:
            raise BoxError("invalid_request", "request differs from the frozen iHC comparison")

    def _verify_phase(self, rows, stack, *, expected=None, restored=False):
        bindings = super()._verify_phase(rows, stack, expected=expected, restored=restored)
        first = next(iter(rows.values()))
        if first["operation"] not in {"install", "uninstall"} or first["phase"] not in {
            "apply",
            "rollback",
        }:
            return bindings
        profile = self._lab.profile.triton
        request = {
            key: value
            for key, value in first.items()
            if key not in {"schema_version", "member", "details", "code"}
        }
        # These rows are already collected against the exact caller command.
        # The payload is immaterial to iHC witness validation.
        command = GroupCommand.parse(
            encode(
                {
                    **request,
                    "payload": {},
                    "schema_version": GROUP_SCHEMA_VERSION,
                }
            )
        )
        name = "aclgraph_probe" if profile.mode == "aclgraph" else "triton_probe"
        outputs = set()
        for key, module in bindings.items():
            if self._members[key].role != "worker":
                continue
            probe = rows[key]["details"].get(name)
            if not isinstance(probe, dict):
                raise BoxError("in_doubt", "missing request-scoped iHC transition probe")
            validate_triton_witness(profile, command, module[IHC_MODULE], probe)
            outputs.add(encode(probe["output"]))
        if len(outputs) != 1:
            raise BoxError("in_doubt", "iHC rank probes disagree about request completion")
        return bindings

    def _observe(self, command, cancellation):
        result = super()._observe(command, cancellation)
        if command.operation == "check" and result["code"] == "ok":
            details = result["details"]
            profile = self._lab.profile.triton
            for key, member in self._members.items():
                if member.role == "worker":
                    probe = details["participants"][key]
                    validate_triton_witness(
                        profile,
                        command,
                        self._active[key][IHC_MODULE],
                        probe,
                        cold=self._lab.cold,
                    )
                    if probe["output"] != details["output"]:
                        raise BoxError("in_doubt", "rank iHC witness disagrees with served output")
        return result


class TritonGraphBox(TritonBox, GraphBox):
    """Retain the Stage 3 graph validator for every graph-bound iHC operation."""

    def _expected_graph_variant(self, command, code):
        # The scoped patch registry admits only iHC. The MoE activation remains
        # at startup's original binding while capture/replay generation advances.
        return None, {}
