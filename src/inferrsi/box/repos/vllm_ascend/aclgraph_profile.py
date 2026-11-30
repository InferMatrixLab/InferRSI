"""Registered source and descriptor for the one HY4 target decode graph."""

from pathlib import Path
from types import MethodType
from uuid import uuid4

from ...kernel.swap import _code_hash
from ...protocol import BoxError, source_hash

MOE_MODULE = "vllm_ascend.models.hy_v4_flash.moe"
MOE_PATH = "language_model.model.layers.1.mlp"
MOE_TARGET = f"{MOE_PATH}.forward"
MOE_WITNESS = f"{MOE_MODULE}:{MOE_TARGET}"
DEVICE = "Ascend950DT"
BUCKET = [1, 1]
CANDIDATES = {"clone": 1, "contiguous_clone": 2}
REGISTRATION = "\n# Box HY4 decode forward: "
ABSENT = object()


def candidate_source(parent: str, candidate: str) -> str:
    """Return the canonical source registration of a trusted built-in candidate."""
    if not isinstance(candidate, str) or candidate not in CANDIDATES:
        raise BoxError("restart_required", "unregistered HY4 forward artifact")
    return f"{parent}{REGISTRATION}{candidate}\n"


def validate_patch(compound):
    if len(compound.parts) != 1:
        raise BoxError("restart_required", "HY4 patch must name the single registered forward")
    part = compound.parts[0]
    if (
        part.role != "worker"
        or part.patch.module != MOE_MODULE
        or part.patch.targets != (MOE_TARGET,)
    ):
        raise BoxError("restart_required", "patch is outside the registered HY4 forward")


class _ForwardBinding:
    def __init__(self, layer, capture_candidate):
        self.layer = layer
        self.capture_candidate = capture_candidate
        self.original = layer.forward
        self.original_attribute = vars(layer).get("forward", ABSENT)
        self.original_function = type(layer).forward
        if (
            not isinstance(self.original, MethodType)
            or self.original.__self__ is not layer
            or self.original.__func__ is not self.original_function
        ):
            raise BoxError("restart_required", "HY4 MoE has an unregistered forward binding")
        self.original_hash = _code_hash(self.original_function.__code__)
        self.binding_id = uuid4().hex
        self.code = None
        self._installed = ABSENT

    def verify(self):
        raw = vars(self.layer).get("forward", ABSENT)
        active = self.layer.forward
        if (
            type(self.layer).forward is not self.original_function
            or _code_hash(self.original_function.__code__) != self.original_hash
            or raw is not (self.original_attribute if self.code is None else self._installed)
            or (
                self.code is None
                and (
                    getattr(active, "__self__", None) is not self.layer
                    or getattr(active, "__func__", None) is not self.original_function
                )
            )
            or (self.code is not None and active is not self._installed)
        ):
            raise BoxError("binding_mismatch", "HY4 MoE no longer uses the verified forward")

    def apply(self, candidate):
        if candidate is None:
            if self.original_attribute is ABSENT:
                if "forward" in vars(self.layer):
                    del self.layer.forward
            else:
                self.layer.forward = self.original_attribute
            self._installed = ABSENT
        else:
            original = self.original
            transform = self.capture_candidate

            def forward(*args, **kwargs):
                return transform(candidate, original(*args, **kwargs))

            self.layer.forward = self._installed = forward
        self.code = candidate
        self.verify()

    def describe(self):
        return {
            "binding_id": self.binding_id,
            "code_hash": self.original_hash
            if self.code is None
            else source_hash(
                f"{self.original_hash}:{_code_hash(self._installed.__code__)}:{self.code}"
            ),
            "verified_aliases": 1,
        }


class RegisteredMoE:
    """Adapt the single instance binding to the existing group undo stack."""

    def __init__(self, source_root, module, vllm_root, layer, capture_candidate):
        root = Path(source_root).resolve(strict=True)
        self.path = Path(module.__file__).resolve(strict=True)
        if self.path != root.joinpath(*MOE_MODULE.split(".")).with_suffix(".py"):
            raise BoxError("binding_mismatch", "HY4 MoE loaded outside the plugin source")
        self.base_source = self.source = self.path.read_text(encoding="utf-8")
        binding = _ForwardBinding(layer, capture_candidate)
        original = Path(binding.original_function.__code__.co_filename).resolve(strict=True)
        if not original.is_relative_to(Path(vllm_root).resolve(strict=True)):
            raise BoxError("binding_mismatch", "HY4 original forward is outside the engine source")
        self.bindings = {MOE_TARGET: binding}

    @property
    def binding(self):
        return self.bindings[MOE_TARGET]

    def verify(self, *, quiescent=False):
        if self.path.read_text(encoding="utf-8") != self.base_source:
            raise BoxError("binding_mismatch", "HY4 MoE source changed on disk")
        binding = self.binding
        expected = (
            self.base_source
            if binding.code is None
            else candidate_source(self.base_source, binding.code)
        )
        if self.source != expected:
            raise BoxError("binding_mismatch", "HY4 source registration differs from its binding")
        binding.verify()

    def describe(self):
        self.verify()
        return {
            "module": MOE_MODULE,
            "source": self.source,
            "source_hash": source_hash(self.source),
            "bindings": {MOE_TARGET: self.binding.describe()},
        }

    def prepare(self, patch):
        self.verify()
        if patch.base_hash != source_hash(self.source):
            raise BoxError("base_mismatch", "candidate was built from different effective source")
        if patch.targets != (MOE_TARGET,):
            raise BoxError("restart_required", "the HY4 forward is the only registered target")
        if patch.source == self.source:
            raise BoxError("no_change", "HY4 forward artifact is already active")
        for candidate in CANDIDATES:
            if patch.source == candidate_source(self.base_source, candidate):
                return {MOE_TARGET: candidate}
        raise BoxError("restart_required", "candidate source is outside the trusted HY4 registry")

    def apply(self, codes):
        self.binding.apply(codes[MOE_TARGET])
