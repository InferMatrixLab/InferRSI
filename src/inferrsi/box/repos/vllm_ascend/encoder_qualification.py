"""Request-scoped evidence for native dense MRv2 image encoder reinitialization."""

import re
from dataclasses import dataclass
from hashlib import sha256
from inspect import unwrap
from io import BytesIO
from pathlib import Path
from weakref import ref

from ...kernel.swap import verify_source_definition
from ...protocol import BoxError, fields, identifier
from .config_state import NativeMethods
from .group_witness import GroupWitness, matches_request

WORKLOAD = "encoder-cache-image"
OUTPUT_TOKENS = 4
IMAGE_MODULE = "vllm.multimodal.image"
ENGINE_OPTIONS = frozenset(
    {"max_model_len", "max_num_batched_tokens", "gpu_memory_utilization", "limit_mm_per_prompt"}
)


@dataclass(frozen=True)
class EncoderQualification:
    image_path: str
    image_sha256: str
    prompt: str

    def __post_init__(self):
        if (
            not isinstance(self.image_path, str)
            or not Path(self.image_path).is_absolute()
            or not isinstance(self.image_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.image_sha256) is None
            or not isinstance(self.prompt, str)
            or not self.prompt.strip()
            or len(self.prompt) > 1024
        ):
            raise BoxError("invalid_request", "qualification requires a pinned PNG and prompt")

    def image_bytes(self):
        path = Path(self.image_path)
        if path.is_symlink() or not path.is_file():
            raise BoxError("invalid_request", "qualification image must be a direct regular file")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != self.image_sha256:
            raise BoxError("binding_mismatch", "qualification image SHA-256 differs")
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise BoxError("invalid_request", "qualification image must be a PNG")
        return raw

    def load_image(self):
        from vllm.multimodal.image import open_image

        with open_image(BytesIO(self.image_bytes())) as image:
            if image.format != "PNG" or image.mode != "RGB" or getattr(image, "is_animated", False):
                raise BoxError("invalid_request", "qualification requires a single RGB image")
            return image.copy()


def encoder_request(command):
    return command.operation == "check" and command.payload.get("workload") == WORKLOAD


class EncoderWitness(GroupWitness):
    """Observe the enrolled scheduler and worker bodies without replacing them."""

    def __init__(self, owner, request_ids, control, qualification, methods, *, device=None):
        super().__init__(owner, request_ids)
        self.control = control
        self.qualification = qualification
        self.methods = methods
        self.device = device
        self.encoder = methods.owner if device is not None else None
        self.capture_code = next(iter(methods.proof.bindings.values())).code
        if self.encoder is not None:
            self.forward = self.encoder.execute_mm_encoder.__func__
            inner = unwrap(self.forward)
            if (
                inner.__globals__ is not vars(methods.proof.module)
                or Path(inner.__code__.co_filename).resolve() != methods.proof.path
            ):
                raise BoxError("binding_mismatch", "live image encoder differs from enrollment")
            verify_source_definition(
                inner, methods.proof.base_source, "EncoderRunner.execute_mm_encoder"
            )
            self.forward_code = inner.__code__

    @classmethod
    def core(cls, core, request_ids, control, profile, sources):
        from vllm.v1.core.sched import scheduler

        methods = NativeMethods(
            core.scheduler, scheduler, ("Scheduler.schedule",), profile.vllm_root, sources
        )
        return cls(core, request_ids, control, profile.qualify_encoder, methods)

    @classmethod
    def worker(cls, worker, request_ids, control, profile, sources):
        from vllm.v1.worker.gpu.mm import encoder_runner

        runner = worker.model_runner
        methods = NativeMethods(
            runner.model_state.encoder_runner,
            encoder_runner,
            ("EncoderRunner.prepare_mm_inputs",),
            profile.vllm_root,
            sources,
        )
        return cls(
            runner, request_ids, control, profile.qualify_encoder, methods, device=worker.device
        )

    def _verify(self):
        self.methods.verify()
        if self.encoder is not None and (
            self.encoder.execute_mm_encoder.__func__ is not self.forward
            or self.encoder.execute_mm_encoder.__self__ is not self.encoder
            or unwrap(self.forward).__code__ is not self.forward_code
        ):
            raise BoxError("binding_mismatch", "live image encoder differs from enrollment")

    def arm(self, command, targets):
        if encoder_request(command):
            self._verify()
            if not self.control.clean(self.control.view(quiescent=True)):
                raise BoxError("in_doubt", "image request did not start with empty encoder caches")
            self.image_feature = self.mm_kwargs = self.cached_output = None
        return super().arm(command, targets)

    def _feature(self, scheduled, requests):
        if len(scheduled) != 1:
            raise ValueError
        ((request_id, indexes),) = scheduled.items()
        (feature,) = requests(request_id)
        if (
            indexes != [0]
            or not matches_request(self.command, request_id)
            or feature.modality != "image"
            or self.image_feature is not None
        ):
            raise ValueError
        self.image_feature = request_id, identifier(feature.identifier)

    def _profile(self, frame, event, arg):
        if event == "return" and encoder_request(self.command):
            if (
                frame.f_code is self.capture_code
                and frame.f_locals.get("self") is self.methods.owner
            ):
                owner = self.methods.owner
                try:
                    if self.encoder is None:
                        scheduled = arg.scheduled_encoder_inputs
                        if scheduled:
                            self._feature(scheduled, lambda key: owner.requests[key].mm_features)
                    else:
                        scheduled = frame.f_locals["scheduled_encoder_inputs"]
                        keys, kwargs = arg
                        if scheduled:
                            self._feature(scheduled, owner.encoder_cache.mm_features.__getitem__)
                            self.mm_kwargs = kwargs
                            if keys != [self.image_feature[1]] or [
                                modality for modality, _ in kwargs
                            ] != ["image"]:
                                self.invalid = True
                        elif keys or kwargs:
                            self.invalid = True
                except (AttributeError, BoxError, KeyError, TypeError, ValueError):
                    self.invalid = True
            elif (
                self.encoder is not None
                and frame.f_code is self.forward_code
                and frame.f_locals.get("self") is self.encoder
            ):
                try:
                    (output,) = arg
                    if (
                        self.mm_kwargs is None
                        or frame.f_locals["mm_kwargs"] is not self.mm_kwargs
                        or self.cached_output is not None
                        or output.device != self.device
                        or len(output.shape) < 2
                        or output.numel() <= 0
                    ):
                        self.invalid = True
                    else:
                        self.cached_output = ref(output)
                    self.mm_kwargs = None
                except (AttributeError, KeyError, TypeError, ValueError):
                    self.invalid = True
        super()._profile(frame, event, arg)

    def finish(self, command, targets, output):
        try:
            details = super().finish(command, targets, output)
            if not encoder_request(command):
                return details
            self._verify()
            internal_id, feature_id = self.image_feature or (None, None)
            if internal_id != details["internal_id"]:
                raise BoxError("in_doubt", "encoder did not schedule the completed image request")
            if self.encoder is None:
                entries = self.methods.owner.encoder_cache_manager.cached
                evidence = {"scheduled_image_inputs": 1}
            else:
                entries = self.encoder.encoder_cache.encoder_outputs
                result = self.cached_output() if self.cached_output is not None else None
                if result is None or entries.get(feature_id) is not result:
                    raise BoxError("in_doubt", "worker cache lacks the fresh image encoder output")
                evidence = {
                    "image_forwards": 1,
                    "output_shape": list(result.shape),
                    "output_device": str(result.device),
                }
            if set(entries) != {feature_id}:
                raise BoxError("in_doubt", "encoder cache did not hold the request's image entry")
            details["encoder_qualification"] = {
                **evidence,
                "image_sha256": self.qualification.image_sha256,
                "internal_id": internal_id,
                "feature_id": feature_id,
                "entries_before": 0,
            }
            return details
        finally:
            self.image_feature = self.mm_kwargs = self.cached_output = None


def verify_image_observation(result, qualification):
    """Require the populated scheduler entry and a matching forward on each rank."""
    details = result["details"]
    output = details["output"]
    if len(output["token_ids"]) != OUTPUT_TOKENS:
        raise BoxError("in_doubt", "image generation did not complete the frozen token budget")
    participants = details["participants"]
    feature = None
    for name, row in participants.items():
        proof = fields(
            row.get("encoder_qualification"),
            {"entries_before", "image_sha256", "internal_id", "feature_id"}
            | (
                {"scheduled_image_inputs"}
                if name == "core"
                else {"image_forwards", "output_shape", "output_device"}
            ),
        )
        cache = row["controlled_config"]["encoder_cache"]
        if (
            type(proof["entries_before"]) is not int
            or proof["entries_before"] != 0
            or proof.get("image_sha256") != qualification.image_sha256
            or proof.get("internal_id") != output["internal_id"]
            or cache["entries"] != 1
            or row["output"] != output
            or not all(witness["hit"] for witness in row["witnesses"].values())
        ):
            raise BoxError("in_doubt", "image request lacked complete execution and cache proof")
        key = identifier(proof.get("feature_id"))
        if feature is None:
            feature = key
        if key != feature:
            raise BoxError("in_doubt", "image feature differed across encoder owners")
        if name == "core":
            if (
                type(proof["scheduled_image_inputs"]) is not int
                or proof["scheduled_image_inputs"] != 1
            ):
                raise BoxError("in_doubt", "scheduler did not prove fresh image scheduling")
        elif (
            type(proof["image_forwards"]) is not int
            or proof["image_forwards"] != 1
            or proof["output_device"] != "npu:" + name.removeprefix("worker-")
            or not isinstance(proof["output_shape"], list)
            or len(proof["output_shape"]) < 2
            or any(type(size) is not int or size <= 0 for size in proof["output_shape"])
        ):
            raise BoxError("in_doubt", "worker did not prove a fresh image forward")
    details["image_feature"] = feature
