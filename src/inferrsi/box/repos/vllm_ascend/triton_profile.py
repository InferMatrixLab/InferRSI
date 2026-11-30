"""Trusted source and binary receipts for the HY4-Flash iHC post target."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass

from ...patch import validate_source
from ...protocol import BoxError, encode, fields, source_hash

IHC_MODULE = "vllm_ascend.models.hy_v4_flash.ihc"
IHC_CALL = "fused_ihc_post"
IHC_KERNEL = "_ihc_post_kernel"
IHC_OWNER = "FlashHCLayer.post"
IHC_WITNESS = f"{IHC_MODULE}:{IHC_CALL}"
IHC_SOURCE = "7c9774cc7570a39f2b6adf64a8963d59ac8b59cce3df23a69298c5f07cc48051"
IHC_IMAGE = "a68ffd8ce11f0a4eb7d4575f5b8b810da4fbb569b62f5b2d57fbfeccc7b70db7"
IHC_PROMPT = "Complete the phrase with a city: the capital of France is"
HIDDEN, CHANNELS, BLOCK = 3072, 4, 1024
OPTIONS = {"num_warps": 1, "enable_fp_fusion": False}
POINTERS = {"hidden": "*bf16", "residual": "*bf16", "gates": "*fp32", "output": "*bf16"}
CONSTANTS = {"HIDDEN_SIZE": HIDDEN, "CHANNELS": CHANNELS, "BLOCK": BLOCK}


def _digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


@dataclass(frozen=True)
class TritonRuntime:
    soc: str
    compiler_sha256: str
    backend_sha256: str
    cann: str
    triton_ascend: str
    torch_npu: str

    def validate(self):
        prefix = "Ascend950DT_"
        suffix = (
            self.soc[len(prefix) :]
            if isinstance(self.soc, str) and self.soc.startswith(prefix)
            else ""
        )
        if (
            not suffix.isascii()
            or not suffix.isdecimal()
            or not _digest(self.compiler_sha256)
            or not _digest(self.backend_sha256)
            or self.cann != "9.3.0"
            or self.triton_ascend != "3.6.0.post2"
            or not isinstance(self.torch_npu, str)
            or not self.torch_npu
        ):
            raise BoxError("restart_required", "unregistered Triton-Ascend runtime identity")


@dataclass(frozen=True)
class TritonBinary:
    """One observed specialization of the registered ABI in the native compiler."""

    specialization: str
    compiler_key: str
    npubin_sha256: str
    entrypoint: str

    def validate(self):
        if (
            not _digest(self.specialization)
            or not _digest(self.compiler_key)
            or not _digest(self.npubin_sha256)
            or self.entrypoint != IHC_KERNEL
        ):
            raise BoxError("restart_required", "incomplete registered iHC binary identity")


@dataclass(frozen=True)
class TritonArtifact:
    source_sha256: str
    revision: str
    marker: int
    binaries: tuple[TritonBinary, ...]

    def validate(self):
        if (
            not _digest(self.source_sha256)
            or not isinstance(self.revision, str)
            or len(self.revision) != 40
            or any(char not in "0123456789abcdef" for char in self.revision)
            or type(self.marker) is not int
            or not 0 <= self.marker < 2**31
            or not self.binaries
        ):
            raise BoxError("restart_required", "incomplete trusted iHC artifact")
        for binary in self.binaries:
            binary.validate()
        if len({binary.specialization for binary in self.binaries}) != len(self.binaries):
            raise BoxError("restart_required", "ambiguous registered iHC specializations")

    @classmethod
    def parse(cls, value):
        value = fields(value, set(cls.__dataclass_fields__))
        rows = value["binaries"]
        if not isinstance(rows, (list, tuple)):
            raise BoxError("invalid_request", "iHC artifact needs a specialization list")
        return cls(
            **{
                **value,
                "binaries": tuple(
                    TritonBinary(**fields(row, set(TritonBinary.__dataclass_fields__)))
                    for row in rows
                ),
            }
        )


def receipt_hash(value):
    return source_hash(encode(value).decode("ascii"))


def output_hash(output):
    return receipt_hash({"token_ids": output["token_ids"], "text": output["text"]})


@dataclass(frozen=True)
class TritonReference:
    """Expected output from an independent process on the same launch profile."""

    instance_id: str
    profile_sha256: str
    output_sha256: str

    def validate(self):
        if (
            not isinstance(self.instance_id, str)
            or len(self.instance_id) != 32
            or any(char not in "0123456789abcdef" for char in self.instance_id)
            or not _digest(self.profile_sha256)
            or not _digest(self.output_sha256)
        ):
            raise BoxError("restart_required", "independent iHC output receipt is incomplete")


@dataclass(frozen=True)
class TritonProfile:
    """Trusted boot input. A patch request cannot enroll its own artifact."""

    image_sha256: str
    model_sha256: str
    runtime: TritonRuntime
    parent: TritonArtifact
    candidates: tuple[TritonArtifact, ...]
    token_counts: tuple[int, ...]
    mode: str
    references: tuple[TritonReference, ...]

    @classmethod
    def parse(cls, value):
        value = fields(value, set(cls.__dataclass_fields__))
        candidates, tokens, refs = value["candidates"], value["token_counts"], value["references"]
        if any(not isinstance(rows, (list, tuple)) for rows in (candidates, tokens, refs)):
            raise BoxError(
                "invalid_request", "iHC profile needs candidate, token and reference lists"
            )
        profile = cls(
            image_sha256=value["image_sha256"],
            model_sha256=value["model_sha256"],
            runtime=TritonRuntime(
                **fields(value["runtime"], set(TritonRuntime.__dataclass_fields__))
            ),
            parent=TritonArtifact.parse(value["parent"]),
            candidates=tuple(TritonArtifact.parse(row) for row in candidates),
            token_counts=tuple(tokens),
            mode=value["mode"],
            references=tuple(
                TritonReference(**fields(row, set(TritonReference.__dataclass_fields__)))
                for row in refs
            ),
        )
        profile.validate()
        return profile

    def validate(self):
        if (
            self.image_sha256 != IHC_IMAGE
            or not _digest(self.model_sha256)
            or self.parent.source_sha256 != IHC_SOURCE
            or self.parent.marker != 0
            or not self.candidates
            or self.mode not in ("eager", "aclgraph")
            or not self.token_counts
            or 1 not in self.token_counts
            or any(type(tokens) is not int or tokens <= 0 for tokens in self.token_counts)
            or len(set(self.token_counts)) != len(self.token_counts)
        ):
            raise BoxError("restart_required", "unknown HY4-Flash iHC source or workload profile")
        self.runtime.validate()
        artifacts = (self.parent, *self.candidates)
        binaries, keys = set(), set()
        for artifact in artifacts:
            artifact.validate()
            artifact_binaries = {binary.npubin_sha256 for binary in artifact.binaries}
            artifact_keys = {binary.compiler_key for binary in artifact.binaries}
            if binaries & artifact_binaries or keys & artifact_keys:
                raise BoxError("restart_required", "registered generations share an iHC artifact")
            binaries.update(artifact_binaries)
            keys.update(artifact_keys)
        for attr in ("source_sha256", "revision", "marker"):
            if len({getattr(artifact, attr) for artifact in artifacts}) != len(artifacts):
                raise BoxError("restart_required", "ambiguous registered iHC generations")
        for reference in self.references:
            reference.validate()
        if self.references and (
            len(self.references) != len(artifacts)
            or len({ref.instance_id for ref in self.references}) != len(artifacts)
            or {ref.profile_sha256 for ref in self.references}
            != {self.reference_key(artifact) for artifact in artifacts}
        ):
            raise BoxError("restart_required", "iHC profile lacks distinct frozen output receipts")

    def reference_key(self, artifact):
        return receipt_hash(
            {
                "image_sha256": self.image_sha256,
                "model_sha256": self.model_sha256,
                "runtime": asdict(self.runtime),
                "mode": self.mode,
                "prompt": IHC_PROMPT,
                "artifact": asdict(artifact),
                "token_counts": self.token_counts,
            }
        )

    def reference_for(self, artifact):
        key = self.reference_key(artifact)
        return next(reference for reference in self.references if reference.profile_sha256 == key)

    def cold_artifact(self, source):
        if source is None:
            return self.parent
        digest = source_hash(validate_source(source))
        for candidate in self.candidates:
            if candidate.source_sha256 == digest:
                return candidate
        raise BoxError("restart_required", "cold iHC source has no registered artifact")

    def artifact_for(self, patch):
        if patch.module != IHC_MODULE or patch.targets != (IHC_CALL, IHC_KERNEL):
            raise BoxError(
                "restart_required", "patch is outside the registered iHC call and kernel"
            )
        for candidate in self.candidates:
            if (
                patch.baseline_revision == self.parent.revision
                and patch.candidate_revision == candidate.revision
                and source_hash(patch.source) == candidate.source_sha256
            ):
                return candidate
        raise BoxError("restart_required", "iHC patch has no trusted source and artifact receipt")

    def describe(self):
        return asdict(self)


def kernel_source(parent, candidate, marker):
    """Extract the sole modified definition without importing the patch module."""
    try:
        before, after = (ast.parse(validate_source(source)) for source in (parent, candidate))
        old = next(
            node
            for node in before.body
            if isinstance(node, ast.FunctionDef) and node.name == IHC_KERNEL
        )
        new = next(
            node
            for node in after.body
            if isinstance(node, ast.FunctionDef) and node.name == IHC_KERNEL
        )
        first, last = new.decorator_list[0].lineno, new.end_lineno
        old_first, old_last = old.decorator_list[0].lineno, old.end_lineno
        before_lines, after_lines = (
            parent.splitlines(keepends=True),
            candidate.splitlines(keepends=True),
        )
        expected_args = list(old.args.args)
        if marker:
            expected_args.insert(len(POINTERS), ast.arg(arg="marker"))
        expected = ast.arguments(
            posonlyargs=[], args=expected_args, kwonlyargs=[], kw_defaults=[], defaults=[]
        )
        marker_write = ast.parse(
            f"if token == 0 and channel == 0 and tl.program_id(2) == 0:\n"
            f"    tl.store(marker, {marker})\n"
        ).body[0]
        if (
            ast.dump(new.args) != ast.dump(expected)
            or new.returns is not None
            or (marker and ast.dump(new.body[-1]) != ast.dump(marker_write))
            or any(
                isinstance(node, ast.Name) and node.id == "marker"
                for statement in new.body[:-1]
                for node in ast.walk(statement)
            )
        ):
            raise ValueError("kernel launch ABI differs")
        after.body[after.body.index(new)] = ast.FunctionDef(
            name=new.name,
            args=old.args,
            body=old.body,
            decorator_list=new.decorator_list,
            returns=new.returns,
            type_comment=new.type_comment,
            **({"type_params": new.type_params} if hasattr(new, "type_params") else {}),
        )
        if (
            ast.dump(before) != ast.dump(after)
            or before_lines[: old_first - 1] != after_lines[: first - 1]
            or before_lines[old_last:] != after_lines[last:]
            or marker == 0
            and parent != candidate
        ):
            raise ValueError("change outside the sole registered kernel")
    except (SyntaxError, StopIteration, ValueError, RecursionError, IndexError) as exc:
        raise BoxError(
            "restart_required", "iHC source exceeds the fixed caller and kernel ABI"
        ) from exc
    # Keep the pinned source line for Triton's JIT cache identity in fresh processes.
    return "\n" * (first - 1) + "".join(after_lines[first - 1 : last])
