"""Inputs for the registered, synchronous Python body-swap profile."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from .protocol import MAX_SOURCE_BYTES, BoxError, fields, identifier


def validate_source(source: object) -> str:
    if not isinstance(source, str):
        raise BoxError("invalid_request", "module source must be text")
    try:
        size = len(source.encode("utf-8"))
    except UnicodeError as exc:
        raise BoxError("invalid_request", "module source must be valid Unicode") from exc
    if size > MAX_SOURCE_BYTES:
        raise BoxError("oversize", "module source exceeds its size limit")
    return source


@dataclass(frozen=True)
class PatchSpec:
    patch_id: str
    module: str
    instance_id: str
    generation: int
    base_hash: str | None
    targets: tuple[str, ...]
    source: str
    baseline_revision: str | None = None
    candidate_revision: str | None = None
    role: str = "worker"
    action: Literal["edit", "create"] = "edit"

    def payload(self) -> dict:
        value = asdict(self)
        if self.role == "worker":
            del value["role"]
        if self.action == "edit":
            del value["action"]
        return value

    @classmethod
    def parse(cls, value: object) -> PatchSpec:
        if isinstance(value, dict):
            value = {"role": "worker", "action": "edit", "targets": (), **value}
        value = fields(value, set(cls.__dataclass_fields__))
        if value["role"] not in ("worker", "core", "all"):
            raise BoxError("invalid_request", "patch role must be worker, core or all")
        for name in ("patch_id", "module", "instance_id"):
            identifier(value[name])
        if type(value["generation"]) is not int or value["generation"] < 0:
            raise BoxError("invalid_request", "invalid patch generation")
        targets = value["targets"]
        if not isinstance(targets, (list, tuple)):
            raise BoxError("invalid_request", "patch targets must be an array")
        targets = tuple(identifier(target) for target in targets)
        if len(set(targets)) != len(targets):
            raise BoxError("invalid_request", "patch repeats a target")
        if value["action"] == "edit":
            identifier(value["base_hash"])
        elif value["action"] == "create":
            if (
                value["base_hash"] is not None
                or targets
                or "." not in value["module"]
                or not all(part.isidentifier() for part in value["module"].split("."))
            ):
                raise BoxError(
                    "invalid_request", "create needs a dotted new module without targets or base"
                )
        else:
            raise BoxError("invalid_request", "patch action must be edit or create")
        revisions = (value["baseline_revision"], value["candidate_revision"])
        if (revisions[0] is None) != (revisions[1] is None):
            raise BoxError("invalid_request", "patch provenance needs both revisions")
        for revision in revisions:
            if revision is not None:
                identifier(revision)
        validate_source(value["source"])
        return cls(**{**value, "targets": targets})


@dataclass(frozen=True)
class CompoundPatchSpec:
    """Apply several module edits as one patch and uninstall them together."""

    patch_id: str
    edits: tuple[PatchSpec, ...]

    def payload(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "edits": [{**edit.payload(), "patch_id": self.patch_id} for edit in self.edits],
        }


def module_key(role: str, module: str) -> str:
    return f"core@{module}" if role == "core" else module


def module_role(key: str) -> tuple[str, str]:
    return ("core", key[5:]) if key.startswith("core@") else ("worker", key)


def install_rebuild(payload: dict) -> tuple[bool, tuple[int, ...] | None]:
    actions = payload.get("rebuild", ())
    if not isinstance(actions, (tuple, list)) or tuple(actions) not in ((), ("recapture",)):
        raise BoxError("invalid_request", "rebuild must be empty or contain recapture")
    sizes = payload.get("sizes")
    if sizes is None:
        return bool(actions), None
    if (
        not actions
        or not isinstance(sizes, (tuple, list))
        or not sizes
        or any(type(size) is not int or size <= 0 for size in sizes)
        or len(sizes) != len(set(sizes))
    ):
        raise BoxError("invalid_request", "sizes must be distinct positive recapture buckets")
    return True, tuple(sizes)


def install_specs(payload: dict) -> tuple[str, tuple[PatchSpec, ...]]:
    install_rebuild(payload)
    payload = {key: value for key, value in payload.items() if key not in {"rebuild", "sizes"}}
    if "edits" not in payload:
        patch = PatchSpec.parse(payload)
        return patch.patch_id, (patch,)
    value = fields(payload, {"patch_id", "edits"})
    patch_id = identifier(value["patch_id"])
    if not isinstance(value["edits"], list) or not value["edits"]:
        raise BoxError("invalid_request", "compound patch requires module edits")
    edits = tuple(PatchSpec.parse(item) for item in value["edits"])
    modules = [
        module_key(role, edit.module)
        for edit in edits
        for role in (("worker", "core") if edit.role == "all" else (edit.role,))
    ]
    if any(edit.patch_id != patch_id for edit in edits) or len(modules) != len(set(modules)):
        raise BoxError("invalid_request", "compound patch has conflicting IDs or module roles")
    return patch_id, edits


def install_summary(payload: dict) -> dict:
    patch_id, edits = install_specs(payload)
    entries = [
        {
            "module": module_key(role, edit.module),
            "targets": list(edit.targets),
            "baseline_revision": edit.baseline_revision,
            "candidate_revision": edit.candidate_revision,
            **({"action": "create"} if edit.action == "create" else {}),
        }
        for edit in edits
        for role in (("worker", "core") if edit.role == "all" else (edit.role,))
    ]
    if "edits" not in payload and len(entries) == 1:
        return {"patch_id": patch_id, **entries[0]}
    return {"patch_id": patch_id, "edits": entries}
