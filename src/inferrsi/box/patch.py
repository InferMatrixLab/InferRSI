"""Inputs for the registered, synchronous Python body-swap profile."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Literal

from .kernel.syntax import check_unstarted_edit as check_unstarted_edit
from .protocol import MAX_SOURCE_BYTES, BoxError, fields, identifier, is_sha256, source_hash

MAX_DELTA_SOURCE_BYTES = 1024 * 1024
MAX_REBUILT_BYTES = 8 * 1024 * 1024


def _utf8(source: object) -> bytes:
    if not isinstance(source, str):
        raise BoxError("invalid_request", "module source must be text")
    try:
        return source.encode("utf-8")
    except UnicodeError as exc:
        raise BoxError("invalid_request", "module source must be valid Unicode") from exc


def validate_source(source: object) -> str:
    if len(_utf8(source)) > MAX_SOURCE_BYTES:
        raise BoxError("oversize", "module source exceeds its size limit")
    return source


def validate_delta_source(source: object) -> str:
    if len(_utf8(source)) > MAX_DELTA_SOURCE_BYTES:
        raise BoxError("oversize", "delta module exceeds its size limit")
    return source


@dataclass(frozen=True)
class SourceDelta:
    """Ordered half-open UTF-8 byte ranges in the parent and their replacement text."""

    ranges: tuple[tuple[int, int, str], ...]
    candidate_hash: str

    @classmethod
    def parse(cls, value):
        fields(value, {"ranges", "candidate_hash"})
        ranges = value["ranges"]
        if not isinstance(ranges, (list, tuple)) or not is_sha256(value["candidate_hash"]):
            raise BoxError("invalid_request", "invalid source delta")
        end = size = 0
        for item in ranges:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise BoxError("invalid_request", "invalid source range")
            start, stop, text = item
            if type(start) is not int or type(stop) is not int or not end <= start <= stop:
                raise BoxError("invalid_request", "source ranges must be ordered and disjoint")
            end = stop
            size += len(_utf8(text))
            if size > MAX_SOURCE_BYTES:
                raise BoxError("oversize", "source delta exceeds its size limit")
        return cls(tuple(map(tuple, ranges)), value["candidate_hash"])

    def rebuild(self, parent, base_hash, remaining):
        raw = _utf8(parent)
        if len(raw) > MAX_DELTA_SOURCE_BYTES:
            raise BoxError("oversize", "delta parent exceeds its size limit")
        if source_hash(parent) != base_hash:
            raise BoxError("base_mismatch", "delta parent differs from expected base")
        size = len(raw)
        for start, stop, text in self.ranges:
            if stop > len(raw) or any(
                pos < len(raw) and raw[pos] & 0xC0 == 0x80 for pos in (start, stop)
            ):
                raise BoxError("invalid_request", "source range is outside UTF-8 boundaries")
            size += len(text.encode("utf-8")) - (stop - start)
        if size > min(MAX_DELTA_SOURCE_BYTES, remaining):
            raise BoxError("oversize", "rebuilt source exceeds module or transaction budget")
        data = bytearray()
        cursor = 0
        for start, stop, text in self.ranges:
            data.extend(raw[cursor:start])
            data.extend(text.encode("utf-8"))
            cursor = stop
        data.extend(raw[cursor:])
        source = data.decode("utf-8")
        if source_hash(source) != self.candidate_hash:
            raise BoxError("binding_mismatch", "rebuilt source differs from candidate")
        return source, remaining - size


def _field_name(name):
    return isinstance(name, str) and name.isidentifier() and not name.startswith("__")


@dataclass(frozen=True)
class PatchSpec:
    patch_id: str
    module: str
    instance_id: str
    generation: int
    base_hash: str | None
    targets: tuple[str, ...]
    source: str | SourceDelta
    baseline_revision: str | None = None
    candidate_revision: str | None = None
    role: str = "worker"
    action: Literal["edit", "create"] = "edit"
    repairs: dict[str, dict] = field(default_factory=dict, hash=False)
    stage_id: int | None = None
    model_role: str | None = None
    attach_buffers: dict[str, dict] = field(default_factory=dict, hash=False)

    @property
    def candidate_hash(self):
        if isinstance(self.source, SourceDelta):
            return self.source.candidate_hash
        return source_hash(self.source)

    def module_keys(self):
        return tuple(
            module_key(role, self.module, stage_id=self.stage_id, model_role=self.model_role)
            for role in (("worker", "core") if self.role == "all" else (self.role,))
        )

    def payload(self) -> dict:
        value = asdict(self)
        if not self.repairs:
            del value["repairs"]
        if self.role == "worker":
            del value["role"]
        if self.action == "edit":
            del value["action"]
        if self.stage_id is None:
            del value["stage_id"]
        if self.model_role is None:
            del value["model_role"]
        if not self.attach_buffers:
            del value["attach_buffers"]
        return value

    @classmethod
    def parse(cls, value: object) -> PatchSpec:
        if isinstance(value, dict):
            value = {
                "role": "worker",
                "action": "edit",
                "targets": (),
                "repairs": {},
                "stage_id": None,
                "model_role": None,
                "attach_buffers": {},
                **value,
            }
        value = fields(value, set(cls.__dataclass_fields__))
        if value["role"] not in ("worker", "core", "all"):
            raise BoxError("invalid_request", "patch role must be worker, core or all")
        stage_id = value["stage_id"]
        model_role = value["model_role"]
        if (stage_id is None) != (model_role is None):
            raise BoxError(
                "invalid_request", "stage_id and model_role must be specified together"
            )
        if stage_id is not None:
            if type(stage_id) is not int or stage_id < 0:
                raise BoxError("invalid_request", "stage_id must be a non-negative integer")
            identifier(model_role)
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
        repairs = value["repairs"]
        if not isinstance(repairs, dict) or (repairs and (targets or value["action"] != "edit")):
            raise BoxError("invalid_request", "instance repairs require a structural module edit")
        for owner, assignments in repairs.items():
            if not _field_name(owner) or not isinstance(assignments, dict):
                raise BoxError("invalid_request", "invalid repair owner or field map")
            for name, rule in assignments.items():
                if not _field_name(name) or not isinstance(rule, dict):
                    raise BoxError("invalid_request", "invalid instance field repair")
                if rule.keys() == {"value"} and type(rule["value"]) in (
                    str,
                    int,
                    float,
                    bool,
                    type(None),
                ):
                    continue
                path = rule.get("from")
                if (
                    rule.keys() != {"from"}
                    or not isinstance(path, str)
                    or len(parts := path.split(".")) < 2
                    or parts[0] not in ("instance", "worker")
                    or not all(_field_name(part) for part in parts[1:])
                ):
                    raise BoxError(
                        "invalid_request", "repair requires a scalar value or an owned field path"
                    )
        attachments = value["attach_buffers"]
        if not isinstance(attachments, dict) or (
            attachments
            and (repairs or targets or value["action"] != "edit" or value["role"] != "worker")
        ):
            raise BoxError("invalid_request", "buffer attachments require a structural worker edit")
        for owner, bindings in attachments.items():
            if not _field_name(owner) or not isinstance(bindings, dict) or not bindings:
                raise BoxError("invalid_request", "invalid buffer attachment owner or slots")
            for name, rule in bindings.items():
                if (
                    not _field_name(name)
                    or not isinstance(rule, dict)
                    or rule.keys() != {"derive", "source", "persistent"}
                    or rule["derive"] != "clone_buffer"
                    or not _field_name(rule["source"])
                    or rule["source"] == name
                    or rule["persistent"] is not False
                ):
                    raise BoxError(
                        "invalid_request", "attach_buffer needs a CPU clone and persistent=False"
                    )
        if isinstance(value["source"], dict) and value["action"] == "edit":
            value["source"] = SourceDelta.parse(value["source"])
        else:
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


def module_key(
    role: str,
    module: str,
    *,
    stage_id: int | None = None,
    model_role: str | None = None,
) -> str:
    if stage_id is not None or model_role is not None:
        if stage_id is None or model_role is None:
            raise BoxError(
                "invalid_request", "stage_id and model_role must be specified together"
            )
        return f"stage{stage_id}:{model_role}:{role}:{module}"
    return f"core@{module}" if role == "core" else module


def module_role(key: str) -> tuple[str, str]:
    return ("core", key[5:]) if key.startswith("core@") else ("worker", key)


def _parse_rebuild_options(payload: dict) -> tuple[bool, tuple[int, ...] | None]:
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


def install_rebuild(payload: dict) -> tuple[bool, tuple[int, ...] | None, bool]:
    rebuild, sizes = _parse_rebuild_options(payload)
    release_old = payload.get("release_old", False)
    if type(release_old) is not bool:
        raise BoxError("invalid_request", "release_old must be a boolean")
    if release_old and not rebuild:
        raise BoxError("invalid_request", "release_old requires rebuild=['recapture']")
    return rebuild, sizes, release_old


def uninstall_rebuild(payload: dict) -> tuple[bool, tuple[int, ...] | None]:
    if (
        not isinstance(payload, dict)
        or "patch_id" not in payload
        or not set(payload) <= {"patch_id", "rebuild", "sizes"}
    ):
        raise BoxError("invalid_request", "unexpected object fields")
    return _parse_rebuild_options(payload)


def install_specs(payload: dict) -> tuple[str, tuple[PatchSpec, ...]]:
    rebuild, _, _ = install_rebuild(payload)
    payload = {
        key: value
        for key, value in payload.items()
        if key not in {"rebuild", "sizes", "release_old"}
    }
    if "edits" not in payload:
        patch = PatchSpec.parse(payload)
        if patch.attach_buffers and (rebuild or patch.stage_id is not None):
            raise BoxError("invalid_request", "buffer attachments require one eager worker edit")
        return patch.patch_id, (patch,)
    value = fields(payload, {"patch_id", "edits"})
    patch_id = identifier(value["patch_id"])
    if not isinstance(value["edits"], list) or not value["edits"]:
        raise BoxError("invalid_request", "compound patch requires module edits")
    edits = tuple(PatchSpec.parse(item) for item in value["edits"])
    if any(edit.attach_buffers for edit in edits):
        raise BoxError("invalid_request", "buffer attachments require a single module edit")
    modules = [key for edit in edits for key in edit.module_keys()]
    if any(edit.patch_id != patch_id for edit in edits) or len(modules) != len(set(modules)):
        raise BoxError("invalid_request", "compound patch has conflicting IDs or module roles")
    return patch_id, edits


def rebuild_sources(edits, parents, *, worker=False):
    """Resolve deltas against this participant's own effective sources before planning."""
    remaining = MAX_REBUILT_BYTES
    resolved = []
    for edit in edits:
        if isinstance(edit.source, SourceDelta):
            keys = (edit.module,) if worker else edit.module_keys()
            if any(key not in parents for key in keys):
                raise BoxError("restart_required", "source delta requires a managed parent")
            parent = parents[keys[0]]
            if any(parents[key] != parent for key in keys[1:]):
                raise BoxError("base_mismatch", "delta parents differ across roles")
            source, remaining = edit.source.rebuild(parent, edit.base_hash, remaining)
            edit = replace(edit, source=source)
        resolved.append(edit)
    return resolved


def edit_summaries(edits: tuple[PatchSpec, ...]) -> list[dict]:
    return [
        {
            "module": module_key(
                role, edit.module, stage_id=edit.stage_id, model_role=edit.model_role
            ),
            "targets": list(edit.targets),
            "baseline_revision": edit.baseline_revision,
            "candidate_revision": edit.candidate_revision,
            **({"repairs": edit.repairs} if edit.repairs else {}),
            **({"attach_buffers": edit.attach_buffers} if edit.attach_buffers else {}),
            **({"action": "create"} if edit.action == "create" else {}),
            **(
                {"stage_id": edit.stage_id, "model_role": edit.model_role}
                if edit.stage_id is not None
                else {}
            ),
        }
        for edit in edits
        for role in (("worker", "core") if edit.role == "all" else (edit.role,))
    ]


def install_summary(payload: dict) -> dict:
    patch_id, edits = install_specs(payload)
    entries = edit_summaries(edits)
    if "edits" not in payload and len(entries) == 1:
        return {"patch_id": patch_id, **entries[0]}
    return {"patch_id": patch_id, "edits": entries}
