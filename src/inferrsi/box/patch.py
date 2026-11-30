"""Inputs for the registered, synchronous Python body-swap profile."""

from __future__ import annotations

from dataclasses import asdict, dataclass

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
    base_hash: str
    targets: tuple[str, ...]
    source: str
    baseline_revision: str | None = None
    candidate_revision: str | None = None

    def payload(self) -> dict:
        return asdict(self)

    @classmethod
    def parse(cls, value: object) -> PatchSpec:
        value = fields(value, set(cls.__dataclass_fields__))
        for name in ("patch_id", "module", "instance_id", "base_hash"):
            identifier(value[name])
        if type(value["generation"]) is not int or value["generation"] < 0:
            raise BoxError("invalid_request", "invalid patch generation")
        targets = value["targets"]
        if not isinstance(targets, list) or not targets:
            raise BoxError("invalid_request", "patch requires registered targets")
        targets = tuple(identifier(target) for target in targets)
        if len(set(targets)) != len(targets):
            raise BoxError("invalid_request", "patch repeats a target")
        revisions = (value["baseline_revision"], value["candidate_revision"])
        if (revisions[0] is None) != (revisions[1] is None):
            raise BoxError("invalid_request", "patch provenance needs both revisions")
        for revision in revisions:
            if revision is not None:
                identifier(revision)
        validate_source(value["source"])
        return cls(**{**value, "targets": targets})
