"""Wire format for a transaction over an enrolled set of Box participants."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from time import monotonic

from .patch import PatchSpec
from .protocol import (
    MUTATIONS,
    OBSERVATIONS,
    RESULT_CODES,
    BoxError,
    Identity,
    decode,
    encode,
    fields,
    identifier,
)

GROUP_SCHEMA_VERSION = 2
MUTATION_PHASES = frozenset({"prepare", "apply", "commit", "rollback", "discard"})
PHASES = MUTATION_PHASES | {"observe", "arm"}
ROLES = frozenset({"core", "worker"})
GROUP_RESULT_CODES = RESULT_CODES | {"apply_failed"}


@dataclass(frozen=True)
class Member:
    participant: str
    role: str
    proof: dict

    @classmethod
    def parse(cls, value: object) -> Member:
        value = fields(value, {"participant", "role", "proof"})
        identifier(value["participant"])
        if (
            not isinstance(value["role"], str)
            or value["role"] not in ROLES
            or not isinstance(value["proof"], dict)
        ):
            raise BoxError("invalid_request", "invalid group member")
        return cls(**value)


@dataclass(frozen=True)
class ScopedPatch:
    role: str
    patch: PatchSpec

    @classmethod
    def parse(cls, value: object) -> ScopedPatch:
        value = fields(value, {"role", "patch"})
        if not isinstance(value["role"], str) or value["role"] not in ROLES:
            raise BoxError("invalid_request", "invalid patch role")
        return cls(value["role"], PatchSpec.parse(value["patch"]))


@dataclass(frozen=True)
class CompoundPatch:
    parts: tuple[ScopedPatch, ...]

    def payload(self) -> dict:
        return {"parts": [asdict(part) for part in self.parts]}

    @classmethod
    def parse(cls, value: object) -> CompoundPatch:
        rows = fields(value, {"parts"})["parts"]
        if not isinstance(rows, list) or not rows:
            raise BoxError("invalid_request", "compound patch requires one or more parts")
        parts = tuple(ScopedPatch.parse(row) for row in rows)
        if len({(part.role, part.patch.module) for part in parts}) != len(parts):
            raise BoxError("invalid_request", "compound patch repeats a role and module")
        if (
            len(
                {
                    (part.patch.patch_id, part.patch.instance_id, part.patch.generation)
                    for part in parts
                }
            )
            != 1
        ):
            raise BoxError("invalid_request", "compound patch parts disagree on identity")
        return cls(parts)

    @property
    def patch_id(self) -> str:
        return self.parts[0].patch.patch_id


@dataclass(frozen=True)
class GroupCommand:
    operation: str
    operation_id: str
    transaction_id: str
    deadline: float
    expected: Identity
    activation_id: str
    phase: str
    payload: dict

    def wire(self) -> bytes:
        return encode({**asdict(self), "schema_version": GROUP_SCHEMA_VERSION})

    @classmethod
    def parse(cls, data: bytes) -> GroupCommand:
        value = decode(data, schema_version=GROUP_SCHEMA_VERSION)
        fields(value, set(cls.__dataclass_fields__) | {"schema_version"})
        del value["schema_version"]
        for key in ("operation", "operation_id", "transaction_id", "activation_id", "phase"):
            identifier(value[key])
        operation, phase = value["operation"], value["phase"]
        expected = Identity.parse(value["expected"])
        deadline = value["deadline"]
        if (
            operation not in MUTATIONS | OBSERVATIONS
            or phase not in PHASES
            or (phase in MUTATION_PHASES) != (operation in MUTATIONS)
            or (phase == "arm" and operation != "check")
            or (value["activation_id"] != expected.activation_id) != (operation in MUTATIONS)
            or type(deadline) is not float
            or not isfinite(deadline)
            or deadline <= 0
            or not isinstance(value["payload"], dict)
        ):
            raise BoxError("invalid_request", "invalid group command")
        return cls(**{**value, "expected": expected})

    def require_live(self) -> None:
        if monotonic() >= self.deadline:
            raise BoxError("deadline_exceeded", "group phase deadline expired")


def group_receipt(command: GroupCommand, member: Member, code: str, details: dict) -> bytes:
    return encode(
        {
            "schema_version": GROUP_SCHEMA_VERSION,
            "operation": command.operation,
            "operation_id": command.operation_id,
            "transaction_id": command.transaction_id,
            "deadline": command.deadline,
            "expected": asdict(command.expected),
            "activation_id": command.activation_id,
            "phase": command.phase,
            "member": asdict(member),
            "code": code,
            "details": details,
        }
    )


class MissingPhaseReceipts(BoxError):
    """A valid phase receipt set lacks enrolled participants."""

    def __init__(self, missing: tuple[str, ...]):
        super().__init__("in_doubt", "incomplete group phase receipts")
        self.missing = missing


def collect(
    command: GroupCommand, enrolled: dict[str, Member], rows: list[bytes], *, check_deadline=True
) -> dict[str, dict]:
    """Validate independent replies and reject partial, duplicate, or stale sets."""
    if not isinstance(rows, list) or len(rows) > len(enrolled):
        raise BoxError("in_doubt", "incomplete group phase receipts")
    receipts = {}
    for row in rows:
        value = decode(row, schema_version=GROUP_SCHEMA_VERSION)
        member = Member.parse(value.get("member"))
        if member.participant in receipts or enrolled.get(member.participant) != member:
            raise BoxError("in_doubt", "group phase member proof differs from enrollment")
        details, code = value.get("details"), value.get("code")
        if (
            not isinstance(details, dict)
            or not isinstance(code, str)
            or code not in GROUP_RESULT_CODES
        ):
            raise BoxError("in_doubt", "invalid group phase receipt")
        if row != group_receipt(command, member, code, details):
            raise BoxError("in_doubt", "receipt refers to a different group phase")
        receipts[member.participant] = value
    if missing := enrolled.keys() - receipts.keys():
        raise MissingPhaseReceipts(tuple(sorted(missing)))
    if check_deadline:
        command.require_live()
    return receipts
