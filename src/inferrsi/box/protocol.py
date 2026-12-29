"""Bounded JSON envelopes for the local Box control channel."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1
MAX_SOURCE_BYTES = 256 * 1024
MAX_MESSAGE_BYTES = 2 * 1024 * 1024
OBSERVATIONS = frozenset({"source", "check"})
MUTATIONS = frozenset({"install", "uninstall", "reset_state"})
OPERATIONS = OBSERVATIONS | MUTATIONS
RESULT_CODES = frozenset(
    {
        "ok",
        "malformed",
        "unsupported_version",
        "oversize",
        "invalid_request",
        "no_change",
        "base_mismatch",
        "binding_mismatch",
        "restart_required",
        "unsafe_point",
        "unknown_patch",
        "conflict",
        "deadline_exceeded",
        "cancelled",
        "rolled_back",
        "in_doubt",
        "workload_error",
        "stale_instance",
    }
)
DIAGNOSTIC_CODES = RESULT_CODES | {"worker_error", "rebuild_failed"}
DIAGNOSTIC_PHASES = frozenset(
    {"prepare", "cancel_prepare", "commit", "rollback", "finalize",
     "source", "arm", "finish", "abort_arm", "cancel_arm"}
)
DIAGNOSTIC_REASONS = frozenset(
    {"missing_receipt", "decode_error", "field_mismatch", "participant_in_doubt"}
)
DIAGNOSTIC_FIELDS = frozenset({
    "schema_version", "operation", "operation_id", "transaction_id", "deadline", "requested",
    "identity", "participants", "code", "phase", "details", "receipt_fields", "failure_diagnostics",
    "rank", "pid", "device", "role", "authorized", "capture_plan", "release_old", "result", "error",
    "restored_request_state", "patch_stack", "reset_items", "source_hashes", "bindings",
    "structure_hashes", "graphs", "runtime_targets", "first_bindings", "late_rpc",
    "class_branches", "annotation_writes", "class_witness",
})
MAX_DIAGNOSTIC_ENTRIES = 32
MAX_DIAGNOSTIC_BYTES = 16 * 1024


class BoxError(Exception):
    """A structured error, safe to return on the control channel."""

    def __init__(self, code: str, reason: str, *, mismatched_fields=(), failure_diagnostics=None):
        super().__init__(reason)
        self.code = code
        self.mismatched_fields = mismatched_fields
        self.failure_diagnostics = failure_diagnostics


class LateReceipt(BoxError):
    """Completed transport evidence that arrived outside the admission window."""

    def __init__(self, reason: str, data: bytes, *, failure_diagnostics=None):
        super().__init__("in_doubt", reason, failure_diagnostics=failure_diagnostics)
        self.data = data


def source_hash(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def encode(value: Any) -> bytes:
    try:
        result = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise BoxError("malformed", "value cannot be encoded as JSON") from exc
    if len(result) > MAX_MESSAGE_BYTES:
        raise BoxError("oversize", "JSON message exceeds its size limit")
    return result


def _unique_pairs(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate keys")
    return value


def _invalid_constant(_):
    raise ValueError("non-finite number")


def _finite_float(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def decode(data: bytes) -> dict:
    if not isinstance(data, bytes):
        raise BoxError("malformed", "JSON message must be bytes")
    if len(data) > MAX_MESSAGE_BYTES:
        raise BoxError("oversize", "JSON message exceeds its size limit")
    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_pairs,
            parse_constant=_invalid_constant,
            parse_float=_finite_float,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise BoxError("malformed", "invalid JSON message") from exc
    if not isinstance(value, dict):
        raise BoxError("malformed", "JSON envelope must be an object")
    if type(value.get("schema_version")) is not int or value["schema_version"] != SCHEMA_VERSION:
        raise BoxError("unsupported_version", "unsupported Box schema version")
    return value


def fields(value: object, expected: set[str]) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise BoxError("invalid_request", "unexpected object fields")
    return value


def identifier(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 256 or not value.isprintable():
        raise BoxError("invalid_request", "invalid identifier")
    return value


@dataclass(frozen=True)
class Identity:
    instance_id: str
    lease_id: str
    participant: str
    generation: int
    activation_id: str

    @classmethod
    def parse(cls, value: object) -> Identity:
        value = fields(value, set(cls.__dataclass_fields__))
        if type(value["generation"]) is not int or value["generation"] < 0:
            raise BoxError("invalid_request", "invalid generation")
        for key in ("instance_id", "lease_id", "participant", "activation_id"):
            identifier(value[key])
        return cls(**value)


def pack_failure_diagnostics(entries, omitted_count=0) -> dict:
    """Keep a bounded prefix and count entries discarded at either limit."""
    entries = list(entries)
    kept = entries[:MAX_DIAGNOSTIC_ENTRIES]
    while True:
        message = {"entries": kept, "omitted_count": omitted_count + len(entries) - len(kept)}
        if len(encode(message)) <= MAX_DIAGNOSTIC_BYTES:
            return message
        kept.pop()


def validate_failure_diagnostics(details, operation_id, transaction_id) -> dict | None:
    if not isinstance(details, dict):
        raise BoxError("conflict", "invalid receipt details")
    if "failure_diagnostics" not in details:
        return None
    document = fields(details["failure_diagnostics"], {"entries", "omitted_count"})
    entries, omitted = document["entries"], document["omitted_count"]
    if (
        not isinstance(entries, list)
        or len(entries) > MAX_DIAGNOSTIC_ENTRIES
        or type(omitted) is not int
        or not 0 <= omitted <= 2**31 - 1
        or not (entries or omitted)
        or len(encode(document)) > MAX_DIAGNOSTIC_BYTES
    ):
        raise BoxError("conflict", "invalid failure diagnostics bounds")
    required = {
        "phase", "role", "rank", "operation_id", "transaction_id", "code", "reason",
        "mismatched_fields",
    }
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"identity"} != required:
            raise BoxError("conflict", "invalid failure diagnostic fields")
        names = entry["mismatched_fields"]
        if (
            entry["operation_id"] != operation_id
            or entry["transaction_id"] != transaction_id
            or entry["role"] not in ("worker", "core")
            or type(entry["rank"]) is not int
            or not 0 <= entry["rank"] <= 2**31 - 1
            or not isinstance(entry["phase"], str)
            or entry["phase"] not in DIAGNOSTIC_PHASES
            or not isinstance(entry["code"], str)
            or entry["code"] not in DIAGNOSTIC_CODES
            or not isinstance(entry["reason"], str)
            or entry["reason"] not in DIAGNOSTIC_REASONS
            or not isinstance(names, list)
            or any(not isinstance(name, str) or name not in DIAGNOSTIC_FIELDS for name in names)
            or len(names) != len(set(names))
            or (entry["reason"] == "field_mismatch" and not names)
        ):
            raise BoxError("conflict", "invalid failure diagnostic or transaction association")
        if "identity" in entry:
            Identity.parse(entry["identity"])
    return document


def public_failure_diagnostics(document: dict, phase: str) -> dict:
    return {
        "state": phase,
        "entries": [{key: entry[key] for key in (
            "phase", "role", "rank", "code", "mismatched_fields",
        )} for entry in document["entries"]],
        "omitted_count": document["omitted_count"],
    }


def validate_late_rpc(value: object) -> dict:
    evidence = fields(value, {"phase", "ranks", "omitted_count"})
    phase, ranks, omitted = evidence["phase"], evidence["ranks"], evidence["omitted_count"]
    if (
        not isinstance(phase, str) or phase not in DIAGNOSTIC_PHASES
        or not isinstance(ranks, list) or len(ranks) > MAX_DIAGNOSTIC_ENTRIES
        or any(type(rank) is not int or not 0 <= rank <= 2**31 - 1 for rank in ranks)
        or ranks != sorted(set(ranks))
        or type(omitted) is not int or not 0 <= omitted <= 2**31 - 1
    ):
        raise BoxError("conflict", "invalid late worker RPC evidence")
    return evidence


@dataclass(frozen=True)
class Command:
    operation: str
    operation_id: str
    transaction_id: str
    deadline: float
    expected: Identity
    payload: dict

    def wire(self) -> bytes:
        return encode({**asdict(self), "schema_version": SCHEMA_VERSION})

    @classmethod
    def parse(cls, data: bytes) -> Command:
        value = fields(decode(data), set(cls.__dataclass_fields__) | {"schema_version"})
        del value["schema_version"]
        for key in ("operation", "operation_id", "transaction_id"):
            identifier(value[key])
        if value["operation"] not in OPERATIONS:
            raise BoxError("invalid_request", "unknown operation")
        deadline = value["deadline"]
        if type(deadline) is not float or not math.isfinite(deadline) or deadline <= 0:
            raise BoxError("invalid_request", "invalid deadline")
        if not isinstance(value["payload"], dict):
            raise BoxError("invalid_request", "operation payload must be an object")
        return cls(**{**value, "expected": Identity.parse(value["expected"])})


def valid_annotation_writes(value):
    return isinstance(value, dict) and all(
        isinstance(module, str) and isinstance(fields, dict) and fields and all(
            isinstance(name, str) and name.count(".") == 1
            and all(part.isidentifier() for part in name.split("."))
            and slots in (["class"], ["class", "cache"], ["class", "field"],
                          ["class", "field", "cache"], ["class", "field", "constructor"],
                          ["class", "field", "constructor", "cache"])
            for name, slots in fields.items()
        )
        for module, fields in value.items()
    )



def receipt(command, current, code, *, phase="rejected", details=None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "operation": command.operation,
        "operation_id": command.operation_id,
        "transaction_id": command.transaction_id,
        "deadline": command.deadline,
        "requested": asdict(command.expected),
        "identity": asdict(current),
        "participants": [current.participant],
        "phase": phase,
        "code": code,
        "details": details if details is not None else {},
    }


def validate_receipt_header(command: Command, data: bytes) -> tuple[dict, Identity]:
    value = decode(data)
    expected = command.expected
    baseline = receipt(command, expected, "ok")
    if set(value) != set(baseline):
        raise BoxError("invalid_request", "unexpected object fields",
                       mismatched_fields=tuple(sorted(set(baseline) - set(value)))
                       or ("receipt_fields",))
    mismatches = [
        key for key in ("operation", "operation_id", "transaction_id", "deadline", "requested")
        if value[key] != baseline[key]
    ]
    for key in ("identity", "requested"):
        try:
            Identity.parse(value[key])
        except BoxError:
            if key not in mismatches:
                mismatches.append(key)
    if mismatches:
        raise BoxError("conflict", "receipt belongs to a different operation",
                       mismatched_fields=mismatches)
    current = Identity.parse(value["identity"])
    mismatches = []
    if (current.instance_id, current.lease_id, current.participant) != (
        expected.instance_id, expected.lease_id, expected.participant
    ):
        mismatches.append("identity")
    if value["participants"] != [expected.participant]:
        mismatches.append("participants")
    if mismatches:
        raise BoxError("conflict", "receipt has different ownership or participants",
                       mismatched_fields=mismatches)
    code, phase = value["code"], value["phase"]
    if not isinstance(code, str) or code not in RESULT_CODES:
        raise BoxError("conflict", "invalid receipt result", mismatched_fields=("code",))
    if not isinstance(value["details"], dict):
        raise BoxError("conflict", "invalid receipt result", mismatched_fields=("details",))
    if code == "rolled_back":
        if command.operation not in MUTATIONS:
            raise BoxError("conflict", "a read operation cannot reverse a mutation",
                           mismatched_fields=("code",))
        required_phase, advances = "rolled_back", True
    elif code == "in_doubt":
        required_phase, advances = "in_doubt", False
    elif code == "ok" and command.operation in MUTATIONS:
        required_phase, advances = "committed", True
    else:
        required_phase, advances = ("observed" if code == "ok" else "rejected"), False
    if phase != required_phase:
        mismatches.append("phase")
    if (current.generation != expected.generation + int(advances)
            or (current.activation_id != expected.activation_id) != advances):
        mismatches.append("identity")
    if mismatches:
        raise BoxError("conflict", "receipt has an invalid phase or activation transition",
                       mismatched_fields=mismatches)
    if "late_rpc" in value["details"]:
        try:
            if code != "in_doubt":
                raise BoxError("conflict", "late RPC cannot prove settlement")
            validate_late_rpc(value["details"]["late_rpc"])
        except BoxError as exc:
            raise BoxError(
                "conflict", "invalid late worker RPC", mismatched_fields=("late_rpc",),
            ) from exc
    try:
        validate_failure_diagnostics(value["details"], command.operation_id, command.transaction_id)
    except BoxError as exc:
        raise BoxError("conflict", "invalid receipt failure diagnostics",
                       mismatched_fields=("failure_diagnostics",)) from exc
    return value, current


def validate_receipt(
    command: Command,
    data: bytes,
    patches: Mapping[str, PatchHistory | tuple[str, ...]],
    known_modules: Mapping[str, tuple[str, dict]],
    expected_reset: tuple[str, ...],
    *,
    local_sources: Mapping[str, str] | None = None,
) -> tuple[dict, Identity]:
    value, current = validate_receipt_header(command, data)
    if value["code"] in {"ok", "rolled_back"}:
        try:
            _validate_proof(
                command,
                value["code"],
                value["details"],
                patches,
                known_modules,
                expected_reset,
                local_sources or {},
            )
        except BoxError as error:
            error.failure_diagnostics = value["details"].get("failure_diagnostics")
            raise
    return value, current


def _require(verified: bool) -> None:
    if not verified:
        raise BoxError("conflict", "receipt does not prove the requested result")


def is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def runtime_manifest_digest(module_hashes: Mapping[str, str]) -> str:
    """Hash the canonical JSON mapping of runtime module names to source hashes."""
    if not isinstance(module_hashes, Mapping):
        raise BoxError("invalid_request", "runtime manifest requires at least one module")
    modules = dict(module_hashes)
    if not modules or not all(
        isinstance(name, str) and name and is_sha256(digest)
        for name, digest in modules.items()
    ):
        raise BoxError("invalid_request", "runtime manifest contains an invalid module digest")
    return hashlib.sha256(encode(modules)).hexdigest()


_hash = is_sha256


def valid_bindings(value: object) -> bool:
    return isinstance(value, dict) and all(
        isinstance(name, str)
        and isinstance(proof, dict)
        and isinstance(proof.get("binding_id"), str)
        and bool(proof["binding_id"])
        and _hash(proof.get("code_hash"))
        and type(proof.get("verified_aliases")) is int
        and proof["verified_aliases"] >= 0
        for name, proof in value.items()
    )


@dataclass(frozen=True)
class PatchHistory:
    previous: dict
    targets: dict
    sources: dict[str, str] = field(default_factory=dict)


def _validate_proof(
    command: Command,
    code: str,
    details: dict,
    patches: Mapping[str, PatchHistory | tuple[str, ...]],
    known_modules: Mapping[str, tuple[str, dict]],
    expected_reset: tuple[str, ...],
    local_sources: Mapping[str, str],
) -> None:
    operation, payload = command.operation, command.payload
    elapsed = details.get("elapsed_seconds")
    _require(type(elapsed) in (float, int) and elapsed >= 0)
    stack = list(patches)
    if operation == "source":
        source = details.get("source")
        if payload.get("delta"):
            _require("source" not in details)
            source = local_sources.get(payload["module"])
        _require(
            details.get("module") == payload["module"]
            and isinstance(source, str)
            and details.get("source_hash") == source_hash(source)
            and valid_bindings(details.get("bindings"))
            and details.get("patch_stack") == stack
            and ("structure_hash" not in details or _hash(details["structure_hash"]))
            and (
                payload["module"] not in known_modules
                or known_modules[payload["module"]] == (details["source_hash"], details["bindings"])
            )
        )
        return
    if operation == "check":
        witnesses = details.get("witnesses")
        _require(
            details.get("request_id") == command.operation_id
            and details.get("completed") is True
            and "output" in details
            and isinstance(witnesses, dict)
            and bool(witnesses)
            and {
                f"{module}:{target}"
                for module, (_, active) in known_modules.items()
                for target in active
            }
            <= witnesses.keys()
            and all(
                isinstance(observation, dict)
                and type(observation.get("calls")) is int
                and observation["calls"] >= 0
                and observation.get("hit") is (observation["calls"] > 0)
                for observation in witnesses.values()
            )
        )
        if local_sources:
            sources = details.get("source_hashes", {})
            _require(isinstance(sources, dict))
            observed = {target.rpartition(":")[0] for target in witnesses}
            for module in observed | sources.keys():
                if module in local_sources:
                    _require(sources.get(module) == source_hash(local_sources[module]))
        return
    bindings = details.get("bindings")
    sources = details.get("source_hashes")
    _require(
        isinstance(bindings, dict)
        and all(valid_bindings(proof) for proof in bindings.values())
        and isinstance(sources, dict)
        and set(sources) == set(bindings)
        and all(_hash(digest) for digest in sources.values())
    )
    fingerprints = details.get("structure_hashes")
    if fingerprints is not None:
        _require(
            isinstance(fingerprints, dict)
            and fingerprints.keys() == bindings.keys()
            and all(_hash(value) for value in fingerprints.values())
        )
    expected = dict(known_modules)
    required_targets = {}
    changed = set()
    if operation == "install":
        from .patch import SourceDelta, install_specs, install_summary, module_key

        patch_id, edits = install_specs(payload)
        _require(patch_id not in patches)
        if any(not edit.targets for edit in edits):
            _require(fingerprints is not None)
        for edit in edits:
            for module in edit.module_keys():
                if isinstance(edit.source, SourceDelta):
                    source = local_sources.get(module)
                    _require(isinstance(source, str))
                    candidate = source_hash(source)
                    _require(candidate == edit.candidate_hash)
                else:
                    candidate = edit.candidate_hash
                expected_source = edit.base_hash if code == "rolled_back" else candidate
                _require(sources.get(module) == expected_source)
                changed.add(module)
                if code == "ok":
                    _require(module in bindings)
                    old = known_modules.get(module)
                    if edit.action == "create":
                        _require(old is None)
                    if old is not None and edit.targets:
                        _require(old[1].keys() == bindings[module].keys())
                    allowed = bindings[module].keys() | (old[1].keys() if old else set())
                    _require(set(edit.targets) <= allowed)
                    expected.pop(module, None)
        if code == "ok":
            _require(
                all(details.get(key) == value for key, value in install_summary(payload).items())
            )
            annotations = details.get("annotation_writes", {})
            _require(valid_annotation_writes(annotations) and annotations.keys() <= changed)
            if "first_bindings" in details or "runtime_targets" in details:
                first = details.get("first_bindings")
                runtime_targets = details.get("runtime_targets")
                editable = {module_key(edit.role, edit.module) for edit in edits
                            if edit.action == "edit"}
                _require(
                    isinstance(first, list)
                    and all(isinstance(name, str) for name in first)
                    and first == sorted(set(first))
                    and set(first) <= editable - known_modules.keys()
                    and isinstance(runtime_targets, dict)
                    and runtime_targets.keys() == changed
                    and all(
                        isinstance(targets, list)
                        and (targets or module in annotations)
                        and all(isinstance(target, str) for target in targets)
                        and targets == sorted(set(targets))
                        and set(targets) <= bindings[module].keys()
                        for module, targets in runtime_targets.items()
                    )
                )
            stack.append(patch_id)
    elif operation == "uninstall":
        patch_id = payload["patch_id"]
        _require(bool(stack) and (patch_id is None or patch_id in patches))
        index = len(stack) - 1 if patch_id is None else stack.index(patch_id)
        if any(
            isinstance(history, PatchHistory) and not all(history.targets.values())
            for history in (patches[name] for name in stack[index:])
        ):
            _require(fingerprints is not None)
        if code == "ok":
            removed = list(reversed(stack[index:]))
            _require(details.get("removed_patch_ids") == removed)
            for identifier in removed:
                history = patches[identifier]
                if isinstance(history, PatchHistory):
                    expected.update(history.previous)
                    required_targets.update(history.targets)
                else:
                    for target in history:
                        module, _, name = target.partition(":")
                        _require(name in bindings.get(module, {}))
                        expected.pop(module, None)
            stack = stack[:index]

    if local_sources:
        for module in sources.keys() - expected.keys() - changed:
            if module in local_sources:
                _require(sources[module] == source_hash(local_sources[module]))
    for module, (previous_source, previous_bindings) in expected.items():
        _require(sources.get(module) == previous_source)
        if previous_bindings is not None:
            _require(bindings.get(module) == previous_bindings)
    for module, targets in required_targets.items():
        _require(set(targets) <= bindings.get(module, {}).keys())
    if code == "ok" and operation == "install":
        for module in changed & known_modules.keys():
            _, active = known_modules[module]
            for name in active.keys() & bindings[module].keys():
                new, old = bindings[module][name], active[name]
                _require(
                    new["binding_id"] == old["binding_id"]
                    and new["verified_aliases"] == old["verified_aliases"]
                )
    if code == "rolled_back":
        _require(
            isinstance(details.get("reason"), str) and details.get("restored_request_state") is True
        )
    else:
        _require(details.get("reset_items") == list(expected_reset))
    _require(details.get("patch_stack") == stack)
