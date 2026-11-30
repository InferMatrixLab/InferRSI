"""Admission and settlement for a fixed group of Box participants."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, replace
from math import isfinite
from threading import Event, Lock
from time import monotonic
from typing import Protocol
from uuid import uuid4

from .group_protocol import (
    GROUP_SCHEMA_VERSION,
    CompoundPatch,
    GroupCommand,
    Member,
    MissingPhaseReceipts,
    collect,
)
from .protocol import MUTATIONS, BoxError, Identity, decode, encode, identifier, source_hash

_CLEAN_REJECTIONS = frozenset(
    {
        "base_mismatch",
        "conflict",
        "invalid_request",
        "no_change",
        "restart_required",
        "unknown_patch",
    }
)


class GroupLab(Protocol):
    """Own a private request ingress and the complete process domain."""

    def start(self, deadline: float) -> tuple[Identity, list[Member]]: ...

    def cleanup(self, deadline: float) -> bool: ...

    def exchange(self, data: bytes, deadline: float, cancellation: Event | None) -> list[bytes]: ...

    def resume(self, command: GroupCommand, cancellation: Event | None) -> None: ...


class GroupBox:
    """Coordinate one activation across one EngineCore and its enrolled workers."""

    def __init__(
        self,
        lab: GroupLab,
        expected_members: Mapping[str, str],
        *,
        timeout: float = 5.0,
    ):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Box timeout must be finite and positive")
        self._lab = lab
        self._expected_members = {identifier(key): value for key, value in expected_members.items()}
        if (
            list(self._expected_members.values()).count("core") != 1
            or "worker" not in self._expected_members.values()
            or set(self._expected_members.values()) != {"core", "worker"}
        ):
            raise ValueError("Box requires one Core and at least one worker")
        self._timeout = timeout
        self._lock = Lock()
        self._isolated = self._closed = False
        self._settled: dict[str, tuple[bytes, bytes]] = {}
        self._diagnostics: deque[dict] = deque(maxlen=100)
        self._stack: dict[str, dict] = {}
        self._instances: set[str] = set()
        self._activations: set[str] = set()
        try:
            self._start(monotonic() + timeout)
        except BaseException:
            self._lab.cleanup(monotonic() + timeout)
            raise

    @property
    def identity(self) -> Identity:
        with self._lock:
            return self._identity

    @property
    def isolated(self) -> bool:
        with self._lock:
            return self._isolated

    @property
    def diagnostics(self) -> tuple[dict, ...]:
        with self._lock:
            return tuple(dict(item) for item in self._diagnostics)

    def source(self, module: str, **options) -> dict:
        return self._run("source", {"module": module}, **options)

    def install(self, patch: CompoundPatch, **options) -> dict:
        return self._run("install", patch.payload(), **options)

    def check(self, workload: str, payload=None, **options) -> dict:
        return self._run("check", {"workload": workload, "input": payload}, **options)

    def uninstall(self, patch_id: str | None = None, **options) -> dict:
        return self._run("uninstall", {"patch_id": patch_id}, **options)

    def reset(self, kind: str = "state", **options) -> dict:
        return self._run(f"reset_{kind}", {}, **options)

    def close(self) -> bool:
        with self._lock:
            self._closed = self._isolated = True
            return self._lab.cleanup(monotonic() + self._timeout)

    def accept_evidence(self, evidence: dict) -> bool:
        with self._lock:
            try:
                stored = self._settled.get(evidence["operation_id"])
                return bool(
                    not self._isolated
                    and stored
                    and stored[1] == encode(evidence)
                    and evidence["operation"] == "check"
                    and evidence["code"] == "ok"
                    and evidence["identity"] == asdict(self._identity)
                    and evidence["details"]["completed"] is True
                )
            except (BoxError, KeyError, TypeError):
                return False

    def _start(self, deadline: float) -> None:
        identity, members = self._lab.start(deadline)
        identity = Identity.parse(asdict(identity))
        members = [Member.parse(asdict(member)) for member in members]
        if (
            monotonic() >= deadline
            or identity.generation != 0
            or identity.instance_id in self._instances
            or identity.activation_id in self._activations
            or len(members) != len(self._expected_members)
            or {member.participant: member.role for member in members} != self._expected_members
        ):
            raise BoxError("in_doubt", "group did not prove startup membership and identity")
        processes = [member.proof.get("process") for member in members]
        ranks = [member.proof.get("rank") for member in members if member.role == "worker"]
        if (
            any(type(pid) is not int or pid <= 0 for pid in processes)
            or len(set(processes)) != len(processes)
            or any(type(rank) is not int for rank in ranks)
            or set(ranks) != set(range(len(ranks)))
            or any(
                member.participant != f"worker-{member.proof['rank']}"
                for member in members
                if member.role == "worker"
            )
        ):
            raise BoxError("in_doubt", "group did not prove distinct process and rank identities")
        active = {member.participant: member.proof.get("baseline") for member in members}
        for proof in active.values():
            self._validate_module_proof(proof)
        self._active = active
        self._identity = identity
        self._members = {member.participant: member for member in members}
        self._instances.add(identity.instance_id)
        self._activations.add(identity.activation_id)

    def _run(
        self,
        operation: str,
        payload: dict,
        *,
        operation_id: str | None = None,
        expected: Identity | None = None,
        cancellation: Event | None = None,
    ) -> dict:
        with self._lock:
            identity = self._identity
            op_id = uuid4().hex if operation_id is None else operation_id
            changed = operation in MUTATIONS
            command = GroupCommand(
                operation,
                op_id,
                uuid4().hex,
                monotonic() + self._timeout,
                identity,
                uuid4().hex if changed else identity.activation_id,
                "prepare" if changed else "observe",
                payload,
            )
            try:
                identifier(op_id)
                key = encode(
                    {
                        "operation": operation,
                        "payload": payload,
                        "expected": asdict(expected) if expected is not None else None,
                    }
                )
            except (BoxError, TypeError):
                return self._receipt(replace(command, operation_id=uuid4().hex), "invalid_request")
            previous = self._settled.get(op_id)
            if previous is not None:
                if previous[0] == key:
                    return decode(previous[1], schema_version=GROUP_SCHEMA_VERSION)
                return self._receipt(command, "conflict")
            result = self._execute(command, expected, cancellation)
            try:
                self._settled[op_id] = key, encode(result)
            except BoxError:
                result = self._in_doubt(command, "settled proof exceeded the protocol limits")
                self._settled[op_id] = key, encode(result)
            return result

    def _execute(self, command, expected, cancellation) -> dict:
        if self._closed or (self._isolated and command.operation != "reset_respawn"):
            return self._in_doubt(command, "group admission is closed")
        if expected is not None and expected != self._identity:
            return self._receipt(command, "stale_instance")
        if cancellation is not None and cancellation.is_set():
            return self._receipt(command, "cancelled")
        if command.operation == "reset_respawn":
            try:
                self._isolated = True
                if self._lab.cleanup(command.deadline) is not True:
                    return self._in_doubt(command, "old process domain cleanup is unproven")
                self._require_live(command, cancellation)
                self._start(command.deadline)
                self._require_live(command, cancellation)
            except Exception:
                return self._in_doubt(command, "group respawn did not prove a new process domain")
            self._stack.clear()
            self._isolated = False
            return self._receipt(command, "ok", "committed", {"old_domain_empty": True})
        try:
            command = GroupCommand.parse(command.wire())
            self._validate_request(command)
        except BoxError as exc:
            return self._receipt(command, exc.code, details={"reason": str(exc)})
        try:
            if command.operation in MUTATIONS:
                return self._mutate(command, cancellation)
            return self._observe(command, cancellation)
        except BoxError as exc:
            return self._in_doubt(command, str(exc))
        except Exception:
            return self._in_doubt(command, "group control transport failed")
        except BaseException:
            self._in_doubt(command, "group operation was interrupted")
            raise

    def _validate_request(self, command: GroupCommand) -> None:
        if command.operation == "install":
            patch = CompoundPatch.parse(command.payload)
            if any(
                (part.patch.instance_id, part.patch.generation)
                != (command.expected.instance_id, command.expected.generation)
                for part in patch.parts
            ):
                raise BoxError("stale_instance", "patch was built for a different activation")
        elif command.operation == "source":
            identifier(command.payload["module"])
        elif command.operation == "check":
            identifier(command.payload["workload"])
        elif command.operation == "uninstall" and command.payload["patch_id"] is not None:
            identifier(command.payload["patch_id"])

    @staticmethod
    def _require_live(command, cancellation) -> None:
        command.require_live()
        if cancellation is not None and cancellation.is_set():
            raise BoxError("in_doubt", "operation was cancelled in flight")

    def _phase(self, command, phase, cancellation) -> dict[str, dict]:
        command = replace(command, phase=phase)
        self._require_live(command, cancellation)
        rows = self._lab.exchange(command.wire(), command.deadline, cancellation)
        try:
            self._require_live(command, cancellation)
            return collect(command, self._members, rows)
        except BoxError as exc:
            if monotonic() >= command.deadline or (
                cancellation is not None and cancellation.is_set()
            ):
                try:
                    late = collect(command, self._members, rows, check_deadline=False)
                except BoxError:
                    late = {}
                self._diagnostics.append(
                    {
                        "reason": "late_receipts",
                        "phase": phase,
                        "transaction_id": command.transaction_id,
                        "results": {key: row["code"] for key, row in late.items()},
                    }
                )
            elif isinstance(exc, MissingPhaseReceipts):
                self._diagnostics.append(
                    {
                        "reason": "missing_phase_receipts",
                        "phase": command.phase,
                        "operation_id": command.operation_id,
                        "transaction_id": command.transaction_id,
                        "missing": exc.missing,
                    }
                )
            raise

    def _mutate(self, command, cancellation) -> dict:
        prepared = self._phase(command, "prepare", cancellation)
        bad = {key: row["code"] for key, row in prepared.items() if row["code"] != "ok"}
        previous_stack = list(self._stack)
        if bad:
            if any(code not in _CLEAN_REJECTIONS for code in bad.values()):
                raise BoxError("in_doubt", "participant could not prove a clean preflight")
            discarded = self._phase(command, "discard", cancellation)
            self._verify_phase(discarded, previous_stack, expected=self._active)
            for key in prepared.keys() - bad.keys():
                if discarded[key]["details"]["bindings"] != prepared[key]["details"]["bindings"]:
                    raise BoxError("in_doubt", "discard modified a prepared binding")
            self._lab.resume(command, cancellation)
            self._require_live(command, cancellation)
            code = next(iter(bad.values()))
            return self._receipt(command, code, details={"participants": prepared})
        before = self._verify_phase(prepared, previous_stack, expected=self._active)
        self._verify_write_plan(command, before, prepared)
        next_stack, expected = self._next_stack(command, before)
        applied = self._phase(command, "apply", cancellation)
        failures = {row["code"] for row in applied.values()} - {"ok"}
        if failures:
            if failures != {"apply_failed"}:
                raise BoxError("in_doubt", "participant could not prove the local apply outcome")
            rolled_back = self._phase(command, "rollback", cancellation)
            self._verify_phase(rolled_back, previous_stack, expected=before, restored=True)
            return self._advance(command, "rolled_back", rolled_back, self._stack, cancellation)
        after = self._verify_phase(applied, list(next_stack))
        self._verify_changes(command, before, after, expected)
        committed = self._phase(command, "commit", cancellation)
        self._verify_phase(committed, list(next_stack), expected=after)
        return self._advance(command, "ok", committed, next_stack, cancellation, applied=applied)

    def _next_stack(self, command, before: dict) -> tuple[dict, dict | None]:
        next_stack = dict(self._stack)
        expected = before
        if command.operation == "install":
            patch = CompoundPatch.parse(command.payload)
            next_stack[patch.patch_id] = before
            expected = None
        elif command.operation == "uninstall":
            ids = list(next_stack)
            patch_id = command.payload["patch_id"] or ids[-1]
            expected = next_stack[patch_id]
            for entry in ids[ids.index(patch_id) :]:
                del next_stack[entry]
        return next_stack, expected

    def _verify_write_plan(self, command, before, prepared) -> None:
        if command.operation != "install":
            return
        patch = CompoundPatch.parse(command.payload)
        for key, modules in before.items():
            parts = [part.patch for part in patch.parts if part.role == self._members[key].role]
            if (
                type(prepared[key]["details"].get("writes")) is not int
                or prepared[key]["details"]["writes"] != len(parts)
                or any(
                    modules.get(part.module, {}).get("source_hash") != part.base_hash
                    or not set(part.targets) <= modules[part.module]["bindings"].keys()
                    for part in parts
                )
            ):
                raise BoxError("in_doubt", "rank preparation does not prove requested bindings")

    def _verify_changes(self, command, before, after, expected) -> None:
        if expected is not None:
            if after != expected:
                raise BoxError(
                    "in_doubt", "mutation did not restore or preserve the expected bindings"
                )
            return
        patch = CompoundPatch.parse(command.payload)
        for key, modules in before.items():
            parts = {
                part.patch.module: part.patch
                for part in patch.parts
                if part.role == self._members[key].role
            }
            if modules.keys() != after[key].keys():
                raise BoxError("in_doubt", "rank module set changed during apply")
            for name, old in modules.items():
                new, part = after[key][name], parts.get(name)
                if part is None:
                    if old != new:
                        raise BoxError("in_doubt", "an undeclared module changed")
                    continue
                if (
                    new["source_hash"] != source_hash(part.source)
                    or old["bindings"].keys() != new["bindings"].keys()
                ):
                    raise BoxError("in_doubt", "rank applied an unexpected source or binding set")
                for target, binding in old["bindings"].items():
                    active = new["bindings"][target]
                    if (
                        active["binding_id"] != binding["binding_id"]
                        or active["verified_aliases"] != binding["verified_aliases"]
                        or (active["code_hash"] != binding["code_hash"]) != (target in part.targets)
                    ):
                        raise BoxError(
                            "in_doubt", "rank binding did not prove the requested code change"
                        )

    def _verify_phase(self, rows, stack, *, expected=None, restored=False) -> dict:
        proofs = {}
        for key, row in rows.items():
            details = row["details"]
            proof = details.get("bindings")
            if (
                row["code"] != "ok"
                or details.get("patch_stack") != stack
                or not isinstance(proof, dict)
                or not proof
                or (expected is not None and proof != expected[key])
                or (restored and details.get("restored_request_state") is not True)
            ):
                raise BoxError("in_doubt", "group phase did not prove binding and stack state")
            self._validate_module_proof(proof)
            if row["phase"] == "apply" and details.get("reset_items") != self._members[
                key
            ].proof.get("reset_items"):
                raise BoxError("in_doubt", "participant did not prove its registered reset items")
            proofs[key] = proof
        return proofs

    @staticmethod
    def _validate_module_proof(proof) -> None:
        if not isinstance(proof, dict) or not proof:
            raise BoxError("in_doubt", "group phase is missing module proof")
        for record in proof.values():
            if not isinstance(record, dict) or not isinstance(record.get("source_hash"), str):
                raise BoxError("in_doubt", "group phase has invalid module proof")
            bindings = record.get("bindings")
            if (
                not isinstance(bindings, dict)
                or not bindings
                or any(
                    not isinstance(binding, dict)
                    or not isinstance(binding.get("binding_id"), str)
                    or not isinstance(binding.get("code_hash"), str)
                    or type(binding.get("verified_aliases")) is not int
                    for binding in bindings.values()
                )
            ):
                raise BoxError("in_doubt", "group phase has invalid target binding proof")

    def _advance(self, command, code, rows, stack, cancellation, *, applied=None) -> dict:
        if command.activation_id in self._activations:
            raise BoxError("in_doubt", "group reused an activation ID")
        self._require_live(command, cancellation)
        next_identity = replace(
            self._identity,
            generation=self._identity.generation + 1,
            activation_id=command.activation_id,
        )
        phase = "committed" if code == "ok" else "rolled_back"
        details = {"participants": rows, "apply": applied, "patch_stack": list(stack)}
        result = {**self._receipt(command, code, phase, details), "identity": asdict(next_identity)}
        encode(result)
        self._lab.resume(command, cancellation)
        self._require_live(command, cancellation)
        self._identity = next_identity
        self._activations.add(command.activation_id)
        self._stack = stack
        self._active = {key: row["details"]["bindings"] for key, row in rows.items()}
        return result

    def _observe(self, command, cancellation) -> dict:
        rows = self._phase(command, "observe", cancellation)
        if any(row["code"] != "ok" for row in rows.values()):
            raise BoxError("in_doubt", "group observation did not complete")
        if command.operation == "source":
            module = command.payload["module"]
            sources = []
            for key, row in rows.items():
                details = row["details"]
                expected = self._active[key].get(module)
                if details.get("patch_stack") != list(self._stack):
                    raise BoxError(
                        "in_doubt", "participant source view used a different patch stack"
                    )
                if expected is None:
                    if details.get("source") is not None:
                        raise BoxError("in_doubt", "unexpected participant source view")
                    continue
                source = details.get("source")
                if (
                    not isinstance(source, str)
                    or details.get("module") != module
                    or source_hash(source) != expected["source_hash"]
                    or details.get("source_hash") != expected["source_hash"]
                    or details.get("bindings") != expected["bindings"]
                ):
                    raise BoxError("in_doubt", "participant source view differs from active code")
                sources.append(source)
            if not sources:
                return self._receipt(command, "restart_required")
            source = sources[0]
            return self._receipt(
                command,
                "ok",
                "observed",
                {
                    "module": command.payload["module"],
                    "source": source,
                    "source_hash": source_hash(source),
                    "participants": {
                        key: row["details"].get("bindings", {}) for key, row in rows.items()
                    },
                    "patch_stack": list(self._stack),
                },
            )
        core = next(key for key, member in self._members.items() if member.role == "core")
        core_details = rows[core]["details"]
        internal_id = identifier(core_details.get("internal_id"))
        for key, row in rows.items():
            current = row["details"]
            witnesses = current.get("witnesses")
            registered = {
                f"{module}:{target}": binding
                for module, record in self._active[key].items()
                for target, binding in record["bindings"].items()
            }
            if (
                current.get("request_id") != command.operation_id
                or current.get("completed") is not True
                or current.get("internal_id") != internal_id
                or not isinstance(witnesses, dict)
                or witnesses.keys() != registered.keys()
                or any(
                    not isinstance(witness, dict)
                    or type(witness.get("calls")) is not int
                    or witness["calls"] < 0
                    or witness.get("hit") is not (witness["calls"] > 0)
                    or any(witness.get(field) != value for field, value in registered[name].items())
                    for name, witness in witnesses.items()
                )
            ):
                raise BoxError("in_doubt", f"request witness from {key} did not correlate")
        return self._receipt(
            command,
            "ok",
            "observed",
            {
                "output": rows[core]["details"]["output"],
                "completed": True,
                "request_id": command.operation_id,
                "participants": {key: row["details"] for key, row in rows.items()},
            },
        )

    def _in_doubt(self, command, reason) -> dict:
        self._isolated = True
        return self._receipt(
            command, "in_doubt", "in_doubt", {"reason": reason, "cleanup_required": True}
        )

    def _receipt(self, command, code, phase="rejected", details=None) -> dict:
        return {
            "schema_version": GROUP_SCHEMA_VERSION,
            "operation": command.operation,
            "operation_id": command.operation_id,
            "transaction_id": command.transaction_id,
            "deadline": command.deadline,
            "requested": asdict(command.expected),
            "identity": asdict(self._identity),
            "participants": list(self._members),
            "phase": phase,
            "code": code,
            "details": details or {},
        }
