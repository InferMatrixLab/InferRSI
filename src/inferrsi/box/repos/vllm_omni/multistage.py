"""Multi-stage vLLM-Omni coordinator, residency witnesses, and cross-generation isolation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from time import monotonic
from typing import Any

from ...patch import PatchSpec, install_specs, module_key
from ...protocol import BoxError, Command, Identity, decode, identifier, receipt

FROZEN_MULTISTAGE_PIPELINE = "minimax_h3_disaggregated"
MINIMAX_H3_ADMITTED_HTTP_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/v1/videos/sync"),
        ("GET", "/v1/models"),
        ("HEAD", "/v1/models"),
        ("GET", "/health"),
        ("HEAD", "/health"),
        ("GET", "/version"),
        ("HEAD", "/version"),
        ("GET", "/load"),
        ("HEAD", "/load"),
        ("GET", "/ping"),
        ("HEAD", "/ping"),
    }
)


@dataclass(frozen=True)
class StageSpec:
    """Static declaration for one stage in a multi-stage vLLM-Omni pipeline."""

    stage_id: int
    model_role: str
    num_ranks: int = 1
    has_kv_cache: bool = False
    connector_in: str | None = None
    connector_out: str | None = None

    def __post_init__(self) -> None:
        if type(self.stage_id) is not int or self.stage_id < 0:
            raise ValueError("stage_id must be a non-negative integer")
        identifier(self.model_role)
        if type(self.num_ranks) is not int or self.num_ranks < 1:
            raise ValueError("num_ranks must be a positive integer")
        if self.connector_in is not None:
            identifier(self.connector_in)
        if self.connector_out is not None:
            identifier(self.connector_out)

    @property
    def address(self) -> tuple[int, str]:
        return (self.stage_id, self.model_role)


@dataclass(frozen=True)
class MultiStagePipelineProfile:
    """Frozen multi-stage pipeline topology and route-admission contract."""

    name: str
    stages: tuple[StageSpec, ...]
    connector_kind: str = "SharedMemoryConnector"
    admitted_routes: frozenset[tuple[str, str]] = MINIMAX_H3_ADMITTED_HTTP_ROUTES

    def __post_init__(self) -> None:
        identifier(self.name)
        identifier(self.connector_kind)
        if len(self.stages) < 2:
            raise ValueError("multi-stage pipeline must declare at least two stages")
        stage_ids = [stage.stage_id for stage in self.stages]
        if stage_ids != list(range(len(self.stages))):
            raise ValueError(
                f"stage_id values must be contiguous 0..{len(self.stages) - 1}, got {stage_ids}"
            )
        addresses = [stage.address for stage in self.stages]
        if len(set(addresses)) != len(addresses):
            raise ValueError("stage (stage_id, model_role) addresses must be unique")

    def stage_by_address(self, stage_id: int, model_role: str) -> StageSpec:
        for stage in self.stages:
            if stage.stage_id == stage_id and stage.model_role == model_role:
                return stage
        raise BoxError(
            "invalid_request",
            f"unknown multi-stage participant ({stage_id}, {model_role!r})",
        )

    def admit_route(self, scope_type: str, method: str, path: str) -> tuple[bool, int]:
        """Return ``(admitted, status_code)``; fail closed on unadmitted HTTP/WS routes."""
        if scope_type == "websocket":
            return False, 1008
        if scope_type != "http":
            return False, 404
        normalized = path.rstrip("/") or "/"
        if (method.upper(), normalized) in self.admitted_routes:
            return True, 200
        return False, 404


def minimax_h3_disaggregated_profile(
    *, encoder_ranks: int = 1, dit_ranks: int = 1
) -> MultiStagePipelineProfile:
    """Return the frozen ``minimax_h3_disaggregated`` AR/Encoder -> DiT profile (#1140)."""
    return MultiStagePipelineProfile(
        name=FROZEN_MULTISTAGE_PIPELINE,
        stages=(
            StageSpec(
                stage_id=0,
                model_role="ar_encoder",
                num_ranks=encoder_ranks,
                has_kv_cache=True,
                connector_out="shm_stage0_to_stage1",
            ),
            StageSpec(
                stage_id=1,
                model_role="dit_diffusion",
                num_ranks=dit_ranks,
                has_kv_cache=False,
                connector_in="shm_stage0_to_stage1",
            ),
        ),
        connector_kind="SharedMemoryConnector",
        admitted_routes=MINIMAX_H3_ADMITTED_HTTP_ROUTES,
    )


@dataclass(frozen=True)
class ResidencyWitness:
    """Per-stage, per-rank process/model/weight residency proof."""

    stage_id: int
    model_role: str
    rank: int
    pid: int
    model_instance_id: str
    weight_storage_id: str

    @property
    def key(self) -> tuple[int, str, int]:
        return (self.stage_id, self.model_role, self.rank)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_residency_witnesses(
    baseline: Mapping[tuple[int, str, int], ResidencyWitness],
    current: Mapping[tuple[int, str, int], ResidencyWitness],
) -> dict[str, Any]:
    """Fail closed with ``binding_mismatch`` if any stage/rank residency witness drifted."""
    if set(baseline) != set(current):
        missing = sorted(set(baseline) - set(current))
        extra = sorted(set(current) - set(baseline))
        raise BoxError(
            "binding_mismatch",
            f"residency participant set drifted (missing={missing}, extra={extra})",
        )
    drifts: list[str] = []
    for key in sorted(baseline):
        base = baseline[key]
        now = current[key]
        if base.pid != now.pid:
            drifts.append(f"{key}: pid {base.pid} -> {now.pid}")
        if base.model_instance_id != now.model_instance_id:
            drifts.append(
                f"{key}: model_instance_id {base.model_instance_id} -> {now.model_instance_id}"
            )
        if base.weight_storage_id != now.weight_storage_id:
            drifts.append(
                f"{key}: weight_storage_id {base.weight_storage_id} -> {now.weight_storage_id}"
            )
    if drifts:
        raise BoxError(
            "binding_mismatch",
            "residency witness drift detected: " + "; ".join(drifts),
        )
    return {
        "matched": True,
        "participants": [current[key].to_dict() for key in sorted(current)],
    }


@dataclass(frozen=True)
class ConnectorChunk:
    """Generation-tagged inter-stage payload transported over a stage connector."""

    connector_id: str
    src_stage_id: int
    dst_stage_id: int
    generation: int
    payload: Any
    transfer_id: str = ""


class VersionedStageConnector:
    """Inter-stage connector enforcing generation matching and drain/reset."""

    def __init__(
        self,
        connector_id: str,
        *,
        src_stage_id: int,
        dst_stage_id: int,
        connector_kind: str = "SharedMemoryConnector",
        generation: int = 0,
    ):
        self.connector_id = identifier(connector_id)
        self.src_stage_id = src_stage_id
        self.dst_stage_id = dst_stage_id
        self.connector_kind = identifier(connector_kind)
        self.generation = generation
        self._buffered: dict[str, ConnectorChunk] = {}
        self._next_transfer_seq: int = 0
        self._in_flight: int = 0

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def send(self, payload: Any) -> ConnectorChunk:
        self._next_transfer_seq += 1
        transfer_id = f"{self.connector_id}:{self.generation}:{self._next_transfer_seq}"
        chunk = ConnectorChunk(
            connector_id=self.connector_id,
            src_stage_id=self.src_stage_id,
            dst_stage_id=self.dst_stage_id,
            generation=self.generation,
            payload=payload,
            transfer_id=transfer_id,
        )
        self._buffered[transfer_id] = chunk
        return chunk

    def receive(self, chunk: ConnectorChunk) -> Any:
        if chunk.connector_id != self.connector_id:
            raise BoxError(
                "in_doubt",
                f"connector chunk targeted {chunk.connector_id!r}, expected {self.connector_id!r}",
            )
        if chunk.generation != self.generation:
            raise BoxError(
                "in_doubt",
                f"stale_generation: delayed connector chunk from generation {chunk.generation} "
                f"arrived at active generation {self.generation} on {self.connector_id!r}",
            )
        if chunk.transfer_id:
            self._buffered.pop(chunk.transfer_id, None)
        return chunk.payload

    def drain(self, deadline: float) -> None:
        if monotonic() >= deadline:
            raise TimeoutError("connector drain deadline exceeded")
        if self._in_flight > 0:
            raise BoxError(
                "unsafe_point",
                f"connector {self.connector_id!r} still has {self._in_flight} in-flight transfers",
            )

    def reset(self, new_generation: int) -> dict[str, Any]:
        dropped = len(self._buffered)
        self._buffered.clear()
        self.generation = new_generation
        return {
            "connector_id": self.connector_id,
            "connector_kind": self.connector_kind,
            "generation": new_generation,
            "dropped_chunks": dropped,
        }


@dataclass
class StageResetState:
    """Mutable stage-local buffers, optional KV cache, and RNG state reset per generation."""

    stage_id: int
    model_role: str
    has_kv_cache: bool = False
    generation: int = 0
    stage_buffers: dict[str, Any] = field(default_factory=dict)
    kv_cache: dict[str, Any] = field(default_factory=dict)
    rng_seed: int = 0
    rng_step: int = 0

    def reset(self, new_generation: int) -> dict[str, Any]:
        cleared_buffers = len(self.stage_buffers)
        self.stage_buffers.clear()
        cleared_kv = len(self.kv_cache) if self.has_kv_cache else 0
        if self.has_kv_cache:
            self.kv_cache.clear()
        self.generation = new_generation
        self.rng_seed = new_generation
        self.rng_step = 0
        return {
            "stage_id": self.stage_id,
            "model_role": self.model_role,
            "generation": new_generation,
            "cleared_buffers": cleared_buffers,
            "cleared_kv_entries": cleared_kv,
            "rng_reseeded": True,
        }


@dataclass
class StageParticipant:
    """One enrolled rank inside a multi-stage vLLM-Omni pipeline."""

    stage_id: int
    model_role: str
    rank: int
    service: Any
    residency_probe: Callable[[], ResidencyWitness]
    reset_state: StageResetState
    in_flight: int = 0

    @property
    def address(self) -> tuple[int, str]:
        return (self.stage_id, self.model_role)

    @property
    def key(self) -> tuple[int, str, int]:
        return (self.stage_id, self.model_role, self.rank)


class MultiStageCoordinator:
    """Coordinate whole-pipeline drain, versioned reset, residency, and atomic commit/rollback."""

    def __init__(
        self,
        profile: MultiStagePipelineProfile,
        participants: list[StageParticipant],
        connectors: list[VersionedStageConnector],
        identity: Identity,
    ):
        self.profile = profile
        self.identity = identity
        self.pipeline_generation = identity.generation
        self.isolated = False
        self.draining = False
        self._participants: dict[tuple[int, str, int], StageParticipant] = {}
        for item in participants:
            if item.key in self._participants:
                raise BoxError("invalid_request", f"duplicate stage participant {item.key}")
            self._participants[item.key] = item
        self._connectors: dict[str, VersionedStageConnector] = {}
        for conn in connectors:
            if conn.connector_id in self._connectors:
                raise BoxError("invalid_request", f"duplicate connector {conn.connector_id!r}")
            self._connectors[conn.connector_id] = conn
        self._validate_enrollment()
        self._baseline_residency: dict[tuple[int, str, int], ResidencyWitness] = {}
        self._applied_stages_by_patch: dict[str, tuple[tuple[int, str], ...]] = {}

    def _validate_enrollment(self) -> None:
        expected_keys: set[tuple[int, str, int]] = set()
        expected_connectors: set[str] = set()
        for stage in self.profile.stages:
            for rank in range(stage.num_ranks):
                expected_keys.add((stage.stage_id, stage.model_role, rank))
            if stage.connector_in:
                expected_connectors.add(stage.connector_in)
            if stage.connector_out:
                expected_connectors.add(stage.connector_out)
        if set(self._participants) != expected_keys:
            raise BoxError(
                "restart_required",
                f"enrolled participants {sorted(self._participants)} do not match profile "
                f"{sorted(expected_keys)}",
            )
        if set(self._connectors) != expected_connectors:
            raise BoxError(
                "restart_required",
                f"enrolled connectors {sorted(self._connectors)} do not match profile "
                f"{sorted(expected_connectors)}",
            )

    def boot(self) -> dict[str, Any]:
        """Capture and freeze baseline residency witnesses for all enrolled stages and ranks."""
        snapshot = self._collect_residency()
        self._baseline_residency = dict(snapshot)
        return {
            "pipeline": self.profile.name,
            "generation": self.pipeline_generation,
            "residency": compare_residency_witnesses(self._baseline_residency, snapshot),
        }

    def _collect_residency(self) -> dict[tuple[int, str, int], ResidencyWitness]:
        collected: dict[tuple[int, str, int], ResidencyWitness] = {}
        for key, participant in self._participants.items():
            witness = participant.residency_probe()
            if witness.key != key:
                raise BoxError(
                    "binding_mismatch",
                    f"participant {key} returned residency witness for {witness.key}",
                )
            collected[key] = witness
        return collected

    def verify_residency(self) -> dict[str, Any]:
        if not self._baseline_residency:
            raise BoxError("in_doubt", "multi-stage coordinator has not completed boot")
        return compare_residency_witnesses(self._baseline_residency, self._collect_residency())

    def admit_public_request(self, scope_type: str, method: str, path: str) -> tuple[bool, int]:
        """Apply route admission and drain/isolation gating for public traffic."""
        admitted, status = self.profile.admit_route(scope_type, method, path)
        if not admitted:
            return False, status
        normalized = path.rstrip("/") or "/"
        if normalized == "/health" and method.upper() in {"GET", "HEAD"}:
            return True, 200
        if self.isolated or self.draining:
            return False, 503
        return True, 200

    def deliver_connector_chunk(self, connector_id: str, chunk: ConnectorChunk) -> Any:
        """Deliver an inter-stage chunk; isolate and fail closed on cross-generation drift."""
        if self.isolated:
            raise BoxError("in_doubt", "multi-stage pipeline is isolated")
        conn = self._connectors.get(connector_id)
        if conn is None:
            raise BoxError("invalid_request", f"unknown connector {connector_id!r}")
        try:
            return conn.receive(chunk)
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.isolated = True
            raise

    def _drain_pipeline(self, deadline: float) -> None:
        if monotonic() >= deadline:
            raise TimeoutError("pipeline drain deadline exceeded")
        for participant in self._participants.values():
            if participant.in_flight > 0:
                raise BoxError(
                    "unsafe_point",
                    f"stage participant {participant.key} has {participant.in_flight} in-flight",
                )
        for conn in self._connectors.values():
            conn.drain(deadline)

    def _reset_pipeline_state(self, new_generation: int) -> dict[str, Any]:
        stage_resets = [
            self._participants[key].reset_state.reset(new_generation)
            for key in sorted(self._participants)
        ]
        connector_resets = [
            self._connectors[cid].reset(new_generation) for cid in sorted(self._connectors)
        ]
        self.pipeline_generation = new_generation
        return {
            "generation": new_generation,
            "stages": stage_resets,
            "connectors": connector_resets,
        }

    def _route_install_edits(
        self, command: Command
    ) -> tuple[str, dict[tuple[int, str], list[PatchSpec]]]:
        patch_id, edits = install_specs(command.payload)
        routed: dict[tuple[int, str], list[PatchSpec]] = {}
        for edit in edits:
            if edit.stage_id is None or edit.model_role is None:
                raise BoxError(
                    "invalid_request",
                    "multi-stage install edits must specify both stage_id and model_role",
                )
            self.profile.stage_by_address(edit.stage_id, edit.model_role)
            routed.setdefault((edit.stage_id, edit.model_role), []).append(edit)
        return patch_id, routed

    def _stage_participants(self, address: tuple[int, str]) -> list[StageParticipant]:
        return [
            self._participants[key]
            for key in sorted(self._participants)
            if (key[0], key[1]) == address
        ]

    def _stage_command(
        self, command: Command, participant: StageParticipant, edits: list[PatchSpec]
    ) -> Command:
        svc_identity = participant.service.endpoint.identity
        staged_edits = [
            PatchSpec(
                patch_id=edit.patch_id,
                module=edit.module,
                instance_id=svc_identity.instance_id,
                generation=svc_identity.generation,
                base_hash=edit.base_hash,
                targets=edit.targets,
                source=edit.source,
                baseline_revision=edit.baseline_revision,
                candidate_revision=edit.candidate_revision,
                role=edit.role,
                action=edit.action,
                repairs=edit.repairs,
            ).payload()
            for edit in edits
        ]
        payload: dict[str, Any]
        if len(staged_edits) == 1:
            payload = staged_edits[0]
        else:
            payload = {"patch_id": edits[0].patch_id, "edits": staged_edits}
        return Command(
            operation=command.operation,
            operation_id=command.operation_id,
            transaction_id=command.transaction_id,
            deadline=command.deadline,
            expected=svc_identity,
            payload=payload,
        )

    def _advance_identity(self, next_gen: int, activation_id: str) -> Identity:
        self.identity = Identity(
            instance_id=self.identity.instance_id,
            lease_id=self.identity.lease_id,
            participant=self.identity.participant,
            generation=next_gen,
            activation_id=activation_id,
        )
        return self.identity

    def _rollback_committed(
        self,
        command: Command,
        prepared: list[tuple[StageParticipant, Command]],
        committed: list[tuple[StageParticipant, Command]],
        *,
        failed_participant: StageParticipant | None,
        failed_cmd: Command | None,
        cause: str,
        force_isolate: bool = False,
    ) -> dict[str, Any]:
        rollback_errors: list[str] = []
        to_rollback = list(committed)
        if (
            failed_participant is not None
            and failed_cmd is not None
            and getattr(failed_participant.service, "pending_reversal", None) is not None
            and all(p.key != failed_participant.key for p, _ in to_rollback)
        ):
            to_rollback.append((failed_participant, failed_cmd))
        for prev_participant, prev_cmd in reversed(to_rollback):
            try:
                rb = decode(prev_participant.service.group_rollback(prev_cmd))
                if rb["code"] != "rolled_back":
                    rollback_errors.append(f"{prev_participant.key}: {rb['code']}")
            except Exception as rb_exc:
                rollback_errors.append(f"{prev_participant.key}: {rb_exc}")
        rolled_set = {p.key for p, _ in to_rollback}
        for rem_participant, rem_cmd in prepared:
            if rem_participant.key not in rolled_set:
                try:
                    rem_participant.service.cancel_prepare(rem_cmd)
                except Exception:
                    pass
        if rollback_errors or force_isolate:
            self.isolated = True
            reason = (
                cause if force_isolate else "multi-stage rollback failed; pipeline isolated"
            )
            details: dict[str, Any] = {
                "reason": reason,
                "commit_error": cause,
            }
            if rollback_errors:
                details["rollback_errors"] = rollback_errors
            return receipt(command, self.identity, "in_doubt", details=details)
        try:
            residency_proof = self.verify_residency()
        except Exception as res_exc:
            self.isolated = True
            return receipt(
                command,
                self.identity,
                "in_doubt",
                details={
                    "reason": f"post-rollback residency verification failed: {res_exc}",
                    "commit_error": cause,
                },
            )
        next_gen = self.pipeline_generation + 1
        reset_proof = self._reset_pipeline_state(next_gen)
        self._advance_identity(next_gen, command.transaction_id)
        details = {
            "reason": cause,
            "reset": reset_proof,
            "residency": residency_proof,
        }
        if failed_participant is not None:
            details["failed_stage"] = list(failed_participant.key)
        return receipt(command, self.identity, "rolled_back", details=details)

    def execute_install(self, command: Command) -> dict[str, Any]:
        """Atomically install stage-addressed edits across the multi-stage pipeline."""
        if self.isolated:
            return receipt(
                command,
                self.identity,
                "in_doubt",
                details={"reason": "multi-stage pipeline is isolated"},
            )
        try:
            patch_id, routed = self._route_install_edits(command)
        except BoxError as exc:
            return receipt(command, self.identity, exc.code, details={"reason": str(exc)})
        if patch_id in self._applied_stages_by_patch:
            return receipt(
                command,
                self.identity,
                "invalid_request",
                details={"reason": f"patch_id {patch_id!r} is already installed in pipeline"},
            )

        self.draining = True
        prepared: list[tuple[StageParticipant, Command]] = []
        committed: list[tuple[StageParticipant, Command]] = []
        try:
            self._drain_pipeline(command.deadline)
            self.verify_residency()

            for address in sorted(routed):
                edits = routed[address]
                for participant in self._stage_participants(address):
                    stage_cmd = self._stage_command(command, participant, edits)
                    prep = participant.service.prepare(stage_cmd)
                    if "rejection" in prep:
                        rej = decode(prep["rejection"])
                        for prev_participant, prev_cmd in reversed(prepared):
                            prev_participant.service.cancel_prepare(prev_cmd)
                        return receipt(
                            command,
                            self.identity,
                            rej["code"],
                            details={
                                "reason": rej.get("details", {}).get("reason", "stage rejected"),
                                "rejected_stage": list(participant.key),
                            },
                        )
                    prepared.append((participant, stage_cmd))

            for participant, stage_cmd in prepared:
                try:
                    raw = participant.service.group_commit(stage_cmd)
                    reply = decode(raw)
                    if reply["code"] != "ok":
                        raise BoxError(
                            reply["code"],
                            reply.get("details", {}).get("reason", "stage commit failed"),
                        )
                except Exception as commit_exc:
                    return self._rollback_committed(
                        command,
                        prepared,
                        committed,
                        failed_participant=participant,
                        failed_cmd=stage_cmd,
                        cause=str(commit_exc),
                    )
                committed.append((participant, stage_cmd))

            # Verify residency while reversals are still available (before finalize).
            try:
                residency_proof = self.verify_residency()
            except Exception as res_exc:
                return self._rollback_committed(
                    command,
                    prepared,
                    committed,
                    failed_participant=None,
                    failed_cmd=None,
                    cause=str(res_exc),
                    force_isolate=True,
                )

            for participant, stage_cmd in committed:
                participant.service.group_finalize(stage_cmd)

            next_gen = self.pipeline_generation + 1
            reset_proof = self._reset_pipeline_state(next_gen)
            self._advance_identity(next_gen, command.transaction_id)
            self._applied_stages_by_patch[patch_id] = tuple(sorted(routed))
            return receipt(
                command,
                self.identity,
                "ok",
                details={
                    "patch_id": patch_id,
                    "stages": [list(addr) for addr in sorted(routed)],
                    "module_keys": [
                        module_key(
                            role,
                            edit.module,
                            stage_id=edit.stage_id,
                            model_role=edit.model_role,
                        )
                        for addr in sorted(routed)
                        for edit in routed[addr]
                        for role in (("worker", "core") if edit.role == "all" else (edit.role,))
                    ],
                    "reset": reset_proof,
                    "residency": residency_proof,
                },
            )
        except TimeoutError as exc:
            return receipt(
                command, self.identity, "deadline_exceeded", details={"reason": str(exc)}
            )
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.isolated = True
            return receipt(command, self.identity, exc.code, details={"reason": str(exc)})
        finally:
            self.draining = False

    def execute_uninstall(self, command: Command) -> dict[str, Any]:
        """Atomically uninstall a previously installed patch across its target stages."""
        if self.isolated:
            return receipt(
                command,
                self.identity,
                "in_doubt",
                details={"reason": "multi-stage pipeline is isolated"},
            )
        try:
            patch_id = identifier(command.payload.get("patch_id"))
        except BoxError as exc:
            return receipt(command, self.identity, exc.code, details={"reason": str(exc)})
        addresses = self._applied_stages_by_patch.get(patch_id)
        if not addresses:
            return receipt(
                command,
                self.identity,
                "invalid_request",
                details={"reason": f"unknown installed patch_id {patch_id!r}"},
            )

        self.draining = True
        prepared: list[tuple[StageParticipant, Command]] = []
        committed: list[tuple[StageParticipant, Command]] = []
        try:
            self._drain_pipeline(command.deadline)
            self.verify_residency()

            for address in addresses:
                for participant in self._stage_participants(address):
                    svc_identity = participant.service.endpoint.identity
                    stage_cmd = Command(
                        operation="uninstall",
                        operation_id=command.operation_id,
                        transaction_id=command.transaction_id,
                        deadline=command.deadline,
                        expected=svc_identity,
                        payload={"patch_id": patch_id},
                    )
                    prep = participant.service.prepare(stage_cmd)
                    if "rejection" in prep:
                        rej = decode(prep["rejection"])
                        for prev_participant, prev_cmd in reversed(prepared):
                            prev_participant.service.cancel_prepare(prev_cmd)
                        return receipt(
                            command,
                            self.identity,
                            rej["code"],
                            details={
                                "reason": rej.get("details", {}).get("reason", "stage rejected"),
                                "rejected_stage": list(participant.key),
                            },
                        )
                    prepared.append((participant, stage_cmd))

            for participant, stage_cmd in prepared:
                try:
                    raw = participant.service.group_commit(stage_cmd)
                    reply = decode(raw)
                    if reply["code"] != "ok":
                        raise BoxError(
                            reply["code"],
                            reply.get("details", {}).get("reason", "stage uninstall failed"),
                        )
                except Exception as commit_exc:
                    return self._rollback_committed(
                        command,
                        prepared,
                        committed,
                        failed_participant=participant,
                        failed_cmd=stage_cmd,
                        cause=str(commit_exc),
                    )
                committed.append((participant, stage_cmd))

            try:
                residency_proof = self.verify_residency()
            except Exception as res_exc:
                return self._rollback_committed(
                    command,
                    prepared,
                    committed,
                    failed_participant=None,
                    failed_cmd=None,
                    cause=str(res_exc),
                    force_isolate=True,
                )

            for participant, stage_cmd in committed:
                participant.service.group_finalize(stage_cmd)

            next_gen = self.pipeline_generation + 1
            reset_proof = self._reset_pipeline_state(next_gen)
            self._advance_identity(next_gen, command.transaction_id)
            del self._applied_stages_by_patch[patch_id]
            return receipt(
                command,
                self.identity,
                "ok",
                details={
                    "removed_patch_id": patch_id,
                    "stages": [list(addr) for addr in addresses],
                    "reset": reset_proof,
                    "residency": residency_proof,
                },
            )
        except TimeoutError as exc:
            return receipt(
                command, self.identity, "deadline_exceeded", details={"reason": str(exc)}
            )
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.isolated = True
            return receipt(command, self.identity, exc.code, details={"reason": str(exc)})
        finally:
            self.draining = False

    def execute_reset(self, command: Command) -> dict[str, Any]:
        """Drain and reset all stage buffers, KV caches, connectors, and RNG states."""
        if self.isolated:
            return receipt(
                command,
                self.identity,
                "in_doubt",
                details={"reason": "multi-stage pipeline is isolated"},
            )
        self.draining = True
        try:
            self._drain_pipeline(command.deadline)
            residency_proof = self.verify_residency()
            next_gen = self.pipeline_generation + 1
            reset_proof = self._reset_pipeline_state(next_gen)
            self._advance_identity(next_gen, command.transaction_id)
            return receipt(
                command,
                self.identity,
                "ok",
                details={"reset": reset_proof, "residency": residency_proof},
            )
        except TimeoutError as exc:
            return receipt(
                command, self.identity, "deadline_exceeded", details={"reason": str(exc)}
            )
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.isolated = True
            return receipt(command, self.identity, exc.code, details={"reason": str(exc)})
        finally:
            self.draining = False


__all__ = [
    "ConnectorChunk",
    "FROZEN_MULTISTAGE_PIPELINE",
    "MINIMAX_H3_ADMITTED_HTTP_ROUTES",
    "MultiStageCoordinator",
    "MultiStagePipelineProfile",
    "ResidencyWitness",
    "StageParticipant",
    "StageResetState",
    "StageSpec",
    "VersionedStageConnector",
    "compare_residency_witnesses",
    "minimax_h3_disaggregated_profile",
]
