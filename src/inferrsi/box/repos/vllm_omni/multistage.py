"""Multi-stage vLLM-Omni coordinator, residency witnesses, and cross-generation isolation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from time import monotonic
from typing import Any

from ...patch import PatchSpec, install_specs, install_summary, module_key
from ...protocol import (
    BoxError,
    Command,
    Identity,
    decode,
    fields,
    identifier,
    is_sha256,
    receipt,
    runtime_manifest_digest,
    source_hash,
    valid_annotation_writes,
    validate_receipt_header,
)
from ..vllm_common.participants import bounded_participant_reason, valid_class_witness

FROZEN_MULTISTAGE_PIPELINE = "minimax_h3_disaggregated"
# Every state a whole-pipeline reset must clear before a new generation runs.
PIPELINE_RESET_ITEMS = ("requests", "stage_buffers", "connectors", "rng")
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


def expanded_roles(role: str) -> tuple[str, ...]:
    """Roles one ``PatchSpec.role`` claims, matching ``patch.install_specs``/``edit_summaries``."""
    return ("worker", "core") if role == "all" else (role,)


def edit_role_modules(edits: Iterable[PatchSpec]) -> list[tuple[str, str]]:
    """``(role, module)`` pairs an edit list claims, from the single role expansion."""
    return [(role, edit.module) for edit in edits for role in expanded_roles(edit.role)]


def install_module_maps(
    routed: Mapping[tuple[int, str], Iterable[PatchSpec]],
) -> tuple[
    dict[tuple[int, str], list[tuple[str, str]]],
    dict[tuple[int, str], list[tuple[str, str]]],
]:
    """Return the ``(role, module)`` maps an install must prove and must prove absent.

    Both maps come from :func:`edit_role_modules`, so the tuple-equality strip in
    ``_rollback_committed`` can never stop matching the created entries.
    """
    extra_modules: dict[tuple[int, str], list[tuple[str, str]]] = {}
    created_modules: dict[tuple[int, str], list[tuple[str, str]]] = {}
    for address, edits in routed.items():
        extra_modules[address] = edit_role_modules(edits)
        created = edit_role_modules([edit for edit in edits if edit.action == "create"])
        if created:
            created_modules[address] = created
    return extra_modules, created_modules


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
    """Inter-stage connector enforcing generation matching and drain/reset.

    ``transport`` is optional. Without it the connector buffers payloads in this
    object, which is the CPU contract. With it, ``send`` publishes through the
    real inter-stage connector's ``put``, ``receive`` reads through its ``get``
    after the generation guard has passed, and ``reset`` releases every
    still-pending transfer through its ``cleanup``. The guard therefore runs on
    the real connector's payload path rather than on a private dict.
    """

    def __init__(
        self,
        connector_id: str,
        *,
        src_stage_id: int,
        dst_stage_id: int,
        connector_kind: str = "SharedMemoryConnector",
        generation: int = 0,
        transport: Any | None = None,
    ):
        self.connector_id = identifier(connector_id)
        self.src_stage_id = src_stage_id
        self.dst_stage_id = dst_stage_id
        self.connector_kind = identifier(connector_kind)
        self.generation = generation
        self.transport = transport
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
        if self.transport is not None:
            published = self.transport.put(
                self.src_stage_id, self.dst_stage_id, transfer_id, payload
            )
            if not published["ok"]:
                raise BoxError(
                    "in_doubt",
                    f"connector {self.connector_id!r} did not publish {transfer_id!r}",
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
        if self.transport is None:
            return chunk.payload
        received = self.transport.get(
            self.src_stage_id, self.dst_stage_id, chunk.transfer_id
        )
        if received is None:
            raise BoxError(
                "in_doubt",
                f"connector {self.connector_id!r} published no payload for "
                f"{chunk.transfer_id!r}",
            )
        return received["data"]

    def drain(self, deadline: float) -> None:
        if monotonic() >= deadline:
            raise TimeoutError("connector drain deadline exceeded")
        if self._in_flight > 0:
            raise BoxError(
                "unsafe_point",
                f"connector {self.connector_id!r} still has {self._in_flight} in-flight transfers",
            )

    def reset(self, new_generation: int) -> dict[str, Any]:
        if self.transport is None:
            dropped = len(self._buffered)
        else:
            dropped = sum(
                1
                for transfer_id in list(self._buffered)
                if self.transport.cleanup(transfer_id)
            )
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
        *,
        allow_compound: bool = False,
        baseline_modules: Mapping[str, str] | None = None,
    ):
        self.profile = profile
        self.identity = identity
        self.pipeline_generation = identity.generation
        self.isolated = False
        self.draining = False
        if type(allow_compound) is not bool:
            raise BoxError("invalid_request", "allow_compound must be a boolean")
        self._allow_compound = allow_compound
        self._baseline_manifest: dict[str, str] | None = None
        self._active_manifest: dict[str, str] | None = None
        self._manifest_by_patch: dict[str, dict[str, str]] = {}
        if allow_compound and baseline_modules is None:
            raise BoxError(
                "invalid_request",
                "allow_compound=True requires baseline_modules",
            )
        if baseline_modules is not None:
            if not allow_compound:
                raise BoxError(
                    "invalid_request",
                    "baseline_modules requires allow_compound=True",
                )
            modules = dict(baseline_modules)
            runtime_manifest_digest(modules)
            self._baseline_manifest = dict(sorted(modules.items()))
            self._active_manifest = dict(self._baseline_manifest)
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
        self._applied_modules_by_patch: dict[
            str, dict[tuple[int, str], list[tuple[str, str]]]
        ] = {}
        self._patch_stack: list[str] = []
        self._reset_items: tuple[str, ...] = PIPELINE_RESET_ITEMS

    @property
    def allow_compound(self) -> bool:
        return self._allow_compound

    @property
    def runtime_manifest(self) -> dict[str, str] | None:
        return dict(self._active_manifest) if self._active_manifest is not None else None

    @property
    def artifact_id(self) -> str | None:
        if self._active_manifest is None:
            return None
        return "sha256:" + runtime_manifest_digest(self._active_manifest)

    @property
    def reset_items(self) -> tuple[str, ...]:
        return self._reset_items

    def _validate_enrollment(self) -> None:
        expected_keys: set[tuple[int, str, int]] = set()
        expected_connectors: set[str] = set()
        connector_sources: dict[str, int] = {}
        connector_targets: dict[str, int] = {}
        stages_by_address = {stage.address: stage for stage in self.profile.stages}
        for stage in self.profile.stages:
            for rank in range(stage.num_ranks):
                expected_keys.add((stage.stage_id, stage.model_role, rank))
            if stage.connector_in:
                expected_connectors.add(stage.connector_in)
                connector_targets[stage.connector_in] = stage.stage_id
            if stage.connector_out:
                expected_connectors.add(stage.connector_out)
                connector_sources[stage.connector_out] = stage.stage_id
        if set(self._participants) != expected_keys:
            raise BoxError(
                "restart_required",
                f"enrolled participants {sorted(self._participants)} do not match profile "
                f"{sorted(expected_keys)}",
            )
        for key, participant in sorted(self._participants.items()):
            stage = stages_by_address[participant.address]
            if participant.reset_state.generation != self.pipeline_generation:
                raise BoxError(
                    "restart_required",
                    f"participant {key} reset state generation "
                    f"{participant.reset_state.generation} does not match pipeline "
                    f"generation {self.pipeline_generation}",
                )
            if (
                participant.reset_state.stage_id,
                participant.reset_state.model_role,
            ) != participant.address:
                raise BoxError(
                    "restart_required",
                    f"participant {key} reset state address "
                    f"({participant.reset_state.stage_id}, "
                    f"{participant.reset_state.model_role!r}) "
                    f"does not match stage address {participant.address}",
                )
            if participant.reset_state.has_kv_cache != stage.has_kv_cache:
                raise BoxError(
                    "restart_required",
                    f"participant {key} reset state has_kv_cache="
                    f"{participant.reset_state.has_kv_cache} does not match stage "
                    f"has_kv_cache={stage.has_kv_cache}",
                )
        if set(self._connectors) != expected_connectors:
            raise BoxError(
                "restart_required",
                f"enrolled connectors {sorted(self._connectors)} do not match profile "
                f"{sorted(expected_connectors)}",
            )
        if self._active_manifest is not None:
            for mkey in self._active_manifest:
                self._parse_manifest_key(mkey)
        for cid, conn in sorted(self._connectors.items()):
            if conn.generation != self.pipeline_generation:
                raise BoxError(
                    "restart_required",
                    f"connector {cid!r} generation {conn.generation} does not match pipeline "
                    f"generation {self.pipeline_generation}",
                )
            if conn.connector_kind != self.profile.connector_kind:
                raise BoxError(
                    "restart_required",
                    f"connector {cid!r} connector_kind {conn.connector_kind!r} does not match "
                    f"profile connector_kind {self.profile.connector_kind!r}",
                )
            expected_src = connector_sources.get(cid)
            expected_dst = connector_targets.get(cid)
            if (conn.src_stage_id, conn.dst_stage_id) != (expected_src, expected_dst):
                raise BoxError(
                    "restart_required",
                    f"connector {cid!r} endpoints ({conn.src_stage_id}->{conn.dst_stage_id}) "
                    f"do not match declared stage edge ({expected_src}->{expected_dst})",
                )

    def boot(self) -> dict[str, Any]:
        """Capture and freeze baseline residency witnesses for all enrolled stages and ranks."""
        snapshot = self._collect_residency()
        self._baseline_residency = dict(snapshot)
        result: dict[str, Any] = {
            "pipeline": self.profile.name,
            "generation": self.pipeline_generation,
            "residency": compare_residency_witnesses(self._baseline_residency, snapshot),
        }
        if self._active_manifest is not None:
            _, sources, _ = self._collect_module_proofs()
            self._validate_manifest_sources(
                self._active_manifest, sources, context="boot manifest verification"
            )
            result["artifact_id"] = "sha256:" + runtime_manifest_digest(self._active_manifest)
            result["manifest_modules"] = dict(self._active_manifest)
        return result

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

    def execute_source(self, command: Command) -> dict[str, Any]:
        """Read one stage-addressed module's registered source, bindings and structure.

        The payload module key must name its stage (``stage<id>:<model_role>:worker:<module>``);
        an unaddressed module key cannot be resolved to one enrolled stage and is refused.
        """
        started = monotonic()
        try:
            self._require_pipeline_identity(command)
            name = identifier(fields(command.payload, {"module"})["module"])
            address, _role, module = self._parse_manifest_key(name)
            lead = self._stage_participants(address)[0]
            log = getattr(getattr(lead.service, "endpoint", None), "log", None)
            if log is None:
                raise BoxError("in_doubt", f"stage participant {lead.key} has no endpoint log")
            registered = module in log.modules
            proof = log.modules[module] if registered else log.inspect_module(module)
        except BoxError as exc:
            receipt_identity = command.expected if exc.code == "stale_instance" else self.identity
            details: dict[str, Any] = {
                "reason": str(exc),
                "elapsed_seconds": max(0.0, monotonic() - started),
            }
            if exc.code == "stale_instance":
                details["active_generation"] = self.identity.generation
                details["active_instance_id"] = self.identity.instance_id
            return receipt(
                command,
                receipt_identity,
                exc.code,
                phase="rejected",
                details=details,
            )
        source = proof.source
        return receipt(
            command,
            self.identity,
            "ok",
            phase="observed",
            details={
                "module": name,
                "source": source,
                "source_hash": source_hash(source),
                "structure_hash": proof.fingerprint(),
                "bindings": {
                    target: binding.describe() for target, binding in proof.bindings.items()
                },
                "patch_stack": list(self._patch_stack),
                "registered": registered,
                "stage": list(address),
                "elapsed_seconds": max(0.0, monotonic() - started),
            },
        )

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
        if any(
            p.reset_state.generation != self.pipeline_generation
            for p in self._participants.values()
        ):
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
        stages_by_address = {stage.address: stage for stage in self.profile.stages}
        for key, participant in sorted(self._participants.items()):
            stage = stages_by_address[participant.address]
            if participant.reset_state.has_kv_cache != stage.has_kv_cache:
                raise BoxError(
                    "in_doubt",
                    f"participant {key} reset state has_kv_cache="
                    f"{participant.reset_state.has_kv_cache} drifted from stage "
                    f"has_kv_cache={stage.has_kv_cache}",
                )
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

    def _require_pipeline_identity(self, command: Command) -> None:
        if command.expected != self.identity:
            raise BoxError(
                "stale_instance",
                f"command expected {command.expected} does not match active pipeline "
                f"identity {self.identity}",
            )

    def _route_install_edits(
        self, command: Command
    ) -> tuple[str, tuple[PatchSpec, ...], dict[tuple[int, str], list[PatchSpec]]]:
        patch_id, edits = install_specs(command.payload)
        routed: dict[tuple[int, str], list[PatchSpec]] = {}
        revisions: set[tuple[str | None, str | None]] = set()
        for edit in edits:
            if edit.instance_id != self.identity.instance_id:
                raise BoxError("stale_instance", "patch refers to another pipeline instance")
            if edit.generation != self.identity.generation:
                raise BoxError(
                    "base_mismatch",
                    f"patch generation {edit.generation} does not match active pipeline "
                    f"generation {self.identity.generation}",
                )
            if edit.role != "worker":
                raise BoxError(
                    "invalid_request",
                    f"multi-stage coordinator supports role='worker' only (got {edit.role!r})",
                )
            if edit.stage_id is None or edit.model_role is None:
                raise BoxError(
                    "invalid_request",
                    "multi-stage install edits must specify both stage_id and model_role",
                )
            self.profile.stage_by_address(edit.stage_id, edit.model_role)
            revisions.add((edit.baseline_revision, edit.candidate_revision))
            if self._active_manifest is not None:
                mkey = self._manifest_key_for(edit)
                if edit.action == "edit" and not is_sha256(edit.base_hash):
                    raise BoxError(
                        "invalid_request",
                        f"compound multi-stage edit {mkey!r} requires a valid sha256 base_hash",
                    )
                if edit.action == "create":
                    if mkey in self._active_manifest:
                        raise BoxError(
                            "conflict",
                            f"cannot create an active runtime manifest module {mkey!r}",
                        )
                elif mkey not in self._active_manifest:
                    raise BoxError(
                        "invalid_request",
                        f"edit {mkey!r} is outside the active runtime manifest",
                    )
                elif edit.base_hash != self._active_manifest[mkey]:
                    raise BoxError(
                        "base_mismatch",
                        f"edit {mkey!r} base_hash does not match the active runtime manifest",
                    )
            routed.setdefault((edit.stage_id, edit.model_role), []).append(edit)
        if len(routed) > 1:
            if not self._allow_compound:
                raise BoxError(
                    "invalid_request",
                    "multi-stage coordinator admits single-target-stage installs by default; "
                    f"enable allow_compound=True for simultaneous multi-stage activation "
                    f"({sorted(routed)})",
                )
            if "edits" not in command.payload:
                raise BoxError(
                    "invalid_request",
                    "simultaneous multi-stage activation requires a compound edits payload",
                )
            if any(
                field_name in command.payload
                for field_name in ("rebuild", "sizes", "release_old")
            ):
                raise BoxError(
                    "invalid_request",
                    "simultaneous multi-stage compound activation does not admit rebuild options",
                )
        if self._allow_compound and len(revisions) > 1:
            raise BoxError(
                "invalid_request",
                "compound multi-stage edits must share (baseline_revision, candidate_revision)",
            )
        if self._active_manifest is not None and (
            edits[0].candidate_revision is None or len(revisions) != 1
        ):
            raise BoxError(
                "invalid_request",
                "manifest-tracked compound multi-stage installs require shared provenance "
                "revisions",
            )
        return patch_id, edits, routed

    def _provenance_details(self, manifest: Mapping[str, str] | None) -> dict[str, Any]:
        if manifest is None:
            return {}
        return {
            "artifact_id": "sha256:" + runtime_manifest_digest(manifest),
            "manifest_modules": dict(sorted(manifest.items())),
        }

    def _validate_manifest_sources(
        self,
        expected_manifest: Mapping[str, str],
        sources: Mapping[str, str],
        *,
        context: str,
    ) -> None:
        mismatched = [
            key
            for key, expected_hash in sorted(expected_manifest.items())
            if sources.get(key) != expected_hash
        ]
        if mismatched:
            raise BoxError(
                "in_doubt",
                f"{context}: runtime manifest hash mismatch for {mismatched}",
            )

    def _parse_manifest_key(self, mkey: str) -> tuple[tuple[int, str], str, str]:
        parts = mkey.split(":", 3)
        if len(parts) != 4 or not parts[0].startswith("stage"):
            raise BoxError(
                "invalid_request",
                f"manifest key {mkey!r} must use stage<id>:<model_role>:<role>:<module>",
            )
        try:
            m_stage_id = int(parts[0][5:])
        except ValueError as exc:
            raise BoxError(
                "invalid_request",
                f"manifest key {mkey!r} has non-integer stage_id",
            ) from exc
        m_model_role, m_role, m_module = parts[1], parts[2], parts[3]
        if m_role != "worker" or not m_module:
            raise BoxError(
                "invalid_request",
                f"manifest key {mkey!r} must target role='worker' and a module",
            )
        self.profile.stage_by_address(m_stage_id, m_model_role)
        return (m_stage_id, m_model_role), m_role, m_module

    def _manifest_key_for(self, edit: PatchSpec) -> str:
        """Return the runtime-manifest key one edit claims, admitted only if it parses.

        A stage process only exposes ``role='worker'`` modules, so the manifest must never
        gain a key that ``_parse_manifest_key`` (and therefore every later proof collection
        and uninstall) would reject. Building the key through the parser keeps the write
        side and the read side on one vocabulary instead of two.
        """
        mkey = module_key(
            edit.role,
            edit.module,
            stage_id=edit.stage_id,
            model_role=edit.model_role,
        )
        self._parse_manifest_key(mkey)
        return mkey

    def _manifest_extra_modules(
        self,
        manifest: Mapping[str, str] | None,
        extra_modules: Mapping[tuple[int, str], list[tuple[str, str]]] | None = None,
    ) -> dict[tuple[int, str], list[tuple[str, str]]]:
        merged: dict[tuple[int, str], list[tuple[str, str]]] = {
            addr: list(items) for addr, items in (extra_modules or {}).items()
        }
        if manifest is not None:
            for mkey in sorted(manifest):
                addr, role, mod_name = self._parse_manifest_key(mkey)
                entries = merged.setdefault(addr, [])
                if (role, mod_name) not in entries:
                    entries.append((role, mod_name))
        return merged

    def _collect_module_proofs(
        self,
        extra_modules: Mapping[tuple[int, str], list[tuple[str, str]]] | None = None,
        *,
        manifest: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, str]]:
        """Collect protocol-keyed module proofs per stage and verify cross-rank parity.

        Residency witnesses cover every rank; module bindings/hashes are collected
        from each stage's lead participant and cross-checked against follower ranks.
        """
        bindings: dict[str, dict[str, Any]] = {}
        sources: dict[str, str] = {}
        structures: dict[str, str] = {}
        target_manifest = self._active_manifest if manifest is None else manifest
        resolved_extras = self._manifest_extra_modules(target_manifest, extra_modules)
        for stage in self.profile.stages:
            address = stage.address
            participants = self._stage_participants(address)
            if not participants:
                continue
            lead = participants[0]
            log = getattr(getattr(lead.service, "endpoint", None), "log", None)
            if log is None:
                continue
            role_name = getattr(lead.service, "role", "worker")
            mod_entries: list[tuple[str, str, Any]] = [
                (role_name, name, managed) for name, managed in log.modules.items()
            ]
            for extra_role, extra_mod in resolved_extras.get(address, ()):
                if extra_mod not in log.modules:
                    managed = log.inspect_module(extra_mod)
                    mod_entries.append((extra_role, extra_mod, managed))
            # Collect proofs from every stage (and fail closed if any rank in a multi-rank
            # stage disagrees with its stage lead on source hashes or target code hashes).
            for role, mod_name, managed in mod_entries:
                key = module_key(
                    role,
                    mod_name,
                    stage_id=stage.stage_id,
                    model_role=stage.model_role,
                )
                lead_source = source_hash(managed.source)
                lead_structure = managed.fingerprint()
                lead_bindings = {
                    target: binding.describe() for target, binding in managed.bindings.items()
                }
                for follower in participants[1:]:
                    f_log = getattr(getattr(follower.service, "endpoint", None), "log", None)
                    if f_log is None:
                        raise BoxError(
                            "in_doubt",
                            f"rank {follower.key} missing endpoint.log for cross-rank parity check",
                        )
                    f_managed = (
                        f_log.modules[mod_name]
                        if mod_name in f_log.modules
                        else f_log.inspect_module(mod_name)
                    )
                    if source_hash(f_managed.source) != lead_source:
                        raise BoxError(
                            "in_doubt",
                            f"rank {follower.key} source hash for {key!r} drifted from lead rank",
                        )
                    f_bindings = {
                        target: binding.describe()
                        for target, binding in f_managed.bindings.items()
                    }
                    lead_code = {
                        target: (proof["code_hash"], proof["verified_aliases"])
                        for target, proof in lead_bindings.items()
                    }
                    f_code = {
                        target: (proof["code_hash"], proof["verified_aliases"])
                        for target, proof in f_bindings.items()
                    }
                    if f_code != lead_code:
                        raise BoxError(
                            "in_doubt",
                            f"rank {follower.key} bindings for {key!r} drifted from lead rank",
                        )
                sources[key] = lead_source
                structures[key] = lead_structure
                bindings[key] = lead_bindings
        return bindings, sources, structures

    def _verify_modules_absent(
        self,
        modules_by_address: Mapping[tuple[int, str], list[tuple[str, str]]],
        *,
        context: str,
    ) -> None:
        """Fail closed unless every affected rank dropped the named modules from its log.

        ``_collect_module_proofs`` only enumerates the modules a stage lead still
        exposes, so a follower rank that retained a removed module is invisible to
        the lead-keyed proof set. Absence is therefore re-checked per rank here.
        """
        for address in sorted(modules_by_address):
            entries = modules_by_address[address]
            if not entries:
                continue
            for participant in self._stage_participants(address):
                log = getattr(getattr(participant.service, "endpoint", None), "log", None)
                if log is None:
                    raise BoxError(
                        "in_doubt",
                        f"{context}: rank {participant.key} missing endpoint.log for module "
                        "absence check",
                    )
                retained = sorted({name for _, name in entries if name in log.modules})
                if retained:
                    raise BoxError(
                        "in_doubt",
                        f"{context}: rank {participant.key} still lists module(s) {retained}",
                    )

    @staticmethod
    def _is_endpoint_isolated(participant: StageParticipant) -> bool:
        return bool(getattr(getattr(participant.service, "endpoint", None), "_isolated", False))

    @classmethod
    def _is_uncertain_commit_failure(
        cls, participant: StageParticipant, exc: Exception
    ) -> bool:
        return (isinstance(exc, BoxError) and exc.code == "in_doubt") or (
            cls._is_endpoint_isolated(participant)
        )

    def _verify_commit_reply(
        self,
        stage_cmd: Command,
        participant: StageParticipant,
        raw: bytes,
        default_reason: str,
    ) -> dict[str, Any]:
        try:
            reply, _ = validate_receipt_header(stage_cmd, raw)
        except Exception as exc:
            raise BoxError("in_doubt", f"{default_reason}: {exc}") from exc
        if reply["code"] != "ok" or reply["phase"] != "committed":
            code = (
                "in_doubt"
                if reply["phase"] == "in_doubt" or reply["code"] == "in_doubt"
                else (
                    reply["code"]
                    if reply["phase"] in ("rejected", "rolled_back")
                    else "in_doubt"
                )
            )
            reason = reply["details"].get("reason") or default_reason
            raise BoxError(code, str(reason))
        if self._is_endpoint_isolated(participant):
            raise BoxError("in_doubt", "stage endpoint is isolated")
        return reply["details"]

    def _cancel_prepared(
        self,
        prepared: list[tuple[StageParticipant, Command]],
        *,
        uncertain: tuple[StageParticipant, Command] | None = None,
    ) -> list[str]:
        """Cancel prepared participants (plus an uncertain one) and return cleanup errors."""
        errors: list[str] = []
        targets = list(reversed(prepared))
        if uncertain is not None and all(p.key != uncertain[0].key for p, _ in targets):
            targets.insert(0, uncertain)
        for participant, stage_cmd in targets:
            try:
                participant.service.cancel_prepare(stage_cmd)
                if getattr(participant.service, "prepared", None) is not None:
                    errors.append(f"{participant.key}: worker still holds prepared transaction")
            except Exception as cancel_exc:
                errors.append(f"{participant.key}: {cancel_exc}")
        return errors

    def _prepare_mutation(self, command, stages, prepared, started):
        witnessed = set()

        def refusal(code, reason, stage, *, uncertain=None, participant_reason=None):
            cleanup_errors = self._cancel_prepared(prepared, uncertain=uncertain)
            if (
                cleanup_errors
                or self._is_endpoint_isolated(stage)
                or any(self._is_endpoint_isolated(participant) for participant, _ in prepared)
            ):
                code = "in_doubt"
            if code == "in_doubt":
                self.isolated = True
            details = {
                "reason": reason,
                "failed_stage" if uncertain else "rejected_stage": list(stage.key),
                "elapsed_seconds": max(0.0, monotonic() - started),
            }
            if cleanup_errors:
                details["cleanup_errors"] = cleanup_errors
            if participant_reason := bounded_participant_reason(participant_reason):
                details["participant_reason"] = participant_reason
            return receipt(
                command, self.identity, code,
                phase="in_doubt" if code == "in_doubt" else "rejected", details=details,
            )

        for stage in stages:
            witnesses = set()
            rejected = None
            for participant, stage_cmd in stage:
                try:
                    response = participant.service.prepare(stage_cmd)
                    if "rejection" in response:
                        rejection, _ = validate_receipt_header(stage_cmd, response["rejection"])
                        if rejection["phase"] not in ("rejected", "in_doubt"):
                            raise BoxError("conflict", "stage prepare rejection was not settled")
                        rej_code = (
                            "in_doubt"
                            if self._is_endpoint_isolated(participant)
                            else rejection["code"]
                        )
                        rejected = participant, rej_code, rejection["details"].get(
                            "reason", "stage rejected",
                        )
                        if rej_code != "restart_required":
                            break
                        continue
                    if response.get("authorized") != stage_cmd.transaction_id:
                        raise BoxError("conflict", "stage did not authorize this transaction")
                    witness = response.get("class_witness")
                    if "class_witness" in response and not valid_class_witness(witness):
                        raise BoxError("conflict", "stage did not supply a valid class witness")
                except Exception as exc:
                    code = "deadline_exceeded" if isinstance(exc, TimeoutError) else (
                        exc.code if isinstance(exc, BoxError) else "conflict"
                    )
                    return refusal(
                        code, str(exc), participant, uncertain=(participant, stage_cmd),
                    ), witnessed
                prepared.append((participant, stage_cmd))
                witnesses.add(witness)
            if rejected is not None:
                if rejected[1] != "restart_required" or not witnesses - {None}:
                    return refusal(rejected[1], rejected[2], rejected[0]), witnessed
            if rejected is not None or len(witnesses) > 1:
                return refusal(
                    "binding_mismatch", "stage ranks did not agree on the class update witness",
                    participant if rejected is None else rejected[0],
                    participant_reason=None if rejected is None else rejected[2],
                ), witnessed
            if witnesses - {None}:
                witnessed.add(participant.address)
        return None, witnessed

    def _class_proofs(self, replies, witnessed, edited_modules):
        stage_proofs = {}
        merged = {"class_branches": {}, "annotation_writes": {}}
        for participant, details in replies:
            proofs = {key: details.get(key, {}) for key in merged}
            address = participant.address
            if not isinstance(proofs["class_branches"], dict) or not valid_annotation_writes(
                proofs["annotation_writes"]
            ):
                raise BoxError("conflict", "stage supplied malformed class proof")
            if address in witnessed and not any(proofs.values()):
                raise BoxError("conflict", "stage omitted the prepared class proof")
            if address in stage_proofs:
                if stage_proofs[address] != proofs:
                    raise BoxError("binding_mismatch", "stage class proofs disagree")
                continue
            stage_proofs[address] = proofs
            for key, modules in proofs.items():
                for name, proof in modules.items():
                    if not isinstance(name, str) or (
                        "worker", name
                    ) not in edited_modules.get(address, ()):
                        raise BoxError("conflict", "stage class proof names an unedited module")
                    merged[key][module_key(
                        "worker", name, stage_id=participant.stage_id,
                        model_role=participant.model_role,
                    )] = proof
        return {key: value for key, value in merged.items() if value}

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
        started: float,
        extra_modules: Mapping[tuple[int, str], list[tuple[str, str]]] | None = None,
        created_modules: Mapping[tuple[int, str], list[tuple[str, str]]] | None = None,
        force_isolate: bool = False,
    ) -> dict[str, Any]:
        rollback_errors: list[str] = []
        to_rollback = list(committed)
        if (
            failed_participant is not None
            and failed_cmd is not None
            and all(p.key != failed_participant.key for p, _ in to_rollback)
        ):
            try:
                has_pending_reversal = (
                    getattr(failed_participant.service, "pending_reversal", None) is not None
                )
            except Exception as rev_exc:
                has_pending_reversal = False
                rollback_errors.append(f"{failed_participant.key}: {rev_exc}")
            if has_pending_reversal:
                to_rollback.append((failed_participant, failed_cmd))
        for prev_participant, prev_cmd in reversed(to_rollback):
            try:
                rb = decode(prev_participant.service.group_rollback(prev_cmd))
                if rb.get("code") != "rolled_back" or rb.get("phase") != "rolled_back":
                    rollback_errors.append(
                        f"{prev_participant.key}: {rb.get('code')} (phase={rb.get('phase')})"
                    )
            except Exception as rb_exc:
                rollback_errors.append(f"{prev_participant.key}: {rb_exc}")
        rolled_set = {p.key for p, _ in to_rollback}
        for rem_participant, rem_cmd in prepared:
            if rem_participant.key not in rolled_set:
                try:
                    rem_participant.service.cancel_prepare(rem_cmd)
                    if getattr(rem_participant.service, "prepared", None) is not None:
                        rollback_errors.append(
                            f"{rem_participant.key}: worker still holds prepared transaction"
                        )
                except Exception as cancel_exc:
                    rollback_errors.append(f"{rem_participant.key}: {cancel_exc}")
        if not force_isolate:
            candidates = [p for p, _ in prepared] + [p for p, _ in to_rollback]
            if failed_participant is not None:
                candidates.append(failed_participant)
            isolated_keys = list(
                dict.fromkeys(
                    participant.key
                    for participant in candidates
                    if self._is_endpoint_isolated(participant)
                )
            )
            for key in isolated_keys:
                rollback_errors.append(f"{key}: endpoint is isolated")
        if rollback_errors or force_isolate:
            self.isolated = True
            reason = (
                cause if force_isolate else "multi-stage rollback failed; pipeline isolated"
            )
            details: dict[str, Any] = {
                "reason": reason,
                "commit_error": cause,
                "elapsed_seconds": max(0.0, monotonic() - started),
            }
            if rollback_errors:
                details["rollback_errors"] = rollback_errors
            return receipt(
                command, self.identity, "in_doubt", phase="in_doubt", details=details
            )
        try:
            residency_proof = self.verify_residency()
            # Reversal removed the modules this install tried to create, so they must not be
            # re-inspected; only the pre-install manifest and the still-present edits are proven.
            created_by_address = {
                address: set(items) for address, items in (created_modules or {}).items()
            }
            remaining_extras = (
                {
                    address: [
                        item
                        for item in items
                        if item not in created_by_address.get(address, ())
                    ]
                    for address, items in extra_modules.items()
                }
                if extra_modules
                else None
            )
            bindings, sources, structures = self._collect_module_proofs(
                extra_modules=remaining_extras
            )
            if self._active_manifest is not None:
                self._validate_manifest_sources(
                    self._active_manifest, sources, context="post-rollback verification"
                )
            if created_modules:
                self._verify_modules_absent(
                    created_modules, context="post-rollback verification"
                )
        except Exception as res_exc:
            self.isolated = True
            return receipt(
                command,
                self.identity,
                "in_doubt",
                phase="in_doubt",
                details={
                    "reason": f"post-rollback verification failed: {res_exc}",
                    "commit_error": cause,
                    "elapsed_seconds": max(0.0, monotonic() - started),
                },
            )
        next_gen = self.pipeline_generation + 1
        reset_proof = self._reset_pipeline_state(next_gen)
        self._advance_identity(next_gen, command.transaction_id)
        details = {
            "reason": cause,
            "restored_request_state": True,
            "elapsed_seconds": max(0.0, monotonic() - started),
            "bindings": bindings,
            "source_hashes": sources,
            "structure_hashes": structures,
            "patch_stack": list(self._patch_stack),
            "reset": reset_proof,
            "residency": residency_proof,
            **self._provenance_details(self._active_manifest),
        }
        if failed_participant is not None:
            details["failed_stage"] = list(failed_participant.key)
        return receipt(
            command, self.identity, "rolled_back", phase="rolled_back", details=details
        )

    def execute_install(self, command: Command) -> dict[str, Any]:
        """Atomically install stage-addressed edits across the multi-stage pipeline."""
        started = monotonic()
        if self.isolated:
            return receipt(
                command,
                self.identity,
                "in_doubt",
                phase="in_doubt",
                details={
                    "reason": "multi-stage pipeline is isolated",
                    "elapsed_seconds": max(0.0, monotonic() - started),
                },
            )
        try:
            self._require_pipeline_identity(command)
            patch_id, all_edits, routed = self._route_install_edits(command)
        except BoxError as exc:
            receipt_identity = command.expected if exc.code == "stale_instance" else self.identity
            details: dict[str, Any] = {
                "reason": str(exc),
                "elapsed_seconds": max(0.0, monotonic() - started),
            }
            if exc.code == "stale_instance":
                details["active_generation"] = self.identity.generation
                details["active_instance_id"] = self.identity.instance_id
            return receipt(
                command,
                receipt_identity,
                exc.code,
                phase="rejected",
                details=details,
            )
        if patch_id in self._applied_modules_by_patch:
            return receipt(
                command,
                self.identity,
                "invalid_request",
                phase="rejected",
                details={
                    "reason": f"patch_id {patch_id!r} is already installed in pipeline",
                    "elapsed_seconds": max(0.0, monotonic() - started),
                },
            )

        extra_modules, created_modules = install_module_maps(routed)
        self.draining = True
        prepared: list[tuple[StageParticipant, Command]] = []
        committed: list[tuple[StageParticipant, Command]] = []
        try:
            self._drain_pipeline(command.deadline)
            self.verify_residency()

            stages = (
                [(participant, self._stage_command(command, participant, routed[address]))
                 for participant in self._stage_participants(address)]
                for address in sorted(routed)
            )
            rejection, witnessed = self._prepare_mutation(command, stages, prepared, started)
            if rejection is not None:
                return rejection

            replies = []
            for participant, stage_cmd in prepared:
                try:
                    raw = participant.service.group_commit(stage_cmd)
                    details = self._verify_commit_reply(
                        stage_cmd, participant, raw, "stage commit failed"
                    )
                    committed.append((participant, stage_cmd))
                    replies.append((participant, details))
                except Exception as commit_exc:
                    return self._rollback_committed(
                        command,
                        prepared,
                        committed,
                        failed_participant=participant,
                        failed_cmd=stage_cmd,
                        cause=str(commit_exc),
                        started=started,
                        extra_modules=extra_modules,
                        created_modules=created_modules,
                        force_isolate=self._is_uncertain_commit_failure(participant, commit_exc),
                    )

            # Verify residency and collect module proofs while reversals are still available.
            candidate_manifest: dict[str, str] | None = None
            try:
                residency_proof = self.verify_residency()
                class_proofs = self._class_proofs(replies, witnessed, extra_modules)
                bindings, sources, structures = self._collect_module_proofs(
                    extra_modules=extra_modules
                )
                if self._active_manifest is not None:
                    candidate_manifest = dict(self._active_manifest)
                    for edit in all_edits:
                        mkey = self._manifest_key_for(edit)
                        candidate_manifest[mkey] = source_hash(edit.source)
                    self._validate_manifest_sources(
                        candidate_manifest, sources, context="post-commit install verification"
                    )
                    if not set(candidate_manifest) <= set(structures) or not all(
                        is_sha256(structures[k]) for k in candidate_manifest
                    ):
                        raise BoxError(
                            "in_doubt",
                            "post-commit install verification: missing structure hashes",
                        )
            except Exception as res_exc:
                return self._rollback_committed(
                    command,
                    prepared,
                    committed,
                    failed_participant=None,
                    failed_cmd=None,
                    cause=str(res_exc),
                    started=started,
                    extra_modules=extra_modules,
                    force_isolate=True,
                )

            try:
                for participant, stage_cmd in committed:
                    participant.service.group_finalize(stage_cmd)

                next_gen = self.pipeline_generation + 1
                reset_proof = self._reset_pipeline_state(next_gen)
                summary = install_summary(command.payload)
                self._applied_modules_by_patch[patch_id] = extra_modules
                if candidate_manifest is not None:
                    self._active_manifest = dict(sorted(candidate_manifest.items()))
                    self._manifest_by_patch[patch_id] = dict(self._active_manifest)
                self._patch_stack.append(patch_id)
                self._advance_identity(next_gen, command.transaction_id)
            except Exception as fin_exc:
                self.isolated = True
                return receipt(
                    command,
                    self.identity,
                    "in_doubt",
                    phase="in_doubt",
                    details={
                        "reason": f"post-finalize settlement failed: {fin_exc}",
                        "elapsed_seconds": max(0.0, monotonic() - started),
                    },
                )
            details = {
                **summary,
                **class_proofs,
                "elapsed_seconds": max(0.0, monotonic() - started),
                "bindings": bindings,
                "source_hashes": sources,
                "structure_hashes": structures,
                "reset_items": list(self._reset_items),
                "patch_stack": list(self._patch_stack),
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
                    for role in expanded_roles(edit.role)
                ],
                "reset": reset_proof,
                "residency": residency_proof,
                **self._provenance_details(self._active_manifest),
            }
            if candidate_manifest is not None:
                details["candidate_revision"] = all_edits[0].candidate_revision
            return receipt(
                command,
                self.identity,
                "ok",
                phase="committed",
                details=details,
            )
        except TimeoutError as exc:
            return receipt(
                command,
                self.identity,
                "deadline_exceeded",
                phase="rejected",
                details={"reason": str(exc), "elapsed_seconds": max(0.0, monotonic() - started)},
            )
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.isolated = True
            return receipt(
                command,
                self.identity,
                exc.code,
                phase="in_doubt" if exc.code == "in_doubt" else "rejected",
                details={"reason": str(exc), "elapsed_seconds": max(0.0, monotonic() - started)},
            )
        finally:
            self.draining = False

    def execute_uninstall(self, command: Command) -> dict[str, Any]:
        """Atomically uninstall a patch and any later stacked patches (LIFO cascade)."""
        started = monotonic()
        if self.isolated:
            return receipt(
                command,
                self.identity,
                "in_doubt",
                phase="in_doubt",
                details={
                    "reason": "multi-stage pipeline is isolated",
                    "elapsed_seconds": max(0.0, monotonic() - started),
                },
            )
        try:
            self._require_pipeline_identity(command)
            raw_patch_id = command.payload.get("patch_id")
            if raw_patch_id is None:
                if not self._patch_stack:
                    raise BoxError("invalid_request", "no installed patches to uninstall")
                patch_id = self._patch_stack[-1]
            else:
                patch_id = identifier(raw_patch_id)
        except BoxError as exc:
            receipt_identity = command.expected if exc.code == "stale_instance" else self.identity
            details: dict[str, Any] = {
                "reason": str(exc),
                "elapsed_seconds": max(0.0, monotonic() - started),
            }
            if exc.code == "stale_instance":
                details["active_generation"] = self.identity.generation
                details["active_instance_id"] = self.identity.instance_id
            return receipt(
                command,
                receipt_identity,
                exc.code,
                phase="rejected",
                details=details,
            )
        if patch_id not in self._patch_stack:
            return receipt(
                command,
                self.identity,
                "invalid_request",
                phase="rejected",
                details={
                    "reason": f"unknown installed patch_id {patch_id!r}",
                    "elapsed_seconds": max(0.0, monotonic() - started),
                },
            )
        index = self._patch_stack.index(patch_id)
        removed_ids = list(reversed(self._patch_stack[index:]))
        removed_modules: dict[tuple[int, str], set[tuple[str, str]]] = {}
        stage_target_patch: dict[tuple[int, str], str] = {}
        # Preserve latest-stage-first order and end at each stage's oldest removed patch.
        for pid in removed_ids:
            for address, modules in sorted(self._applied_modules_by_patch[pid].items()):
                removed_modules.setdefault(address, set()).update(modules)
                stage_target_patch[address] = pid

        self.draining = True
        prepared: list[tuple[StageParticipant, Command]] = []
        committed: list[tuple[StageParticipant, Command]] = []
        try:
            self._drain_pipeline(command.deadline)
            self.verify_residency()

            stages = (
                [(participant, Command(
                    operation="uninstall",
                    operation_id=command.operation_id,
                    transaction_id=command.transaction_id,
                    deadline=command.deadline,
                    expected=participant.service.endpoint.identity,
                    payload={"patch_id": stage_target_patch[address]},
                )) for participant in self._stage_participants(address)]
                for address in removed_modules
            )
            rejection, witnessed = self._prepare_mutation(command, stages, prepared, started)
            if rejection is not None:
                return rejection

            replies = []
            for participant, stage_cmd in prepared:
                try:
                    raw = participant.service.group_commit(stage_cmd)
                    details = self._verify_commit_reply(
                        stage_cmd, participant, raw, "stage uninstall failed"
                    )
                    committed.append((participant, stage_cmd))
                    replies.append((participant, details))
                except Exception as commit_exc:
                    return self._rollback_committed(
                        command,
                        prepared,
                        committed,
                        failed_participant=participant,
                        failed_cmd=stage_cmd,
                        cause=str(commit_exc),
                        started=started,
                        force_isolate=self._is_uncertain_commit_failure(participant, commit_exc),
                    )

            restored_manifest: dict[str, str] | None = None
            removed_manifest_keys: set[str] = set()
            removed_by_address: dict[tuple[int, str], list[tuple[str, str]]] = {}
            try:
                residency_proof = self.verify_residency()
                class_proofs = self._class_proofs(replies, witnessed, removed_modules)
                if self._active_manifest is not None:
                    remaining_stack = self._patch_stack[:index]
                    if remaining_stack:
                        restored_manifest = dict(self._manifest_by_patch[remaining_stack[-1]])
                    else:
                        if self._baseline_manifest is None:
                            raise BoxError(
                                "in_doubt",
                                "post-commit uninstall verification: missing baseline manifest",
                            )
                        restored_manifest = dict(self._baseline_manifest)
                    removed_manifest_keys = set(self._active_manifest) - set(restored_manifest)
                    for mkey in sorted(removed_manifest_keys):
                        m_address, m_role, m_module = self._parse_manifest_key(mkey)
                        removed_by_address.setdefault(m_address, []).append((m_role, m_module))
                bindings, sources, structures = self._collect_module_proofs(
                    manifest=restored_manifest
                )
                if restored_manifest is not None:
                    self._validate_manifest_sources(
                        restored_manifest, sources, context="post-commit uninstall verification"
                    )
                    still_present = sorted(k for k in removed_manifest_keys if k in sources)
                    if still_present:
                        raise BoxError(
                            "in_doubt",
                            "post-commit uninstall verification: removed module(s) still "
                            f"present: {still_present}",
                        )
                    # The lead-keyed proofs cannot see a follower rank that kept a removed
                    # module, so absence is re-checked on every affected rank.
                    self._verify_modules_absent(
                        removed_by_address, context="post-commit uninstall verification"
                    )
            except Exception as res_exc:
                return self._rollback_committed(
                    command,
                    prepared,
                    committed,
                    failed_participant=None,
                    failed_cmd=None,
                    cause=str(res_exc),
                    started=started,
                    force_isolate=True,
                )

            try:
                for participant, stage_cmd in committed:
                    participant.service.group_finalize(stage_cmd)

                next_gen = self.pipeline_generation + 1
                reset_proof = self._reset_pipeline_state(next_gen)
                for pid in removed_ids:
                    del self._applied_modules_by_patch[pid]
                    self._manifest_by_patch.pop(pid, None)
                self._patch_stack = self._patch_stack[:index]
                if restored_manifest is not None:
                    self._active_manifest = dict(sorted(restored_manifest.items()))
                self._advance_identity(next_gen, command.transaction_id)
            except Exception as fin_exc:
                self.isolated = True
                return receipt(
                    command,
                    self.identity,
                    "in_doubt",
                    phase="in_doubt",
                    details={
                        "reason": f"post-finalize uninstall settlement failed: {fin_exc}",
                        "elapsed_seconds": max(0.0, monotonic() - started),
                    },
                )
            return receipt(
                command,
                self.identity,
                "ok",
                phase="committed",
                details={
                    "removed_patch_id": patch_id,
                    "removed_patch_ids": removed_ids,
                    **class_proofs,
                    "elapsed_seconds": max(0.0, monotonic() - started),
                    "bindings": bindings,
                    "source_hashes": sources,
                    "structure_hashes": structures,
                    "reset_items": list(self._reset_items),
                    "patch_stack": list(self._patch_stack),
                    "stages": [list(address) for address in removed_modules],
                    "reset": reset_proof,
                    "residency": residency_proof,
                    **self._provenance_details(self._active_manifest),
                },
            )
        except TimeoutError as exc:
            return receipt(
                command,
                self.identity,
                "deadline_exceeded",
                phase="rejected",
                details={"reason": str(exc), "elapsed_seconds": max(0.0, monotonic() - started)},
            )
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.isolated = True
            return receipt(
                command,
                self.identity,
                exc.code,
                phase="in_doubt" if exc.code == "in_doubt" else "rejected",
                details={"reason": str(exc), "elapsed_seconds": max(0.0, monotonic() - started)},
            )
        finally:
            self.draining = False

    def execute_reset(self, command: Command) -> dict[str, Any]:
        """Drain and reset all stage buffers, KV caches, connectors, and RNG states."""
        started = monotonic()
        if self.isolated:
            return receipt(
                command,
                self.identity,
                "in_doubt",
                phase="in_doubt",
                details={
                    "reason": "multi-stage pipeline is isolated",
                    "elapsed_seconds": max(0.0, monotonic() - started),
                },
            )
        try:
            self._require_pipeline_identity(command)
        except BoxError as exc:
            receipt_identity = command.expected if exc.code == "stale_instance" else self.identity
            details: dict[str, Any] = {
                "reason": str(exc),
                "elapsed_seconds": max(0.0, monotonic() - started),
            }
            if exc.code == "stale_instance":
                details["active_generation"] = self.identity.generation
                details["active_instance_id"] = self.identity.instance_id
            return receipt(
                command,
                receipt_identity,
                exc.code,
                phase="rejected",
                details=details,
            )
        self.draining = True
        try:
            self._drain_pipeline(command.deadline)
            residency_proof = self.verify_residency()
            bindings, sources, structures = self._collect_module_proofs()
            if self._active_manifest is not None:
                self._validate_manifest_sources(
                    self._active_manifest, sources, context="reset_state manifest verification"
                )
            next_gen = self.pipeline_generation + 1
            reset_proof = self._reset_pipeline_state(next_gen)
            self._advance_identity(next_gen, command.transaction_id)
            return receipt(
                command,
                self.identity,
                "ok",
                phase="committed",
                details={
                    "elapsed_seconds": max(0.0, monotonic() - started),
                    "bindings": bindings,
                    "source_hashes": sources,
                    "structure_hashes": structures,
                    "reset_items": list(self._reset_items),
                    "patch_stack": list(self._patch_stack),
                    "reset": reset_proof,
                    "residency": residency_proof,
                    **self._provenance_details(self._active_manifest),
                },
            )
        except TimeoutError as exc:
            return receipt(
                command,
                self.identity,
                "deadline_exceeded",
                phase="rejected",
                details={"reason": str(exc), "elapsed_seconds": max(0.0, monotonic() - started)},
            )
        except BoxError as exc:
            if exc.code == "in_doubt":
                self.isolated = True
            return receipt(
                command,
                self.identity,
                exc.code,
                phase="in_doubt" if exc.code == "in_doubt" else "rejected",
                details={"reason": str(exc), "elapsed_seconds": max(0.0, monotonic() - started)},
            )
        finally:
            self.draining = False


__all__ = [
    "ConnectorChunk",
    "FROZEN_MULTISTAGE_PIPELINE",
    "MINIMAX_H3_ADMITTED_HTTP_ROUTES",
    "MultiStageCoordinator",
    "MultiStagePipelineProfile",
    "PIPELINE_RESET_ITEMS",
    "ResidencyWitness",
    "StageParticipant",
    "StageResetState",
    "StageSpec",
    "VersionedStageConnector",
    "compare_residency_witnesses",
    "minimax_h3_disaggregated_profile",
]
