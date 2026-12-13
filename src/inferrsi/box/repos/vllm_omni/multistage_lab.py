"""Box Lab driving a multi-stage ``vllm serve --omni`` pipeline through the stage coordinator.

The coordinator in :mod:`inferrsi.box.repos.vllm_omni.multistage` addresses every
enrolled stage rank by ``(stage_id, model_role, rank)`` and drives one rank's
group RPC at a time. This Lab is the production producer of those participants:
it launches the pipeline, waits for every stage host to prove readiness, and
hands the coordinator a remote service per rank instead of an in-process object.

Every value the coordinator reads from a rank crosses a private per-stage Unix
socket: the rank's identity, its module proofs, its residency witnesses and its
real inter-stage connector calls.
"""

from __future__ import annotations

import json
import os
import socket
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from ...patch import module_key
from ...protocol import (
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    fields,
    receipt,
)
from ..vllm_common.owned import read_frame
from .admission import Admission
from .config import VllmOmniConfig, parse_omni_workload, parse_qualified_target
from .engine_hook import remaining
from .host import _merge_witnesses
from .multistage import (
    PIPELINE_RESET_ITEMS,
    MultiStageCoordinator,
    MultiStagePipelineProfile,
    ResidencyWitness,
    StageParticipant,
    StageResetState,
    VersionedStageConnector,
)
from .server_lab import NativeOmniServeLab
from .stage_host import unwire


class StageControlChannel:
    """Line-framed Box control channel to one stage engine process."""

    def __init__(self, socket_path: Path, stage_id: int):
        self.socket = Path(socket_path)
        self.stage_id = int(stage_id)

    def _call(self, key: str, request: dict, deadline: float) -> Any:
        data = encode({"schema_version": SCHEMA_VERSION, key: request})
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.settimeout(remaining(deadline))
            channel.connect(str(self.socket))
            channel.sendall(data + b"\n")
            with channel.makefile("rb") as stream:
                reply = decode(read_frame(stream))
        if "box_stage_error" in reply:
            error = reply["box_stage_error"]
            raise BoxError(error["code"], error["reason"])
        return unwire(fields(reply, {"schema_version", "box_stage_reply"})["box_stage_reply"])

    def group_rpc(self, rank: int, action: str, command: Command, args: tuple = ()) -> dict:
        request = {
            "rank": rank,
            "action": action,
            "command": {**asdict(command), "schema_version": SCHEMA_VERSION},
            "args": list(args),
        }
        return self._call("box_stage_rpc", request, command.deadline)

    def state(self, rank: int, module: str | None, deadline: float) -> dict:
        return self._call(
            "box_stage_state", {"rank": rank, "module": module, "deadline": deadline}, deadline
        )

    def connector(self, rank: int, connector_id: str, action: str, request: dict, deadline: float):
        return self._call(
            "box_stage_connector",
            {
                "rank": rank,
                "connector_id": connector_id,
                "action": action,
                "request": request,
                "deadline": deadline,
            },
            deadline,
        )


class _RemoteBinding:
    def __init__(self, proof: dict):
        self._proof = dict(proof)

    def describe(self) -> dict:
        return dict(self._proof)


class _RemoteManagedModule:
    def __init__(self, proof: dict):
        self._proof = proof
        self.source = proof["source"]

    def fingerprint(self) -> str:
        return self._proof["structure_hash"]

    @property
    def bindings(self) -> dict[str, _RemoteBinding]:
        return {name: _RemoteBinding(proof) for name, proof in self._proof["bindings"].items()}


class RemoteStageLog:
    """Transaction-log surface backed by one rank's live module proofs."""

    def __init__(self, service: RemoteStageService):
        self._service = service

    @property
    def modules(self) -> dict[str, _RemoteManagedModule]:
        state = self._service.state()
        return {name: _RemoteManagedModule(proof) for name, proof in state["modules"].items()}

    def inspect_module(self, name: str) -> _RemoteManagedModule:
        return _RemoteManagedModule(self._service.state(name)["module"])


class _RemoteEndpoint:
    def __init__(self, service: RemoteStageService, identity: Identity):
        self._service = service
        self.identity = identity
        self.log = RemoteStageLog(service)


class RemoteStageService:
    """Client proxy exposing the coordinator's service surface for one stage rank."""

    role = "worker"

    def __init__(self, channel: StageControlChannel, *, stage_id, model_role, rank, identity):
        self.channel = channel
        self.stage_id = stage_id
        self.model_role = model_role
        self.rank = rank
        self.deadline = 0.0
        self.endpoint = _RemoteEndpoint(self, identity)

    def state(self, module: str | None = None) -> dict:
        return self.channel.state(self.rank, module, self.deadline)

    def _frame(self, action: str, command: Command) -> dict:
        frame = self.channel.group_rpc(self.rank, action, command)
        self.endpoint.identity = Identity.parse(frame["identity"])
        return frame

    def prepare(self, command: Command) -> dict:
        return self._frame("prepare", command)["result"]

    def cancel_prepare(self, command: Command) -> bool:
        return self._frame("cancel_prepare", command)["result"]

    def group_commit(self, command: Command) -> bytes:
        return self._frame("commit", command)["result"]

    def group_rollback(self, command: Command) -> bytes:
        return self._frame("rollback", command)["result"]

    def group_finalize(self, command: Command) -> bool:
        return self._frame("finalize", command)["result"]

    @property
    def prepared(self) -> str | None:
        return self.state()["prepared"]

    @property
    def pending_reversal(self) -> str | None:
        return self.state()["pending_reversal"]


class RemoteConnectorTransport:
    """Drive one real inter-stage connector instance inside a stage worker process.

    The connector object is per rank: vLLM-Omni builds one instance per worker
    model runner and resolves its spec with that worker's local TP rank
    (``omni_connector_runtime.py`` ``_create_connector`` ->
    ``resolve_connector_spec(local_rank=get_local_tp_rank())``, pinned to
    vLLM-Omni 06a28821). The ordinary stage-payload edge, however, is driven by
    one rank only: ``is_data_transfer_rank`` lets only the rank leading every
    payload group talk to the connector and falls back to ``LOCAL_RANK == 0``
    (``omni_connector_runtime.py:1102-1112``), the sender publishes only on that
    rank (``diffusion/worker/stage_payload.py:120``) and the receiver reads only
    on it (``omni_connector_payload_transport.py:222-232``). A ``get`` also
    consumes the single key-addressed segment, so a second rank's ``get`` returns
    ``None`` by design. This transport therefore addresses the edge's
    data-transfer rank, which is the rank the upstream edge itself uses.
    """

    def __init__(self, channel: StageControlChannel, *, rank: int, connector_id: str):
        self.channel = channel
        self.rank = rank
        self.connector_id = connector_id
        self.deadline = 0.0

    def put(self, src_stage_id: int, dst_stage_id: int, key: str, data: Any) -> dict:
        return self.channel.connector(
            self.rank,
            self.connector_id,
            "put",
            {
                "from_stage": str(src_stage_id),
                "to_stage": str(dst_stage_id),
                "key": key,
                "data": data,
            },
            self.deadline,
        )

    def get(self, src_stage_id: int, dst_stage_id: int, key: str) -> dict | None:
        return self.channel.connector(
            self.rank,
            self.connector_id,
            "get",
            {"from_stage": str(src_stage_id), "to_stage": str(dst_stage_id), "key": key},
            self.deadline,
        )

    def cleanup(self, key: str) -> bool:
        return self.channel.connector(
            self.rank, self.connector_id, "cleanup", {"key": key}, self.deadline
        )


class MultiStageOmniLab(NativeOmniServeLab):
    """Own one ``vllm serve --omni`` process domain and drive its enrolled stages."""

    def __init__(
        self,
        stage_configs: dict[int, VllmOmniConfig],
        lease_id: str,
        launch,
        *,
        profile: MultiStagePipelineProfile,
        connector_bindings: dict[str, str] | None = None,
        port: int | None = None,
        executable: str = "vllm",
        device_prefix: str = "npu",
        serve_args: tuple[str, ...] = (),
        require_distinct_worker_pid: bool = True,
        channel_factory=StageControlChannel,
    ):
        if set(stage_configs) != {stage.stage_id for stage in profile.stages}:
            raise ValueError("stage_configs must configure exactly the profile's stages")
        super().__init__(
            stage_configs[0],
            lease_id,
            launch,
            port=port,
            executable=executable,
            device_prefix=device_prefix,
            serve_args=serve_args,
            require_distinct_worker_pid=require_distinct_worker_pid,
        )
        self.stage_configs = dict(stage_configs)
        self.profile = profile
        self.connector_bindings = dict(connector_bindings or {})
        self.channel_factory = channel_factory
        self.reset_items = PIPELINE_RESET_ITEMS
        self.participants: list[StageParticipant] = []
        self.connectors: dict[str, VersionedStageConnector] = {}
        self.coordinator: MultiStageCoordinator | None = None

    def residency_snapshot(self, deadline: float | None = None) -> dict[tuple[int, str, int], dict]:
        """Read every enrolled rank's compared residency values from its own stage."""
        moment = monotonic() + 30.0 if deadline is None else deadline
        for participant in self.participants:
            participant.service.deadline = moment
        return {p.key: p.residency_probe().to_dict() for p in self.participants}

    def _prepare(self, participant, **extras):
        expected, config = super()._prepare(participant, **extras)
        payload = json.loads(config.read_text(encoding="utf-8"))
        payload["stage_configs"] = {
            str(stage_id): stage.to_dict() for stage_id, stage in self.stage_configs.items()
        }
        payload["connector_bindings"] = dict(self.connector_bindings)
        config.write_text(json.dumps(payload), encoding="utf-8")
        return expected, config

    def _verify_domain(self, pids, *, distinct=True):
        group = self._owner.get("process_group_id")
        return (
            group == self._process.pid
            and (not distinct or len(set(pids)) == len(pids))
            and all(type(pid) is int and pid > 0 and os.getpgid(pid) == group for pid in pids)
            and all(self._stage_socket(sid).is_socket() for sid in self.stage_configs)
        )

    def _engine_args(self) -> dict:
        """The frontend command carries no per-stage engine args.

        Each stage's engine args come from its own enrolled configuration and
        from the deploy YAML, so repeating one stage's args on the frontend
        command line would describe a pipeline the launcher never builds.
        """
        return {}

    def _stage_socket(self, stage_id: int) -> Path:
        return self._socket.with_name(f"control-stage{stage_id}.sock")

    def _stage_ready(self, stage_id: int) -> Path:
        return self._socket.with_name(f"ready-stage{stage_id}.json")

    def _verify_stage_worker(self, worker: dict, expected: Identity, *, stage, rank: int) -> bool:
        device = worker.get("device")
        prefix = worker.get("device_prefix")
        return (
            Identity.parse(worker["identity"]) == expected
            and worker.get("stage_id") == stage.stage_id
            and worker.get("rank") == rank
            and isinstance(device, str)
            and isinstance(prefix, str)
            and prefix == self.device_prefix
            and device.split(":", 1)[0] == prefix
            and type(worker.get("device_sync_sequence")) is int
            and worker["device_sync_sequence"] >= 1
            and worker.get("enforce_eager") is True
            and worker.get("diffusion_use_graph") is False
        )

    def start(self, deadline: float) -> Identity:
        port = self.port
        if port is None:
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
        expected, launch_config = self._prepare(
            "multistage",
            env=self.config.effective_env(),
            deadline=deadline,
            device_prefix=self.device_prefix,
        )
        self._port = port
        self.base_url = f"http://127.0.0.1:{port}"
        Admission(self._socket.parent).initialize()
        self._launch(self._argv(launch_config, port))

        readiness: dict[int, dict] = {}
        all_worker_pids: list[int] = []
        for stage in self.profile.stages:

            def accept(value: dict, stage=stage):
                self._raise_if_error(value)
                workers = value["workers"]
                if len(workers) != stage.num_ranks or value.get("stage_id") != stage.stage_id:
                    raise BoxError("in_doubt", "stage readiness did not prove the enrolled ranks")
                if not all(
                    self._verify_stage_worker(worker, expected, stage=stage, rank=rank)
                    for rank, worker in enumerate(workers)
                ):
                    raise BoxError("in_doubt", "stage readiness did not prove the owned domain")
                return value

            readiness[stage.stage_id] = self._wait_ready(
                self._stage_ready(stage.stage_id),
                deadline,
                accept,
                timeout_reason=(
                    f"multi-stage omni stage {stage.stage_id} failed to prove readiness"
                ),
            )
            all_worker_pids.extend(worker["pid"] for worker in readiness[stage.stage_id]["workers"])
        if not self._validate_readiness_pids(
            readiness[self.profile.stages[0].stage_id]["pid"], tuple(all_worker_pids)
        ):
            raise BoxError("in_doubt", "multi-stage omni readiness did not prove the owned domain")
        self._build_coordinator(expected, readiness, deadline)
        # The stage hosts prove readiness from inside their own engine processes,
        # which can happen before the frontend has finished serving its HTTP app.
        while self._process.poll() is None:
            if self._healthy(deadline):
                first = readiness[self.profile.stages[0].stage_id]
                self._record_startup(first, first["worker"], self._owner["process_group_id"])
                return expected
            sleep(min(remaining(deadline), 0.2))
        raise BoxError("in_doubt", "multi-stage omni frontend failed to prove readiness")

    def _build_coordinator(self, expected: Identity, readiness: dict[int, dict], deadline: float):
        channels = {
            sid: self.channel_factory(self._stage_socket(sid), sid) for sid in readiness
        }
        self.participants = []
        for stage in self.profile.stages:
            channel = channels[stage.stage_id]
            for worker in readiness[stage.stage_id]["workers"]:
                service = RemoteStageService(
                    channel,
                    stage_id=stage.stage_id,
                    model_role=stage.model_role,
                    rank=worker["rank"],
                    identity=Identity.parse(worker["identity"]),
                )
                service.deadline = deadline
                self.participants.append(
                    StageParticipant(
                        stage_id=stage.stage_id,
                        model_role=stage.model_role,
                        rank=worker["rank"],
                        service=service,
                        residency_probe=self._residency_probe(service),
                        reset_state=StageResetState(
                            stage.stage_id,
                            stage.model_role,
                            has_kv_cache=stage.has_kv_cache,
                            generation=expected.generation,
                        ),
                    )
                )
        sources = {s.connector_out: s.stage_id for s in self.profile.stages if s.connector_out}
        targets = {s.connector_in: s.stage_id for s in self.profile.stages if s.connector_in}
        connectors = []
        for connector_id, src in sorted(sources.items()):
            if connector_id not in targets:
                raise BoxError("restart_required", f"connector {connector_id!r} has no destination")
            transport = RemoteConnectorTransport(
                # Rank 0 is the edge's upstream data-transfer rank; see
                # RemoteConnectorTransport for the per-rank instance and the
                # single-rank payload edge it drives.
                channels[src],
                rank=0,
                connector_id=connector_id,
            )
            transport.deadline = deadline
            connectors.append(
                VersionedStageConnector(
                    connector_id,
                    src_stage_id=src,
                    dst_stage_id=targets[connector_id],
                    connector_kind=self.profile.connector_kind,
                    generation=expected.generation,
                    transport=transport,
                )
            )
        self.connectors = {conn.connector_id: conn for conn in connectors}
        self.coordinator = MultiStageCoordinator(
            self.profile, self.participants, connectors, expected
        )
        self.coordinator.boot()

    @staticmethod
    def _residency_probe(service: RemoteStageService):
        """Read one rank's compared residency values from the rank itself."""

        def probe() -> ResidencyWitness:
            state = service.state()["residency"]
            return ResidencyWitness(
                service.stage_id,
                service.model_role,
                service.rank,
                state["pid"],
                state["model_instance_id"],
                state["weight_storage_id"],
            )

        return probe

    def isolate(self) -> None:
        if self._temporary is None:
            return
        directory = self._socket.parent
        Admission(directory).isolate()
        for stage_id in self.stage_configs:
            Admission(directory / f"stage{stage_id}").isolate()

    def _arm(self, deadline: float) -> None:
        """Refresh every participant's deadline and in-flight count from its stage."""
        for participant in self.participants:
            participant.service.deadline = deadline
            participant.in_flight = participant.service.state()["in_flight"]

    def exchange(self, data: bytes, deadline: float, cancellation: Event | None) -> bytes:
        command = Command.parse(data)
        coordinator = self.coordinator
        if coordinator is None:
            raise BoxError("in_doubt", "multi-stage coordinator was not started")
        self._arm(command.deadline)
        if command.operation == "check":
            return self._check(command, cancellation)
        if command.operation == "source":
            return encode(coordinator.execute_source(command))
        handlers = {
            "install": coordinator.execute_install,
            "uninstall": coordinator.execute_uninstall,
            "reset_state": coordinator.execute_reset,
        }
        handler = handlers.get(command.operation)
        if handler is None:
            raise BoxError(
                "invalid_request",
                f"unsupported multi-stage operation {command.operation}",
            )
        gate = self._gate()
        with gate.drain(command.deadline):
            reply = handler(command)
        # The drain closed admission and nothing reopens it; a settled mutation
        # hands the frontend back to public traffic, as the single-stage host does.
        gate.set_mode(b"open")
        return encode(reply)

    def _gate(self) -> Admission:
        return Admission(self._socket.parent)

    def _stage_observe_targets(
        self, participant: StageParticipant, observe_targets: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Return the requested observe targets this participant's own stage owns.

        One stage's module policy never covers another stage's modules, so a
        participant is armed only with the targets its own enrolled
        configuration admits: the module policy and the target policy are both
        consulted, and a target neither admits stays unowned so the check is
        refused as ``invalid_request`` before any rank is armed. Arming is still
        per participant, so every enrolled rank opens its own witness window
        over its own registered modules and the merged receipt carries a
        witness for every known module.
        """
        config = self.stage_configs[participant.stage_id]
        owned = []
        for qualified in observe_targets:
            module_name, target_name = parse_qualified_target(qualified)
            if config.is_module_allowed(module_name) and config.is_target_allowed(
                module_name, target_name
            ):
                owned.append(qualified)
        return tuple(owned)

    def _stage_check_command(
        self,
        command: Command,
        participant: StageParticipant,
        observe_targets: tuple[str, ...],
    ) -> Command:
        payload = {
            **command.payload,
            "input": {**command.payload["input"], "observe_targets": list(observe_targets)},
        }
        return replace(command, expected=participant.service.endpoint.identity, payload=payload)

    def _check(self, command: Command, cancellation: Event | None) -> bytes:
        coordinator = self.coordinator
        assert coordinator is not None
        try:
            _name, options = parse_omni_workload(command)
        except BoxError as exc:
            return encode(
                receipt(
                    command,
                    coordinator.identity,
                    exc.code,
                    details={"reason": str(exc)},
                )
            )
        observe_targets = options["observe_targets"]
        try:
            owned = {
                participant.key: self._stage_observe_targets(participant, observe_targets)
                for participant in self.participants
            }
        except BoxError as exc:
            return encode(
                receipt(command, coordinator.identity, exc.code, details={"reason": str(exc)})
            )
        unowned = [
            qualified
            for qualified in observe_targets
            if not any(qualified in targets for targets in owned.values())
        ]
        if unowned:
            return encode(
                receipt(
                    command,
                    coordinator.identity,
                    "invalid_request",
                    details={
                        "reason": f"no enrolled stage owns observe target(s) {unowned}",
                    },
                )
            )
        external_id = f"box-{uuid4().hex}"
        window = uuid4().hex
        armed: list[tuple[StageParticipant, Command]] = []
        gate = self._gate()
        try:
            with gate.drain(command.deadline):
                for participant in self.participants:
                    stage_cmd = self._stage_check_command(
                        command, participant, owned[participant.key]
                    )
                    frame = participant.service.channel.group_rpc(
                        participant.rank, "arm", stage_cmd, (external_id,)
                    )
                    result = frame["result"]
                    if isinstance(result, dict) and "rejection" in result:
                        continue
                    armed.append((participant, stage_cmd))
                if not armed:
                    gate.set_mode(b"open")
                    return encode(
                        receipt(
                            command,
                            coordinator.identity,
                            "invalid_request",
                            details={"reason": "no enrolled stage armed the check"},
                        )
                    )
                gate.set_mode(window.encode("ascii"))
        except Exception:
            # The drain closed admission and no window replaced it, so an arming
            # loop that did not settle leaves the gate neither open nor
            # isolated; mark it isolated the way StageBoxHost._connection does.
            gate.isolate()
            raise
        try:
            output = self._workload(
                command, {"window": window, "external_id": external_id}, cancellation
            )
        except TimeoutError:
            raise
        except (OSError, KeyError, TypeError, ValueError):
            output = None
        if cancellation is not None and cancellation.is_set():
            raise TimeoutError("Box check was cancelled")
        with gate.drain(command.deadline):
            gate.set_mode(b"open")
            if output is None:
                return encode(
                    receipt(
                        command,
                        coordinator.identity,
                        "workload_error",
                        details={"reason": "multi-stage public workload failed"},
                    )
                )
            started = monotonic()
            witnesses: dict[str, dict] = {}
            sources: dict[str, str] = {}
            stage_witnesses: dict[str, dict] = {}
            observations: dict[tuple[int, str], list[tuple[int, dict]]] = {}
            for participant, stage_cmd in armed:
                frame = participant.service.channel.group_rpc(
                    participant.rank, "finish", stage_cmd, (output,)
                )
                reply = decode(frame["result"])
                if reply["code"] != "ok":
                    raise BoxError("in_doubt", "stage participant did not observe the workload")
                details = reply["details"]
                observations.setdefault(participant.address, []).append(
                    (participant.rank, details["witnesses"])
                )
                for module_name, digest in details["source_hashes"].items():
                    key = module_key(
                        "worker",
                        module_name,
                        stage_id=participant.stage_id,
                        model_role=participant.model_role,
                    )
                    if sources.setdefault(key, digest) != digest:
                        raise BoxError(
                            "in_doubt", f"stage {key!r} ranks disagree on the module source"
                        )
                stage_witnesses[f"stage{participant.stage_id}/rank{participant.rank}"] = {
                    "stage_id": participant.stage_id,
                    "model_role": participant.model_role,
                    "rank": participant.rank,
                    "pid": frame["pid"],
                    "device": frame["device"],
                    "witnesses": details["witnesses"],
                }
            for (stage_id, model_role), stage_observations in sorted(observations.items()):
                merged = _merge_witnesses(stage_observations, options["witness_policy"])
                for qualified, proof in merged.items():
                    module_name, _, target = qualified.rpartition(":")
                    key = module_key(
                        "worker", module_name, stage_id=stage_id, model_role=model_role
                    )
                    witnesses[f"{key}:{target}"] = proof
        return encode(
            receipt(
                command,
                coordinator.identity,
                "ok",
                phase="observed",
                details={
                    "request_id": command.operation_id,
                    "completed": True,
                    "output": output,
                    "witnesses": witnesses,
                    "source_hashes": sources,
                    "stage_witnesses": stage_witnesses,
                    "elapsed_seconds": max(0.0, monotonic() - started),
                },
            )
        )
