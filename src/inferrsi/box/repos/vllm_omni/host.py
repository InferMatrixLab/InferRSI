"""Private Box control channel and participant coordinator inside DiffusionEngine."""

from __future__ import annotations

import json
import os
import socket
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

from ...protocol import (
    MUTATIONS,
    RESULT_CODES,
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    fields,
    receipt,
)
from ..vllm_common.owned import read_frame, write_ready
from ..vllm_common.participants import (
    _collect_commit_errors,
    class_witness_disagrees,
    class_witness_rejection,
    valid_class_witness,
)
from .admission import Admission
from .config import VllmOmniConfig, parse_omni_workload
from .engine_hook import remaining


def _require(proof: object, reason: str) -> None:
    if not proof:
        raise BoxError("in_doubt", reason)


_UNREPORTED = object()


def _fingerprints(bindings: dict) -> dict[str, str]:
    return {name: proof["code_hash"] for name, proof in bindings.items()}


def _identity_next(command: Command) -> Identity:
    return replace(
        command.expected,
        generation=command.expected.generation + 1,
        activation_id=command.transaction_id,
    )


def _merge_witnesses(observations: list[tuple[int, dict]], policy: str) -> dict:
    first = observations[0][1]
    expected = _fingerprints(first)
    _require(
        all(_fingerprints(items) == expected for _, items in observations),
        "witness code fingerprints differ across ranks",
    )
    result = {}
    for target, witness in first.items():
        counts = [items[target]["calls"] for _, items in observations]
        total, minimum = sum(counts), min(counts)
        result[target] = {
            **witness,
            "calls": total,
            "hit": total > 0,
            "total_calls": total,
            "min_calls": minimum,
            "ranks_hit": [rank for (rank, _), count in zip(observations, counts) if count],
            "expected_ranks": [rank for rank, _ in observations],
            "witness_uneven": len(set(counts)) > 1,
            "policy_satisfied": (minimum if policy == "all_ranks" else total) > 0,
        }
    return result


class DiffusionParticipants:
    """Coordinate Box RPCs across a diffusion stage's worker rank(s)."""

    def __init__(self, engine, raw: dict, *, rank_rpc=None):
        self.engine = engine
        self.process_group = os.getpgrp()
        self.config = VllmOmniConfig.from_dict(raw["config"])
        expected = Identity.parse(raw["identity"])
        od_config = getattr(engine, "od_config", None)
        args = self.config.effective_engine_args()
        world_size = int(args.get("num_gpus", 1))
        if world_size < 1:
            raise BoxError(
                "restart_required",
                f"diffusion num_gpus {world_size} is not a positive world size",
            )
        if od_config is not None and getattr(od_config, "num_gpus", 1) != world_size:
            raise BoxError(
                "restart_required",
                f"engine num_gpus {getattr(od_config, 'num_gpus', None)} != {world_size}",
            )
        self.stage_id = int(
            getattr(od_config, "stage_id", self.config.stage_id)
            if od_config is not None
            else self.config.stage_id
        )
        self.ranks = frozenset(range(world_size))
        self._rank_rpc = rank_rpc or self._engine_rank_rpc
        self.boot = self._boot_workers(raw, expected)

    def _engine_rank_rpc(self, rank: int, method: str, args: tuple, deadline: float):
        return self.engine.collective_rpc(
            method,
            timeout=remaining(deadline),
            args=args,
            unique_reply_rank=rank,
        )

    def _rpc_rank(self, rank: int, method: str, args: tuple, deadline: float):
        return self._rank_rpc(rank, method, args, deadline)

    def _boot_workers(self, raw: dict, expected: Identity) -> dict[int, dict]:
        deadline = raw["deadline"]
        boot: dict[int, dict] = {}
        for rank in sorted(self.ranks):
            value = self._rpc_rank(rank, "box_boot", (raw["identity"], raw["config"]), deadline)
            if not isinstance(value, dict):
                raise BoxError("in_doubt", "diffusion worker boot returned malformed payload")
            if "error" in value:
                error = value["error"]
                raise BoxError(error["code"], error["reason"])
            _require(
                value.get("rank") == rank
                and value.get("stage_id") == self.stage_id
                and type(value.get("pid")) is int
                and value["pid"] > 0
                and os.getpgid(value["pid"]) == self.process_group
                and isinstance(value.get("device"), str)
                and value["device"]
                and Identity.parse(value["identity"]) == expected,
                "diffusion worker did not prove boot ownership or stage identity",
            )
            groups = value.get("hsdp_groups", _UNREPORTED)
            _require(
                groups is not _UNREPORTED,
                "diffusion worker boot did not report its own HSDP group identity",
            )
            _require(
                groups is None
                or (
                    isinstance(groups, (list, tuple))
                    and len(groups) == 2
                    and all(type(item) is int for item in groups)
                ),
                "diffusion worker reported a malformed HSDP group identity",
            )
            boot[rank] = value
        devices = [value["device"] for value in boot.values()]
        _require(len(set(devices)) == len(devices), "diffusion workers share one device")
        pids = [value["pid"] for value in boot.values()]
        _require(len(set(pids)) == len(pids), "diffusion workers share one PID")
        if len(boot) > 1:
            _require(
                os.getpid() not in pids,
                "a multi-rank diffusion stage cannot host a worker in the engine process",
            )
        return boot

    def _checked_frame(self, rank, action, command, args, valid_identities):
        expected = asdict(command.expected)
        frame = self._rpc_rank(
            rank, "box_group_rpc", (action, command.wire(), *args), command.deadline
        )
        remaining(command.deadline)
        _require(isinstance(frame, dict), "diffusion worker RPC did not return a frame")
        boot = self.boot[rank]
        _require(
            frame.get("pid") == boot["pid"]
            and frame.get("device") == boot["device"]
            and frame.get("role") == "worker"
            and frame.get("stage_id") == self.stage_id
            and frame.get("rank") == rank
            and os.getpgid(frame["pid"]) == self.process_group,
            "diffusion worker RPC came from an unbound process",
        )
        _require(
            frame.get("phase") == action
            and frame.get("operation_id") == command.operation_id
            and frame.get("transaction_id") == command.transaction_id
            and frame.get("requested") == expected
            and frame.get("identity") in valid_identities,
            "diffusion worker RPC returned stale command or activation evidence",
        )
        if frame.get("error") is not None and not (
            action == "commit" and frame["error"] in {"worker_error", "rebuild_failed"}
        ):
            raise BoxError("in_doubt", "diffusion participant did not settle its RPC")
        return frame

    def call(self, action: str, command: Command, *args, valid_identities: tuple[dict, ...]):
        return {
            f"stage{self.stage_id}/rank{rank}": self._checked_frame(
                rank, action, command, args, valid_identities
            )
            for rank in sorted(self.ranks)
        }

    def rank_frame(self, rank: int, action: str, command: Command, *args, valid_identities):
        """Run one group RPC on one enrolled rank of this stage."""
        self._require_rank(rank)
        return self._checked_frame(rank, action, command, args, valid_identities)

    def _require_rank(self, rank: int) -> None:
        if rank not in self.ranks:
            raise BoxError(
                "invalid_request", f"stage {self.stage_id} did not enrol rank {rank}"
            )

    def rank_state(self, rank: int, module: str | None, deadline: float) -> dict:
        """Read one rank's live identity, module proofs and residency values."""
        self._require_rank(rank)
        value = self._rpc_rank(rank, "box_stage_state", (module,), deadline)
        remaining(deadline)
        _require(isinstance(value, dict), "stage worker state RPC did not return a payload")
        boot = self.boot[rank]
        _require(
            value.get("pid") == boot["pid"]
            and value.get("rank") == rank
            and value.get("stage_id") == self.stage_id
            and value.get("role") == "worker"
            and os.getpgid(value["pid"]) == self.process_group,
            "stage worker state came from an unbound process",
        )
        return value

    def rank_connector(self, rank: int, connector_id: str, action: str, request: dict, deadline):
        """Run one real inter-stage connector call on one enrolled rank."""
        self._require_rank(rank)
        value = self._rpc_rank(
            rank, "box_stage_connector", (connector_id, action, request), deadline
        )
        remaining(deadline)
        return value

    def _replies(self, command: Command, frames: dict[str, dict], *, field: str | None = None):
        expected = asdict(command.expected)
        replies = {}
        for label, frame in frames.items():
            raw = frame["result"] if field is None else frame["result"][field]
            reply = decode(raw)
            _require(
                reply["operation"] == command.operation
                and reply["operation_id"] == command.operation_id
                and reply["transaction_id"] == command.transaction_id
                and reply["deadline"] == command.deadline
                and reply["requested"] == expected
                and reply["identity"] == frame["identity"]
                and reply["code"] in RESULT_CODES
                and reply["phase"] != "in_doubt",
                "diffusion participant returned an incompatible command receipt",
            )
            replies[label] = reply
        return replies

    def _evidence(self, frames: dict[str, dict], replies: dict[str, dict]) -> dict[str, dict]:
        return {
            label: {
                "stage_id": frame["stage_id"],
                "rank": frame["rank"],
                "pid": frame["pid"],
                "role": frame["role"],
                "device": frame["device"],
                "hsdp_groups": self.boot[frame["rank"]]["hsdp_groups"],
                "code": replies[label]["code"] if label in replies else frame["error"],
                "phase": replies[label]["phase"] if label in replies else frame["phase"],
                "operation_id": frame["operation_id"],
                "transaction_id": frame["transaction_id"],
                "instance_id": frame["identity"]["instance_id"],
                "generation": frame["identity"]["generation"],
                "activation_id": frame["identity"]["activation_id"],
            }
            for label, frame in frames.items()
        }

    def _rejection(self, command: Command, frames: dict[str, dict], *, field: str | None = None):
        replies = self._replies(command, frames, field=field)
        result = next(iter(replies.values()))
        _require(
            all(reply["phase"] == "rejected" for reply in replies.values()),
            "participant did not prove a clean refusal",
        )
        result["details"]["participants"] = self._evidence(frames, replies)
        return encode(result)

    def source(self, command: Command) -> tuple[bytes, Identity]:
        expected = (asdict(command.expected),)
        frames = self.call("source", command, valid_identities=expected)
        replies = self._replies(command, frames)
        if any(reply["code"] != "ok" for reply in replies.values()):
            _require(
                all(reply["code"] != "ok" for reply in replies.values()),
                "rank source availability is inconsistent",
            )
            return self._rejection(command, frames), command.expected
        value = next(iter(replies.values()))
        details = value["details"]
        attested = (
            details["source_hash"],
            _fingerprints(details["bindings"]),
            details["patch_stack"],
            details.get("structure_hash"),
        )
        _require(
            all(
                (
                    proof["source_hash"],
                    _fingerprints(proof["bindings"]),
                    proof["patch_stack"],
                    proof.get("structure_hash"),
                )
                == attested
                for proof in (reply["details"] for reply in replies.values())
            ),
            "diffusion worker source or code fingerprint differs across ranks",
        )
        details["participants"] = self._evidence(frames, replies)
        return encode(value), command.expected

    def mutate(self, command: Command, isolated_check) -> tuple[bytes, Identity]:
        expected = (asdict(command.expected),)
        settled = _identity_next(command)
        next_id = (asdict(settled),)

        prepared = self.call("prepare", command, valid_identities=expected)
        rejected = {k: v for k, v in prepared.items() if set(v["result"]) == {"rejection"}}
        for label, frame in prepared.items():
            if label not in rejected:
                _require(
                    frame["result"].get("authorized") == command.transaction_id,
                    "diffusion participant did not authorize this transaction",
                )
        result = self._rejection(command, rejected, field="rejection") if rejected else None
        for label, frame in prepared.items():
            if label not in rejected and "class_witness" in frame["result"]:
                _require(valid_class_witness(frame["result"]["class_witness"]),
                         "participant did not supply a valid class witness")
        if class_witness_disagrees(prepared, rejected, result):
            result = class_witness_rejection(command, rejected)
        if result is not None:
            cancelled = self.call("cancel_prepare", command, valid_identities=expected)
            _require(
                all(frame["result"] is (k not in rejected) for k, frame in cancelled.items()),
                "preflight cancellation was not verified by all participants",
            )
            return result, command.expected

        remaining(command.deadline)
        _require(not isolated_check(), "mutation control was isolated before commit")

        committed = self.call(
            "commit", command, valid_identities=(asdict(command.expected), asdict(settled))
        )
        replies = self._replies(command, {k: f for k, f in committed.items() if f["error"] is None})
        if len(replies) == len(committed) and all(
            r["code"] == "ok" and r["phase"] == "committed" for r in replies.values()
        ):
            doc = self._mutation_receipt(command, committed, replies, "ok", settled)
            finalized = self.call("finalize", command, valid_identities=next_id)
            _require(
                all(frame["result"] is True for frame in finalized.values()),
                "commit finalization did not reach every participant",
            )
            return encode(doc), settled

        reversed_frames = self.call("rollback", command, valid_identities=next_id)
        reversed_replies = self._replies(command, reversed_frames)
        _require(
            all(
                r["code"] == "rolled_back"
                and r["phase"] == "rolled_back"
                and r["details"]["restored_request_state"] is True
                for r in reversed_replies.values()
            ),
            "diffusion participant did not verify rollback",
        )
        doc = self._mutation_receipt(
            command, reversed_frames, reversed_replies, "rolled_back", settled
        )
        doc["details"]["commit_errors"] = _collect_commit_errors(committed, replies)
        return encode(doc), settled

    def _mutation_receipt(
        self, command: Command, frames: dict, replies: dict, code: str, settled: Identity
    ) -> dict:
        canonical = None
        participants = self._evidence(frames, replies)
        expected_identity = asdict(settled)
        group_sig = None
        for label, reply in replies.items():
            proof = reply["details"]
            _require(reply["identity"] == expected_identity, "mutation did not advance activation")
            canonical = canonical or proof
            _require(
                (proof["patch_stack"], proof.get("reset_items"))
                == (canonical["patch_stack"], canonical.get("reset_items")),
                "participant stack or reset items disagree",
            )
            sig = (
                proof["source_hashes"],
                {name: _fingerprints(items) for name, items in proof["bindings"].items()},
                proof.get("structure_hashes", {}),
                proof.get("class_branches", {}),
                proof.get("annotation_writes", {}),
            )
            participants[label].update(
                source_hashes=sig[0],
                code_hashes=sig[1],
                structure_hashes=sig[2],
            )
            if group_sig is None:
                group_sig = sig
            else:
                _require(group_sig == sig, "workers disagree on source or code fingerprint")
        details = {**canonical, "participants": participants}
        phase = "committed" if code == "ok" else "rolled_back"
        return receipt(command, settled, code, phase=phase, details=details)

    def arm(self, command: Command, external_id: str) -> bytes | None:
        expected = (asdict(command.expected),)
        frames = self.call("arm", command, external_id, valid_identities=expected)
        rejected = {k: f for k, f in frames.items() if set(f["result"]) == {"rejection"}}
        if rejected:
            result = self._rejection(command, rejected, field="rejection")
        else:
            _require(
                all(f["result"]["external_id"] == external_id for f in frames.values()),
                "participant armed a different diffusion workload",
            )
            if any(f["result"]["observed"] for f in frames.values()):
                return None
            result = encode(
                receipt(
                    command,
                    command.expected,
                    "invalid_request",
                    details={"reason": "no managed module is registered for witness observation"},
                )
            )
        disarmed = self.call("cancel_arm", command, valid_identities=expected)
        _require(
            all(f["result"] is True for f in disarmed.values()),
            "check arming was not cancelled by all participants",
        )
        return result

    def finish(self, command: Command, output: dict, policy: str) -> tuple[bytes, Identity]:
        expected = (asdict(command.expected),)
        frames = self.call("finish", command, output, valid_identities=expected)
        replies = self._replies(command, frames)
        _require(
            all(
                r["code"] == "ok" and r["phase"] == "observed" and r["details"]["output"] == output
                for r in replies.values()
            ),
            "participant did not observe the completed diffusion workload",
        )
        canonical = next(iter(replies.values()))["details"]
        participants = self._evidence(frames, replies)
        observations: list[tuple[int, dict]] = []
        hashes: dict[str, str] = {}
        for label, reply in replies.items():
            frame, details = frames[label], reply["details"]
            witness_map = details["witnesses"]
            observations.append((frame["rank"], witness_map))
            for name, digest in details["source_hashes"].items():
                _require(
                    hashes.setdefault(name, digest) == digest,
                    "witness source differs by rank",
                )
            _require(
                all(
                    type(item["calls"]) is int
                    and item["calls"] >= 0
                    and item["hit"] is (item["calls"] > 0)
                    and item["rank"] == frame["rank"]
                    and item["stage_id"] == frame["stage_id"]
                    and item["pid"] == frame["pid"]
                    and item["device"] == frame["device"]
                    for item in witness_map.values()
                ),
                "participant witness lost its rank or request evidence",
            )
            participants[label]["witnesses"] = {
                target: item["calls"] for target, item in witness_map.items()
            }
        witnesses = _merge_witnesses(observations, policy)
        details = {
            **canonical,
            "witnesses": witnesses,
            "source_hashes": hashes,
            "participants": participants,
            "witness_policy": policy,
            "stage_id": self.stage_id,
        }
        observed = command.payload["input"].get("observe_targets")
        if observed:
            details["observed_targets"] = observed
        return (
            encode(receipt(command, command.expected, "ok", phase="observed", details=details)),
            command.expected,
        )

    def abort(self, command: Command) -> tuple[bytes, Identity]:
        expected = (asdict(command.expected),)
        frames = self.call(
            "abort_arm", command, "native HTTP diffusion workload failed", valid_identities=expected
        )
        return self._rejection(command, frames), command.expected


class DiffusionEngineHost:
    """Private Unix-socket Box control server running inside StageDiffusionProc."""

    def __init__(self, engine, path: str | Path):
        self.engine = engine
        self.socket = Path(path)
        self.directory = self.socket.parent
        self.gate = Admission(self.directory)
        self.isolated = False
        self._stopped = Event()
        self._listener: socket.socket | None = None
        self._thread: Thread | None = None

    def start(self) -> None:
        owner = self.directory.stat()
        if owner.st_uid != os.getuid() or owner.st_mode & 0o077:
            raise BoxError("restart_required", "Box control directory must be private")
        raw = json.loads((self.directory / "launch.json").read_text(encoding="utf-8"))
        self.identity = Identity.parse(raw["identity"])
        try:
            self.participants = DiffusionParticipants(self.engine, raw)
            workers = list(self.participants.boot.values())
            self.gate.initialize()
        except BoxError as exc:
            write_ready(self.directory, error={"code": exc.code, "reason": str(exc)})
            raise
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.socket))
        self.socket.chmod(0o600)
        listener.listen(1)
        listener.settimeout(0.2)
        self._listener = listener
        self._thread = Thread(
            target=self._serve, args=(listener, self._stopped), daemon=True, name="OmniBoxHost"
        )
        self._thread.start()
        write_ready(
            self.directory,
            stage_id=self.participants.stage_id,
            worker=workers[0],
            workers=workers,
        )

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None

    def _wait_engine_idle(self, deadline: float) -> list[int]:
        scheduler = getattr(self.engine, "scheduler", None)
        has_requests = getattr(scheduler, "has_requests", None)
        if callable(has_requests):
            while has_requests():
                remaining(deadline)
                sleep(min(remaining(deadline), 0.01))
        # Pinned to vLLM-Omni 06a28821 (multiproc_executor.py:799-826,
        # diffusion_worker.py:2108-2126): collective_rpc sets
        # execute_all_ranks = (unique_reply_rank is None or exec_all_ranks),
        # so passing unique_reply_rank with the default exec_all_ranks=False
        # executes synchronize_device on that single rank only.
        synced_ranks: list[int] = []
        for rank in sorted(self.participants.ranks):
            self.engine.collective_rpc(
                "synchronize_device",
                timeout=remaining(deadline),
                kwargs={"timeout": remaining(deadline)},
                unique_reply_rank=rank,
            )
            synced_ranks.append(rank)
        return synced_ranks

    def _serve(self, listener: socket.socket, stopped: Event) -> None:
        while not stopped.is_set():
            try:
                channel, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with channel, channel.makefile("rb") as stream:
                self._connection(channel, stream)

    def _connection(self, channel: socket.socket, stream) -> None:
        channel.settimeout(2.0)
        try:
            data = read_frame(stream)
            command = Command.parse(data)
        except BoxError as exc:
            try:
                error = encode({"schema_version": SCHEMA_VERSION, "code": exc.code})
                channel.sendall(error + b"\n")
            except OSError:
                pass
            return
        except OSError:
            return

        try:
            if self.isolated or self.gate.isolation.exists():
                raise BoxError("in_doubt", "diffusion engine host is isolated")
            remaining(command.deadline)
            if command.expected != self.identity:
                reply, next_identity = (
                    self._error(command, "stale_instance", "activation changed"),
                    self.identity,
                )
            elif command.operation == "check":
                reply, next_identity = self._check(command, channel, stream)
            elif command.operation in MUTATIONS:
                reply, next_identity = self._mutate(command)
            else:
                reply, next_identity = self.participants.source(command)
            channel.settimeout(remaining(command.deadline))
            self.identity = next_identity
            if command.operation != "source":
                self.gate.set_mode(b"open")
            channel.sendall(reply + b"\n")
        except Exception as exc:
            self.isolated = True
            self.gate.isolate()
            reason = str(exc) if isinstance(exc, BoxError) else "omni Box control did not settle"
            try:
                channel.sendall(self._error(command, "in_doubt", reason) + b"\n")
            except OSError:
                pass

    def _error(self, command: Command, code: str, reason: str) -> bytes:
        phase = "in_doubt" if code == "in_doubt" else "rejected"
        return encode(
            receipt(command, self.identity, code, phase=phase, details={"reason": reason})
        )

    def _mutate(self, command: Command) -> tuple[bytes, Identity]:
        drain_started_monotonic = monotonic()
        with self.gate.drain(command.deadline):
            drain_acquired_monotonic = monotonic()
            idle_synced_ranks = self._wait_engine_idle(command.deadline)
            reply, settled = self.participants.mutate(command, self.gate.isolation.exists)
            settled_monotonic = monotonic()
        doc = decode(reply)
        doc["details"]["drain_window"] = {
            "started_monotonic": drain_started_monotonic,
            "leases_drained_monotonic": drain_acquired_monotonic,
            "settled_monotonic": settled_monotonic,
            "idle_synced_ranks": idle_synced_ranks,
        }
        return encode(doc), settled

    def _check(self, command: Command, channel: socket.socket, stream) -> tuple[bytes, Identity]:
        deadline = command.deadline
        try:
            _, options = parse_omni_workload(command)
        except BoxError as exc:
            return self._error(command, exc.code, str(exc)), self.identity

        with self.gate.drain(deadline):
            self._wait_engine_idle(deadline)
            external_id = f"box-{uuid4().hex}"
            rejected = self.participants.arm(command, external_id)
            if rejected is not None:
                return rejected, self.identity
            window = uuid4().hex
            self.gate.set_mode(window.encode("ascii"))

        channel.settimeout(remaining(deadline))
        channel.sendall(
            encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "transaction_id": command.transaction_id,
                    "window": window,
                    "external_id": external_id,
                }
            )
            + b"\n"
        )
        result = fields(
            decode(read_frame(stream)), {"schema_version", "transaction_id", "output", "failed"}
        )
        if result["transaction_id"] != command.transaction_id:
            raise BoxError("in_doubt", "HTTP diffusion workload returned for a different check")
        with self.gate.drain(deadline):
            self._wait_engine_idle(deadline)
            if result["failed"] is True and result["output"] is None:
                return self.participants.abort(command)
            if result["failed"] is not False:
                raise BoxError("in_doubt", "invalid HTTP diffusion workload completion")
            return self.participants.finish(command, result["output"], options["witness_policy"])
