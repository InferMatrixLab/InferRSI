"""Process-owned instrumentation for the attested HY4 graph qualification runner."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

from ...group_protocol import collect
from ...protocol import BoxError, Identity, decode, encode, fields, identifier
from .aclgraph_group import validate_inventory

HOT_LAUNCH = "INFERRSI_BOX_HY4_HOT_QUALIFICATION_LAUNCH"
_HOT_BOOT = "INFERRSI_BOX_HY4_HOT_QUALIFICATION_BOOT"
MISSING_RANK = "missing_rank_fault"
INSTALL_CAPTURE = "candidate_create_fault"
UNDO_CAPTURE = "undo_create_fault"
RESOURCES = "repeated_memory_pool_bucket_sampling"
FAULTS = {MISSING_RANK: "install", INSTALL_CAPTURE: "install", UNDO_CAPTURE: "uninstall"}
FAULT_RANK = 7
CAPTURE_BOUNDARY = "native_capture_synchronized_before_publication"
INCOMPLETE_RECEIPTS = "incomplete group phase receipts"


@dataclass(frozen=True)
class HotQualification:
    arm: str
    lease_id: str
    plan_sha256: str
    operation_id: str | None = None
    trace_dir: str | None = None

    def validate(self, profile, identity):
        from .aclgraph_qualification import validate_qualification_options

        participant = "ascend-hy4-aclgraph"
        if self.arm == RESOURCES and profile.triton is not None:
            participant = "ascend-hy4-ihc-aclgraph"
        if (
            self.arm not in (*FAULTS, RESOURCES)
            or self.lease_id != identity.lease_id
            or identity.participant != participant
            or identity.generation != 0
            or not profile.aclgraph
            or profile.triton is not None
            and (self.arm != RESOURCES or profile.triton.mode != "aclgraph")
            or profile.tensor_parallel_size != 8
            or not profile.expert_parallel
            or not isinstance(self.plan_sha256, str)
            or len(self.plan_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.plan_sha256)
        ):
            raise BoxError("restart_required", "unregistered hot HY4 qualification launch")
        validate_qualification_options(profile.engine_options)
        if self.arm in FAULTS:
            identifier(self.operation_id)
            path = Path(self.trace_dir) if isinstance(self.trace_dir, str) else None
            if (
                path is None
                or not path.is_absolute()
                or not path.is_dir()
                or path.is_symlink()
                or path.stat().st_uid != os.getuid()
                or path.stat().st_mode & 0o077
            ):
                raise BoxError(
                    "restart_required", "qualification fault records need a private owner"
                )
        elif self.operation_id is not None or self.trace_dir is not None:
            raise BoxError("restart_required", "resource qualification cannot inject faults")

    def matches_fault(self, command):
        return (
            self.arm in FAULTS
            and command.phase == "apply"
            and command.operation == FAULTS[self.arm]
            and command.operation_id == self.operation_id
            and command.expected.lease_id == self.lease_id
        )

    def release(self, command, graph):
        if self.arm != RESOURCES:
            graph.release(command)
            return None
        retired = validate_inventory(graph.inventory())
        graph.release(command)
        return {
            "retired_graph": retired,
            "remaining_graphs": len(graph.manager.graphs),
            "reserved_pool": list(graph.pool),
            "resources": sample_memory(graph),
        }

    def observe(self, command, graph, details, released):
        if self.arm == RESOURCES:
            if command.operation == "check":
                live = validate_inventory(graph.inventory())
                if live != validate_inventory(details["graph"]):
                    raise BoxError("in_doubt", "resource sample lost the replayed graph")
                return {**details, "resources": sample_memory(graph)}
            if released is None or released[0] != command:
                raise BoxError("in_doubt", "resource sample lacks its matching graph release")
            return {**details, "release": released[1]}
        return details

    def record(self, role, command, details):
        payload = encode(
            {
                "schema_version": 1,
                "arm": self.arm,
                "plan_sha256": self.plan_sha256,
                "process": os.getpid(),
                "process_group_id": os.getpgrp(),
                "operation": command.operation,
                "operation_id": command.operation_id,
                "transaction_id": command.transaction_id,
                "expected": asdict(command.expected),
                "activation_id": command.activation_id,
                "phase": command.phase,
                "details": details,
            }
        )
        with (Path(self.trace_dir) / f"{role}.json").open("xb") as stream:
            stream.write(payload)

    def fail_capture(self, command, graph, candidate):
        if (
            self.arm not in (INSTALL_CAPTURE, UNDO_CAPTURE)
            or graph.worker.device.index != FAULT_RANK
            or not self.matches_fault(command)
        ):
            return None

        def inject():
            command.require_live()
            # Native capture and device synchronization have finished on this rank.
            # The injected rejection precedes publication of its replayable graph.
            if (
                not graph.manager._graphs_captured
                or set(graph.manager.graphs) != {graph.descriptor}
                or graph.recorded
                or graph.graph_ref is not None
            ):
                raise BoxError("in_doubt", "qualification capture did not reach publication")
            self.record(
                "rank",
                command,
                {
                    "rank": FAULT_RANK,
                    "boundary": CAPTURE_BOUNDARY,
                    "generation": graph.generation,
                    "candidate": candidate,
                    "pool": list(graph.pool),
                    "bucket": [graph.descriptor.num_reqs, graph.descriptor.num_tokens],
                    "capture_visits": graph.capture_visits,
                    "capture_candidate_launches": graph.capture_launches,
                },
            )
            raise BoxError("in_doubt", "qualification injected ACLGraph capture failure")

        return inject

    def capture_receipts(self, command, workers, rows):
        """Record actual returns from the collective before withholding any receipt."""
        proofs = collect(command, workers, rows)
        omitted = f"worker-{FAULT_RANK}" if self.arm == MISSING_RANK else None
        self.record(
            "core",
            command,
            {
                "withheld": omitted,
                "ranks": {
                    key: {
                        "code": row["code"],
                        **(
                            {"graph": validate_inventory(row["details"].get("graph"))}
                            if row["code"] == "ok"
                            else {"reason": row["details"].get("reason")}
                        ),
                    }
                    for key, row in proofs.items()
                },
            },
        )
        if omitted is None:
            return rows
        return [row for key, row in zip(proofs, rows, strict=True) if key != omitted]

    def record_collection_rejection(self, command, workers, rows, rejection):
        if (
            self.arm != MISSING_RANK
            or rejection.code != "in_doubt"
            or str(rejection) != INCOMPLETE_RECEIPTS
        ):
            return
        remaining = {
            key: member for key, member in workers.items() if key != f"worker-{FAULT_RANK}"
        }
        try:
            received = collect(command, remaining, rows)
        except BoxError:
            return
        observed = monotonic()
        if observed < command.deadline and all(row["code"] == "ok" for row in received.values()):
            self.record(
                "collector",
                command,
                {
                    "action": "capture",
                    "code": rejection.code,
                    "reason": str(rejection),
                    "received": sorted(received),
                    "observed_monotonic": observed,
                },
            )


def configure_hot_qualification(profile, identity, *, independent):
    """Bind the runner's opt-in to the supervised process before EngineCore spawns."""
    os.environ.pop(_HOT_BOOT, None)
    requested = os.environ.pop(HOT_LAUNCH, None)
    if requested is None:
        return
    value = fields(decode(requested.encode("ascii")), {"schema_version", "parent", "selection"})
    owner = os.getpid()
    if (
        independent
        or type(value["parent"]) is not int
        or value["parent"] != os.getppid()
        or os.getpgrp() != owner
    ):
        raise BoxError("stale_instance", "hot HY4 qualification requires its own process domain")
    selection = HotQualification(**value["selection"])
    selection.validate(profile, identity)
    os.environ[_HOT_BOOT] = encode(
        {
            "schema_version": 1,
            "owner": owner,
            "identity": asdict(identity),
            "selection": asdict(selection),
        }
    ).decode("ascii")


def read_hot_qualification(profile, identity, config):
    raw = os.environ.get(_HOT_BOOT)
    if raw is None:
        return None
    from .aclgraph_qualification import _verify_model_inputs

    value = fields(
        decode(raw.encode("ascii")), {"schema_version", "owner", "identity", "selection"}
    )
    if (
        type(value["owner"]) is not int
        or os.getpgrp() != value["owner"]
        or os.getpid() == value["owner"]
        or Identity.parse(value["identity"]) != identity
    ):
        raise BoxError("stale_instance", "hot HY4 participant is outside its owned process")
    selection = HotQualification(**value["selection"])
    selection.validate(profile, identity)
    _verify_model_inputs(profile.model, config.model_config)
    return selection


def sample_memory(graph):
    """Read physical and allocator counters from the rank's synchronized NPU."""
    graph.synchronize()
    device, npu = graph.worker.device, graph.api.npu
    with npu.device(device):
        if npu.current_device() != device.index:
            raise BoxError("in_doubt", "resource sample lost its enrolled NPU")
        free, total = npu.mem_get_info()
        allocated = npu.memory_allocated()
        reserved = npu.memory_reserved()
    if (
        any(type(value) is not int for value in (free, total, allocated, reserved))
        or total <= 0
        or not 0 <= free <= total
        or not 0 <= allocated <= reserved
    ):
        raise BoxError("in_doubt", "invalid TorchNPU memory sample")
    return {
        "device_index": device.index,
        "device_free_bytes": free,
        "device_total_bytes": total,
        "device_used_bytes": total - free,
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
    }
