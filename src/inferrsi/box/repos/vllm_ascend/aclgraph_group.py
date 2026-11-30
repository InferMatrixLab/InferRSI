"""ACLGraph-only extensions to the existing Ascend group transaction."""

from contextlib import nullcontext
from dataclasses import replace
from time import monotonic

from ...group_control import GroupBox
from ...group_protocol import CompoundPatch, collect, group_receipt
from ...protocol import BoxError
from .aclgraph_profile import (
    BUCKET,
    CANDIDATES,
    MOE_MODULE,
    MOE_TARGET,
    MOE_WITNESS,
    REGISTRATION,
    RegisteredMoE,
    validate_patch,
)
from .group_witness import external_id, matches_request

GRAPH_OPT_IN = "INFERRSI_BOX_ASCEND_ACLGRAPH"
GRAPH_WRITES = frozenset({"install", "uninstall"})
_GRAPH_FIELDS = frozenset(
    {
        "bucket",
        "mode",
        "pool",
        "graph_id",
        "generation",
        "capture_visits",
        "capture_candidate_launches",
        "candidate",
    }
)


def graph_write(command):
    return command.operation in GRAPH_WRITES and command.phase in {"apply", "rollback"}


class GraphWorker:
    triton = None
    qualification = None
    qualification_release = None

    def __init__(self, worker, profile, sources, state):
        from vllm_ascend.models.hy_v4_flash import moe

        self.graph = getattr(worker, "inferrsi_box_aclgraph", None)
        if self.graph is None:
            raise BoxError("restart_required", "worker did not reserve its HY4 startup capture")
        self.module = RegisteredMoE(
            profile.ascend_root,
            moe,
            profile.vllm_root,
            self.graph.layer,
            self.graph.candidate_forward,
        )
        if self.module.describe()["source_hash"] != sources[MOE_MODULE]:
            raise BoxError("binding_mismatch", "worker loaded unexpected HY4 MoE source")
        self.state = state
        self.enrolled = self.graph.inventory()
        self.targets = {MOE_WITNESS: self.module.binding}
        self.last_write = None

    def register_triton(self, witness):
        self.triton = witness
        self.targets.update(witness.targets)
        self.inventory()

    def inventory(self):
        self.module.verify()
        graph = self.graph.inventory()
        if graph["candidate"] != self.module.binding.code:
            raise BoxError("in_doubt", "graph was recorded under a different MoE binding")
        if self.triton is not None:
            self.triton.module.verify_capture(graph)
        return graph

    def arm(self, command, targets):
        self.inventory()
        return (self.triton or self.graph).arm(command, targets)

    def finish(self, command, targets, output):
        self.inventory()
        details = (self.triton or self.graph).finish(command, targets, output)
        if self.qualification is not None:
            return self.qualification.observe(
                command, self.graph, details, self.qualification_release
            )
        return details

    def auxiliary(self, endpoint, command, action, output):
        try:
            command.require_live()
            if not graph_write(command):
                raise BoxError("in_doubt", "graph utility used outside a binding transition")
            if action == "release":
                endpoint.require_prepared(command)
                if self.qualification is None:
                    self.graph.release(command)
                else:
                    released = self.qualification.release(command, self.graph)
                    self.qualification_release = command, released
                if self.triton is not None:
                    self.triton.module.graph_capture = None
                details = {"released": True}
            else:
                if command != self.last_write:
                    raise BoxError("in_doubt", "graph utility has no matching applied binding")
                if action == "capture":
                    self.state.snapshot()
                    self.module.verify()
                    candidate = self.module.binding.code
                    before_publish = (
                        self.qualification.fail_capture(command, self.graph, candidate)
                        if self.qualification is not None
                        else None
                    )
                    trace = self.triton.module.trace_capture() if self.triton else nullcontext()
                    with trace:
                        details = {
                            "graph": self.graph.capture(
                                command, candidate, before_publish=before_publish
                            )
                        }
                elif action == "graph_arm":
                    details = self.arm(command, self.targets)
                elif action == "graph_finish":
                    self.state.snapshot()
                    details = self.finish(command, self.targets, output)
                else:
                    raise BoxError("in_doubt", "unknown ACLGraph action")
            command.require_live()
        except Exception:
            # Native failures may leave capture or allocator ownership ambiguous.
            return group_receipt(
                command, endpoint.member, "in_doubt", {"reason": f"ACLGraph {action} failed"}
            )
        return group_receipt(command, endpoint.member, "ok", details)


class GraphCoordinator:
    def __init__(self, core, workers, core_state, *, qualification=None):
        self.core = core
        self.workers = workers
        self.core_state = core_state
        self.captured = None
        self.qualification = qualification

    def rpc(self, command, action, output=None):
        command.require_live()
        rows = self.core.collective_rpc(
            "inferrsi_box_group_graph",
            timeout=command.deadline - monotonic(),
            args=(command.wire(), action, output),
        )
        qualification = self.qualification
        if qualification is not None and (
            action != "capture" or not qualification.matches_fault(command)
        ):
            qualification = None
        if qualification is not None:
            self.core_state.snapshot()
            rows = qualification.capture_receipts(command, self.workers, rows)
            # The completeness check in collect precedes its deadline check.
            command.require_live()
        try:
            proofs = collect(command, self.workers, rows)
        except BoxError as rejection:
            if qualification is not None:
                qualification.record_collection_rejection(command, self.workers, rows, rejection)
            raise
        if any(row["code"] != "ok" for row in proofs.values()):
            raise BoxError("in_doubt", f"ACLGraph {action} lacks a complete successful rank set")
        return {key: row["details"] for key, row in proofs.items()}

    def release(self, command):
        self.core_state.reset()
        self.captured = None
        detached = self.rpc(command, "release")
        if any(row != {"released": True} for row in detached.values()):
            raise BoxError("in_doubt", "not all ranks released the enrolled ACLGraph")

    def capture(self, command):
        proofs = self.rpc(command, "capture")
        graphs = {key: validate_inventory(row.get("graph")) for key, row in proofs.items()}
        self.captured = command, graphs

    def probe(self, command, action, output):
        if self.captured is None or self.captured[0] != command:
            raise BoxError("in_doubt", "ACLGraph probe has no matching capture")
        result = self.rpc(command, action, output)
        if action == "graph_arm":
            expected = {"request_id": command.operation_id, "external_id": external_id(command)}
            if any(row != expected for row in result.values()):
                raise BoxError("in_doubt", "workers did not arm the private ACLGraph probe")
        else:
            for key, row in result.items():
                validate_replay(command, row, self.captured[1][key])
                if row["output"] != output:
                    raise BoxError("in_doubt", "worker replay did not match the private request")
        return result


def validate_inventory(value):
    if not isinstance(value, dict):
        raise BoxError("in_doubt", "rank omitted its ACLGraph inventory")
    candidate = value.get("candidate")
    generation = value.get("generation")
    pool = value.get("pool")
    graph_id = value.get("graph_id")
    if (
        value.get("bucket") != BUCKET
        or value.get("mode") != "FULL"
        or type(generation) is not int
        or generation <= 0
        or not isinstance(pool, list)
        or len(pool) != 2
        or any(type(item) is not int or item < 0 for item in pool)
        or type(graph_id) is not str
        or len(graph_id) != 32
        or any(char not in "0123456789abcdef" for char in graph_id)
        or not (candidate is None or isinstance(candidate, str) and candidate in CANDIDATES)
        or type(value.get("capture_visits")) is not int
        or value["capture_visits"] != 1
        or type(value.get("capture_candidate_launches")) is not int
        or value["capture_candidate_launches"] != (0 if candidate is None else 1)
    ):
        raise BoxError("in_doubt", "rank ACLGraph inventory is inconsistent")
    return {key: value[key] for key in _GRAPH_FIELDS}


def validate_replay(command, details, inventory):
    graph = details.get("graph")
    validate_inventory(graph)
    output = details.get("output")
    if (
        any(graph.get(key) != value for key, value in inventory.items())
        or type(graph.get("native_replays")) is not int
        or graph["native_replays"] != 1
        or type(graph.get("decode_steps")) is not int
        or graph["decode_steps"] != 1
        or type(graph.get("eager_decode_forwards")) is not int
        or graph["eager_decode_forwards"] != 0
        or type(graph.get("device_marker")) is not int
        or graph["device_marker"] != graph["generation"]
        or type(graph.get("candidate_marker")) is not int
        or graph["candidate_marker"] != CANDIDATES.get(graph["candidate"], 0)
        or type(graph.get("candidate_python_launches")) is not int
        or graph["candidate_python_launches"] != 0
        or details.get("completed") is not True
        or details.get("request_id") != command.operation_id
        or not matches_request(command, details.get("internal_id"))
        or not isinstance(output, dict)
        or output.get("external_id") != external_id(command)
        or output.get("internal_id") != details["internal_id"]
        or not isinstance(output.get("token_ids"), list)
        or len(output["token_ids"]) != 2
        or any(type(token) is not int or token < 0 for token in output["token_ids"])
    ):
        raise BoxError("in_doubt", "rank did not prove request-scoped native ACLGraph replay")
    return graph


class GraphBox(GroupBox):
    """Require stage-3 graph proof before releasing the normal group admission."""

    def _start(self, deadline):
        self._cleanup_confirmed = False
        super()._start(deadline)
        self._graph_stack = {}
        self._graphs = {
            key: validate_inventory(member.proof.get("aclgraph"))
            for key, member in self._members.items()
            if member.role == "worker"
        }
        self._graph_pools = {key: {tuple(graph["pool"])} for key, graph in self._graphs.items()}
        if any(
            graph["generation"] != 1 or graph["candidate"] is not None
            for graph in self._graphs.values()
        ):
            raise BoxError("in_doubt", "HY4 startup did not enroll one original graph per rank")

    def _validate_request(self, command):
        super()._validate_request(command)
        if command.operation == "install":
            validate_patch(CompoundPatch.parse(command.payload))

    def _expected_graph_variant(self, command, code):
        previous = next(iter(self._graphs.values()))["candidate"]
        variants = dict(self._graph_stack)
        if command.operation not in GRAPH_WRITES or code == "rolled_back":
            return previous, variants
        if command.operation == "install":
            patch = CompoundPatch.parse(command.payload).parts[0].patch
            proposed = patch.source.rsplit(REGISTRATION, 1)[-1].removesuffix("\n")
            if proposed not in CANDIDATES:
                raise BoxError("in_doubt", "applied graph source has no registered candidate")
            variants[patch.patch_id] = previous
            return proposed, variants
        patch_id = command.payload["patch_id"] or next(reversed(variants))
        proposed = variants[patch_id]
        for entry in list(variants)[list(variants).index(patch_id) :]:
            del variants[entry]
        return proposed, variants

    def _advance(self, command, code, rows, stack, cancellation, *, applied=None):
        graphs = self._graphs
        candidate, variants = self._expected_graph_variant(command, code)
        if command.operation in GRAPH_WRITES:
            phase = "apply" if code == "ok" else "rollback"
            graph_command = replace(command, phase=phase)
            proofs = applied if code == "ok" else rows
            graphs = {}
            output = None
            for key, previous in self._graphs.items():
                details = proofs[key]["details"].get("aclgraph_probe")
                if not isinstance(details, dict):
                    raise BoxError("in_doubt", "participant lacks a native ACLGraph probe")
                graph = validate_replay(graph_command, details, {})
                witness = details.get("witnesses", {}).get(MOE_WITNESS, {})
                binding = rows[key]["details"]["bindings"][MOE_MODULE]["bindings"][MOE_TARGET]
                if (
                    tuple(graph["pool"]) in self._graph_pools[key]
                    or graph["graph_id"] == previous["graph_id"]
                    or graph["generation"] <= previous["generation"]
                    or graph["candidate"] != candidate
                    or witness != {**binding, "hit": True, "calls": graph["native_replays"]}
                    or (output is not None and output != details["output"])
                ):
                    raise BoxError("in_doubt", "mutation did not prove the new rank ACLGraph")
                output = details["output"]
                graphs[key] = validate_inventory(graph)
        result = super()._advance(command, code, rows, stack, cancellation, applied=applied)
        self._graphs, self._graph_stack = graphs, variants
        for key, graph in graphs.items():
            self._graph_pools[key].add(tuple(graph["pool"]))
        return result

    def _observe(self, command, cancellation):
        result = super()._observe(command, cancellation)
        if command.operation == "check" and result["code"] == "ok":
            for key, graph in self._graphs.items():
                proof = result["details"]["participants"][key]
                validate_replay(command, proof, graph)
                if proof["output"] != result["details"]["output"]:
                    raise BoxError("in_doubt", "graph proof has a different request completion")
        return result

    def _in_doubt(self, command, reason):
        result = super()._in_doubt(command, reason)
        if not self._cleanup_confirmed:
            try:
                self._cleanup_confirmed = self._lab.cleanup(monotonic() + self._timeout) is True
            except Exception:
                self._cleanup_confirmed = False
        result["details"]["cleanup_required"] = not self._cleanup_confirmed
        result["details"]["old_domain_empty"] = self._cleanup_confirmed
        return result
