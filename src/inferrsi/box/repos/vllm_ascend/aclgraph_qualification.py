"""Read-only, process-owned startup and request proof for HY4 ACLGraph qualification."""

import os
from dataclasses import asdict, dataclass, replace
from functools import wraps
from time import monotonic
from uuid import uuid4

from ...group_protocol import GroupCommand
from ...protocol import BoxError, Identity, decode, encode, fields, source_hash
from .aclgraph import REPLAY_NOT_PROVEN, register_startup_capture
from .aclgraph_group import (
    GRAPH_OPT_IN,
    validate_inventory,
    validate_replay,
)
from .aclgraph_profile import (
    CANDIDATES,
    MOE_MODULE,
    MOE_TARGET,
    MOE_WITNESS,
    RegisteredMoE,
    candidate_source,
)
from .group_engine import OPT_IN
from .group_profile import GroupProfile
from .group_witness import external_id, matches_request

_BOOT = "INFERRSI_BOX_HY4_GRAPH_QUALIFICATION"
PROMPT = "Complete the phrase with a city: the capital of France is"
ABI = "ascend-hy4-aclgraph-qualification"
VARIANTS = ("parent", *CANDIDATES)
_LOCAL_OPTIONS = frozenset(
    {
        "max_model_len",
        "max_num_batched_tokens",
        "kv_cache_dtype",
        "kv_cache_memory_bytes",
        "async_scheduling",
        "engram_config",
    }
)
_ENGRAM_OPTIONS = frozenset({"cpu_offload", "dp_shared_memory"})


def validate_qualification_options(options):
    """Keep model, config, tokenizer and code resolution on the attested local input."""
    if not isinstance(options, dict) or set(options) - _LOCAL_OPTIONS:
        raise BoxError("restart_required", "qualification has unsupported engine input overrides")
    engram = options.get("engram_config", {})
    if (
        not isinstance(engram, dict)
        or set(engram) - _ENGRAM_OPTIONS
        or any(type(value) is not bool for value in engram.values())
        or os.environ.get("VLLM_MODEL_REDIRECT_PATH")
    ):
        raise BoxError("restart_required", "qualification has unsupported local model overrides")


def _verify_model_inputs(model, config):
    if (
        config.model != model
        or config.tokenizer != model
        or config.hf_config_path not in (None, model)
        or config.trust_remote_code is not False
    ):
        raise BoxError("binding_mismatch", "live engine input differs from the attested mount")


@dataclass(frozen=True)
class ColdGraph:
    variant: str
    sources: dict[str, str]
    candidate_sha256: str
    force_eager: bool = False

    @property
    def candidate(self):
        return None if self.variant == "parent" else self.variant

    def validate(self, profile):
        if (
            self.variant not in VARIANTS
            or type(self.force_eager) is not bool
            or self.force_eager
            and self.variant != "clone"
            or not profile.aclgraph
            or profile.triton is not None
            or profile.tensor_parallel_size != 8
            or not profile.expert_parallel
            or not isinstance(self.candidate_sha256, str)
            or len(self.candidate_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.candidate_sha256)
        ):
            raise BoxError("restart_required", "unregistered independent HY4 ACLGraph launch")
        validate_qualification_options(profile.engine_options)
        if profile.expected_sources() != self.sources:
            raise BoxError("binding_mismatch", "qualification engine sources differ from the pins")


def configure_launch(profile, identity, selection):
    if (
        not isinstance(selection, ColdGraph)
        or identity.participant != ABI
        or identity.generation != 0
        or os.getpid() != os.getpgrp()
        or os.environ.get(OPT_IN) != identity.instance_id
        or os.environ.get(GRAPH_OPT_IN) != identity.instance_id
    ):
        raise BoxError("stale_instance", "HY4 qualification requires its own process domain")
    selection.validate(profile)
    os.environ.pop(OPT_IN)
    os.environ.pop(GRAPH_OPT_IN)
    os.environ[_BOOT] = encode(
        {
            "schema_version": 1,
            "identity": asdict(identity),
            "profile": asdict(profile),
            "selection": asdict(selection),
            "owner": os.getpid(),
        }
    ).decode("ascii")
    return f"{__name__}.QualificationWorker"


def _boot():
    value = fields(
        decode(os.environ.get(_BOOT, "").encode("ascii")),
        {"schema_version", "identity", "profile", "selection", "owner"},
    )
    identity = Identity.parse(value["identity"])
    if (
        identity.participant != ABI
        or identity.generation != 0
        or OPT_IN in os.environ
        or GRAPH_OPT_IN in os.environ
        or type(value["owner"]) is not int
        or os.getpgrp() != value["owner"]
        or os.getpid() == value["owner"]
    ):
        raise BoxError("stale_instance", "qualification worker is outside its owned launch")
    profile = GroupProfile(**value["profile"])
    profile.check_imports()
    selection = ColdGraph(**value["selection"])
    selection.validate(profile)
    return identity, profile, selection


class ColdGraphOwner:
    """Hold the bootstrap binding and allow exactly one qualification request."""

    def __init__(self, identity, profile, selection, module):
        self.identity = identity
        self.profile = profile
        self.selection = selection
        self.module = module
        self.graph = None
        self.bound = None
        self.command = None
        self.finished = self.forced = False

    def select(self, graph):
        if self.graph is not None or graph.generation != 0 or graph.manager.graphs:
            raise BoxError("in_doubt", "candidate selection missed the first ACLGraph capture")
        bound = RegisteredMoE(
            self.profile.ascend_root,
            self.module,
            self.profile.vllm_root,
            graph.layer,
            graph.candidate_forward,
        )
        candidate = self.selection.candidate
        if source_hash(bound.base_source) != self.selection.sources[MOE_MODULE]:
            raise BoxError("binding_mismatch", "cold HY4 parent does not match the source pin")
        source = (
            bound.base_source
            if candidate is None
            else candidate_source(bound.base_source, candidate)
        )
        if source_hash(source) != self.selection.candidate_sha256:
            raise BoxError("binding_mismatch", "cold HY4 candidate differs from the source pin")
        if candidate is not None:
            bound.apply({MOE_TARGET: candidate})
            bound.source = source
        bound.verify()
        self.graph, self.bound = graph, bound
        return candidate

    def inventory(self):
        if self.graph is None or self.bound is None:
            raise BoxError("in_doubt", "owned graph worker never reached initial capture")
        graph = validate_inventory(self.graph.inventory())
        binding = self.bound.describe()
        if (
            graph["generation"] != 1
            or graph["candidate"] != self.selection.candidate
            or binding["source_hash"] != self.selection.candidate_sha256
            or self.bound.binding.code != graph["candidate"]
            or self.graph.transition is not None
        ):
            raise BoxError("in_doubt", "worker did not prove its first candidate capture")
        return {
            "graph": graph,
            "source_hash": binding["source_hash"],
            "binding": binding["bindings"][MOE_TARGET],
        }

    def _force_eager(self):
        graph = self.graph
        manager = graph.manager
        native = manager.dispatch

        @wraps(native)
        def dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=None,
            num_ubatches=1,
        ):
            args = (num_reqs, num_tokens, uniform_token_count, num_active_loras)
            if graph.observation is not None and graph.decode_step:
                if self.forced or args != (1, 1, 1, 0) or num_ubatches != 1:
                    raise BoxError("in_doubt", "forced eager did not reach the unique decode")
                eager = native(1, 1, None, 0, max_query_len, num_ubatches)
                if (
                    eager.cg_mode is not graph.api.eager
                    or eager.num_reqs != 1
                    or eager.num_tokens != 1
                ):
                    raise BoxError("in_doubt", "native dispatch did not select the eager path")
                self.forced = True
                return eager
            return native(*args, max_query_len, num_ubatches)

        if "dispatch" in vars(manager):
            raise BoxError("in_doubt", "qualification manager already has a dispatch override")
        manager.dispatch = dispatch

    def arm(self, command):
        self._require(command, "arm")
        if self.command is not None:
            raise BoxError("in_doubt", "cold qualification accepts a single request")
        self.inventory()
        if self.selection.force_eager:
            self._force_eager()
        self.command = command
        return self.graph.arm(command, {MOE_WITNESS: self.bound.binding})

    def finish(self, command, output):
        self._require(command, "observe")
        if self.command is None or replace(self.command, phase="observe") != command:
            raise BoxError("in_doubt", "qualification did not arm this request")
        self.finished = True
        inventory = self.inventory()["graph"]
        targets = {MOE_WITNESS: self.bound.binding}
        if not self.selection.force_eager:
            reply = self.graph.finish(command, targets, output)
            validate_replay(command, reply, inventory)
            return reply

        graph = self.graph
        active = graph.observation
        if active is None:
            raise BoxError("in_doubt", "forced eager request has no device observation")
        graph.synchronize()
        with graph.api.npu.device(graph.worker.device):
            device_marker, candidate_marker = graph.marker.item(), graph.candidate_marker.item()
        negative = {
            "forced": self.forced,
            "decode_steps": active.decode_steps,
            "eager_decode_forwards": active.eager_decode_forwards,
            "native_replays": sum(active.calls.values()),
            "device_marker": device_marker,
            "candidate_marker": candidate_marker,
            "candidate_python_launches": graph.python_launches - active.launches,
        }
        try:
            graph.finish(command, targets, output)
        except BoxError as exc:
            if exc.code != "in_doubt" or str(exc) != REPLAY_NOT_PROVEN:
                raise
        else:
            raise BoxError("in_doubt", "real graph checker admitted a forced eager request")

        expected = {
            "forced": True,
            "decode_steps": 1,
            "eager_decode_forwards": 1,
            "native_replays": 0,
            "device_marker": 0,
            "candidate_marker": 0,
            "candidate_python_launches": int(self.selection.candidate is not None),
        }
        if negative != expected or not _matched_output(command, output):
            raise BoxError("in_doubt", "forced eager did not prove the expected failure boundary")
        return {"rejected": "in_doubt", "graph": negative, "output": output}

    def _require(self, command, phase):
        command.require_live()
        if (
            self.finished
            or command.operation != "check"
            or command.expected != self.identity
            or command.phase != phase
            or command.payload != {"workload": "generate", "input": {"prompt": PROMPT}}
        ):
            raise BoxError("restart_required", "request is outside the read-only HY4 qualification")


def _matched_output(command, output):
    return (
        isinstance(output, dict)
        and output.get("external_id") == external_id(command)
        and matches_request(command, output.get("internal_id"))
        and isinstance(output.get("text"), str)
        and isinstance(output.get("token_ids"), list)
        and len(output["token_ids"]) == 2
        and all(type(token) is int and token >= 0 for token in output["token_ids"])
    )


class QualificationWorker:
    """Dedicated extension for an owned qualification process, with no mutation RPCs."""

    def init_worker_extension(self):
        from vllm_ascend.models.hy_v4_flash import moe

        identity, profile, selection = _boot()
        _verify_model_inputs(profile.model, self.vllm_config.model_config)
        owner = ColdGraphOwner(identity, profile, selection, moe)
        self.inferrsi_box_hy4_qualification = owner
        register_startup_capture(self, select=owner.select)

    def inferrsi_box_hy4_qual_inventory(self):
        owner = self.inferrsi_box_hy4_qualification
        return {
            **owner.profile.worker_proof(self),
            **owner.inventory(),
            "process": os.getpid(),
            "identity": asdict(owner.identity),
        }

    def inferrsi_box_hy4_qual_arm(self, data):
        owner = self.inferrsi_box_hy4_qualification
        return {"rank": self.rank, **owner.arm(GroupCommand.parse(data))}

    def inferrsi_box_hy4_qual_finish(self, data, output):
        owner = self.inferrsi_box_hy4_qualification
        return {"rank": self.rank, **owner.finish(GroupCommand.parse(data), output)}


def collect_ranks(rows):
    if not isinstance(rows, list) or len(rows) != 8:
        raise BoxError("in_doubt", "qualification lacks all eight worker receipts")
    by_rank = {}
    for row in rows:
        rank = row.get("rank") if isinstance(row, dict) else None
        if type(rank) is not int or rank not in range(8) or rank in by_rank:
            raise BoxError("in_doubt", "qualification rank proof is duplicate or unregistered")
        by_rank[rank] = row
    return by_rank


async def check_cold(engine, params, identity, selection, deadline):
    """Obtain an actual request and eight rank receipts without a mutation endpoint."""
    from .group_runtime import Frontend

    async def rpc(action, *args):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise BoxError("deadline_exceeded", "qualification request expired")
        rows = await engine.collective_rpc(
            f"inferrsi_box_hy4_qual_{action}", timeout=remaining, args=args
        )
        return collect_ranks(rows)

    startup = await rpc("inventory")
    processes = {os.getpid()}
    for rank, row in startup.items():
        graph = validate_inventory(row.get("graph"))
        pid = row.get("process")
        if (
            Identity.parse(row["identity"]) != identity
            or row["device"] != f"npu:{rank}"
            or type(pid) is not int
            or pid <= 0
            or pid in processes
            or os.getpgid(pid) != os.getpgrp()
            or row["source_hash"] != selection.candidate_sha256
            or graph["generation"] != 1
            or graph["candidate"] != selection.candidate
        ):
            raise BoxError("in_doubt", "initial graph proof does not match its owned rank")
        processes.add(pid)

    command = GroupCommand(
        "check",
        uuid4().hex,
        uuid4().hex,
        deadline,
        identity,
        identity.activation_id,
        "arm",
        {"workload": "generate", "input": {"prompt": PROMPT}},
    )
    armed = await rpc("arm", command.wire())
    if any(
        row
        != {"rank": rank, "request_id": command.operation_id, "external_id": external_id(command)}
        for rank, row in armed.items()
    ):
        raise BoxError("in_doubt", "qualification workers did not arm the same request")
    frontend = Frontend(engine, params, identity, (), aclgraph=True)
    output = await frontend.complete_request(external_id(command), PROMPT)
    end = replace(command, phase="observe")
    finished = await rpc("finish", end.wire(), output)
    for rank, row in finished.items():
        if row.get("output") != output:
            raise BoxError("in_doubt", "qualification worker proved a different output")
        if selection.force_eager:
            if row.get("rejected") != "in_doubt" or row["graph"].get("forced") is not True:
                raise BoxError("in_doubt", "rank did not report rejection of forced eager")
        else:
            validate_replay(end, row, startup[rank]["graph"])
            witness = row["witnesses"][MOE_WITNESS]
            if any(witness.get(key) != value for key, value in startup[rank]["binding"].items()):
                raise BoxError("in_doubt", "cold replay changed the enrolled forward binding")
    return {
        "identity": asdict(identity),
        "startup": list(startup.values()),
        "output": output,
        "ranks": list(finished.values()),
    }
