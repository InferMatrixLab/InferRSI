"""Qualify HY4 ACLGraph on one exclusive TP8/EP lease using serial owned engine launches."""

import argparse
import asyncio
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import monotonic
from uuid import uuid4

from ascend_eager_attestation import load_inputs, verify_mounted_inputs

from inferrsi.box.group_protocol import CompoundPatch, ScopedPatch
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import (
    MAX_MESSAGE_BYTES,
    Identity,
    decode,
    encode,
    fields,
    identifier,
    source_hash,
)
from inferrsi.box.repos.vllm_ascend.aclgraph_group import validate_inventory
from inferrsi.box.repos.vllm_ascend.aclgraph_hot_qualification import (
    CAPTURE_BOUNDARY,
    FAULT_RANK,
    FAULTS,
    HOT_LAUNCH,
    INCOMPLETE_RECEIPTS,
    MISSING_RANK,
    RESOURCES,
    UNDO_CAPTURE,
    HotQualification,
)
from inferrsi.box.repos.vllm_ascend.aclgraph_profile import (
    BUCKET,
    DEVICE,
    MOE_MODULE,
    MOE_TARGET,
    MOE_WITNESS,
    candidate_source,
)
from inferrsi.box.repos.vllm_ascend.aclgraph_qualification import (
    ABI,
    PROMPT,
    VARIANTS,
    ColdGraph,
    check_cold,
    collect_ranks,
    validate_qualification_options,
)
from inferrsi.box.repos.vllm_ascend.group_adapter import AscendGroupLab
from inferrsi.box.repos.vllm_ascend.group_profile import GroupProfile
from inferrsi.box.repos.vllm_ascend.group_runtime import start_engine
from inferrsi.harness.executor.local_process import supervised_service

NEGATIVE = "forced-eager"
HOT = "hot"
SLICE = "cold_hot_output_comparison_and_forced_eager"
MEMORY_GROWTH = ("allocated_bytes", "reserved_bytes", "device_used_bytes")
_CHILD = "INFERRSI_BOX_HY4_QUALIFICATION_CHILD"


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def read(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_MESSAGE_BYTES + 1)
    require(len(raw) <= MAX_MESSAGE_BYTES, "qualification document exceeds its bound")
    return raw


def manifest(path, digest):
    raw = read(path)
    require(sha256(raw).hexdigest() == digest, "qualification manifest does not match its SHA256")
    plan = decode(raw)
    fields(
        plan,
        {
            "schema_version",
            "versions",
            "engine_options",
            "sources",
            "candidate_sha256",
            "attestation_sha256",
            "prompt",
            "lease_id",
        }
        | ({"resources"} if "resources" in plan else set()),
    )
    require(plan["prompt"] == PROMPT, "qualification prompt differs from the frozen workload")
    identifier(plan["lease_id"])
    require(
        isinstance(plan["candidate_sha256"], dict)
        and set(plan["candidate_sha256"]) == set(VARIANTS),
        "qualification must pin all three source registrations",
    )
    if "resources" in plan:
        resources = plan["resources"]
        require(isinstance(resources, dict), "qualification resources must be a frozen object")
        fields(
            resources,
            {"cycles"}
            | (
                {"max_restored_growth_bytes"} if "max_restored_growth_bytes" in resources else set()
            ),
        )
        require(
            type(resources["cycles"]) is int and resources["cycles"] >= 2,
            "resource qualification needs at least two complete cycles",
        )
        if "max_restored_growth_bytes" in resources:
            limits = fields(resources["max_restored_growth_bytes"], set(MEMORY_GROWTH))
            require(
                all(type(value) is int and value >= 0 for value in limits.values()),
                "resource growth gates must be nonnegative byte counts",
            )
    return plan


def group_profile(plan, args):
    validate_qualification_options(plan["engine_options"])
    profile = GroupProfile(
        str(args.model),
        str(args.vllm_root),
        str(args.ascend_root),
        plan["versions"],
        DEVICE,
        8,
        True,
        plan["engine_options"],
        aclgraph=True,
    )
    profile.validate()
    require(profile.expected_sources() == plan["sources"], "engine source pins differ")
    parent = args.ascend_root.joinpath(*MOE_MODULE.split(".")).with_suffix(".py")
    text = parent.read_text(encoding="utf-8")
    actual = {
        variant: source_hash(text if variant == "parent" else candidate_source(text, variant))
        for variant in VARIANTS
    }
    require(actual == plan["candidate_sha256"], "candidate source registration pins differ")
    return profile


def _selection(plan, arm):
    name = "clone" if arm == NEGATIVE else arm
    return ColdGraph(name, plan["sources"], plan["candidate_sha256"][name], arm == NEGATIVE)


async def cold_worker(profile, plan, args):
    selection = _selection(plan, args.worker)
    identity = Identity(uuid4().hex, plan["lease_id"], ABI, 0, uuid4().hex)
    engine, params = start_engine(profile, identity, aclgraph_qualification=selection)
    try:
        return await check_cold(engine, params, identity, selection, monotonic() + args.timeout)
    finally:
        engine.shutdown()


def _owner_receipt(owner):
    return {key: owner[key] for key in ("pid", "process_group_id", "domain_empty", "returncode")}


def run_cold(plan, args, arm, evidence):
    output = args.output / f"{arm}.json"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--plan",
        str(args.plan),
        "--plan-sha256",
        args.plan_sha256,
        "--model",
        str(args.model),
        "--vllm-root",
        str(args.vllm_root),
        "--ascend-root",
        str(args.ascend_root),
        "--output",
        str(output),
        "--timeout",
        str(args.timeout),
        "--worker",
        arm,
    ]
    owner = None
    environment = {
        **os.environ,
        _CHILD: json.dumps([os.getpid(), args.plan_sha256, arm]),
    }
    try:
        with supervised_service(
            command,
            args.output,
            environment,
            args.output / f"owner-{arm}",
            {"kind": "box_hy4_aclgraph_qualification", "arm": arm},
        ) as (process, owner):
            require(process.wait(timeout=args.timeout) == 0, f"{arm} worker failed")
            result = json.loads(read(output))
            require(
                result["pid"] == process.pid
                and result["arm"] == arm
                and result["plan_sha256"] == args.plan_sha256,
                f"{arm} result is outside its owned process",
            )
            evidence["arms"][arm] = result["result"]
    finally:
        if owner is not None:
            evidence["cleanup"][arm] = _owner_receipt(owner)
    require(owner["domain_empty"] is True, f"{arm} process cleanup is unproven")
    require(
        evidence["arms"][arm]["identity"]["lease_id"] == plan["lease_id"],
        f"{arm} returned another device lease",
    )


def _ok(reply):
    require(reply["code"] == "ok", f"{reply['operation']} returned {reply['code']}")
    return reply["details"]


def _output(row):
    return row["output"]["token_ids"], row["output"]["text"]


def _compare(actual, cold, plan, variant):
    require(_output(actual) == _output(cold), f"{variant} output differed from its cold reference")
    cold_workers = collect_ranks(cold["startup"])
    hot_workers = _worker_rows(actual)
    for rank, row in hot_workers.items():
        expected = cold_workers[rank]
        require(
            row["graph"]["candidate"] == expected["graph"]["candidate"]
            and row["witnesses"][MOE_WITNESS]["code_hash"] == expected["binding"]["code_hash"]
            and expected["source_hash"] == plan["candidate_sha256"][variant],
            f"{variant} forward binding differs from its cold reference",
        )


@contextmanager
def owned_box(profile, plan, args, evidence, arm, selection=None):
    def launch(argv, attempt):
        environment = os.environ.copy()
        if selection is not None:
            environment[HOT_LAUNCH] = encode(
                {"schema_version": 1, "parent": os.getpid(), "selection": asdict(selection)}
            ).decode("ascii")
        return supervised_service(
            argv,
            args.output,
            environment,
            args.output / f"owner-{arm}-{attempt}",
            {"kind": "box_hy4_aclgraph_qualification", "arm": arm},
        )

    lab = AscendGroupLab(profile, plan["lease_id"], launch)
    box = None
    try:
        box = lab.box(timeout=args.timeout)
        history = {
            "identity": asdict(box.identity),
            "startup": lab.startup,
            "receipts": {},
            "checks": {},
        }
        require(
            all(
                row["identity"]["instance_id"] != box.identity.instance_id
                for row in evidence["arms"].values()
            ),
            "qualification owners reused an instance",
        )
        evidence["arms"][arm] = history
        yield lab, box, history
    finally:
        try:
            cleaned = box.close() if box is not None else lab.cleanup(monotonic() + args.timeout)
        finally:
            evidence["cleanup"][arm] = lab.cleanup_proof
        require(
            cleaned
            and lab.cleanup_proof is not None
            and lab.cleanup_proof["domain_empty"] is True
            and (
                lab.startup is None
                or lab.startup["process_group_id"] == lab.cleanup_proof["process_group_id"]
            ),
            f"{arm} graph owner cleanup is unproven",
        )


def check_box(box, plan, evidence, history, label, variant):
    source = _ok(box.source(MOE_MODULE))
    require(
        source["source_hash"] == plan["candidate_sha256"][variant],
        f"{label} did not prove the selected registration",
    )
    reply = box.check("generate", {"prompt": PROMPT})
    history["checks"][label] = reply
    observed = _ok(reply)
    require(box.accept_evidence(reply), f"{label} graph replay was not accepted")
    _compare(observed, evidence["arms"][variant], plan, variant)
    return reply


def install(box, variant, original, **options):
    identity = box.identity
    patch = PatchSpec(
        variant,
        MOE_MODULE,
        identity.instance_id,
        identity.generation,
        _ok(box.source(MOE_MODULE))["source_hash"],
        (MOE_TARGET,),
        candidate_source(original, variant),
    )
    return box.install(CompoundPatch((ScopedPatch("worker", patch),)), **options)


def run_hot(profile, plan, args, evidence):
    with owned_box(profile, plan, args, evidence, HOT) as (_, box, history):

        def check(label, variant):
            return check_box(box, plan, evidence, history, label, variant)

        original = _ok(box.source(MOE_MODULE))["source"]
        check("parent", "parent")
        check("parent-repeat", "parent")
        for variant in VARIANTS[1:]:
            history["receipts"][variant] = install(box, variant, original)
            _ok(history["receipts"][variant])
            check(variant, variant)
        for label, variant in (("restored-clone", "clone"), ("restored-parent", "parent")):
            history["receipts"][label] = box.uninstall()
            _ok(history["receipts"][label])
            check(label, variant)
        history["receipts"]["reset-state"] = box.reset("state")
        _ok(history["receipts"]["reset-state"])
        check("reset-parent", "parent")


def _worker_rows(details):
    return collect_ranks(
        [
            {**row, "rank": int(key.removeprefix("worker-"))}
            for key, row in details["participants"].items()
            if key.startswith("worker-")
        ]
    )


def _startup_workers(history):
    return collect_ranks(
        [member["proof"] for member in history["startup"]["members"] if member["role"] == "worker"]
    )


def _verify_capture_change(current, previous, candidate):
    require(
        current["bucket"] == BUCKET
        and current["candidate"] == candidate
        and current["generation"] == previous["generation"] + 1
        and isinstance(current["pool"], list)
        and len(current["pool"]) == 2
        and all(type(item) is int and item >= 0 for item in current["pool"])
        and current["pool"] != previous["pool"],
        "receipt does not show a new target capture",
    )


def _verify_fault_trace(history, selection, prior, fault):
    startup = history["startup"]
    expected = {
        "arm": selection.arm,
        "plan_sha256": selection.plan_sha256,
        "operation": FAULTS[selection.arm],
        "operation_id": selection.operation_id,
        "transaction_id": fault["transaction_id"],
        "expected": prior["identity"],
        "phase": "apply",
        "process_group_id": startup["process_group_id"],
    }
    rank_key = f"worker-{FAULT_RANK}"
    processes = {row["participant"]: row["proof"]["process"] for row in startup["members"]}
    core = history["trace"]["core"]
    require(
        all(core[key] == value for key, value in expected.items())
        and core["process"] == processes["core"]
        and identifier(core["activation_id"]) != prior["identity"]["activation_id"],
        "Core recorded a capture outside the fault transaction",
    )
    candidate = None if selection.arm == UNDO_CAPTURE else "clone"
    previous = _worker_rows(prior["details"])
    missing = selection.arm == MISSING_RANK
    ranks = core["details"]["ranks"]
    require(
        set(ranks) == {f"worker-{rank}" for rank in previous}
        and core["details"]["withheld"] == (rank_key if missing else None),
        "fault trace does not cover the enrolled rank set",
    )
    for rank, before in previous.items():
        row = ranks[f"worker-{rank}"]
        if rank == FAULT_RANK and not missing:
            require(
                row == {"code": "in_doubt", "reason": "ACLGraph capture failed"},
                "fault rank did not return the native capture rejection",
            )
            continue
        require(row["code"] == "ok", "an unrelated rank failed the native capture")
        graph = validate_inventory(row["graph"])
        _verify_capture_change(graph, before["graph"], candidate)
        require(graph["graph_id"] != before["graph"]["graph_id"], "fault capture reused a graph")
    if missing:
        collector = history["trace"]["collector"]
        details = collector["details"]
        require(
            all(collector[key] == value for key, value in expected.items())
            and collector["activation_id"] == core["activation_id"]
            and collector["process"] == core["process"]
            and details["action"] == "capture"
            and details["code"] == "in_doubt"
            and details["reason"] == INCOMPLETE_RECEIPTS
            and details["received"] == sorted(ranks.keys() - {rank_key})
            and type(details["observed_monotonic"]) is float
            and 0 < details["observed_monotonic"] < fault["deadline"],
            "Core did not prove the capture receipt collector rejected the omitted rank",
        )
    else:
        rank = history["trace"]["rank"]
        capture = rank["details"]
        require(
            all(rank[key] == value for key, value in expected.items())
            and rank["activation_id"] == core["activation_id"]
            and rank["process"] == processes[rank_key]
            and capture["rank"] == FAULT_RANK
            and capture["boundary"] == CAPTURE_BOUNDARY
            and capture["capture_visits"] == 1
            and capture["capture_candidate_launches"] == int(candidate is not None),
            "rank did not record the synchronized native capture failure boundary",
        )
        _verify_capture_change(capture, previous[FAULT_RANK]["graph"], candidate)


def run_fault(profile, plan, args, evidence, arm):
    trace = args.output / f"trace-{arm}"
    trace.mkdir(mode=0o700)
    selection = HotQualification(arm, plan["lease_id"], args.plan_sha256, uuid4().hex, str(trace))
    try:
        with owned_box(profile, plan, args, evidence, arm, selection) as (lab, box, history):
            original = _ok(box.source(MOE_MODULE))["source"]
            prior = check_box(box, plan, evidence, history, "parent", "parent")
            if arm == UNDO_CAPTURE:
                history["receipts"]["clone"] = install(box, "clone", original)
                _ok(history["receipts"]["clone"])
                prior = check_box(box, plan, evidence, history, "clone", "clone")
                fault = box.uninstall(operation_id=selection.operation_id)
            else:
                fault = install(box, "clone", original, operation_id=selection.operation_id)
            history["receipts"]["fault"] = fault
            require(
                fault["code"] == fault["phase"] == "in_doubt"
                and fault["operation"] == FAULTS[arm]
                and fault["operation_id"] == selection.operation_id
                and fault["requested"] == fault["identity"] == prior["identity"]
                and fault["details"]["old_domain_empty"] is True
                and fault["details"]["cleanup_required"] is False
                and box.isolated
                and not box.accept_evidence(prior)
                and lab.cleanup_proof is not None
                and lab.cleanup_proof["domain_empty"] is True,
                f"{arm} did not isolate and clean up the old activation",
            )
            denied = box.check("generate", {"prompt": PROMPT})
            history["receipts"]["after-fault"] = denied
            require(
                denied["code"] == "in_doubt"
                and denied["details"]["reason"] == "group admission is closed"
                and denied["identity"] == prior["identity"],
                f"{arm} admitted a request after the failed activation",
            )
    finally:
        if arm in evidence["arms"]:
            evidence["arms"][arm]["trace"] = {
                path.stem: decode(read(path)) for path in sorted(trace.glob("*.json"))
            }
    required_trace = {"core", "collector"} if arm == MISSING_RANK else {"core", "rank"}
    require(set(history["trace"]) == required_trace, f"{arm} lacks its correlated capture evidence")
    _verify_fault_trace(history, selection, prior, fault)


def _verify_memory(cell, rank):
    cell = fields(cell, {"device_index", "device_free_bytes", "device_total_bytes", *MEMORY_GROWTH})
    require(
        all(type(value) is int for value in cell.values())
        and cell["device_index"] == rank
        and 0 <= cell["allocated_bytes"] <= cell["reserved_bytes"]
        and 0 <= cell["device_free_bytes"] <= cell["device_total_bytes"]
        and cell["device_total_bytes"] > 0
        and cell["device_used_bytes"] == cell["device_total_bytes"] - cell["device_free_bytes"],
        "sample did not return valid memory counters from its enrolled rank",
    )
    return cell


def run_resources(profile, plan, args, evidence):
    resource_plan = plan["resources"]
    selection = HotQualification(RESOURCES, plan["lease_id"], args.plan_sha256)
    with owned_box(profile, plan, args, evidence, RESOURCES, selection) as (_, box, history):
        original = _ok(box.source(MOE_MODULE))["source"]
        startup = _startup_workers(history)
        previous = {rank: validate_inventory(row["aclgraph"]) for rank, row in startup.items()}
        pools = {rank: {tuple(row["pool"])} for rank, row in previous.items()}
        graph_ids = {rank: {row["graph_id"]} for rank, row in previous.items()}

        def sample(label, variant, receipt=None):
            reply = check_box(box, plan, evidence, history, label, variant)
            require(
                reply["identity"]["instance_id"] == history["identity"]["instance_id"]
                and reply["identity"]["lease_id"] == plan["lease_id"],
                "resource sample left the enrolled instance or lease",
            )
            counters = {}
            for rank, row in _worker_rows(reply["details"]).items():
                graph = validate_inventory(row["graph"])
                counters[rank] = _verify_memory(row["resources"], rank)
                if receipt is not None:
                    _verify_capture_change(
                        graph, previous[rank], None if variant == "parent" else variant
                    )
                    key = f"worker-{rank}"
                    probe = receipt["details"]["apply"][key]["details"]["aclgraph_probe"]
                    release = probe["release"]
                    require(
                        tuple(graph["pool"]) not in pools[rank]
                        and graph["graph_id"] not in graph_ids[rank]
                        and validate_inventory(probe["graph"]) == graph
                        and validate_inventory(release["retired_graph"]) == previous[rank]
                        and release["remaining_graphs"] == 0
                        and release["reserved_pool"] == graph["pool"]
                        and _verify_memory(release["resources"], rank)["device_total_bytes"]
                        == counters[rank]["device_total_bytes"],
                        "rank did not prove a clean release and a fresh graph and pool",
                    )
                    pools[rank].add(tuple(graph["pool"]))
                    graph_ids[rank].add(graph["graph_id"])
                    previous[rank] = graph
                else:
                    require(graph == previous[rank], "stable resource control changed its graph")
            return counters

        warmup = sample("parent", "parent")
        baseline = sample("parent-repeat", "parent")
        growth = history["restored_growth_bytes"] = {}
        history["resource_plan"] = resource_plan
        capacity = {rank: row["device_total_bytes"] for rank, row in baseline.items()}
        require(
            all(row["device_total_bytes"] == capacity[rank] for rank, row in warmup.items()),
            "device capacity changed during the stable parent controls",
        )
        for cycle in range(1, resource_plan["cycles"] + 1):
            candidate, restored = f"cycle-{cycle}-clone", f"cycle-{cycle}-parent"
            history["receipts"][candidate] = install(box, "clone", original)
            _ok(history["receipts"][candidate])
            installed = sample(candidate, "clone", history["receipts"][candidate])
            history["receipts"][restored] = box.uninstall()
            _ok(history["receipts"][restored])
            returned = sample(restored, "parent", history["receipts"][restored])
            require(
                all(
                    row["device_total_bytes"] == capacity[rank]
                    for snapshot in (installed, returned)
                    for rank, row in snapshot.items()
                ),
                "device capacity changed during repeated graph capture",
            )
            growth[restored] = {
                rank: {key: row[key] - baseline[rank][key] for key in MEMORY_GROWTH}
                for rank, row in returned.items()
            }
        limits = resource_plan.get("max_restored_growth_bytes")
        history["memory_gates"] = "unfrozen"
        if limits is not None:
            within_limits = all(
                row[key] <= limit
                for cycle in growth.values()
                for row in cycle.values()
                for key, limit in limits.items()
            )
            history["memory_gates"] = "within_limits" if within_limits else "exceeded"
            require(within_limits, "restored graph memory exceeded a frozen rank growth gate")


def run(args, plan, profile):
    inputs = load_inputs(args.input_attestation, plan["attestation_sha256"], sharded=True)
    image_owner = verify_mounted_inputs(inputs, args.owner_proof, args.model, sharded=True)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    evidence = {
        "plan_sha256": args.plan_sha256,
        "inputs": inputs,
        "container": image_owner,
        "lease_id": plan["lease_id"],
        "prompt": PROMPT,
        "arms": {},
        "cleanup": {},
        "coverage": {SLICE: "started", **dict.fromkeys((*FAULTS, RESOURCES), "pending")},
    }
    current = SLICE
    try:
        for arm in (*VARIANTS, NEGATIVE):
            run_cold(plan, args, arm, evidence)
        cold = evidence["arms"]
        require(
            all(_output(cold[name]) == _output(cold["parent"]) for name in (*VARIANTS, NEGATIVE)),
            "independent identities changed the frozen two-token output",
        )
        require(
            len({row["identity"]["instance_id"] for row in cold.values()}) == len(cold),
            "independent graph reference reused an instance",
        )
        run_hot(profile, plan, args, evidence)
        evidence["coverage"][SLICE] = "completed"
        if "resources" in plan:
            for current in FAULTS:
                evidence["coverage"][current] = "started"
                run_fault(profile, plan, args, evidence, current)
                evidence["coverage"][current] = "completed"
            current = RESOURCES
            evidence["coverage"][current] = "started"
            run_resources(profile, plan, args, evidence)
            evidence["coverage"][current] = "completed"
    except BaseException as exc:
        evidence["coverage"][current] = "failed"
        evidence["failure"] = type(exc).__name__
        raise
    finally:
        (args.output / "evidence.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("plan", "model", "vllm-root", "ascend-root", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--input-attestation", type=Path)
    parser.add_argument("--owner-proof", type=Path)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--worker", choices=(*VARIANTS, NEGATIVE), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if not args.worker and (args.input_attestation is None or args.owner_proof is None):
        parser.error("qualification requires verified model and container inputs")
    for name in ("plan", "model", "vllm_root", "ascend_root", "output"):
        setattr(args, name, getattr(args, name).resolve())
    plan = manifest(args.plan, args.plan_sha256)
    profile = group_profile(plan, args)
    if args.worker:
        require(
            os.environ.get(_CHILD) == json.dumps([os.getppid(), args.plan_sha256, args.worker]),
            "qualification worker is outside the attested parent",
        )
        payload = {
            "pid": os.getpid(),
            "arm": args.worker,
            "plan_sha256": args.plan_sha256,
            "result": asyncio.run(cold_worker(profile, plan, args)),
        }
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        run(args, plan, profile)


if __name__ == "__main__":
    main()
