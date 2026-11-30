"""Qualify HY4 ACLGraph on one exclusive TP8/EP lease using serial owned engine launches."""

import argparse
import asyncio
import json
import os
import sys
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
    fields,
    identifier,
    source_hash,
)
from inferrsi.box.repos.vllm_ascend.aclgraph_profile import (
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
_PENDING = (
    "missing_rank_fault",
    "candidate_create_fault",
    "undo_create_fault",
    "repeated_memory_pool_bucket_sampling",
)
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
    plan = fields(
        decode(raw),
        {
            "schema_version",
            "versions",
            "engine_options",
            "sources",
            "candidate_sha256",
            "attestation_sha256",
            "prompt",
            "lease_id",
        },
    )
    require(plan["prompt"] == PROMPT, "qualification prompt differs from the frozen workload")
    identifier(plan["lease_id"])
    require(
        isinstance(plan["candidate_sha256"], dict)
        and set(plan["candidate_sha256"]) == set(VARIANTS),
        "qualification must pin all three source registrations",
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
    hot_workers = collect_ranks(
        [
            {"rank": int(key.removeprefix("worker-")), **row}
            for key, row in actual["participants"].items()
            if key.startswith("worker-")
        ]
    )
    for rank, row in hot_workers.items():
        expected = cold_workers[rank]
        require(
            row["graph"]["candidate"] == expected["graph"]["candidate"]
            and row["witnesses"][MOE_WITNESS]["code_hash"] == expected["binding"]["code_hash"]
            and expected["source_hash"] == plan["candidate_sha256"][variant],
            f"{variant} forward binding differs from its cold reference",
        )


def run_hot(profile, plan, args, evidence):
    def launch(argv, attempt):
        return supervised_service(
            argv,
            args.output,
            os.environ.copy(),
            args.output / f"owner-hot-{attempt}",
            {"kind": "box_hy4_aclgraph_qualification", "arm": HOT},
        )

    lab = AscendGroupLab(profile, plan["lease_id"], launch)
    box = None
    try:
        box = lab.box(timeout=args.timeout)
        active = {}

        def check(label, variant):
            source = _ok(box.source(MOE_MODULE))
            require(
                source["source_hash"] == plan["candidate_sha256"][variant],
                f"{label} did not prove the selected registration",
            )
            reply = box.check("generate", {"prompt": PROMPT})
            observed = _ok(reply)
            require(box.accept_evidence(reply), f"{label} graph replay was not accepted")
            require(
                reply["identity"]["instance_id"]
                != evidence["arms"][variant]["identity"]["instance_id"],
                f"{label} used the independent reference instance",
            )
            _compare(observed, evidence["arms"][variant], plan, variant)
            active[label] = reply

        def install(variant, original):
            base = _ok(box.source(MOE_MODULE))["source_hash"]
            identity = box.identity
            patch = PatchSpec(
                variant,
                MOE_MODULE,
                identity.instance_id,
                identity.generation,
                base,
                (MOE_TARGET,),
                candidate_source(original, variant),
            )
            return box.install(CompoundPatch((ScopedPatch("worker", patch),)))

        history = {
            "identity": asdict(box.identity),
            "startup": lab.startup,
            "receipts": {},
            "checks": active,
        }
        evidence["arms"][HOT] = history
        original = _ok(box.source(MOE_MODULE))["source"]
        check("parent", "parent")
        check("parent-repeat", "parent")
        for variant in VARIANTS[1:]:
            history["receipts"][variant] = install(variant, original)
            _ok(history["receipts"][variant])
            check(variant, variant)
        for label, variant in (("restored-clone", "clone"), ("restored-parent", "parent")):
            history["receipts"][label] = box.uninstall()
            _ok(history["receipts"][label])
            check(label, variant)
        history["receipts"]["reset-state"] = box.reset("state")
        _ok(history["receipts"]["reset-state"])
        check("reset-parent", "parent")
    finally:
        try:
            cleaned = box.close() if box is not None else lab.cleanup(monotonic() + args.timeout)
        finally:
            evidence["cleanup"][HOT] = lab.cleanup_proof
        require(
            cleaned and lab.cleanup_proof is not None and lab.cleanup_proof["domain_empty"],
            "hot graph owner cleanup is unproven",
        )


def run(args, plan, profile):
    inputs = load_inputs(args.input_attestation, plan["attestation_sha256"], sharded=True)
    image_owner = verify_mounted_inputs(inputs, args.owner_proof, args.model, sharded=True)
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "plan_sha256": args.plan_sha256,
        "inputs": inputs,
        "container": image_owner,
        "lease_id": plan["lease_id"],
        "prompt": PROMPT,
        "arms": {},
        "cleanup": {},
        "coverage": {SLICE: "started", **dict.fromkeys(_PENDING, "pending")},
    }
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
    except BaseException as exc:
        evidence["coverage"][SLICE] = "failed"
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
