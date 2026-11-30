"""Qualify native image encoder reset and rebuild on a privately owned dense Ascend TP2 group."""

import argparse
import json
import os
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import monotonic

from ascend_eager_attestation import load_inputs, require, verify_mounted_inputs

from inferrsi.box.group_protocol import GROUP_SCHEMA_VERSION, GroupCommand, Member, collect
from inferrsi.box.protocol import decode, identifier
from inferrsi.box.repos.vllm_ascend import ConfigProfile
from inferrsi.box.repos.vllm_ascend.encoder_qualification import (
    ENGINE_OPTIONS,
    WORKLOAD,
    EncoderQualification,
)
from inferrsi.box.repos.vllm_ascend.group_adapter import AscendGroupLab
from inferrsi.box.repos.vllm_ascend.group_profile import DISTRIBUTIONS, GroupProfile
from inferrsi.harness.executor.local_process import supervised_service

PARTICIPANTS = {"core", "worker-0", "worker-1"}


def read_plan(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "qualification plan SHA-256 differs")
    plan = json.loads(raw)
    require(
        isinstance(plan, dict)
        and set(plan)
        == {
            "device_name",
            "versions",
            "runner_slots",
            "active_cap",
            "encoder_capacity",
            "engine_options",
            "sources",
            "lease_id",
            "attestation_sha256",
            "sharded_model",
            "prompt",
            "image_sha256",
            "timeout",
        },
        "invalid encoder qualification plan fields",
    )
    identifier(plan["lease_id"])
    require(
        type(plan["timeout"]) in (int, float) and isfinite(plan["timeout"]) and plan["timeout"] > 0,
        "qualification requires a finite positive operation budget",
    )
    require(type(plan["sharded_model"]) is bool, "invalid model storage layout")
    require(
        type(plan["encoder_capacity"]) is int,
        "qualification requires an independently frozen encoder capacity",
    )
    ConfigProfile(plan["runner_slots"], plan["active_cap"], plan["encoder_capacity"])
    require(
        isinstance(plan["versions"], dict)
        and set(plan["versions"]) == DISTRIBUTIONS
        and all(isinstance(value, str) and value for value in plan["versions"].values()),
        "qualification requires exact engine and Torch package versions",
    )
    opts = plan["engine_options"]
    require(
        isinstance(opts, dict)
        and opts.keys() <= ENGINE_OPTIONS
        and all(
            type(opts.get(key)) is int and opts[key] > 0
            for key in ("max_model_len", "max_num_batched_tokens")
        ),
        "qualification requires frozen context and token budgets",
    )
    if "gpu_memory_utilization" in opts:
        budget = opts["gpu_memory_utilization"]
        require(
            type(budget) in (int, float) and 0 < budget <= 1,
            "qualification GPU memory fraction must be in (0, 1]",
        )
    limits = opts.get("limit_mm_per_prompt")
    require(
        isinstance(limits, dict)
        and type(limits.get("image")) is int
        and limits["image"] == 1
        and all(
            type(value) is int and value == 0 for name, value in limits.items() if name != "image"
        ),
        "qualification permits one image and no additional media inputs",
    )
    return plan


def withhold_rank_apply(command, startup_members, rows, evidence):
    if (
        command.operation == "reset_state"
        and command.payload == {"scope": "encoder_cache"}
        and command.phase == "apply"
    ):
        members = {row["participant"]: Member.parse(row) for row in startup_members}
        verified = collect(command, members, rows)
        verify_clear(verified)
        evidence.update(
            withheld=verified["worker-1"],
            delivered=sorted(verified.keys() - {"worker-1"}),
        )
        return [
            row
            for row in rows
            if decode(row, schema_version=GROUP_SCHEMA_VERSION)["member"]["participant"]
            != "worker-1"
        ]
    return rows


class MissingRankLab(AscendGroupLab):
    """Drop rank 1's real apply receipt at the controller evidence boundary."""

    def __init__(self, profile, lease, launch, fault_evidence):
        super().__init__(profile, lease, launch)
        self.fault_evidence = fault_evidence

    def exchange(self, data, deadline, cancellation):
        rows = super().exchange(data, deadline, cancellation)
        return withhold_rank_apply(
            GroupCommand.parse(data), self.startup["members"], rows, self.fault_evidence
        )

    def resume(self, command, cancellation):
        self.fault_evidence["resume_attempted"] = True
        return super().resume(command, cancellation)


def make_lab(args, profile, plan, arm, evidence):
    def launch(argv, attempt):
        return supervised_service(
            argv,
            args.output,
            {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            args.output / f"{arm}-owner-{attempt}",
            {"kind": WORKLOAD, "arm": arm},
        )

    if arm == "missing_rank":
        evidence["fault_injection"] = fault = {"resume_attempted": False}
        return MissingRankLab(profile, plan["lease_id"], launch, fault)
    return AscendGroupLab(profile, plan["lease_id"], launch)


@contextmanager
def session(args, profile, plan, arm, evidence):
    evidence[arm] = record = {}
    lab = make_lab(args, profile, plan, arm, record)
    box = None
    try:
        box = lab.box(timeout=plan["timeout"])
        record["startup"] = lab.startup
        yield box, record
    finally:
        clean = box.close() if box is not None else lab.cleanup(monotonic() + plan["timeout"])
        record["cleanup"] = lab.cleanup_proof
        require(
            clean and lab.cleanup_proof is not None and lab.cleanup_proof["domain_empty"],
            "encoder qualification process domain was not proven empty",
        )


def observe(box, record, key):
    result = record[key] = box.check(WORKLOAD)
    require(
        result["code"] == "ok" and box.accept_evidence(result),
        "image generation did not prove scheduled and freshly cached output on every owner",
    )
    return result


def verify_clear(rows):
    require(set(rows) == PARTICIPANTS, "encoder reset proof lacks an enrolled owner")
    for row in rows.values():
        require(row["code"] == "ok", "an encoder owner did not clear its cache")
        view = row["details"]["controlled_config"]
        require(
            view["request_count"] == 0
            and view["encoder_cache"]["entries"]
            == view["encoder_cache"]["request_references"]
            == 0,
            "an encoder owner did not prove its cache empty and drained",
        )


def output_key(observation):
    details = observation["details"]
    result = details["output"]
    return details["image_feature"], result["token_ids"], result["text"]


def qualify(args, profile, plan, evidence):
    with session(args, profile, plan, "hot", evidence) as (box, hot):
        before = box.identity
        baseline = observe(box, hot, "populated")
        reset = hot["reset"] = box.reset("encoder_cache")
        require(
            reset["code"] == "ok" and not box.accept_evidence(baseline),
            "encoder reset did not commit a fresh activation",
        )
        verify_clear(reset["details"]["apply"])
        verify_clear(reset["details"]["participants"])
        require(
            box.identity.instance_id == before.instance_id
            and box.identity.generation == before.generation + 1
            and reset["details"]["controlled_config"]["effective_value"] == plan["active_cap"],
            "encoder reset changed the owner or scheduler cap",
        )
        rebuilt = observe(box, hot, "rebuilt")
        require(
            baseline["details"]["output"]["internal_id"]
            != rebuilt["details"]["output"]["internal_id"],
            "rebuilt image output did not use a fresh request",
        )
    with session(args, profile, plan, "cold", evidence) as (box, cold):
        reference = observe(box, cold, "reference")
        require(
            box.identity.instance_id != before.instance_id and box.identity.generation == 0,
            "cold image request did not start in a distinct engine",
        )
    require(
        output_key(rebuilt) == output_key(reference) == output_key(baseline),
        "fresh image encoder outputs did not reproduce the independent cold tokens and text",
    )
    evidence["comparison"] = {
        "same_image_feature": True,
        "exact_token_ids": True,
        "exact_text": True,
    }
    with session(args, profile, plan, "missing_rank", evidence) as (box, negative):
        seed = observe(box, negative, "populated")
        reset = negative["reset"] = box.reset("encoder_cache")
        retry = negative["blocked_check"] = box.check(WORKLOAD)
        fault = negative["fault_injection"]
        negative["diagnostics"] = box.diagnostics
        withheld = fault.get("withheld", {})
        gate = {
            "reason": "missing_phase_receipts",
            "phase": "apply",
            "operation_id": reset["operation_id"],
            "transaction_id": reset["transaction_id"],
            "missing": ("worker-1",),
        }
        require(
            gate in negative["diagnostics"]
            and withheld.get("phase") == gate["phase"]
            and withheld.get("operation_id") == gate["operation_id"]
            and withheld.get("transaction_id") == gate["transaction_id"]
            and withheld.get("member", {}).get("participant") == "worker-1"
            and fault.get("delivered") == ["core", "worker-0"]
            and not fault["resume_attempted"]
            and box.isolated
            and reset["code"] == retry["code"] == "in_doubt"
            and reset["identity"] == retry["identity"] == seed["identity"]
            and not box.accept_evidence(seed),
            "controller did not prove isolation from worker-1's missing apply receipt",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "plan",
        "input-attestation",
        "owner-proof",
        "output",
        "image",
        "model",
        "vllm-root",
        "ascend-root",
    ):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {"arm": WORKLOAD, "plan_sha256": args.plan_sha256}
    try:
        plan = read_plan(args.plan, args.plan_sha256)
        image = EncoderQualification(
            str(args.image.absolute()), plan["image_sha256"], plan["prompt"]
        )
        image.image_bytes()
        profile = GroupProfile(
            str(args.model),
            str(args.vllm_root),
            str(args.ascend_root),
            plan["versions"],
            plan["device_name"],
            2,
            False,
            plan["engine_options"],
            controlled_config=ConfigProfile(
                plan["runner_slots"], plan["active_cap"], plan["encoder_capacity"]
            ),
            qualify_encoder=image,
        )
        profile.validate()
        require(profile.expected_sources() == plan["sources"], "engine source pins differ")
        inputs = load_inputs(
            args.input_attestation, plan["attestation_sha256"], sharded=plan["sharded_model"]
        )
        evidence["owner"] = verify_mounted_inputs(
            inputs, args.owner_proof, args.model, sharded=plan["sharded_model"]
        )
        evidence["model_revision"] = inputs["model_revision"]
        evidence["plan"] = {key: value for key, value in plan.items() if key != "prompt"}
        evidence["prompt_sha256"] = sha256(plan["prompt"].encode("utf-8")).hexdigest()
        qualify(args, profile, plan, evidence)
    except BaseException as exc:
        evidence["failure"] = type(exc).__name__
        raise
    finally:
        (args.output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
