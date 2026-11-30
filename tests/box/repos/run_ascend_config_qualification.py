"""Run the frozen admission cohort in an explicitly owned, pinned Ascend TP2 container."""

import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

from ascend_eager_attestation import load_inputs, require, verify_mounted_inputs

from inferrsi.box.repos.vllm_ascend import SCHEDULER_SETTING, ConfigProfile, SchedulerConfigPatch
from inferrsi.box.repos.vllm_ascend.admission_qualification import PROMPTS, SIZE, WORKLOAD
from inferrsi.box.repos.vllm_ascend.group_adapter import AscendGroupLab
from inferrsi.box.repos.vllm_ascend.group_profile import DISTRIBUTIONS, GroupProfile
from inferrsi.harness.executor.local_process import supervised_service


def read_plan(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "qualification plan SHA-256 differs")
    plan = json.loads(raw)
    require(
        isinstance(plan, dict)
        and set(plan)
        == {
            "device_name",
            "versions",
            "runner_slots",
            "parent_cap",
            "target_cap",
            "engine_options",
        },
        "invalid qualification plan fields",
    )
    caps = plan["parent_cap"], plan["target_cap"]
    require(
        all(type(value) is int and 0 < value < SIZE for value in caps) and caps[0] != caps[1],
        "qualification requires two distinct positive caps below the cohort size",
    )
    ConfigProfile(plan["runner_slots"], max(caps))
    require(
        isinstance(plan["versions"], dict)
        and set(plan["versions"]) == DISTRIBUTIONS
        and all(isinstance(value, str) and value for value in plan["versions"].values()),
        "qualification requires exact engine and Torch package versions",
    )
    options = plan["engine_options"]
    require(
        isinstance(options, dict)
        and set(options) <= {"max_model_len", "max_num_batched_tokens", "gpu_memory_utilization"}
        and {"max_model_len", "max_num_batched_tokens"} <= options.keys()
        and all(
            type(options[key]) is int and options[key] > 0
            for key in ("max_model_len", "max_num_batched_tokens")
        ),
        "qualification requires a fixed context and token budget",
    )
    return plan


def make_lab(args, plan, cap, arm):
    profile = GroupProfile(
        str(args.model),
        str(args.vllm_root),
        str(args.ascend_root),
        plan["versions"],
        plan["device_name"],
        2,
        False,
        plan["engine_options"],
        controlled_config=ConfigProfile(plan["runner_slots"], cap),
        qualify_admission=True,
    )

    def launch(argv, attempt):
        return supervised_service(
            argv,
            args.output,
            {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            args.output / f"{arm}-owner-{attempt}",
            {"kind": "box_ascend_config_qualification", "arm": arm},
        )

    return AscendGroupLab(profile, args.lease, launch)


@contextmanager
def session(args, plan, cap, arm, evidence):
    lab = make_lab(args, plan, cap, arm)
    box = None
    evidence[arm] = record = {}
    try:
        box = lab.box(timeout=args.timeout)
        record["startup"] = lab.startup
        yield box, record
    finally:
        clean = box.close() if box is not None else lab.cleanup(monotonic() + args.timeout)
        record["cleanup"] = lab.cleanup_proof
        require(
            clean and lab.cleanup_proof is not None and lab.cleanup_proof["domain_empty"],
            "qualification process domain was not proven empty",
        )


def observe(box, cap, record, key):
    result = record[key] = box.check(WORKLOAD)
    require(
        result["code"] == "ok"
        and box.accept_evidence(result)
        and result["details"]["peak_running"] == cap
        and result["details"]["effective_value"] == cap,
        "live cohort did not prove its effective admission cap",
    )
    return result


def completion_fields(receipt):
    """Compare actual outputs in frozen prompt order across independent request IDs."""
    return [(row["token_ids"], row["text"]) for row in receipt["details"]["outputs"]]


def qualify(args, plan, evidence):
    parent, target = plan["parent_cap"], plan["target_cap"]
    with session(args, plan, parent, "hot", evidence) as (box, hot):
        identity = box.identity
        observe(box, parent, hot, "baseline")
        hot["install"] = box.install(
            SchedulerConfigPatch("qualification-cap", SCHEDULER_SETTING, identity, parent, target)
        )
        require(hot["install"]["code"] == "ok", "configuration qualification failed to install")
        observe(box, target, hot, "candidate")
        require(not box.accept_evidence(hot["baseline"]), "prior activation proof survived install")
        hot["uninstall"] = box.uninstall("qualification-cap")
        require(hot["uninstall"]["code"] == "ok", "configuration qualification failed to reverse")
        observe(box, parent, hot, "restored")
        require(
            box.identity.instance_id == identity.instance_id
            and not box.accept_evidence(hot["candidate"])
            and len(
                {
                    hot[key]["identity"]["activation_id"]
                    for key in ("baseline", "candidate", "restored")
                }
            )
            == 3,
            "hot qualification did not retain one engine and distinct activations",
        )
    with session(args, plan, target, "cold", evidence) as (box, cold):
        observe(box, target, cold, "target")
        require(
            box.identity.instance_id != identity.instance_id, "cold launch reused the hot owner"
        )
    require(
        completion_fields(hot["baseline"]) == completion_fields(hot["restored"]),
        "restored scheduler outputs differ from baseline",
    )
    require(
        completion_fields(hot["candidate"]) == completion_fields(cold["target"]),
        "hot and independently started scheduler outputs differ",
    )
    evidence["comparison"] = {"restored_matches_baseline": True, "hot_matches_cold": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--input-attestation", type=Path, required=True)
    parser.add_argument("--attestation-sha256", required=True)
    parser.add_argument("--owner-proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for arg in ("model", "vllm-root", "ascend-root"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {"arm": "ascend_config_admission", "input_prompts": PROMPTS}
    try:
        inputs = load_inputs(args.input_attestation, args.attestation_sha256)
        evidence["owner"] = verify_mounted_inputs(inputs, args.owner_proof, args.model)
        evidence["model_revision"] = inputs["model_revision"]
        plan = read_plan(args.plan, args.plan_sha256)
        evidence["plan"] = {"sha256": args.plan_sha256, **plan}
        qualify(args, plan, evidence)
    except BaseException as exc:
        evidence["failure"] = type(exc).__name__
        raise
    finally:
        (args.output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
