"""Run the real #876 Harness lifecycle after the independently qualified eager profile."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from ascend_eager_attestation import (
    load_inputs,
    reject_model_redirect,
    require,
    verify_mounted_inputs,
)
from ascend_eager_harness_protocol import (
    RUNNER_MODULE,
    RUNNER_SOURCE,
    TARGET,
    WITNESS,
    native_bytes,
)
from run_ascend_eager import PROMPT

from inferrsi.apps.workflows.session import run
from inferrsi.box.protocol import SCHEMA_VERSION, identifier, source_hash
from inferrsi.box.repos.vllm_ascend.config import DEFAULT_DISTRIBUTIONS
from inferrsi.harness.executor import service_revision, validate_service_settings
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.executor.serving.box_search import (
    BoxSearchProfile,
    conditions_digest,
    protocol_digest,
)
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    FinalizeSession,
    ScreenServiceCandidates,
    SessionStatus,
    StartProjectSession,
)
from inferrsi.harness.records import service_io
from inferrsi.harness.records.atomic_json import atomic_write_json

PROOFS = (
    "hot", "cold-parent", "cold-equivalent", "cold-zeroed", "fault-recovery", "graph-refusal",
)
PROOF_CANDIDATES = {"parent": "parent", "equivalent": "equivalent", "zeroed": "candidate"}
CANDIDATES = ("equivalent", "zeroed")
STAGES = ("precheck", "service", "ready", "warmup", "measure", "quality", "stop")


def frozen_json(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "frozen qualification document SHA-256 differs")
    return json.loads(raw)


def output(receipt):
    value = receipt["details"]["output"]
    return {"token_ids": value["token_ids"], "text": value["text"]}


def qualified_inputs(directory, pins, inputs, lease):
    require(set(pins) == set(PROOFS), "qualification requires all six eager proof runs")
    arms = {name: frozen_json(directory / name / "evidence.json", pins[name]) for name in PROOFS}
    hot = arms["hot"]
    versions = hot["versions"]
    require(
        set(versions) == set(DEFAULT_DISTRIBUTIONS)
        and all(isinstance(value, str) and value for value in versions.values()),
        "eager qualification package versions are incomplete",
    )
    owners = set()
    for name, arm in arms.items():
        require(
            arm["arm"] == ("cold" if name.startswith("cold-") else name)
            and "failure" not in arm
            and arm["final_cleanup"]["domain_empty"] is True
            and arm["inputs"] == inputs
            and arm["versions"] == versions
            and arm["lease_id"] == lease
            and arm["prompt"] == PROMPT and arm["max_tokens"] == hot["max_tokens"],
            "eager proof has mismatched inputs, lease or incomplete cleanup",
        )
        owner = arm["owner"]["container_id"]
        require(owner not in owners, "eager proof reused a container")
        owners.add(owner)

    hashes = {
        "parent": hot["parent_source_hashes"][RUNNER_MODULE],
        "equivalent": hot["candidate_sources"]["sample_equivalent"],
        "zeroed": hot["candidate_sources"]["sample_visible"],
    }
    require(
        len(set(hashes.values())) == 3
        and type(hot["max_tokens"]) is int and hot["max_tokens"] > 0
        and all(
            hot[name]["code"] == "ok"
            for name in (
                "install_sample_equivalent",
                "install_sample_visible",
                "uninstall_secondary",
                "uninstall_primary_all",
                "reset_state",
            )
        ),
        "eager hot qualification did not prove two candidates and restoration",
    )
    expected = {}
    instances = {hot["startup"]["worker"]["identity"]["instance_id"]}
    for name, digest in hashes.items():
        cold = arms[f"cold-{name}"]
        checked = PROOF_CANDIDATES[name]
        hot_check = hot["checks"][checked]
        cold_check = cold["checks"][checked]
        require(
            cold["compared_candidate"] == checked and cold["compared_source_hash"] == digest
            and output(cold_check) == output(hot_check)
            and len(output(cold_check)["token_ids"]) == hot["max_tokens"],
            "eager hot and cold outputs are not from the same candidate source",
        )
        instance = cold["startup"]["worker"]["identity"]["instance_id"]
        require(instance not in instances, "eager cold proof reused a live instance")
        instances.add(instance)
        for check in (hot_check, cold_check):
            details = check["details"]
            require(
                check["code"] == "ok"
                and details["completed"] is True
                and details["source_hashes"][RUNNER_MODULE] == digest
                and details["witnesses"][WITNESS]["hit"] is True
                and check["identity"]["lease_id"] == lease,
                "eager request lacks the registered sampler and lease proof",
            )
        expected[name] = output(cold_check)
    fault = arms["fault-recovery"]
    graph = arms["graph-refusal"]
    require(
        expected["parent"] == expected["equivalent"]
        and expected["parent"]["token_ids"] != expected["zeroed"]["token_ids"]
        and output(hot["checks"]["restored"]) == expected["parent"]
        and fault["recoverable_stale_base"]["code"] == "base_mismatch"
        and fault["expired"]["code"] == "in_doubt"
        and fault["old_cleanup"]["domain_empty"] is True
        and fault["respawn"]["code"] == "ok"
        and any(
            row["reason"] == "late_receipt" and row.get("phase") == "committed"
            for row in fault["diagnostics"]
        )
        and graph["refused"]["code"] == "restart_required"
        and "graph or compilation path" in graph["refused"]["reason"],
        "eager proof lacks changed output, restored parent or required stops",
    )
    return hot, hashes, expected, owners


def git(root, *args):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(root), *args],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def qualified_revisions(args, plan, hashes):
    require(
        git(args.vllm_root, "rev-parse", "HEAD") == plan["vllm_revision"]
        and not git(args.vllm_root, "status", "--porcelain", "--untracked-files=no"),
        "loaded vLLM source is outside the frozen eager pair",
    )
    paths = {"parent": args.parent, "equivalent": args.equivalent, "zeroed": args.zeroed}
    revisions = {name: service_revision(path, ["vllm_ascend"]) for name, path in paths.items()}
    parent = revisions["parent"]
    require(
        parent == plan["ascend_revision"]
        and git(args.native_root, "rev-parse", "HEAD") == parent
        and not git(args.native_root, "status", "--porcelain", "--untracked-files=no")
        and len(set(revisions.values())) == 3,
        "candidate checkouts do not descend from the frozen eager inputs",
    )
    for name, checkout in paths.items():
        require(
            source_hash((checkout / RUNNER_SOURCE).read_text(encoding="utf-8")) == hashes[name],
            "candidate checkout does not contain the #866 source artifact",
        )
        if name != "parent":
            require(
                git(checkout, "rev-parse", "HEAD^") == parent
                and git(checkout, "diff", "--name-only", parent, revisions[name])
                == RUNNER_SOURCE.as_posix(),
                "candidate changed paths outside the qualified sampler",
            )
    return revisions


def check_native_inventory(native_root, parent, registered):
    package = native_root / "vllm_ascend"
    extensions = list(package.glob("vllm_ascend_C.*.so"))
    opp_root = package / "_cann_ops_custom"
    opp = list(opp_root.rglob("*"))
    opp_files = [path for path in opp if path != opp_root / ".gitkeep" and path.is_file()]
    require(
        len(extensions) == 1
        and opp_files
        and not opp_root.is_symlink()
        and not any(path.is_symlink() for path in opp),
        "the pinned image must provide its native extension and complete direct OPP files",
    )
    files = [
        package / "_build_info.py",
        package / "libengram_hixl.so",
        *extensions,
        *opp_files,
    ]
    paths = {file.relative_to(native_root).as_posix() for file in files}
    require(paths == registered.keys(), "native package inventory differs from the frozen file set")
    for file in files:
        name = file.relative_to(native_root).as_posix()
        entry = registered[name]
        require(
            isinstance(entry, dict)
            and set(entry) == {"size", "sha256"}
            and type(entry["size"]) is int
            and entry["size"] > 0
            and not (parent / name).exists(),
            "native package artifact cannot replace a retained file",
        )
        native_bytes(file, entry)


def freeze_protocol(args, plan, settings, hot, expected):
    commands = {
        phase: [
            "{python}",
            "{protocol}/service.py",
            phase,
            "{candidate}",
            "{service_receipt}",
            "{result}",
        ]
        for phase in STAGES
    }
    require(
        "reference_guard" in settings
        and "short_check" not in settings["reference_guard"]
        and "box_search_profile" not in settings
        and "staged_evaluation" not in settings
        and "screening" not in settings
        and settings.get("commands", commands) == commands
        and len(settings["scenarios"]) == len(settings["objectives"]) == 1,
        "qualification uses one unstaged latency and exact-output protocol",
    )
    settings["commands"] = commands
    validate_service_settings(settings, new_campaign=True)
    objective, scenario, quality = (
        settings["objectives"][0],
        settings["scenarios"][0],
        settings["quality"],
    )
    require(
        objective["key"] == "latency_ms"
        and objective["unit"] == "ms"
        and objective["direction"] == "minimize"
        and scenario["required_successes"] == scenario["requests"]
        and quality["key"] == "exact"
        and quality["mode"] == "absolute"
        and quality["direction"] == "maximize"
        and quality["threshold"] == 1
        and "reference_path" not in quality
        and settings["conditions"]["model"] == hot["inputs"]["model_revision"]
        and settings["conditions"]["effective_config"] == {"lease_id": plan["lease_id"]}
        and all(
            settings["sampling"][role]["warmups"] > 0 for role in ("baseline", "candidate", "final")
        ),
        "settings differ from the frozen lease, model, latency or exact output scope",
    )
    check_native_inventory(args.native_root, args.parent, plan["native_files"])
    protocol = args.output / "protocol"
    protocol.mkdir()
    shutil.copyfile(
        Path(__file__).with_name("ascend_eager_harness_protocol.py"), protocol / "service.py"
    )
    shutil.copy(Path(__file__).with_name("ascend_eager_attestation.py"), protocol)
    atomic_write_json(
        protocol / "workload.json",
        {
            "schema_version": SCHEMA_VERSION,
            "model": str(args.model),
            "vllm_root": str(args.vllm_root),
            "native_root": str(args.native_root),
            "native_files": plan["native_files"],
            "versions": hot["versions"],
            "prompt": PROMPT,
            "max_tokens": hot["max_tokens"],
            "parent_output": expected["parent"],
            "scenario": scenario,
            "objective": objective["id"],
            "quality": quality,
            "sampling": settings["sampling"],
        },
    )
    return protocol


def verify_hot(result, profile, revisions, hashes, expected, root):
    attempts = result["attempts"]
    require(
        result["source"] == "box_hot_search"
        and result["profile"] == profile.registration
        and result["cleanup_verified"] is True
        and result["status"] == "inconclusive"
        and [row["revision"] for row in attempts]
        == [revisions[name] for name in ("parent", *CANDIDATES, "equivalent")],
        "managed qualification did not retain the expected one-service batch",
    )
    activations, requests, owners = set(), set(), set()
    for row, name in zip(attempts, ("parent", *CANDIDATES, "equivalent"), strict=True):
        execution = row["execution"]
        box = execution["box"]
        active = box["activation"]
        bindings = active["identity"]
        require(
            execution["cleanup_verified"] is True
            and execution["binding"]["service_id"] == result["service_id"]
            and execution["assessment"]["eligible"] is False
            and active["revision"] == revisions[name]
            and active["loaded_revision"] == revisions["parent"]
            and active["artifact_id"] == "sha256:" + hashes[name]
            and bindings["instance_id"] == result["instance_id"]
            and bindings["lease_id"] == result["lease_id"]
            and bindings["activation_id"] not in activations,
            "a hot attempt changed its service, lease or activation binding",
        )
        activations.add(bindings["activation_id"])
        for step in execution["steps"]:
            if step["id"] == "ready":
                owners.add(step["result"]["owner_pid"])
            if audit := step.get("box_request_audit"):
                for request in audit["requests"]:
                    request_id = request["request_id"]
                    require(
                        request_id not in requests
                        and request
                        == {**active, "request_id": request_id, "stage_id": audit["stage_id"]},
                        "a real request escaped its active managed stage",
                    )
                    requests.add(request_id)
        if row is not attempts[-1]:
            measured = [step for step in execution["steps"] if step["id"].startswith("measure-")]
            require(
                box["parent_restored"] is True
                and box["source_after"]["details"]["patch_stack"] == []
                and box["source_after"]["details"]["source_hash"] == hashes["parent"]
                and measured
                and all(
                    step.get("box_request_audit", {}).get("requests")
                    and step["result"]["outputs"]
                    == [expected[name]] * len(step["box_request_audit"]["requests"])
                    for step in measured
                ),
                "hot generation or restoration differs from its independent eager reference",
            )
    stale = attempts[-1]["execution"]
    measured = next(
        step
        for step in stale["steps"]
        if step["id"].startswith("measure-") and "box_request_audit" in step
    )
    first = next(
        step["result"] for step in attempts[1]["execution"]["steps"] if step["id"] == measured["id"]
    )
    stale_path = root / attempts[-1]["path"] / "execution" / measured["id"] / "result.json"
    claimed = service_io.read(stale_path)
    observed = measured["box_request_audit"]["requests"]
    require(
        len(owners) == 1
        and claimed["box_requests"] == first["box_requests"] != observed
        and claimed["outputs"] == [expected["equivalent"]] * len(observed)
        and stale["assessment"]["verdict"] == "INCONCLUSIVE"
        and "stale or incompatible Box request evidence" in stale["assessment"]["reason"]
        and stale["measurements"] is None
        and stale["box"]["activation"]["artifact_id"]
        == attempts[1]["execution"]["box"]["activation"]["artifact_id"]
        and not (root / "service-search-owner.json").exists(),
        "stale sample was not refused before formal evidence",
    )
    return owners.pop()


def formal_record(root, path, expected, requests, reservation):
    (attempt,) = (root / path).glob("attempt-*")
    execution = service_io.read(attempt / "execution" / "execution.json")
    if execution["cleanup_verified"] is True:
        reservation.confirm_cleanup()
    ready = next(step["result"] for step in execution["steps"] if step["id"] == "ready")
    measured = [step for step in execution["steps"] if step["id"].startswith("measure-")]
    require(
        "box" not in execution
        and execution["cleanup_verified"] is True
        and execution["assessment"]["verdict"] in {"PASS", "FAIL"}
        and ready["loaded_revision"] == execution["binding"]["revision"]
        and ready["loaded_root"] == str((attempt / "workspace").resolve())
        and measured
        and all(step["result"]["outputs"] == [expected] * requests for step in measured),
        "formal Harness attempt did not prove independent evaluation, output and cleanup",
    )
    return execution, ready["owner_pid"]


def qualify(args, plan, settings, protocol, profile, revisions, hashes, expected, evidence):
    root = args.output / "campaign"
    config = args.output / "evaluation.json"
    settings["box_search_profile"] = profile.registration
    atomic_write_json(config, settings)
    instructions = args.output / "task.md"
    instructions.write_text(
        "Exercise the admitted single-NPU eager Harness lifecycle.\n", encoding="utf-8"
    )
    budgets = plan["budget"]
    run(
        StartProjectSession(
            session=root,
            repo=args.parent,
            include=["vllm_ascend"],
            protocol=protocol,
            instructions=instructions,
            evaluation_config=config,
            condition=settings["conditions"]["id"],
            rounds=1,
            round_mode="exact",
            python=sys.executable,
            max_minutes=budgets["max_minutes"],
            evaluation_timeout_seconds=budgets["attempt_seconds"],
            final_reserve_seconds=budgets["final_reserve_seconds"],
        ),
        project=None,
    )
    requests = settings["scenarios"][0]["requests"]
    lease = DeviceLease(args.lease_directory)

    def independent(operation, path, reference):
        with lease.guard(profile.device) as reservation:
            status = run(operation, project=None)
            execution, pid = formal_record(root, path, reference, requests, reservation)
            return status, execution, pid

    evidence["baseline"], baseline_record, baseline_pid = independent(
        BaselineSession(session=root), "baseline", expected["parent"]
    )
    evidence["baseline_execution"] = baseline_record
    require(
        baseline_record["assessment"]["verdict"] == "PASS", "baseline failed its declared gates"
    )
    diagnosis = args.output / "baseline-summary.json"
    atomic_write_json(diagnosis, baseline_record["measurements"])
    run(
        DiagnoseSession(
            session=root, bottleneck="Measured request completion latency", evidence=diagnosis
        ),
        project=None,
    )
    hot = evidence["hot"] = run(
        ScreenServiceCandidates(
            session=root, candidates=(args.equivalent, args.zeroed, args.equivalent)
        ),
        project=None,
        box_search_profiles={profile.registration: profile},
        box_search_lease=lease,
    )
    hot_pid = verify_hot(hot, profile, revisions, hashes, expected, root)
    require(
        not run(SessionStatus(session=root), project=None)["rounds"],
        "hot search created formal rounds",
    )
    evidence["round"], round_record, round_pid = independent(
        EvaluateSessionRound(
            session=root, candidate=args.equivalent, hypothesis="Equivalent eager sampler"
        ),
        "rounds/round-01",
        expected["equivalent"],
    )
    evidence["round_execution"] = round_record
    require(
        round_record["binding"]["revision"] == revisions["equivalent"],
        "formal round loaded a different artifact",
    )
    evidence["final"], final, final_pid = independent(
        FinalizeSession(session=root, reason="Independent confirmation"),
        "final",
        expected["parent"],
    )
    evidence["final_execution"] = final
    require(
        final["binding"]["revision"] in (revisions["parent"], revisions["equivalent"]),
        "formal final loaded an unqualified revision",
    )
    require(
        len(
            {
                hot["service_id"],
                baseline_record["binding"]["service_id"],
                round_record["binding"]["service_id"],
                final["binding"]["service_id"],
            }
        )
        == 4,
        "formal round or final reused a service identity",
    )
    require(
        len({baseline_pid, hot_pid, round_pid, final_pid}) == 4,
        "formal round or final reused a service process",
    )
    evidence["service_owners"] = {
        "baseline": baseline_pid,
        "hot": hot_pid,
        "round": round_pid,
        "final": final_pid,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "plan",
        "settings",
        "eager-proofs",
        "input-attestation",
        "owner-proof",
        "model",
        "vllm-root",
        "native-root",
        "parent",
        "equivalent",
        "zeroed",
        "output",
        "lease-directory",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--lease", required=True)
    args = parser.parse_args()
    for name in ("vllm_root", "native_root", "parent", "equivalent", "zeroed", "lease_directory"):
        setattr(args, name, getattr(args, name).resolve())
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {"plan_sha256": args.plan_sha256}
    try:
        reject_model_redirect()
        plan = frozen_json(args.plan, args.plan_sha256)
        require(
            set(plan)
            == {
                "settings_sha256",
                "proofs",
                "attestation_sha256",
                "lease_id",
                "device",
                "vllm_revision",
                "ascend_revision",
                "native_files",
                "budget",
            }
            and identifier(plan["lease_id"]) == identifier(args.lease),
            "qualification plan or exclusive lease differs",
        )
        settings = frozen_json(args.settings, plan["settings_sha256"])
        inputs = load_inputs(args.input_attestation, plan["attestation_sha256"])
        hot, hashes, expected, owners = qualified_inputs(
            args.eager_proofs, plan["proofs"], inputs, args.lease
        )
        evidence["owner"] = verify_mounted_inputs(inputs, args.owner_proof, args.model)
        require(
            evidence["owner"]["container_id"] not in owners,
            "Harness must use a new owned container",
        )
        revisions = evidence["revisions"] = qualified_revisions(args, plan, hashes)
        protocol = freeze_protocol(args, plan, settings, hot, expected)
        profile = BoxSearchProfile(
            id="ascend-eager-harness",
            qualification="sha256:" + args.plan_sha256,
            device=plan["device"],
            conditions_digest=conditions_digest(settings["conditions"]),
            protocol_digest=protocol_digest(protocol, settings, python=sys.executable, prefix=[]),
            module=RUNNER_MODULE,
            module_path=RUNNER_SOURCE.as_posix(),
            targets=(TARGET,),
            workload="generate",
            workload_input={"prompt": PROMPT, "observe_targets": [WITNESS]},
            reset_items=("requests", "prefix_cache"),
            warmup_requests=1,
            participant="ascend-eager",
        )
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        qualify(args, plan, settings, protocol, profile, revisions, hashes, expected, evidence)
    except BaseException as exc:
        evidence["failure"] = type(exc).__name__
        raise
    finally:
        atomic_write_json(args.output / "evidence.json", evidence)


if __name__ == "__main__":
    main()
