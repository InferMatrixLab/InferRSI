"""Run a qualification arm inside an Executor-owned single-NPU container."""

import argparse
import ast
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep

from ascend_eager_attestation import load_inputs, verify_mounted_inputs

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, source_hash
from inferrsi.box.repos.vllm_ascend import AscendEagerLab, RuntimeProfile
from inferrsi.box.repos.vllm_ascend.profile import (
    DISTRIBUTIONS,
    MISS_TARGET,
    MISS_WITNESS,
    RUNNER_MODULE,
    TARGET,
    WITNESS,
)
from inferrsi.harness.executor.local_process import supervised_service

PROMPT = "The capital of France is"


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def ok(result):
    require(result["code"] == "ok", f"{result['operation']} returned {result['code']}")
    return result["details"]


def variant(source, *, zero_sample_input):
    tree = ast.parse(source)
    (runner,) = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner"
    ]
    (sample,) = [
        node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name == "sample"
    ]
    returns = []
    for statement in ast.walk(sample):
        if isinstance(statement, ast.Return) and isinstance(statement.value, ast.Call):
            call = statement.value
            if (
                ast.unparse(call.func) == "super().sample"
                and ast.unparse(call.args[0]) == "hidden_states"
            ):
                returns.append(statement)
    (selected,) = returns
    if zero_sample_input:
        selected.value.args[0] = ast.parse("hidden_states * 0", mode="eval").body
    lines = source.splitlines(keepends=True)
    statement = " " * selected.col_offset + "result = " + ast.unparse(selected.value) + "\n"
    returned = " " * selected.col_offset + "return result\n"
    lines[selected.lineno - 1 : selected.end_lineno] = [statement, returned]
    return "".join(lines)


class LateDeliveryLab(AscendEagerLab):
    delay_reply = False

    def exchange(self, data, deadline, cancellation):
        reply = super().exchange(data, deadline, cancellation)
        if self.delay_reply:
            self.delay_reply = False
            sleep(max(0, deadline - monotonic()) + 0.03)
        return reply


def make_lab(args, *, kind=AscendEagerLab):
    profile = RuntimeProfile(args.model, args.vllm_root, args.ascend_root, dict(args.version))

    def launch(argv, attempt):
        return supervised_service(
            argv,
            args.output,
            os.environ.copy(),
            args.output / f"owner-{attempt}",
            {"kind": "box_ascend_eager_qualification"},
        )

    return kind(profile, args.lease, launch, graph_probe=args.arm == "graph")


@contextmanager
def session(args, evidence, *, kind=AscendEagerLab):
    lab = make_lab(args, kind=kind)
    box = None
    try:
        box = Box(lab, timeout=args.timeout)
        evidence["startup"] = lab.startup
        yield box, lab
    finally:
        cleaned = box.close() if box is not None else lab.cleanup(monotonic() + args.timeout)
        evidence["final_cleanup"] = lab.cleanup_proof
        require(
            cleaned and lab.cleanup_proof is not None, "owned frontend domain was not proven empty"
        )


def check(box, evidence, name, *, workload="generate", target=TARGET):
    result = box.check(workload, {"prompt": PROMPT, "target": target})
    details = ok(result)
    witnesses = details["witnesses"]
    require(box.accept_evidence(result), f"{name} did not bind the current activation")
    require(
        details["selected_target"] == f"{RUNNER_MODULE}:{target}",
        f"{name} selected the wrong target",
    )
    require(
        witnesses[WITNESS]["hit"] is (workload == "generate"),
        f"{name} had the wrong sampler outcome",
    )
    require(witnesses[MISS_WITNESS]["calls"] == 0, f"{name} ran the pooling branch")
    for proof in witnesses.values():
        worker = evidence["startup"]["worker"]
        require(
            all(proof[key] == worker[key] for key in ("pid", "rank", "device")),
            f"{name} changed worker",
        )
        require(
            proof["internal_id"] == details["output"]["internal_id"], f"{name} crossed request IDs"
        )
    evidence["checks"][name] = result
    return details["output"]["token_ids"]


def candidate(box, source_details, patch_id, source):
    identity = box.identity
    return PatchSpec(
        patch_id,
        RUNNER_MODULE,
        identity.instance_id,
        identity.generation,
        source_details["source_hash"],
        (TARGET,),
        source,
    )


def hot(args, evidence):
    with session(args, evidence) as (box, _):
        base = ok(box.source(RUNNER_MODULE))
        evidence["parent_source_hash"] = base["source_hash"]
        baseline = check(box, evidence, "parent")
        require(check(box, evidence, "parent_repeat") == baseline, "warm A/A output diverged")

        a_source = variant(base["source"], zero_sample_input=False)
        b_source = variant(base["source"], zero_sample_input=True)
        for name, source in (("equivalent", a_source), ("zeroed", b_source)):
            (args.output / (name + ".py")).write_text(source, encoding="utf-8")
            evidence["candidate_sources"][name] = source_hash(source)

        a = candidate(box, base, "equivalent", a_source)
        evidence["install_a"] = box.install(a)
        a_effective = ok(box.source(RUNNER_MODULE))
        require(
            a_effective["source_hash"] == evidence["candidate_sources"]["equivalent"],
            "A did not load",
        )
        require(
            check(box, evidence, "equivalent") == baseline, "equivalent candidate changed tokens"
        )
        checks = evidence["checks"]
        before_sync = checks["parent_repeat"]["details"]["witnesses"][WITNESS][
            "device_sync_sequence"
        ]
        after_sync = checks["equivalent"]["details"]["witnesses"][WITNESS]["device_sync_sequence"]
        require(after_sync >= before_sync + 3, "candidate did not prove both mutation fences")

        b = candidate(box, a_effective, "zeroed", b_source)
        evidence["install_b"] = box.install(b)
        b_effective = ok(box.source(RUNNER_MODULE))
        require(
            b_effective["source_hash"] == evidence["candidate_sources"]["zeroed"], "B did not load"
        )
        zeroed = check(box, evidence, "zeroed")
        require(zeroed != baseline, "zeroed-hidden-states candidate did not change generation")
        require(
            check(box, evidence, "pool_miss", target=MISS_TARGET) == zeroed,
            "pool-miss request did not finish with the current candidate output",
        )
        check(box, evidence, "tokenizer_only", workload="tokenize")
        stale = candidate(box, base, "stale-base", a_source)
        evidence["stale_base"] = box.install(stale)
        require(evidence["stale_base"]["code"] == "base_mismatch", "stale base was not rejected")
        require(
            ok(box.source(RUNNER_MODULE))["source_hash"] == b_effective["source_hash"],
            "stale base changed source",
        )

        evidence["uninstall_b"] = box.uninstall()
        ok(evidence["uninstall_b"])
        require(check(box, evidence, "back_to_a") == baseline, "LIFO uninstall did not restore A")
        b = candidate(box, ok(box.source(RUNNER_MODULE)), "zeroed-again", b_source)
        ok(box.install(b))
        evidence["uninstall_a_and_b"] = box.uninstall("equivalent")
        ok(evidence["uninstall_a_and_b"])
        require(
            check(box, evidence, "restored") == baseline, "target uninstall did not restore parent"
        )

        ok(box.install(candidate(box, ok(box.source(RUNNER_MODULE)), "reset-proof", b_source)))
        evidence["reset_state"] = box.reset()
        ok(evidence["reset_state"])
        require(
            check(box, evidence, "after_reset_state") == zeroed, "state reset changed patched code"
        )


def cold(args, evidence):
    reference = args.hot_evidence
    name = args.candidate
    digest = (
        reference["parent_source_hash"]
        if name == "parent"
        else reference["candidate_sources"][name]
    )
    with session(args, evidence) as (box, _):
        loaded = ok(box.source(RUNNER_MODULE))
        require(loaded["source_hash"] == digest, "independent arm loaded different source")
        current = check(box, evidence, name)
        hot_check = reference["checks"][name]
        hot_details = hot_check["details"]
        cold_details = evidence["checks"][name]["details"]
        require(
            hot_check["code"] == "ok" and hot_details["completed"] is True,
            "hot candidate was never checked",
        )
        require(
            hot_details["source_hash"] == cold_details["source_hash"] == digest,
            "request witnesses belong to another candidate source",
        )
        require(
            current == hot_details["output"]["token_ids"],
            "hot and independently loaded tokens differ",
        )
        for binding in (WITNESS, MISS_WITNESS):
            hot_proof, cold_proof = (
                hot_details["witnesses"][binding],
                cold_details["witnesses"][binding],
            )
            require(
                cold_proof["code_hash"] == hot_proof["code_hash"],
                "hot and cold binding code differ",
            )
        require(
            evidence["startup"]["worker"]["versions"] == reference["startup"]["worker"]["versions"],
            "hot and cold workers loaded different packages",
        )
        evidence["compared_source_hash"] = digest


def late(args, evidence):
    with session(args, evidence, kind=LateDeliveryLab) as (box, lab):
        original = box.identity
        previous = check(box, evidence, "parent")
        base = ok(box.source(RUNNER_MODULE))
        require(
            base["source_hash"] == args.hot_evidence["parent_source_hash"],
            "late-receipt arm did not start from the frozen parent",
        )
        updated = variant(base["source"], zero_sample_input=True)
        lab.delay_reply = True
        delayed = box.install(candidate(box, base, "late-install", updated))
        evidence["expired"] = delayed
        evidence["diagnostics"] = box.diagnostics
        require(delayed["code"] == "in_doubt" and box.isolated, "expired reply remained eligible")
        require(
            any(
                item["reason"] == "late_receipt" and item.get("phase") == "committed"
                for item in box.diagnostics
            ),
            "no late successful install receipt retained",
        )
        require(
            box.source(RUNNER_MODULE)["code"] == "in_doubt",
            "isolated frontend still admitted commands",
        )
        evidence["respawn"] = box.reset("respawn")
        evidence["old_cleanup"] = lab.cleanup_proof
        ok(evidence["respawn"])
        require(
            evidence["old_cleanup"]["domain_empty"] is True, "old process domain survived respawn"
        )
        require(
            box.identity.instance_id != original.instance_id,
            "respawn reused the old worker instance",
        )
        require(
            not box.accept_evidence(evidence["checks"]["parent"]),
            "old request evidence was accepted",
        )
        evidence["startup"] = lab.startup
        require(
            check(box, evidence, "after_respawn") == previous,
            "respawn did not restore parent output",
        )


def graph(args, evidence):
    try:
        with session(args, evidence):
            raise RuntimeError("graph startup wrongly admitted the eager profile")
    except BoxError as exc:
        require(
            exc.code == "restart_required" and "graph or compilation path" in str(exc),
            "graph rejection did not reach the worker profile",
        )
        evidence["refused"] = {"code": exc.code, "reason": str(exc)}


def compare_inputs(reference, evidence):
    require(reference["arm"] == "hot" and "failure" not in reference, "invalid hot arm reference")
    for key in ("inputs", "lease_id", "prompt", "versions"):
        require(reference[key] == evidence[key], f"qualification arms differ on {key}")
    require(
        reference["owner"]["container_id"] != evidence["owner"]["container_id"],
        "independent arm reuses the hot container",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("hot", "cold", "late", "graph"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--vllm-root", required=True)
    parser.add_argument("--ascend-root", required=True)
    parser.add_argument(
        "--version", nargs=2, action="append", metavar=("PACKAGE", "VERSION"), required=True
    )
    parser.add_argument("--lease", required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--input-attestation", type=Path, required=True)
    parser.add_argument("--attestation-sha256", required=True)
    parser.add_argument("--owner-proof", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", choices=("parent", "equivalent", "zeroed"))
    args = parser.parse_args()
    if sorted(name for name, _ in args.version) != sorted(DISTRIBUTIONS):
        parser.error("supply vllm, vllm-ascend, torch, and torch-npu versions exactly once")
    if args.arm == "cold" and (args.reference is None or args.candidate is None):
        parser.error("the cold arm needs --reference and --candidate")
    if args.arm != "hot" and args.reference is None:
        parser.error("supply the completed hot arm as --reference")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "arm": args.arm,
        "checks": {},
        "candidate_sources": {},
        "prompt": PROMPT,
        "lease_id": args.lease,
        "versions": dict(args.version),
    }
    try:
        evidence["inputs"] = load_inputs(args.input_attestation, args.attestation_sha256)
        evidence["owner"] = verify_mounted_inputs(
            evidence["inputs"], args.owner_proof, Path(args.model)
        )
        if args.arm != "hot":
            args.hot_evidence = json.loads(args.reference.read_text(encoding="utf-8"))
            compare_inputs(args.hot_evidence, evidence)
        {"hot": hot, "cold": cold, "late": late, "graph": graph}[args.arm](args, evidence)
    except BaseException as exc:
        evidence["failure"] = type(exc).__name__
        raise
    finally:
        (args.output / "evidence.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
