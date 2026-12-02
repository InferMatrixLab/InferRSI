"""Post-build native HTTP verifier for the DP1/TP4/EP4 Box candidate."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from time import monotonic, sleep

from verify import completion, launch, ok, output, request, require

from inferrsi.box.control import Box
from inferrsi.box.patch import CompoundPatchSpec, PatchSpec
from inferrsi.box.repos.vllm_ascend import VllmAscendConfig
from inferrsi.box.repos.vllm_common import NativeVllmServeLab
from inferrsi.harness.executor.local_process import supervised_service

WORKER_MODULE = "vllm_ascend.worker.v2.model_runner"
WORKER_TARGET = "NPUModelRunner.sample"
WORKER_WITNESS = f"{WORKER_MODULE}:{WORKER_TARGET}"
CORE_MODULE = "vllm_ascend.patch.platform.patch_balance_schedule"
CORE_TARGET = "BalanceScheduler.schedule"
CORE_WITNESS = f"core@{CORE_MODULE}:{CORE_TARGET}"
PROMPTS = (
    "The capital of France is",
    "The largest planet in the solar system is",
    "For a triangle, the sum of angles is",
    "The chemical symbol for water is",
)
SAMPLING = {"temperature": 0.0, "max_tokens": 8, "ignore_eos": True}
ENGINE_ARGS = {
    "dtype": "bfloat16",
    "enforce_eager": True,
    "data_parallel_size": 1,
    "tensor_parallel_size": 4,
    "enable_expert_parallel": True,
    "max_model_len": 4096,
    "max_num_batched_tokens": 4096,
    "max_num_seqs": 4,
    "kv_cache_memory_bytes": 4294967296,
    "gpu_memory_utilization": 0.95,
    "enable_prefix_caching": True,
    "limit_mm_per_prompt": {"image": 0, "video": 0},
    "seed": 1024,
}


def edit(source, target, assignment):
    cls_name, method_name = target.split(".")
    (cls,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == cls_name
    )
    (method,) = (
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    start = method.body[bool(ast.get_docstring(method))]
    lines = source.splitlines(keepends=True)
    lines.insert(start.lineno - 1, " " * start.col_offset + assignment + "\n")
    return "".join(lines)


def spec(box, role, module, target, source, patch_id):
    prior = ok(box.source(module, role=role))
    state = box.identity
    return PatchSpec(
        patch_id=patch_id,
        module=module,
        instance_id=state.instance_id,
        generation=state.generation,
        base_hash=prior["source_hash"],
        source=source,
        targets=(target,),
        role=role,
    )


def check(box, evidence, label, targets, *, tokenize=False):
    params = {"prompt": PROMPTS[0], "observe_targets": targets}
    if not tokenize:
        params = {
            "prompts": list(PROMPTS),
            "stream": True,
            "concurrent": True,
            "sampling_params": SAMPLING,
            "observe_targets": targets,
            "witness_policy": "all_ranks",
        }
    result = box.check("tokenize" if tokenize else "generate", params)
    evidence[label] = result
    details = ok(result)
    require(box.accept_evidence(result), f"{label} returned evidence for wrong activation")
    return details


def all_rank_witness(details, label):
    aggregate = details["witnesses"][WORKER_WITNESS]
    require(
        aggregate["ranks_hit"] == [0, 1, 2, 3]
        and aggregate["min_calls"] > 0
        and aggregate["policy_satisfied"],
        f"{label} did not witness every TP rank",
    )


def rank_hashes(details):
    keys = [f"workers/rank{rank}" for rank in range(4)]
    participants = details["participants"]
    require(set(keys) <= set(participants), "missing worker rank receipts")
    hashes = [participants[key]["code_hashes"][WORKER_MODULE][WORKER_TARGET] for key in keys]
    require(len(set(hashes)) == 1 and bool(hashes[0]), "worker canonical code hashes diverged")
    return hashes[0]


def completion_arm(base, model, *, size=8, stream=False):
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = [
            pool.submit(completion, base, model, prompt, stream=stream, max_tokens=size)
            for prompt in PROMPTS
        ]
        return [output(run.result()) for run in runs]


def quiet_arm(base, model):
    return [output(completion(base, model, prompt)) for prompt in PROMPTS]


def change_under_streams(lab, args, mutation, label, evidence):
    started = [Event() for _ in PROMPTS]
    generated = Event()
    with ThreadPoolExecutor(max_workers=6) as pool:
        runs = [
            pool.submit(
                completion,
                lab.base_url,
                args.model,
                prompt,
                stream=True,
                max_tokens=64,
                opened=opened,
                first=generated,
            )
            for prompt, opened in zip(PROMPTS, started, strict=True)
        ]
        require(
            all(opened.wait(45) for opened in started) and generated.wait(45),
            f"{label} did not admit all streams and emit a token",
        )
        require(sum(not run.done() for run in runs) >= 2, f"{label} had no concurrent SSE")
        transition = pool.submit(mutation)
        refused = False
        while not transition.done():
            probe = request(
                lab.base_url, "/tokenize", {"model": args.model, "prompt": "admission probe"}
            )
            if probe["status"] == 503:
                refused = True
                break
            sleep(0.015)
        payload = [output(run.result()) for run in runs]
        receipt = transition.result()
    evidence[label] = {"receipt": receipt, "responses": payload, "new_admission_closed": refused}
    details = ok(receipt)
    require(refused, f"{label} emitted no observed closed-admission period")
    require(
        all(len(item["token_ids"]) == 64 for item in payload),
        f"{label} truncated an admitted stream",
    )
    if label == "worker_install":
        require(
            all(0 not in item["token_ids"] for item in payload),
            "old admitted stream produced a candidate marker",
        )
    return details


@contextmanager
def managed(args, evidence):
    config = VllmAscendConfig(
        model=args.model,
        engine_args=ENGINE_ARGS,
        default_sampling_params=SAMPLING,
        use_v2_model_runner=True,
        **getattr(args, "config_extras", {}),
    )
    lab = NativeVllmServeLab(
        config,
        args.lease,
        lambda argv, number: launch(args.output, argv, number),
        serve_args=("--no-async-scheduling",),
    )
    box = None
    try:
        box = Box(lab, timeout=args.deadline)
        evidence["startup"] = lab.startup
        workers = lab.startup["workers"]
        require(
            sorted(worker["rank"] for worker in workers) == [0, 1, 2, 3],
            "startup did not bind the full worker rank set",
        )
        require(len({worker["pid"] for worker in workers}) == 4, "startup worker pids overlap")
        yield box, lab
    finally:
        cleaned = box.close() if box else lab.cleanup(monotonic() + args.deadline)
        evidence["final_cleanup"] = lab.cleanup_proof
        require(cleaned and lab.cleanup_proof["domain_empty"], "owned TP4 domain survived shutdown")


def run_hot(args, evidence):
    with managed(args, evidence) as (box, lab):
        base = lab.base_url
        parent = quiet_arm(base, args.model)
        evidence["parent"] = parent
        evidence["parent_quiet_aa"] = quiet_arm(base, args.model)
        require(evidence["parent_quiet_aa"] == parent, "quiet deterministic A/A differed")
        require(
            any(item["token_ids"] != [0] * 8 for item in parent),
            "parent identical to expected visible patch",
        )
        evidence["parent_concurrent_aa"] = [
            completion_arm(base, args.model),
            completion_arm(base, args.model),
        ]
        evidence["parent_concurrent_sse"] = completion_arm(base, args.model, size=64, stream=True)
        require(
            all(0 not in item["token_ids"] for item in evidence["parent_concurrent_sse"]),
            "parent calibration contains the candidate's zero-token marker",
        )
        worker_before = ok(box.source(WORKER_MODULE, role="worker"))
        core_before = ok(box.source(CORE_MODULE, role="core"))
        visible = edit(worker_before["source"], WORKER_TARGET, "hidden_states = hidden_states * 0")
        shifted_core = edit(core_before["source"], CORE_TARGET, "_box_core_marker = 1")
        evidence["source_sha256"] = {
            "parent_worker": worker_before["source_hash"],
            "parent_core": core_before["source_hash"],
            "candidate_worker": hashlib.sha256(visible.encode()).hexdigest(),
            "candidate_core": hashlib.sha256(shifted_core.encode()).hexdigest(),
        }
        (args.output / "candidate-worker.py").write_text(visible)
        (args.output / "candidate-core.py").write_text(shifted_core)

        bad = spec(box, "worker", WORKER_MODULE, WORKER_TARGET, "def broken(", "invalid-worker")
        evidence["bad_syntax"] = box.install(bad)
        require(
            evidence["bad_syntax"]["phase"] == "rejected" and not box.isolated,
            "preflight rejection isolated service",
        )
        evidence["after_refusal_quiet"] = quiet_arm(base, args.model)
        evidence["after_refusal_concurrent"] = completion_arm(base, args.model)
        require(
            evidence["after_refusal_quiet"] == parent, "preflight refusal changed quiet outputs"
        )

        worker = spec(box, "worker", WORKER_MODULE, WORKER_TARGET, visible, "worker-only")
        detail = change_under_streams(
            lab, args, lambda: box.install(worker), "worker_install", evidence
        )
        evidence["worker_canonical_hash"] = rank_hashes(detail)
        require(
            detail["participants"]["core"]["abstain"] is True,
            "worker-only edit unexpectedly targeted the core",
        )
        candidate = quiet_arm(base, args.model)
        evidence["candidate"] = candidate
        evidence["candidate_quiet_aa"] = quiet_arm(base, args.model)
        require(evidence["candidate_quiet_aa"] == candidate, "quiet candidate A/A differed")
        require(all(item["token_ids"] == [0] * 8 for item in candidate), "visible patch failed")
        all_rank_witness(check(box, evidence, "worker_witness", [WORKER_WITNESS]), "worker-only")
        zero = check(box, evidence, "zero_witness", [WORKER_WITNESS], tokenize=True)
        require(zero["witnesses"][WORKER_WITNESS]["total_calls"] == 0, "tokenize hit model witness")
        ok(box.uninstall())
        evidence["after_worker_rollback"] = quiet_arm(base, args.model)
        require(evidence["after_worker_rollback"] == parent, "worker rollback changed quiet output")

        core = spec(box, "core", CORE_MODULE, CORE_TARGET, shifted_core, "core-only")
        detail = change_under_streams(
            lab, args, lambda: box.install(core), "core_install", evidence
        )
        require(
            all(
                detail["participants"][f"workers/rank{rank}"]["abstain"] is True
                for rank in range(4)
            ),
            "core-only edit unexpectedly targeted workers",
        )
        observed = check(box, evidence, "core_witness", [CORE_WITNESS])
        require(observed["witnesses"][CORE_WITNESS]["calls"] > 0, "core patch target not reached")
        evidence["after_core_install"] = quiet_arm(base, args.model)
        require(
            evidence["after_core_install"] == parent, "equivalent core edit changed quiet output"
        )
        ok(box.uninstall())

        patch_id = "compound"
        edits = (
            spec(box, "worker", WORKER_MODULE, WORKER_TARGET, visible, patch_id),
            spec(box, "core", CORE_MODULE, CORE_TARGET, shifted_core, patch_id),
        )
        evidence["compound_install"] = box.install(CompoundPatchSpec(patch_id, edits=edits))
        require(
            rank_hashes(ok(evidence["compound_install"])) == evidence["worker_canonical_hash"],
            "compound worker code hash differs from worker-only edit",
        )
        observed = check(box, evidence, "compound_witness", [WORKER_WITNESS, CORE_WITNESS])
        all_rank_witness(observed, "compound")
        require(
            observed["witnesses"][CORE_WITNESS]["calls"] > 0,
            "compound core patch target not reached",
        )
        evidence["after_compound_install"] = quiet_arm(base, args.model)
        require(
            evidence["after_compound_install"] == candidate,
            "compound output differs from worker-only",
        )
        ok(box.reset("state"))
        evidence["after_state_reset"] = quiet_arm(base, args.model)
        require(
            evidence["after_state_reset"] == candidate,
            "state reset changed installed compound code",
        )
        ok(box.uninstall())
        evidence["after_compound_rollback"] = quiet_arm(base, args.model)
        require(evidence["after_compound_rollback"] == parent, "compound rollback changed baseline")

        # A downstream hook stalls only rank 2 during this synthetic install.
        old = box.identity
        fault = spec(box, "worker", WORKER_MODULE, WORKER_TARGET, visible, "one-rank-timeout")
        box._timeout = 6.0
        try:
            evidence["rank_fault"] = box.install(fault)
        finally:
            box._timeout = args.deadline
        require(
            evidence["rank_fault"]["code"] == "in_doubt" and box.isolated,
            "single-rank deadline loss did not poison the group",
        )
        require(
            box.identity == old and box.source(WORKER_MODULE)["code"] == "in_doubt",
            "poisoned group admitted old or ambiguous activation",
        )
        fault_marker = args.output / "rank-timeout.json"
        require(fault_marker.is_file(), "fault hook did not confirm rank-local injection")
        evidence["injected_rank"] = json.loads(fault_marker.read_text())
        require(evidence["injected_rank"]["rank"] == 2, "fault affected an unexpected rank")
        require(
            request(base, "/tokenize", {"model": args.model, "prompt": "quarantine"})["status"]
            == 503,
            "poisoned group admitted new native inference",
        )
        evidence["respawn"] = box.reset("respawn")
        evidence["old_cleanup"] = lab.cleanup_proof
        ok(evidence["respawn"])
        require(
            evidence["old_cleanup"]["domain_empty"] and box.identity.instance_id != old.instance_id,
            "respawn failed to replace and prove old TP4 process domain",
        )
        evidence["after_respawn"] = quiet_arm(lab.base_url, args.model)
        require(evidence["after_respawn"] == parent, "respawn changed parent output")


def run_cold(args, evidence):
    reference = json.loads(Path("/reference/evidence.json").read_text())
    port = 8064
    base = f"http://127.0.0.1:{port}"
    cmd = [
        "vllm",
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--distributed-executor-backend",
        "mp",
        "--no-async-scheduling",
        "--compilation-config",
        '{"mode":0,"cudagraph_mode":"NONE"}',
        "--additional-config",
        '{"ascend_compilation_config":{"enable_npugraph_ex":false}}',
    ]
    for key, value in ENGINE_ARGS.items():
        cmd.append("--" + key.replace("_", "-"))
        if value is not True:
            cmd.append(json.dumps(value) if isinstance(value, dict) else str(value))
    env = {**os.environ, "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
    env.pop("INFERRSI_BOX_SOCKET", None)
    with supervised_service(
        cmd, args.output, env, args.output / "cold-service", {"kind": f"box-tp4-{args.arm}"}
    ) as (proc, proof):
        deadline = monotonic() + args.deadline
        while monotonic() < deadline and proc.poll() is None:
            try:
                if request(base, "/health")["status"] == 200:
                    break
            except OSError:
                pass
            sleep(0.5)
        else:
            raise RuntimeError("independent TP4 native cold server failed health")
        selected = "candidate" if args.arm == "cold-candidate" else "parent"
        for label, module in (("worker", WORKER_MODULE), ("core", CORE_MODULE)):
            digest = hashlib.sha256(Path(find_spec(module).origin).read_bytes()).hexdigest()
            evidence[f"{label}_source_hash"] = digest
            require(
                digest == reference["source_sha256"][f"{selected}_{label}"],
                f"cold {label} source does not match expected variant",
            )
        evidence["observed"] = quiet_arm(base, args.model)
        require(evidence["observed"] == reference[selected], "TP4 hot/cold token or text mismatch")
    evidence["final_cleanup"] = proof
    require(proof["domain_empty"], "cold TP4 server process group survived")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("hot", "cold-parent", "cold-candidate"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "arm": args.arm,
        "engine_args": ENGINE_ARGS,
        "async_scheduling": False,
        "deployment": {"DP": 1, "TP": 4, "EP": 4, "graph": "none"},
        "deadline": args.deadline,
    }
    try:
        (run_hot if args.arm == "hot" else run_cold)(args, evidence)
        evidence["complete"] = True
    except Exception as exc:
        evidence["failure"] = {"class": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        (args.output / "evidence.json").write_text(
            json.dumps(evidence, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
