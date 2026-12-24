"""Native FULL_DECODE_ONLY capture/rollback verifier for the pinned Ascend image."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from importlib.util import find_spec
from pathlib import Path
from time import monotonic, sleep

import verify_tp4 as tp4
from verify import completion, ok, output, request, require

from inferrsi.harness.executor.local_process import supervised_service

MODULE = "vllm_ascend.models.hy_v4_flash.vl_model"
TARGET = "HYV4FlashVLForConditionalGeneration.forward"
WITNESS = f"{MODULE}:{TARGET}"
BUCKETS = [1, 2, 4]
COMPILATION = {
    "mode": 0,
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": BUCKETS,
    "cudagraph_mm_encoder": False,
}
GRAPH_ARGS = {
    **tp4.ENGINE_ARGS,
    "enforce_eager": False,
    "enable_prefix_caching": False,
    "compilation_config": COMPILATION,
    "additional_config": {"ascend_compilation_config": {"enable_npugraph_ex": False}},
}


def edit_hidden_states(source, factor=0):
    (cls,) = (
        item
        for item in ast.parse(source).body
        if isinstance(item, ast.ClassDef) and item.name == TARGET.split(".")[0]
    )
    (fn,) = (
        item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == "forward"
    )
    (result,) = [
        ret
        for ret in ast.walk(fn)
        if isinstance(ret, ast.Return)
        and isinstance(ret.value, ast.Call)
        and ast.unparse(ret.value.func) == "self.language_model"
    ]
    indent = " " * result.col_offset
    lines = source.splitlines(keepends=True)
    lines[result.lineno - 1 : result.end_lineno] = [
        f"{indent}hidden_states = {ast.unparse(result.value)}\n",
        f"{indent}return hidden_states * {factor}\n",
    ]
    return "".join(lines)


def issue_single(lab, model):
    return [output(completion(lab.base_url, model, prompt)) for prompt in tp4.PROMPTS]


def check(box, evidence, name, *, prompts=None, tokenize=False):
    request_data = {"observe_targets": [WITNESS]}
    if prompts:
        request_data.update(prompts=prompts, concurrent=True, stream=True)
    else:
        request_data["prompt"] = tp4.PROMPTS[0]
    if not tokenize:
        request_data["sampling_params"] = tp4.SAMPLING
    receipt = box.check("tokenize" if tokenize else "generate", request_data)
    evidence[name] = receipt
    details = ok(receipt)
    require(box.accept_evidence(receipt), f"{name}: wrong active native evidence")
    return details


def workers(details):
    participants = details["participants"]
    return [participants[f"workers/rank{rank}"] for rank in range(4)]


def replayed_on_all_ranks(details, bucket):
    return all(rank["replay_buckets"].get(str(bucket), 0) > 0 for rank in workers(details))


def require_graph_log(directory):
    source = (directory / "stdout.log").read_text()
    require(
        "FULL ACLGraph replay is active for HYV4 Flash target" in source,
        "native Flash full replay marker missing",
    )


def run_hot(args, evidence):
    tp4.ENGINE_ARGS = GRAPH_ARGS
    with tp4.managed(args, evidence) as (box, lab):
        src = ok(box.source(MODULE))
        amended = edit_hidden_states(src["source"])
        (args.output / "candidate-graph.py").write_text(amended)
        evidence["parent_source_hash"] = src["source_hash"]
        evidence["candidate_source_hash"] = hashlib.sha256(amended.encode()).hexdigest()
        parent = issue_single(lab, args.model)
        require_graph_log(args.output / "service-1")
        evidence["parent"] = parent
        base_single = check(box, evidence, "baseline_single")
        require(
            replayed_on_all_ranks(base_single, 1),
            "initial startup size-1 graphs did not replay on every rank",
        )
        base_batch = check(box, evidence, "baseline_batch", prompts=list(tp4.PROMPTS))
        prior_batch_buckets = {
            bucket for bucket in (2, 4) if replayed_on_all_ranks(base_batch, bucket)
        }
        require(
            prior_batch_buckets, "baseline concurrent load never replayed a larger native bucket"
        )

        without_capture = tp4.spec(box, "worker", MODULE, TARGET, amended, "no-recapture")
        rejected = box.install(without_capture)
        evidence["without_capture"] = rejected
        require(
            rejected["phase"] == "rejected" and not box.isolated,
            "graph patch without rebuild leaked",
        )
        require(issue_single(lab, args.model) == parent, "rebuild-required refusal changed outputs")

        selected = tp4.spec(box, "worker", MODULE, TARGET, amended, "rebuild-one")
        installed = box.install(selected, rebuild=["recapture"], sizes=[1])
        evidence["selected_install"] = installed
        details = ok(installed)
        for participant in workers(details):
            graphs = participant["graphs"]
            require(graphs["captured_sizes"] == [1], "capture did not select size 1")
            require(set(graphs["eager_sizes"]) == {2, 4}, "capture did not retire larger buckets")
            require(
                graphs["capture_calls"].get(WITNESS, 0) > 0
                and graphs["recorded_capture_calls"].get(WITNESS, 0) > 0,
                "capture recording did not execute candidate Python on every rank",
            )

        candidate = issue_single(lab, args.model)
        evidence["candidate"] = candidate
        require(candidate != parent, "selected recapture output matches original")
        replayed = check(box, evidence, "selected_decode")
        require(replayed_on_all_ranks(replayed, 1), "candidate size-1 graph failed live replay")
        require(
            all(rank["graph_witnesses"][WITNESS]["replay_calls"] > 0 for rank in workers(replayed)),
            "candidate had no target-native replay witness on one or more ranks",
        )
        eager = check(box, evidence, "non_selected_requests", prompts=list(tp4.PROMPTS))
        require(
            len(eager["output"]["outputs"]) == 4
            and all(
                rank["graph_witnesses"][WITNESS]["eager_calls"] > 0
                and not any(
                    int(size) in (2, 4) and count for size, count in rank["replay_buckets"].items()
                )
                for rank in workers(eager)
            ),
            "non-selected shape traffic replayed a stale graph",
        )
        zero = check(box, evidence, "tokenize_zero", tokenize=True)
        require(zero["witnesses"][WITNESS]["calls"] == 0, "tokenize called model witness")

        evidence["remove"] = box.uninstall()
        ok(evidence["remove"])
        require(
            issue_single(lab, args.model) == parent
            and ok(box.source(MODULE))["source_hash"] == src["source_hash"],
            "uninstall did not restore original graph output and source",
        )
        restored = check(box, evidence, "restored_batch", prompts=list(tp4.PROMPTS))
        require(
            any(replayed_on_all_ranks(restored, bucket) for bucket in prior_batch_buckets),
            "uninstall did not restore an original larger native replay bucket",
        )

        fault = tp4.spec(box, "worker", MODULE, TARGET, amended, "after-capture-fault")
        evidence["rank_capture_fault"] = box.install(fault, rebuild=["recapture"], sizes=[2])
        marker = args.output / "aclgraph-rank-fault.json"
        require(marker.is_file(), "fault hook did not execute after native capture")
        evidence["injection"] = json.loads(marker.read_text())
        require(
            evidence["injection"]["rank"] == 2 and evidence["injection"]["after_capture"] is True,
            "fault evidence did not bind selected rank and post-capture phase",
        )
        require(
            evidence["rank_capture_fault"]["code"] == "rolled_back" and not box.isolated,
            "partial graph publication did not verify original code and graph reversal",
        )
        require(
            issue_single(lab, args.model) == parent,
            "native output changed after graph fault rollback",
        )
        recovers = check(box, evidence, "fault_restored_batch", prompts=list(tp4.PROMPTS))
        require(
            any(replayed_on_all_ranks(recovers, bucket) for bucket in prior_batch_buckets),
            "fault rollback did not restore original graph replay",
        )


def read_resource_samples(args, startup, patch_ids):
    results = {}
    for worker in startup["workers"]:
        rank = worker["rank"]
        path = args.output / f"resource-rank-{rank}.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        require(
            all(event["rank"] == rank and event["pid"] == worker["pid"] for event in events),
            "allocator sample crossed the worker owner",
        )
        require(
            [(e["operation"], e["patch"]) for e in events]
            == [(op, patch) for patch in patch_ids for op in ("install", "uninstall")],
            "missing or reordered allocator cycle samples",
        )
        results[str(rank)] = events
    return results


def run_resource(args, evidence):
    tp4.ENGINE_ARGS = GRAPH_ARGS
    with tp4.managed(args, evidence) as (box, lab):
        source = ok(box.source(MODULE))
        parent = issue_single(lab, args.model)
        evidence["parent"] = parent
        require_graph_log(args.output / "service-1")
        evidence["cycles"] = []
        patch_ids = []
        for trial, sizes in enumerate(([1], [1, 2, 4], [1]), 1):
            patch_id = f"resource-aclgraph-{trial}"
            patch_ids.append(patch_id)
            factor = 0 if trial != 2 else 1
            candidate = edit_hidden_states(source["source"], factor=factor)
            patch = tp4.spec(box, "worker", MODULE, TARGET, candidate, patch_id)
            record = {"cycle": trial, "sizes": sizes, "factor": factor}
            evidence["cycles"].append(record)
            start = monotonic()
            record["install"] = box.install(patch, rebuild=["recapture"], sizes=sizes)
            record["install_seconds"] = monotonic() - start
            details = ok(record["install"])
            require(
                all(p["graphs"]["captured_sizes"] == sizes for p in workers(details)),
                "did not capture the requested cycle's set on all ranks",
            )
            record["active_output"] = issue_single(lab, args.model)
            require(
                (record["active_output"] == parent) is bool(factor),
                "cycle output did not match its declared variant",
            )
            sleep(5)
            start = monotonic()
            record["uninstall"] = box.uninstall(patch_id)
            record["uninstall_seconds"] = monotonic() - start
            ok(record["uninstall"])
            record["restored_output"] = issue_single(lab, args.model)
            require(record["restored_output"] == parent, "cycle undo did not restore parent output")
            restored = check(box, evidence, f"resource_restored_{trial}")
            require(
                replayed_on_all_ranks(restored, 1),
                "cycle undo did not restore original native graphs",
            )
            sleep(5)
        evidence["allocator_boundary_samples"] = read_resource_samples(args, lab.startup, patch_ids)


def run_cold(args, evidence):
    reference = json.loads(Path("/reference/evidence.json").read_text())
    base = "http://127.0.0.1:8064"
    cmd = [
        "vllm",
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        "8064",
        "--distributed-executor-backend",
        "mp",
        "--no-async-scheduling",
        "--disable-prefix-caching",
    ]
    if GRAPH_ARGS["enforce_eager"]:
        cmd.append("--enforce-eager")
    for key, val in GRAPH_ARGS.items():
        if key in {"enforce_eager", "enable_prefix_caching"}:
            continue
        cmd.append("--" + key.replace("_", "-"))
        if val is not True:
            cmd.append(json.dumps(val) if isinstance(val, dict) else str(val))
    env = {
        **os.environ,
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_SERVER_DEV_MODE": "0",
    }
    env.pop("INFERRSI_BOX_SOCKET", None)
    directory = args.output / "cold-service"
    with supervised_service(cmd, args.output, env, directory, {"kind": args.arm}) as (proc, proof):
        deadline = monotonic() + args.deadline
        while monotonic() < deadline and proc.poll() is None:
            try:
                if request(base, "/health")["status"] == 200:
                    break
            except OSError:
                pass
            sleep(0.5)
        else:
            raise RuntimeError("independent ACLGraph cold server failed readiness")
        selected = "candidate" if args.arm == "cold-candidate" else "parent"
        digest = hashlib.sha256(Path(find_spec(MODULE).origin).read_bytes()).hexdigest()
        require(digest == reference[f"{selected}_source_hash"], "cold source digest differs")
        evidence["source_hash"] = digest
        evidence["observed"] = [
            output(completion(base, args.model, prompt)) for prompt in tp4.PROMPTS
        ]
        if not GRAPH_ARGS["enforce_eager"]:
            require_graph_log(directory)
        require(
            evidence["observed"] == reference[selected], "ACLGraph hot/cold token or text mismatch"
        )
    evidence["final_cleanup"] = proof
    require(proof["domain_empty"], "cold ACLGraph process group survived")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("hot", "cold-parent", "cold-candidate", "resource"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {"arm": args.arm, "engine_args": GRAPH_ARGS, "deadline": args.deadline}
    try:
        ({"hot": run_hot, "resource": run_resource}.get(args.arm, run_cold))(args, evidence)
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
