"""Native Triton kernel rewrite with real FULL decode replay and cold parity."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep

import verify_aclgraph as graph
import verify_tp4 as tp4
from verify import ok, require

MODULE = "vllm_ascend.models.hy_v4_flash.ihc"
TARGET = "_ihc_post_kernel"
WITNESS = f"{MODULE}:{TARGET}"


def candidate_source(source, *, equivalent=False):
    (target,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == TARGET
    )
    (statement,) = (
        stmt
        for stmt in target.body
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == "tl.store"
        and ast.unparse(stmt.value.args[1]) == "r + p * x"
    )
    expression = "r + (p * x) * 1.0" if equivalent else "r * 0.0"
    statement.value.args[1] = ast.parse(expression, mode="eval").body
    lines = source.splitlines(keepends=True)
    lines[statement.lineno - 1 : statement.end_lineno] = [
        " " * statement.col_offset + ast.unparse(statement.value) + "\n"
    ]
    return "".join(lines)


def all_native_witnesses(details, phase, profile):
    for participant in graph.workers(details):
        launch = participant["triton_witnesses"][WITNESS]
        require(launch["triton_launches"] > 0, f"{phase}: missing native Triton launch")
        if profile == "full":
            require(
                participant["graph_witnesses"][WITNESS]["eager_calls"] > 0,
                f"{phase}: missing native eager Triton prefill",
            )
            require(
                participant["replay_buckets"].get("1", 0) > 0,
                f"{phase}: missing native decode replay",
            )


def caches(details, field="triton_witnesses"):
    return [rank[field][WITNESS]["compiled_cache_entries"] for rank in graph.workers(details)]


def compiled_by_rank(out, startup):
    counts = []
    for worker in startup["workers"]:
        path = out / f"triton-compile-{worker['pid']}.jsonl"
        if path.is_file():
            events = [json.loads(line) for line in path.read_text().splitlines()]
            require(
                all(
                    event["pid"] == worker["pid"] and event["device"] == worker["rank"]
                    for event in events
                ),
                "Triton compiler trace crossed worker rank",
            )
            counts.append(len(events))
        else:
            counts.append(0)
    return counts


def jit_binding(details):
    binding = details["bindings"][TARGET]
    require(binding["kind"] == "triton_jit", "resolved target is not the pinned JIT function")
    return binding


def resource_cycles(args, evidence, box, lab, parent, candidate, source):
    reference = {"A": parent[0], "B": candidate[0]}
    patch_ids = []
    records = []
    evidence["resource_cycles"] = records
    for cycle in range(1, 4):
        for variant in ("A", "B"):
            patch_id = f"resource-triton-{cycle}-{variant}"
            patch_ids.append(patch_id)
            text = candidate_source(source, equivalent=variant == "A")
            patch = tp4.spec(box, "worker", MODULE, TARGET, text, patch_id)
            record = {"round": cycle, "variant": variant}
            records.append(record)
            start = monotonic()
            record["install"] = box.install(patch, rebuild=["recapture"], sizes=[1])
            record["install_seconds"] = monotonic() - start
            ok(record["install"])
            details = graph.check(box, evidence, patch_id + "_active")
            sample = {key: details["output"][key] for key in ("token_ids", "text")}
            require(sample == reference[variant], "resource-cycle candidate output disagrees")
            all_native_witnesses(details, patch_id, "full")
            sleep(5)
            before = compiled_by_rank(args.output, lab.startup)
            start = monotonic()
            record["uninstall"] = box.uninstall(patch_id)
            record["uninstall_seconds"] = monotonic() - start
            ok(record["uninstall"])
            details = graph.check(box, evidence, patch_id + "_restored")
            restored = {key: details["output"][key] for key in ("token_ids", "text")}
            require(restored == parent[0], "resource-cycle undo changed parent native output")
            require(
                compiled_by_rank(args.output, lab.startup) == before,
                "resource-cycle undo entered native compiler",
            )
            all_native_witnesses(details, patch_id + " restored", "full")
            sleep(5)
    evidence["allocator_boundary_samples"] = graph.read_resource_samples(
        args, lab.startup, patch_ids
    )


def observe_sparse(args, evidence, box, lab):
    # This optional extension runs after all ordinary eager acceptance evidence.
    marker = args.output / "ep-probe-arm.json"
    trace = args.output / "ep-probe-routing.jsonl"
    summary = {"scope": "native final-stage stack, instrumented real routing observation"}
    evidence["optional_sparse"] = summary
    qualified = "ep_route_probe:received_expert"
    prompt = "The following table lists countries, dates, instruments and quantities: " * 24

    def armed(phase, expert, layer):
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps({"phase": phase, "expert": expert, "layer": layer}))
        temporary.replace(marker)

    def rows():
        return (
            [json.loads(line) for line in trace.read_text().splitlines()] if trace.is_file() else []
        )

    def send(phase, expert, layer, policy=None):
        armed(phase, expert, layer)
        try:
            payload = {
                "prompt": prompt,
                "observe_targets": [qualified],
                "sampling_params": {"max_tokens": 1, "temperature": 0.0},
            }
            if policy:
                payload["witness_policy"] = policy
            return box.check("generate", payload)
        finally:
            marker.unlink(missing_ok=True)

    try:
        selected = None
        for expert in (0, 128, 256, 384):
            calibration = send("calibration", expert, None)
            summary.setdefault("calibration_receipts", []).append(calibration)
            ok(calibration)
            observed = [
                event
                for event in rows()
                if event["expert"] == expert and event["phase"] == "calibration"
            ]
            if observed:
                first = observed[0]
                selected = (expert, first["layer"])
                break
        require(selected is not None, "probe did not find a routed expert in calibration")
        expert, layer = selected
        summary["selected_expert"] = expert
        summary["selected_layer"] = layer
        summary["any_rank"] = send("fixed_any", expert, layer)
        summary["all_ranks"] = send("fixed_all", expert, layer, "all_ranks")
        first, second = [
            ok(summary[key])["witnesses"][qualified] for key in ("any_rank", "all_ranks")
        ]
        require(
            first["policy_satisfied"] and first["witness_uneven"] and len(first["ranks_hit"]) == 1,
            "native target did not demonstrate a one-owner positive route",
        )
        require(
            not second["policy_satisfied"]
            and second["witness_uneven"]
            and second["ranks_hit"] == first["ranks_hit"],
            "all-rank policy did not reject genuine sparsity",
        )
        fixed = [event for event in rows() if event["phase"].startswith("fixed_")]
        summary["native_routing_evidence"] = fixed
        rank = first["ranks_hit"][0]
        pid = lab.startup["workers"][rank]["pid"]
        require(
            {event["phase"] for event in fixed} == {"fixed_any", "fixed_all"}
            and all(
                event["pid"] == pid
                and event["layer"] == layer
                and event["expert"] == expert
                and event["native_received_tokens"] > 0
                for event in fixed
            ),
            "native routed count did not bind to witnessed rank and each request",
        )
        summary["complete"] = True
    except Exception as exc:
        summary["complete"] = False
        summary["failure"] = f"{type(exc).__name__}: {exc}"


def run_hot(args, evidence):
    tp4.ENGINE_ARGS = graph.GRAPH_ARGS
    graph.MODULE, graph.TARGET, graph.WITNESS = MODULE, TARGET, WITNESS
    with tp4.managed(args, evidence) as (box, lab):
        source = ok(box.source(MODULE))
        original_hash = jit_binding(source)["code_hash"]
        amended = candidate_source(source["source"])
        (args.output / "candidate-graph.py").write_text(amended)
        evidence.update(
            parent_source_hash=source["source_hash"],
            candidate_source_hash=hashlib.sha256(amended.encode()).hexdigest(),
            parent_code_hash=original_hash,
        )
        parent = graph.issue_single(lab, args.model)
        evidence["parent"] = parent
        parent_check = graph.check(box, evidence, "baseline_jit")
        all_native_witnesses(parent_check, "baseline", args.profile)
        baseline_cache_counts = caches(parent_check)
        require(
            all(count > 0 for count in baseline_cache_counts),
            "parent JIT did not expose compiled caches",
        )
        evidence["parent_cache_counts"] = baseline_cache_counts
        evidence["compile_parent"] = compiled_by_rank(args.output, lab.startup)
        require(
            all(count > 0 for count in evidence["compile_parent"]), "parent compiler trace missing"
        )
        if args.profile == "full":
            graph.require_graph_log(args.output / "service-1")

        invalid = source["source"].replace("BLOCK: tl.constexpr", "BLOCK_RENAMED: tl.constexpr", 1)
        require(invalid != source["source"], "did not find original constexpr name")
        bad = tp4.spec(box, "worker", MODULE, TARGET, invalid, "constexpr-signature-refusal")
        proof = (
            box.install(bad, rebuild=["recapture"], sizes=[1])
            if args.profile == "full"
            else box.install(bad)
        )
        evidence["constexpr_refusal"] = proof
        require(
            proof["phase"] == "rejected" and not box.isolated, "constexpr ABI mutation was admitted"
        )
        require(
            graph.issue_single(lab, args.model) == parent, "constexpr refusal changed parent output"
        )

        if args.profile == "eager":
            equivalent = candidate_source(source["source"], equivalent=True)
            probe = tp4.spec(box, "worker", MODULE, TARGET, equivalent, "equivalent-eager")
            evidence["equivalent_install"] = box.install(probe)
            ok(evidence["equivalent_install"])
            require(
                graph.issue_single(lab, args.model) == parent,
                "equivalent kernel changed eager output",
            )
            equivalent_check = graph.check(box, evidence, "equivalent_eager")
            all_native_witnesses(equivalent_check, "equivalent", "eager")
            ok(box.uninstall("equivalent-eager"))
            require(
                graph.issue_single(lab, args.model) == parent,
                "equivalent undo did not restore output",
            )
            evidence["compile_parent"] = compiled_by_rank(args.output, lab.startup)

        patch = tp4.spec(box, "worker", MODULE, TARGET, amended, "triton-selective-rebuild")
        options = {"rebuild": ["recapture"], "sizes": [1]} if args.profile == "full" else {}
        evidence["installed"] = box.install(patch, **options)
        installed = ok(evidence["installed"])
        revised_hash = jit_binding(ok(box.source(MODULE)))["code_hash"]
        require(revised_hash != original_hash, "activated JIT hash did not advance")
        if args.profile == "full":
            for participant in graph.workers(installed):
                captures = participant["graphs"]
                require(captures["captured_sizes"] == [1], "wrong native captured bucket")
                require(
                    captures["recorded_capture_calls"].get(WITNESS, 0) > 0,
                    "candidate JIT not launched during native capture",
                )
                compiled = captures["triton"][WITNESS]
                require(
                    compiled["compiled_cache_entries"] > 0 and compiled["triton_launches"] > 0,
                    "candidate Triton compilation or pre-run hook absent in capture",
                )
        candidate = graph.issue_single(lab, args.model)
        evidence["candidate"] = candidate
        require(candidate != parent, "candidate JIT did not alter the measured output")
        observed = graph.check(box, evidence, "candidate_jit")
        all_native_witnesses(observed, "candidate", args.profile)
        for participant in graph.workers(observed):
            if args.profile == "full":
                require(
                    participant["graph_witnesses"][WITNESS]["replay_calls"] > 0,
                    "candidate not observed in real native replay",
                )
            launch = participant["triton_witnesses"][WITNESS]
            require(
                launch["triton_launches"] > 0
                and launch["compiled_cache_entries"] > 0
                and launch["launch_sites"],
                "candidate pre-run hook or cache proof absent on a rank",
            )
        zero = graph.check(box, evidence, "tokenize_zero", tokenize=True)
        require(zero["witnesses"][WITNESS]["calls"] == 0, "tokenize launched the native kernel")

        evidence["compile_candidate"] = compiled_by_rank(args.output, lab.startup)
        require(
            all(
                new > old
                for old, new in zip(
                    evidence["compile_parent"], evidence["compile_candidate"], strict=True
                )
            ),
            "candidate did not enter native compiler cache-miss path on every rank",
        )
        evidence["uninstalled"] = box.uninstall()
        undone = ok(evidence["uninstalled"])
        require(
            caches(undone, "triton") == baseline_cache_counts,
            "undo did not immediately restore original compiled cache on every rank",
        )
        restored_source = ok(box.source(MODULE))
        require(
            restored_source["source_hash"] == source["source_hash"]
            and jit_binding(restored_source)["code_hash"] == original_hash,
            "undo did not restore original JIT source and code hash",
        )
        require(
            graph.issue_single(lab, args.model) == parent, "undo changed original decoded outputs"
        )
        restored = graph.check(box, evidence, "restored_jit")
        all_native_witnesses(restored, "restored", args.profile)
        require(
            caches(restored) == baseline_cache_counts,
            "restored eager path recompiled instead of using original cache",
        )
        evidence["compile_after_uninstall"] = compiled_by_rank(args.output, lab.startup)
        require(
            evidence["compile_after_uninstall"] == evidence["compile_candidate"],
            "uninstall or restored native generation entered the compiler",
        )

        if args.profile == "eager":
            bad = tp4.spec(box, "worker", MODULE, TARGET, "def broken(", "invalid-kernel-source")
            evidence["syntax_fault"] = box.install(bad)
            require(
                evidence["syntax_fault"]["phase"] == "rejected" and not box.isolated,
                "invalid Triton source compromised eager admission",
            )
            require(
                graph.issue_single(lab, args.model) == parent,
                "syntax refusal changed eager baseline",
            )
            if os.environ.get("BOX_TEST_EP_PROBE") == "1":
                observe_sparse(args, evidence, box, lab)
            return

        fault = tp4.spec(box, "worker", MODULE, TARGET, amended, "triton-after-capture-failure")
        evidence["capture_fault"] = box.install(fault, rebuild=["recapture"], sizes=[2])
        marker = args.output / "aclgraph-rank-fault.json"
        require(marker.is_file(), "native capture fault fixture did not observe the selected rank")
        evidence["fault_injection"] = json.loads(marker.read_text())
        require(
            evidence["capture_fault"]["code"] == "rolled_back" and not box.isolated,
            "post-capture failure did not reverse the Triton graph/cache transaction",
        )
        fault_restored = graph.check(box, evidence, "fault_restored_jit")
        all_native_witnesses(fault_restored, "fault rollback", args.profile)
        require(
            caches(fault_restored) == baseline_cache_counts
            and graph.issue_single(lab, args.model) == parent,
            "post-capture failure did not preserve baseline compiled caches and output",
        )
        resource_cycles(args, evidence, box, lab, parent, candidate, source["source"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("hot", "cold-parent", "cold-candidate"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lease", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--profile", choices=("full", "eager"), default="full")
    args = parser.parse_args()
    if args.profile == "eager":
        if os.environ.get("BOX_TEST_EP_PROBE") == "1":
            args.config_extras = {"module_prefixes": ("vllm_ascend.", "vllm.", "ep_route_probe")}
        graph.GRAPH_ARGS = {
            **tp4.ENGINE_ARGS,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "compilation_config": {"mode": 0, "cudagraph_mode": "NONE"},
            "additional_config": {"ascend_compilation_config": {"enable_npugraph_ex": False}},
        }
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "arm": args.arm,
        "profile": args.profile,
        "engine_args": graph.GRAPH_ARGS,
        "deadline": args.deadline,
    }
    try:
        graph.MODULE = MODULE
        (run_hot if args.arm == "hot" else graph.run_cold)(args, evidence)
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
