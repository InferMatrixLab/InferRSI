"""External 6-Arm Ascend single-NPU eager qualification driver.

Strict image/weight attestation, fixed package versions, source roots, and
hot-vs-cold deterministic comparison live here in the external acceptance layer,
feeding an opt-in strict ``VllmAscendConfig`` into the generic ``VllmAscendLab``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

from ascend_eager_attestation import load_inputs, verify_mounted_inputs

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, source_hash
from inferrsi.box.repos.vllm_ascend import VllmAscendConfig, VllmAscendLab
from inferrsi.box.repos.vllm_ascend.config import DEFAULT_DISTRIBUTIONS
from inferrsi.harness.executor.local_process import supervised_service

PROMPT = "The capital of France is"
SECOND_PROMPT = "The largest planet in the solar system is"
PRIMARY_MODULE = "vllm_ascend.worker.v2.model_runner"
PRIMARY_TARGET = "NPUModelRunner.sample"
PRIMARY_WITNESS = f"{PRIMARY_MODULE}:{PRIMARY_TARGET}"
DEFAULT_MISS_WITNESS = f"{PRIMARY_MODULE}:NPUModelRunner.pool"
DEFAULT_SECONDARY_CANDIDATES = (
    ("vllm.model_executor.models.qwen3", "Qwen3ForCausalLM.forward"),
    ("vllm.model_executor.models.qwen3", "Qwen3Model.forward"),
    ("vllm_ascend.worker.worker", "NPUWorker.sample_tokens"),
    ("vllm_ascend.worker.worker", "NPUWorker.execute_model"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner.sample"),
)


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def ok(result: dict) -> dict:
    require(result["code"] == "ok", f"{result['operation']} returned {result['code']}: {result}")
    return result["details"]


def sample_variant(source: str, *, zero_sample_input: bool) -> str:
    """Rewrite ``NPUModelRunner.sample`` into an equivalent or visibly zeroed candidate."""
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
                and call.args
                and ast.unparse(call.args[0]) == "hidden_states"
            ):
                returns.append(statement)
    (selected,) = returns
    if zero_sample_input:
        selected.value.args[0] = ast.parse("hidden_states * 0", mode="eval").body
    lines = source.splitlines(keepends=True)
    indent = " " * selected.col_offset
    statement = f"{indent}result = {ast.unparse(selected.value)}\n"
    returned = f"{indent}return result\n"
    lines[selected.lineno - 1 : selected.end_lineno] = [statement, returned]
    return "".join(lines)


def _find_function_node(tree: ast.Module, target: str) -> ast.FunctionDef:
    parts = target.split(".")
    parent: ast.AST = tree
    for index, part in enumerate(parts):
        kind = ast.FunctionDef if index == len(parts) - 1 else ast.ClassDef
        matches = [
            node
            for node in getattr(parent, "body", [])
            if isinstance(node, kind) and node.name == part
        ]
        require(len(matches) == 1, f"target {target!r} has no unique definition")
        parent = matches[0]
    assert isinstance(parent, ast.FunctionDef)
    return parent


def equivalent_noop_variant(source: str, target: str, *, marker: int = 1) -> str:
    """Insert a harmless local assignment after any docstring for an arbitrary function/method."""
    tree = ast.parse(source)
    node = _find_function_node(tree, target)
    body = node.body
    require(bool(body), f"target {target!r} has an empty body")
    has_doc = (
        isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    )
    anchor = body[1] if has_doc and len(body) > 1 else body[0]
    indent = " " * anchor.col_offset
    lines = source.splitlines(keepends=True)
    insert_at = (anchor.end_lineno if has_doc and len(body) == 1 else anchor.lineno - 1)
    assert insert_at is not None
    lines.insert(insert_at, f"{indent}_box_equiv_marker = {marker}\n")
    return "".join(lines)


class LateDeliveryLab(VllmAscendLab):
    """Test double that delays one settled worker reply past the controller deadline."""

    delay_reply = False

    def exchange(self, data, deadline, cancellation):
        reply = super().exchange(data, deadline, cancellation)
        if self.delay_reply:
            self.delay_reply = False
            sleep(max(0.0, deadline - monotonic()) + 0.05)
        return reply


def build_config(
    args: argparse.Namespace,
    *,
    engine_overrides: dict | None = None,
    max_tokens: int | None = None,
) -> VllmAscendConfig:
    base_engine_args = {
        "dtype": "bfloat16",
        "enforce_eager": True,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "enable_expert_parallel": False,
        "distributed_executor_backend": "mp",
        "max_model_len": 512,
        "max_num_batched_tokens": 512,
        "max_num_seqs": 2,
        "gpu_memory_utilization": 0.2,
        "enable_prefix_caching": True,
        "enable_lora": False,
        "seed": 1024,
        "disable_log_stats": True,
    }
    if engine_overrides:
        base_engine_args.update(engine_overrides)
    tokens = args.max_tokens if max_tokens is None else max_tokens
    return VllmAscendConfig(
        model=args.model,
        engine_args=base_engine_args,
        default_sampling_params={
            "temperature": 0.0,
            "max_tokens": tokens,
            "ignore_eos": True,
        },
        use_v2_model_runner=True,
        source_roots={"vllm": args.vllm_root, "vllm_ascend": args.ascend_root},
        expected_versions=dict(args.version),
    )


def make_lab(
    args: argparse.Namespace,
    *,
    kind=VllmAscendLab,
    engine_overrides: dict | None = None,
    max_tokens: int | None = None,
) -> VllmAscendLab:
    config = build_config(args, engine_overrides=engine_overrides, max_tokens=max_tokens)

    def launch(argv, attempt):
        return supervised_service(
            argv,
            args.output,
            os.environ.copy(),
            args.output / f"owner-{attempt}",
            {"kind": f"box_ascend_eager_{args.arm}"},
        )

    return kind(config, args.lease, launch)


@contextmanager
def session(
    args: argparse.Namespace,
    evidence: dict,
    *,
    kind=VllmAscendLab,
    engine_overrides: dict | None = None,
    max_tokens: int | None = None,
):
    lab = make_lab(args, kind=kind, engine_overrides=engine_overrides, max_tokens=max_tokens)
    box = None
    try:
        box = Box(lab, timeout=args.timeout)
        evidence["startup"] = lab.startup
        evidence["observed_versions"] = lab.observed_versions
        evidence["observed_paths"] = lab.observed_paths
        yield box, lab
    finally:
        cleaned = box.close() if box is not None else lab.cleanup(monotonic() + args.timeout)
        evidence["final_cleanup"] = lab.cleanup_proof
        require(
            cleaned and lab.cleanup_proof is not None and lab.cleanup_proof["domain_empty"] is True,
            "owned frontend domain was not proven empty",
        )


def make_patch(
    box: Box,
    module: str,
    source_details: dict,
    patch_id: str,
    targets: tuple[str, ...],
    source: str,
) -> PatchSpec:
    identity = box.identity
    return PatchSpec(
        patch_id,
        module,
        identity.instance_id,
        identity.generation,
        source_details["source_hash"],
        targets,
        source,
    )


def run_check(
    box: Box,
    evidence: dict,
    name: str,
    *,
    workload: str = "generate",
    prompt: str | None = PROMPT,
    prompts: list[str] | None = None,
    sampling_params: dict | None = None,
    observe_targets: list[str] | None = None,
    startup: dict | None = None,
) -> dict:
    payload: dict = {}
    if prompts is not None:
        payload["prompts"] = prompts
    else:
        payload["prompt"] = prompt
    if sampling_params is not None and workload == "generate":
        payload["sampling_params"] = sampling_params
    if observe_targets is not None:
        payload["observe_targets"] = observe_targets
    result = box.check(workload, payload)
    details = ok(result)
    require(box.accept_evidence(result), f"{name} evidence was not accepted for active generation")
    active_startup = evidence["startup"] if startup is None else startup
    worker = active_startup["worker"]
    for proof in details["witnesses"].values():
        require(
            all(proof[key] == worker[key] for key in ("pid", "rank", "device")),
            f"{name} witness crossed worker identity",
        )
    evidence["checks"][name] = result
    return details


def select_secondary_target(args: argparse.Namespace, box: Box) -> tuple[str, str, dict]:
    """Locate a second distinct module/target that is loaded, patchable, and hit on generate."""
    if args.secondary_module and args.secondary_target:
        candidates = ((args.secondary_module, args.secondary_target),)
    else:
        candidates = DEFAULT_SECONDARY_CANDIDATES
    for mod_name, target_name in candidates:
        if mod_name == PRIMARY_MODULE:
            continue
        src_reply = box.source(mod_name)
        if src_reply["code"] != "ok":
            continue
        details = src_reply["details"]
        if target_name not in details["bindings"]:
            continue
        probe = box.check(
            "generate",
            {
                "prompt": PROMPT,
                "sampling_params": {"temperature": 0.0, "max_tokens": 1, "ignore_eos": True},
                "observe_targets": [f"{mod_name}:{target_name}"],
            },
        )
        if probe["code"] == "ok":
            witness = probe["details"]["witnesses"].get(f"{mod_name}:{target_name}", {})
            if witness.get("hit") is True and witness.get("calls", 0) > 0:
                return mod_name, target_name, details
    raise RuntimeError(
        "could not locate an executed secondary target in a second module; "
        "pass --secondary-module and --secondary-target explicitly"
    )


def arm_hot(args: argparse.Namespace, evidence: dict) -> None:
    """Arm 1: Cross-module hot-patch closed loop (>= 2 modules, multi-token, chain, reset)."""
    with session(args, evidence) as (box, _):
        base_primary = ok(box.source(PRIMARY_MODULE))
        sec_module, sec_target, base_secondary = select_secondary_target(args, box)
        sec_witness = f"{sec_module}:{sec_target}"
        evidence["primary_target"] = PRIMARY_WITNESS
        evidence["secondary_target"] = sec_witness
        evidence["parent_source_hashes"] = {
            PRIMARY_MODULE: base_primary["source_hash"],
            sec_module: base_secondary["source_hash"],
        }

        # 1. Repeatable multi-token A/A baseline check.
        base_1 = run_check(box, evidence, "parent", observe_targets=[PRIMARY_WITNESS, sec_witness])
        base_2 = run_check(
            box, evidence, "parent_repeat", observe_targets=[PRIMARY_WITNESS, sec_witness]
        )
        require(
            base_1["output"]["token_ids"] == base_2["output"]["token_ids"]
            and base_1["output"]["text"] == base_2["output"]["text"],
            "warm A/A baseline output diverged",
        )
        require(
            len(base_1["output"]["token_ids"]) == args.max_tokens,
            "baseline did not generate the expected multi-token length",
        )
        require(
            base_1["witnesses"][PRIMARY_WITNESS]["calls"] > 0
            and base_1["witnesses"][sec_witness]["calls"] > 0,
            "baseline did not witness both primary and secondary targets",
        )
        base_tokens = base_1["output"]["token_ids"]
        base_text = base_1["output"]["text"]

        # 2. Prepare and persist candidate module artifacts for independent cold-parity arms.
        equiv_primary_src = sample_variant(base_primary["source"], zero_sample_input=False)
        visible_primary_src = sample_variant(base_primary["source"], zero_sample_input=True)
        equiv_secondary_src = equivalent_noop_variant(
            base_secondary["source"], sec_target, marker=1
        )
        for label, src in (
            ("sample_equivalent", equiv_primary_src),
            ("sample_visible", visible_primary_src),
            ("secondary_equivalent", equiv_secondary_src),
        ):
            (args.output / f"{label}.py").write_text(src, encoding="utf-8")
            evidence["candidate_sources"][label] = source_hash(src)

        # 3. Equivalent rewrite on primary module: bit-exact output, calls > 0, new code_hash.
        p_equiv = make_patch(
            box,
            PRIMARY_MODULE,
            base_primary,
            "sample-equivalent",
            (PRIMARY_TARGET,),
            equiv_primary_src,
        )
        evidence["install_sample_equivalent"] = box.install(p_equiv)
        ok(evidence["install_sample_equivalent"])
        after_equiv = ok(box.source(PRIMARY_MODULE))
        require(
            after_equiv["source_hash"] == evidence["candidate_sources"]["sample_equivalent"],
            "equivalent primary candidate did not load",
        )
        chk_equiv = run_check(
            box, evidence, "equivalent", observe_targets=[PRIMARY_WITNESS, sec_witness]
        )
        require(
            chk_equiv["output"]["token_ids"] == base_tokens
            and chk_equiv["output"]["text"] == base_text,
            "equivalent primary rewrite changed output",
        )
        require(
            chk_equiv["witnesses"][PRIMARY_WITNESS]["calls"] > 0,
            "equivalent primary rewrite did not report positive witness calls",
        )

        # 4. Visible rewrite on primary module: output changes, calls > 0.
        p_visible = make_patch(
            box,
            PRIMARY_MODULE,
            after_equiv,
            "sample-visible",
            (PRIMARY_TARGET,),
            visible_primary_src,
        )
        evidence["install_sample_visible"] = box.install(p_visible)
        ok(evidence["install_sample_visible"])
        chk_vis = run_check(
            box, evidence, "candidate", observe_targets=[PRIMARY_WITNESS, sec_witness]
        )
        vis_tokens = chk_vis["output"]["token_ids"]
        vis_text = chk_vis["output"]["text"]
        require(vis_tokens != base_tokens, "visible candidate did not change output tokens")
        require(
            chk_vis["witnesses"][PRIMARY_WITNESS]["calls"] > 0,
            "visible candidate did not report positive witness calls",
        )

        # 5. Cross-module chained second patch on secondary module/target.
        p_sec = make_patch(
            box,
            sec_module,
            base_secondary,
            "secondary-equivalent",
            (sec_target,),
            equiv_secondary_src,
        )
        evidence["install_secondary_equivalent"] = box.install(p_sec)
        ok(evidence["install_secondary_equivalent"])
        chk_chain = run_check(
            box, evidence, "chained_cross_module", observe_targets=[PRIMARY_WITNESS, sec_witness]
        )
        require(
            chk_chain["output"]["token_ids"] == vis_tokens
            and chk_chain["output"]["text"] == vis_text,
            "secondary equivalent rewrite altered visible candidate output",
        )
        require(
            chk_chain["witnesses"][PRIMARY_WITNESS]["calls"] > 0
            and chk_chain["witnesses"][sec_witness]["calls"] > 0,
            "chained cross-module check missed one of the two patched targets",
        )
        require(
            chk_chain["witnesses"][sec_witness]["code_hash"]
            != base_secondary["bindings"][sec_target]["code_hash"],
            "secondary target code_hash did not reflect the installed patch",
        )

        # 6. Layer-by-layer uninstall back to exact parent across both modules.
        evidence["uninstall_secondary"] = box.uninstall()
        require(
            ok(evidence["uninstall_secondary"])["removed_patch_ids"] == ["secondary-equivalent"],
            "LIFO uninstall did not remove the secondary cross-module patch",
        )
        restored_sec = ok(box.source(sec_module))
        require(
            restored_sec["source_hash"] == base_secondary["source_hash"]
            and restored_sec["bindings"] == base_secondary["bindings"],
            "secondary module did not restore exact parent source and code_hash",
        )

        evidence["uninstall_primary_all"] = box.uninstall("sample-equivalent")
        require(
            ok(evidence["uninstall_primary_all"])["removed_patch_ids"]
            == ["sample-visible", "sample-equivalent"],
            "selective uninstall did not unwind primary patches",
        )
        restored_primary = ok(box.source(PRIMARY_MODULE))
        require(
            restored_primary["source_hash"] == base_primary["source_hash"]
            and restored_primary["bindings"] == base_primary["bindings"],
            "primary module did not restore exact parent source and code_hash",
        )
        chk_restored = run_check(
            box, evidence, "restored", observe_targets=[PRIMARY_WITNESS, sec_witness]
        )
        require(
            chk_restored["output"]["token_ids"] == base_tokens
            and chk_restored["output"]["text"] == base_text,
            "restored parent output diverged from baseline",
        )

        # 7. reset("state") keeps parent output consistent.
        evidence["reset_state"] = box.reset("state")
        ok(evidence["reset_state"])
        chk_reset = run_check(
            box, evidence, "after_reset_state", observe_targets=[PRIMARY_WITNESS, sec_witness]
        )
        require(
            chk_reset["output"]["token_ids"] == base_tokens
            and chk_reset["output"]["text"] == base_text,
            "output after reset('state') diverged from baseline",
        )


def arm_cold(args: argparse.Namespace, evidence: dict) -> None:
    """Arm 2: Independent cold-start parity for parent or visible candidate."""
    reference = args.hot_evidence
    name = args.candidate
    if name == "parent":
        expected_hash = reference["parent_source_hashes"][PRIMARY_MODULE]
        hot_check = reference["checks"]["parent"]
    elif name == "candidate":
        expected_hash = reference["candidate_sources"]["sample_visible"]
        hot_check = reference["checks"]["candidate"]
    else:
        expected_hash = reference["candidate_sources"]["sample_equivalent"]
        hot_check = reference["checks"]["equivalent"]

    with session(args, evidence) as (box, _):
        loaded = ok(box.source(PRIMARY_MODULE))
        require(loaded["source_hash"] == expected_hash, "cold arm loaded unexpected source hash")
        cold_details = run_check(box, evidence, name, observe_targets=[PRIMARY_WITNESS])
        hot_details = hot_check["details"]
        require(
            hot_check["code"] == "ok" and hot_details["completed"] is True,
            "hot reference check was not completed",
        )
        require(
            cold_details["output"]["token_ids"] == hot_details["output"]["token_ids"]
            and cold_details["output"]["text"] == hot_details["output"]["text"],
            "hot and independent cold outputs differ",
        )
        require(
            cold_details["witnesses"][PRIMARY_WITNESS]["code_hash"]
            == hot_details["witnesses"][PRIMARY_WITNESS]["code_hash"],
            "hot and cold canonical code_hash differ",
        )
        require(
            evidence["observed_versions"] == reference["observed_versions"],
            "hot and cold observed package versions differ",
        )
        evidence["compared_candidate"] = name
        evidence["compared_source_hash"] = expected_hash


def arm_zero_witness(args: argparse.Namespace, evidence: dict) -> None:
    """Arm 3: Real zero-witness negative control on generate + tokenize control."""
    miss_witness = args.miss_target
    with session(args, evidence) as (box, _):
        gen = run_check(
            box,
            evidence,
            "generate_with_unentered_target",
            observe_targets=[PRIMARY_WITNESS, miss_witness],
        )
        require(
            gen["witnesses"][PRIMARY_WITNESS]["hit"] is True
            and gen["witnesses"][PRIMARY_WITNESS]["calls"] > 0,
            "primary sampler was not witnessed during real generate",
        )
        require(
            gen["witnesses"][miss_witness]["hit"] is False
            and gen["witnesses"][miss_witness]["calls"] == 0,
            f"unentered target {miss_witness!r} unexpectedly reported calls > 0",
        )

        tok = run_check(
            box,
            evidence,
            "tokenize_control",
            workload="tokenize",
            observe_targets=[PRIMARY_WITNESS, miss_witness],
        )
        require(tok["output"]["internal_id"] is None, "tokenize unexpectedly had an internal_id")
        require(bool(tok["output"]["token_ids"]), "tokenize returned empty token_ids")
        require(
            tok["witnesses"][PRIMARY_WITNESS]["calls"] == 0
            and tok["witnesses"][miss_witness]["calls"] == 0,
            "tokenize control unexpectedly dispatched model execution",
        )


def arm_config_variety(args: argparse.Namespace, evidence: dict) -> None:
    """Arm 4: Non-default config (prefix caching off, multi-prompt, max_tokens > 1)."""
    overrides = {
        "enable_prefix_caching": False,
        "max_num_seqs": 4,
        "max_model_len": 1024,
        "max_num_batched_tokens": 1024,
    }
    multi_tokens = max(2, args.max_tokens)
    with session(args, evidence, engine_overrides=overrides, max_tokens=multi_tokens) as (box, _):
        base = ok(box.source(PRIMARY_MODULE))
        prompts = [PROMPT, SECOND_PROMPT]
        base_multi = run_check(
            box,
            evidence,
            "multi_prompt_base",
            prompts=prompts,
            observe_targets=[PRIMARY_WITNESS],
        )
        base_outputs = base_multi["output"]["outputs"]
        require(len(base_outputs) == 2, "expected 2 outputs for multi-prompt check")
        require(
            all(len(item["token_ids"]) == multi_tokens for item in base_outputs),
            "multi-prompt check did not return max_tokens > 1 tokens per prompt",
        )
        require(
            base_multi["witnesses"][PRIMARY_WITNESS]["calls"] > 0,
            "multi-prompt base check did not witness primary target",
        )

        visible_src = sample_variant(base["source"], zero_sample_input=True)
        patch = make_patch(
            box, PRIMARY_MODULE, base, "config-variety-visible", (PRIMARY_TARGET,), visible_src
        )
        evidence["install"] = box.install(patch)
        installed = ok(evidence["install"])
        require(
            installed["reset_items"] == ["requests"]
            and installed["prefix_cache_enabled"] is False
            and installed["prefix_cache_reset"] is False,
            "install did not record disabled prefix cache reset honestly",
        )

        after_multi = run_check(
            box,
            evidence,
            "multi_prompt_patched",
            prompts=prompts,
            observe_targets=[PRIMARY_WITNESS],
        )
        patched_outputs = after_multi["output"]["outputs"]
        require(
            [item["token_ids"] for item in patched_outputs]
            != [item["token_ids"] for item in base_outputs],
            "patched candidate did not change multi-prompt output",
        )
        require(
            after_multi["witnesses"][PRIMARY_WITNESS]["calls"] > 0,
            "patched multi-prompt check missed witness",
        )

        evidence["uninstall"] = box.uninstall()
        ok(evidence["uninstall"])
        restored_multi = run_check(
            box,
            evidence,
            "multi_prompt_restored",
            prompts=prompts,
            observe_targets=[PRIMARY_WITNESS],
        )
        require(
            [item["token_ids"] for item in restored_multi["output"]["outputs"]]
            == [item["token_ids"] for item in base_outputs],
            "uninstall did not restore multi-prompt baseline output",
        )


def arm_graph_refusal(args: argparse.Namespace, evidence: dict) -> None:
    """Arm 5: Graph/compilation mode via engine_args must fail closed with restart_required."""
    graph_overrides = {
        "enforce_eager": False,
        "compilation_config": {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1],
        },
    }
    try:
        with session(args, evidence, engine_overrides=graph_overrides):
            raise RuntimeError("graph startup wrongly admitted the single-NPU eager adapter")
    except BoxError as exc:
        require(
            exc.code == "restart_required" and "graph or compilation path" in str(exc),
            f"graph rejection returned unexpected error: {exc.code}: {exc}",
        )
        evidence["refused"] = {"code": exc.code, "reason": str(exc)}


def arm_fault_recovery(args: argparse.Namespace, evidence: dict) -> None:
    """Arm 6: Tier-1 recoverable errors (no isolation) then Tier-2 late-delivery isolation."""
    with session(args, evidence, kind=LateDeliveryLab) as (box, lab):
        base = ok(box.source(PRIMARY_MODULE))
        require(
            base["source_hash"] == args.hot_evidence["parent_source_hashes"][PRIMARY_MODULE],
            "fault-recovery arm did not start from the frozen parent",
        )
        parent_details = run_check(box, evidence, "parent", observe_targets=[PRIMARY_WITNESS])
        parent_receipt = evidence["checks"]["parent"]
        parent_tokens = parent_details["output"]["token_ids"]

        # Phase 1: Recoverable errors must NOT isolate the engine.
        bad_syntax = make_patch(
            box,
            PRIMARY_MODULE,
            base,
            "bad-syntax",
            (PRIMARY_TARGET,),
            "class NPUModelRunner:\n    def sample(self:\n",
        )
        evidence["recoverable_syntax"] = box.install(bad_syntax)
        require(
            evidence["recoverable_syntax"]["code"] == "restart_required" and not box.isolated,
            "syntax error unexpectedly isolated the engine",
        )

        stale_base = replace(
            make_patch(
                box,
                PRIMARY_MODULE,
                base,
                "stale-base",
                (PRIMARY_TARGET,),
                sample_variant(base["source"], zero_sample_input=False),
            ),
            base_hash="0" * 64,
        )
        evidence["recoverable_stale_base"] = box.install(stale_base)
        require(
            evidence["recoverable_stale_base"]["code"] == "base_mismatch" and not box.isolated,
            "stale base_hash unexpectedly isolated the engine",
        )

        # Valid hot patch still succeeds after recoverable errors.
        equiv_src = sample_variant(base["source"], zero_sample_input=False)
        evidence["install_after_recoverable"] = box.install(
            make_patch(box, PRIMARY_MODULE, base, "post-recoverable", (PRIMARY_TARGET,), equiv_src)
        )
        ok(evidence["install_after_recoverable"])
        post_rec = run_check(
            box, evidence, "check_after_recoverable", observe_targets=[PRIMARY_WITNESS]
        )
        require(
            post_rec["output"]["token_ids"] == parent_tokens
            and post_rec["witnesses"][PRIMARY_WITNESS]["calls"] > 0,
            "engine failed to run valid hot patch after recoverable errors",
        )
        ok(box.uninstall())

        # Phase 2: Unrecoverable fault (late delivery) isolates until verified respawn.
        original_identity = box.identity
        visible_src = sample_variant(base["source"], zero_sample_input=True)
        lab.delay_reply = True
        delayed = box.install(
            make_patch(box, PRIMARY_MODULE, base, "late-install", (PRIMARY_TARGET,), visible_src)
        )
        evidence["expired"] = delayed
        evidence["diagnostics"] = list(box.diagnostics)
        require(delayed["code"] == "in_doubt" and box.isolated, "late reply did not isolate box")
        require(
            any(
                item["reason"] == "late_receipt" and item.get("phase") == "committed"
                for item in box.diagnostics
            ),
            "no late committed install receipt retained in diagnostics",
        )
        require(
            box.source(PRIMARY_MODULE)["code"] == "in_doubt",
            "isolated box still admitted commands",
        )
        require(
            not box.accept_evidence(parent_receipt),
            "isolated box still accepted old activation evidence",
        )

        evidence["respawn"] = box.reset("respawn")
        evidence["old_cleanup"] = lab.cleanup_proof
        ok(evidence["respawn"])
        require(
            evidence["old_cleanup"] is not None and evidence["old_cleanup"]["domain_empty"] is True,
            "old process domain survived respawn",
        )
        require(
            box.identity.instance_id != original_identity.instance_id,
            "respawn reused the old instance ID",
        )
        require(
            not box.accept_evidence(parent_receipt),
            "respawned box accepted old activation evidence",
        )
        evidence["startup_after_respawn"] = lab.startup
        after_respawn = run_check(
            box,
            evidence,
            "after_respawn",
            observe_targets=[PRIMARY_WITNESS],
            startup=evidence["startup_after_respawn"],
        )
        require(
            after_respawn["output"]["token_ids"] == parent_tokens,
            "respawn did not restore parent output",
        )


def compare_inputs(reference: dict, evidence: dict) -> None:
    require(reference["arm"] == "hot" and "failure" not in reference, "invalid hot arm reference")
    for key in ("inputs", "lease_id", "prompt", "max_tokens", "versions"):
        require(reference[key] == evidence[key], f"qualification arms differ on {key}")
    require(
        reference["owner"]["container_id"] != evidence["owner"]["container_id"],
        "independent arm reuses the hot container",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        choices=(
            "hot",
            "cold",
            "zero-witness",
            "config-variety",
            "graph-refusal",
            "fault-recovery",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--vllm-root", required=True)
    parser.add_argument("--ascend-root", required=True)
    parser.add_argument(
        "--version", nargs=2, action="append", metavar=("PACKAGE", "VERSION"), required=True
    )
    parser.add_argument("--lease", required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--input-attestation", type=Path, required=True)
    parser.add_argument("--attestation-sha256", required=True)
    parser.add_argument("--owner-proof", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", choices=("parent", "equivalent", "candidate"))
    parser.add_argument("--secondary-module")
    parser.add_argument("--secondary-target")
    parser.add_argument("--miss-target", default=DEFAULT_MISS_WITNESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if sorted(name for name, _ in args.version) != sorted(DEFAULT_DISTRIBUTIONS):
        parser.error("supply vllm, vllm-ascend, torch, and torch-npu versions exactly once")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if bool(args.secondary_module) != bool(args.secondary_target):
        parser.error("supply --secondary-module and --secondary-target together")
    if args.arm == "cold" and (args.reference is None or args.candidate is None):
        parser.error("the cold arm needs --reference and --candidate")
    if args.arm != "hot" and args.reference is None:
        parser.error("supply the completed hot arm evidence.json as --reference")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "arm": args.arm,
        "checks": {},
        "candidate_sources": {},
        "prompt": PROMPT,
        "max_tokens": args.max_tokens,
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
        handlers = {
            "hot": arm_hot,
            "cold": arm_cold,
            "zero-witness": arm_zero_witness,
            "config-variety": arm_config_variety,
            "graph-refusal": arm_graph_refusal,
            "fault-recovery": arm_fault_recovery,
        }
        handlers[args.arm](args, evidence)
    except BaseException as exc:
        evidence["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (args.output / "evidence.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
