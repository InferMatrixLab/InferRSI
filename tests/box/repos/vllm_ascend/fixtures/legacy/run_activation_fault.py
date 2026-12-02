"""Execute the current release's acceptance program with one supplemental fault."""

import json
import os

import run_ascend_eager as qa

module = "vllm.model_executor.models.qwen3"
target = "Qwen3ForCausalLM.forward"


def run_activation_fault(args, evidence):
    mode = os.environ["INFERRSI_ACTIVATION_FIXTURE_MODE"]
    with qa.session(args, evidence, engine_overrides={"enable_prefix_caching": False}) as (
        box,
        lab,
    ):
        parent = qa.run_check(box, evidence, "parent", observe_targets=[qa.PRIMARY_WITNESS])
        old_receipt = evidence["checks"]["parent"]
        initial = box.identity
        source = qa.ok(box.source(module))
        qa.require(source["registered"] is False, "supplemental target started registered")
        amended = qa.equivalent_noop_variant(source["source"], target, marker=11)
        patch = qa.make_patch(
            box, module, source, "supplemental-first-activation", (target,), amended
        )
        outcome = box.install(patch)
        evidence["injected_install"] = outcome
        proof = json.loads((args.output.parent / "activation-worker-reply.json").read_text())
        injection = json.loads((args.output.parent / "activation-injected.json").read_text())
        evidence["raw_worker_summary"] = proof
        evidence["injection"] = injection
        qa.require(injection["mode"] == mode, "injection reported the wrong mode")
        qa.require(
            injection["wrote_partial_code"] is (mode == "partial"),
            "injection wrote unexpected code",
        )
        qa.require(
            proof["worker_pid"] == injection["worker_pid"] == evidence["startup"]["worker"]["pid"],
            "fault did not occur in the initial owned worker",
        )
        qa.require(
            proof["code"] == proof["phase"] == "in_doubt"
            and proof["endpoint_isolated"]
            and not proof["registered"]
            and proof["canonical_restored"]
            and not proof["cache_cleared"],
            "worker did not isolate and restore canonical code without adding a registration",
        )
        qa.require(outcome["code"] == "in_doubt" and box.isolated, "Box did not isolate")
        qa.require(box.source(module)["code"] == "in_doubt", "isolated Box admitted source")
        qa.require(not box.accept_evidence(old_receipt), "isolated Box accepted old evidence")
        evidence["respawn"] = box.reset("respawn")
        qa.ok(evidence["respawn"])
        evidence["old_cleanup"] = lab.cleanup_proof
        evidence["startup_after_respawn"] = lab.startup
        qa.require(evidence["old_cleanup"]["domain_empty"] is True, "old process domain survived")
        qa.require(box.identity.instance_id != initial.instance_id, "did not start a new worker")
        qa.require(not box.accept_evidence(old_receipt), "fresh Box accepted old evidence")
        recovered = qa.run_check(
            box,
            evidence,
            "after_respawn",
            observe_targets=[qa.PRIMARY_WITNESS],
            startup=evidence["startup_after_respawn"],
        )
        qa.require(
            recovered["output"]["token_ids"] == parent["output"]["token_ids"]
            and recovered["output"]["text"] == parent["output"]["text"],
            "new worker output did not match the prior parent",
        )


qa.arm_fault_recovery = run_activation_fault
qa.main()
