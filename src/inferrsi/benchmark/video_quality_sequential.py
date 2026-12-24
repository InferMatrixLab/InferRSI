"""Incremental generation, supervised scoring and independently replayable stopping."""

import os
import random
import sys
import uuid
from collections import Counter
from fractions import Fraction

from .artifacts import atomic_write_json, sha256
from .validators import vbench, vbench_context
from .validators import vbench_sequential as seq
from .video_quality import execute, run_stage


def _frozen(path, value):
    if path.exists():
        if vbench.read(path) != value:
            raise ValueError("Frozen sequential execution input changed")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, value)


def _receipt(directory, stage):
    value = vbench.read(directory / "steps" / stage / "execution.json")
    if (not isinstance(value, dict) or value.get("status") != "completed"
            or value.get("returncode") != 0
            or value.get("cleanup_verified") is not True):
        raise ValueError("Incomplete sequential worker or unconfirmed cleanup")


def allocation_check(plan, binding, allocation):
    expected = dict(allocation)
    checksum = expected.pop("receipt_sha256")
    policy = {"protocol_sha256": vbench.digest(plan),
              "alpha_total": str(Fraction(str(plan["sequential"]["risk_pct"])) / 100)}
    ordinal = allocation["ordinal"]
    if (vbench.digest(expected) != checksum or allocation["binding"] != binding
            or allocation["policy"] != policy or type(ordinal) is not int or ordinal < 1
            or allocation["status"] != "spent_before_dispatch"
            or not isinstance(allocation["execution_token"], str)
            or len(allocation["execution_token"]) != 64
            or allocation["alpha"] != str(Fraction(policy["alpha_total"])
                                          / (ordinal * (ordinal + 1)))
            or not allocation["scope"]):
        raise ValueError("Invalid immutable whole-search quality risk allocation")


def observe_block(plan, directory, binding, scope, index):
    """Only local retained paths are opened; original absolute paths are provenance."""
    scope_path = directory / "scopes" / f"{index:06d}.json"
    if vbench.read(scope_path) != scope:
        raise ValueError("Retained block differs from the frozen schedule")
    outputs, by_prompt = {}, {}
    selected = [r for r in plan["requests"] if r["id"] in scope["request_ids"]]
    for request in selected:
        stage = "generate-" + request["id"]
        payload = vbench.read(directory / (stage + ".json"))
        if not isinstance(payload, dict):
            raise ValueError("Invalid retained sequential generation request")
        output = payload.get("output")
        if (payload != {**request, "generation": plan["generation"], "identity": binding,
                        "output": output}
                or not isinstance(output, str) or not output or output in outputs
                or not (directory / request["media"]).is_file()):
            raise ValueError("Missing, duplicated or changed sequential generation input")
        _receipt(directory, stage)
        outputs[output] = request["id"]
        by_prompt.setdefault(request["prompt"], []).append(output)
    metadata = [{**e, "video_list": by_prompt[e["prompt_en"]]} for e in plan["metadata"]
                if e["prompt_en"] in by_prompt]
    if vbench.read(scope_path.with_suffix(".metadata.json")) != metadata:
        raise ValueError("Sequential metadata differs from the frozen request identities")
    stage = f"score-batch-{index:06d}"
    _receipt(directory, stage)
    raw = vbench.read(directory / "steps" / stage / "result.json")
    if (not isinstance(raw, dict) or raw["identity"] != binding
            or raw["media_contract_passed"] is not True
            or raw["scoring_context"] != plan["scoring_context"]
            or not isinstance(raw["dimensions"], dict)
            or set(raw["dimensions"]) != set(scope["dimensions"])):
        raise ValueError("Sequential scorer identity, context, media or dimensions changed")
    ids = {}
    for dim, result in raw["dimensions"].items():
        if not isinstance(result, list) or len(result) != 2 or not vbench.finite(result[0]):
            raise ValueError("Invalid sequential dimension score")
        ids[dim] = [outputs[row["video_path"]] for row in result[1]]
        expected = vbench.expected_dimension_requests(plan, dim)
        expected = Counter({key: value for key, value in expected.items()
                            if key in outputs.values()})
        if Counter(ids[dim]) != expected:
            raise ValueError("Missing, duplicated or unexpected sequential score observations")
    return raw["dimensions"], seq.count_rows(plan, raw["dimensions"], ids)


def execute_sequential(plan, protocol, source, directory, binding, baseline_dir, *,
                       allocate_risk, launch, deadline, python=None):
    _, _, remaining = seq.layout(plan)
    if not remaining:
        execute(plan, protocol, source, directory, binding, launch=launch,
                deadline=deadline, python=python)
        return
    from . import video_quality_qualification as qualification

    directory.mkdir(parents=True, exist_ok=True)
    _frozen(directory / "identity.json", binding)
    certificate = directory / "scorer-qualification"
    if not (certificate / "completed.json").is_file() or not qualification.inspect(
            plan, baseline_dir, certificate)["qualified"]:
        execute(plan, protocol, source, directory, binding, launch=launch,
                deadline=deadline, python=python)
        return
    if allocate_risk is None:
        raise ValueError("Sequential execution requires a persistent session risk allocator")
    directory.mkdir(parents=True, exist_ok=True)
    _frozen(directory / "identity.json", binding)
    schedule_path = directory / "execution-plan.json"
    if not schedule_path.exists():
        if (directory / "steps").exists() or (directory / "risk-allocation.json").exists():
            raise ValueError("Execution plan missing after allocation/dispatch; cannot reshuffle")
        order = remaining.copy()
        random.SystemRandom().shuffle(order)
        _frozen(schedule_path, {"identity": binding, "nonce": uuid.uuid4().hex, "order": order})
    execution_plan = vbench.read(schedule_path)
    if execution_plan["identity"] != binding:
        raise ValueError("Execution plan belongs to a different attempt")
    # The ledger binds this nonce AND permutation. A fresh directory using the
    # same attempt cannot obtain a second random ordering with the same alpha.
    allocation = allocate_risk(binding, vbench.digest(execution_plan))
    allocation_check(plan, binding, allocation)
    _frozen(directory / "risk-allocation.json", allocation)
    if (directory / "completed.json").is_file():
        if vbench.read(directory / "completed.json").get("mode") == "sequential":
            base_binding = vbench.read(baseline_dir / "identity.json")
            result = assess_sequential(plan, baseline_dir, directory, base_binding, binding)
            if result["verdict"] == "INCONCLUSIVE":
                raise ValueError("Invalid retained sequential completion")
        else:
            vbench.inspect_run(plan, directory, binding)
        return
    order_path = directory / "random-order.json"
    _frozen(order_path, {"identity": binding, "allocation_sha256": vbench.digest(allocation),
                         "order": execution_plan["order"]})
    order_record = vbench.read(order_path)
    if (order_record["identity"] != binding
            or order_record["allocation_sha256"] != vbench.digest(allocation)):
        raise ValueError("Sequential order belongs to a different attempt or allocation")
    order = order_record["order"]
    base, base_values = seq.full_values(plan, baseline_dir)
    engine = seq.Decision(plan, base, base_values, order, allocation)
    schedule = seq.blocks(plan, order)
    by_id = {r["id"]: r for r in plan["requests"]}
    python = python or sys.executable
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for index, scope in enumerate(schedule):
        for key in scope["request_ids"]:
            request = by_id[key]
            stage = "generate-" + key
            path = directory / (stage + ".json")
            payload = {**request, "generation": plan["generation"], "identity": binding,
                       "output": str((directory / request["media"]).resolve())}
            _frozen(path, payload)
            (directory / request["media"]).parent.mkdir(parents=True, exist_ok=True)
            run_stage(source, binding, directory, stage,
                      [python, str(protocol / "adapter/generate.py"), "--candidate", str(source),
                       "--request", str(path), "--result", "{result}"],
                      protocol=protocol, launch=launch, deadline=deadline, environment=environment)
        if len(engine.seen) + len(scope["request_ids"]) == len(plan["requests"]):
            break  # The last batch needs the exact scorer only; preserve its deadline budget.
        scope_path = directory / "scopes" / f"{index:06d}.json"
        _frozen(scope_path, scope)
        by_prompt = {}
        for key in scope["request_ids"]:
            r = by_id[key]
            by_prompt.setdefault(r["prompt"], []).append(str((directory / r["media"]).resolve()))
        # Keep plan request order within each prompt, independently of dispatch order.
        for prompt in by_prompt:
            by_prompt[prompt] = [str((directory / r["media"]).resolve())
                                 for r in plan["requests"] if r["prompt"] == prompt
                                 and r["id"] in scope["request_ids"]]
        _frozen(scope_path.with_suffix(".metadata.json"),
                [{**e, "video_list": by_prompt[e["prompt_en"]]} for e in plan["metadata"]
                 if e["prompt_en"] in by_prompt])
        scratch = directory / f"scorer-scratch-{index:06d}"
        argv = vbench_context.scorer_command(
            protocol, ("--protocol", str(protocol), "--run", str(directory),
                       "--scope", str(scope_path), "--result", "{result}"),
            python=plan["scorer_python"], scratch=scratch)
        run_stage(source, binding, directory, f"score-batch-{index:06d}", argv,
                  protocol=protocol, launch=launch, deadline=deadline,
                  environment=vbench_context.worker_environment(plan, scratch))
        scores, values = observe_block(plan, directory, binding, scope, index)
        engine.add(scope, scores, values)
        result = engine.result()
        # At exhaustion the original full scorer is the exact oracle, including
        # equality at the gate and dimensions not supported by the count adapter.
        if result["verdict"] != "INCONCLUSIVE" and result["generation_requests_saved"] > 0:
            evidence = vbench.files_identity(directory)
            atomic_write_json(directory / "completed.json",
                              {"identity": binding, "mode": "sequential", "batches": index + 1,
                               "assessment": result, "evidence": evidence})
            return
    execute(plan, protocol, source, directory, binding, launch=launch,
            deadline=deadline, python=python)


def assess_sequential(plan, baseline_dir, directory, baseline_binding, binding):
    result = {"verdict": "INCONCLUSIVE", "quality_passed": None,
              "assessment_basis": "finite_population_confidence_sequence",
              "target_sha256": vbench.digest(plan), "evaluation_scope": plan["evaluation_scope"]}
    try:
        if (plan["evaluator_identity"] != vbench.evaluator_identity()
                or binding["protocol_sha256"] != vbench.digest(plan)):
            raise ValueError("Sequential evaluator/protocol identity changed")
        vbench.inspect_run(plan, baseline_dir, baseline_binding)
        from . import video_quality_qualification as qualification

        qualified = qualification.inspect(plan, baseline_dir, directory / "scorer-qualification")
        if not qualified["qualified"]:
            raise ValueError("Statistical admission requires retained scorer batch qualification")
        completion = vbench.read(directory / "completed.json")
        if (not isinstance(completion, dict) or completion["identity"] != binding
                or completion["mode"] != "sequential"):
            raise ValueError("Sequential completion belongs to another identity")
        evidence = completion["evidence"]
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("Missing sequential evidence manifest")
        for name, checksum in evidence.items():
            file = directory / name
            if (file.is_symlink() or not file.resolve().is_relative_to(directory.resolve())
                    or sha256(file) != checksum):
                raise ValueError("Sequential retained evidence changed")
        allocation = vbench.read(directory / "risk-allocation.json")
        allocation_check(plan, binding, allocation)
        execution_plan = vbench.read(directory / "execution-plan.json")
        if (execution_plan["identity"] != binding
                or allocation["execution_token"] != vbench.digest(execution_plan)):
            raise ValueError("Risk allocation does not bind this execution plan")
        order = vbench.read(directory / "random-order.json")
        if (order["identity"] != binding or order["allocation_sha256"] != vbench.digest(allocation)
                or order["order"] != execution_plan["order"]):
            raise ValueError("Random order and allocation differ")
        base, values = seq.full_values(plan, baseline_dir)
        engine = seq.Decision(plan, base, values, order["order"], allocation)
        schedule = seq.blocks(plan, order["order"])
        count = completion["batches"]
        if type(count) is not int or not 1 <= count <= len(schedule):
            raise ValueError("Invalid sequential completed prefix")
        required = {"identity.json", "risk-allocation.json", "random-order.json",
                    "execution-plan.json", "scorer-qualification/completed.json"}
        for index, scope in enumerate(schedule[:count]):
            required.update({f"scopes/{index:06d}.json", f"scopes/{index:06d}.metadata.json",
                             f"steps/score-batch-{index:06d}/execution.json",
                             f"steps/score-batch-{index:06d}/result.json"})
            for r in plan["requests"]:
                if r["id"] in scope["request_ids"]:
                    required.update({r["media"], "generate-" + r["id"] + ".json",
                                     "steps/generate-" + r["id"] + "/execution.json"})
            scores, rows = observe_block(plan, directory, binding, scope, index)
            engine.add(scope, scores, rows)
            actual = engine.result()
            if index < count - 1 and actual["verdict"] != "INCONCLUSIVE":
                raise ValueError("Completion did not stop at its first qualifying prefix")
        if (not required <= set(evidence) or actual != completion["assessment"]
                or actual["verdict"] == "INCONCLUSIVE" or actual["generation_requests_saved"] <= 0):
            raise ValueError("Sequential completion lacks matching complete stopping evidence")
        return {**result, **actual, "baseline_identity": baseline_binding,
                "candidate_identity": binding,
                "scorer_batching_qualification": qualified,
                "reason": "time_uniform_relative_loss_gate"}
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        return {**result, "reason": "incomplete_or_invalid_quality_evidence", "detail": str(error)}
