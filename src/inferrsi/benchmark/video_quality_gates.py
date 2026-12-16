"""Managed rule gates, immutable baseline media, and pure retained-evidence replay."""

import os
import re
import shutil
import uuid
from dataclasses import asdict

from .artifacts import atomic_write_json, sha256
from .validators import vbench, vbench_context, vbench_device, video_rules
from .video_quality import check_assets, execute, generate_request, probe_context, run_stage

MODE = "video-output-gates-v1"


def _receipt(directory, stage):
    result = vbench.read_object(directory / "steps" / stage / "execution.json")
    if (result.get("status") != "completed" or result.get("returncode") != 0
            or result.get("cleanup_verified") is not True):
        raise ValueError("Incomplete output-gate execution or unconfirmed cleanup")


def _manifest(directory, name, binding, **fields):
    atomic_write_json(directory / name, {"identity": binding, **fields,
                                       "evidence": vbench.files_identity(directory)})


def _inspect_manifest(directory, name, binding, required=()):
    document = vbench.read_object(directory / name)
    if document.get("identity") != binding or vbench.read(directory / "identity.json") != binding:
        raise ValueError("Output gates belong to another execution identity")
    files = document.get("evidence")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing output-gate evidence")
    if not {"identity.json", *required} <= files.keys():
        raise ValueError("Missing mandatory output-gate evidence")
    for relative, expected in files.items():
        path = directory / relative
        if (not isinstance(relative, str) or path.is_symlink()
                or not path.resolve().is_relative_to(directory.resolve())
                or sha256(path) != expected):
            raise ValueError("Output-gate evidence changed")
    return document


def _required(plan, ids, *, baseline=False):
    shared = plan.get("generation_mode") == "per_side"
    names = (["generation-session.json", "steps/generation/result.json",
              "steps/generation/execution.json"] if shared else [])
    for request in plan["requests"][:len(ids)]:
        generate = "generate-" + request["id"]
        screen = ("screen-baseline-" if baseline else "screen-") + request["id"]
        names.extend((generate + ".json", "steps/" + generate + "/result.json",
                      "steps/" + screen + "/result.json",
                      "steps/" + screen + "/execution.json"))
        if not shared:
            names.append("steps/" + generate + "/execution.json")
    return names


def _generated(plan, directory, binding, ids):
    if (not isinstance(ids, list) or not ids
            or ids != [r["id"] for r in plan["requests"][:len(ids)]]):
        raise ValueError("Generated requests must be a unique target prefix")
    shared = plan.get("generation_mode") == "per_side"
    if shared:
        from .video_quality_generation import inspect

        inspect(plan, directory, binding, ids)
    for request in plan["requests"][:len(ids)]:
        stage = "generate-" + request["id"]
        if not shared:
            _receipt(directory, stage)
        payload = vbench.read_object(directory / (stage + ".json"))
        result = vbench.read_object(directory / "steps" / stage / "result.json")
        vbench_device.validate_generation(plan, result)
        if (payload != {**request, "identity": binding, "generation": plan["generation"],
                        "output": payload.get("output")}
                or not isinstance(payload["output"], str)
                or not payload["output"] or result.get("identity") != binding):
            raise ValueError("Missing or changed frozen generation request")


def _pair(plan, reference, candidate, binding, request, *, baseline=False):
    stage = ("screen-baseline-" if baseline else "screen-") + request["id"]
    _receipt(candidate, stage)
    report = vbench.read_object(candidate / "steps" / stage / "result.json")
    gates = video_rules.OutputGates(**plan["output_gates"])
    observations = [vbench.read_object(root / "steps" / ("generate-" + request["id"]) /
                                      "result.json").get("output_observation")
                    for root in (reference, candidate)]
    contract = video_rules.video.MediaContract(**plan["media_contract"])
    if video_rules.observation_errors(observations[0], contract, gates):
        raise ValueError("Invalid baseline pre-encoding observation")
    defects = video_rules.observation_errors(observations[1], contract, gates)
    paths = [root / request["media"] for root in (reference, candidate)]
    hashes = [sha256(path) if path.is_file() else None for path in paths]
    if hashes[0] is None or (not defects and hashes[1] is None):
        raise ValueError("Missing required generated video")
    if (report.get("gates") != asdict(gates)
            or report.get("output_observations") != observations
            or report.get("reference_sha256") != hashes[0]
            or report.get("candidate_sha256") != hashes[1]):
        raise ValueError("Screen evidence does not match the frozen media, output or gates")
    if defects:
        if report.get("contract_errors") != defects:
            raise ValueError("Screen result omits a pre-encoding contract defect")
    elif not report.get("contract_errors") and len(report.get("frames", [])) != contract.frames:
        raise ValueError("Incomplete frame coverage")
    return _assess_screen(plan, report, gates, baseline=baseline)


def _assess_screen(plan, report, gates, *, baseline):
    """Apply the frozen policy during both generator lifecycles and offline replay."""
    result = video_rules.assess_pair(report, gates)
    # A decoder/contract error can contain an arbitrary message.
    if (baseline or plan.get("review_proxy_defects") is not True
            or report.get("contract_errors") or result["verdict"] != "FAIL"):
        return result
    if any(frame["black"] for frame in report["frames"]):
        return result
    alerts = result["defects"]
    if not alerts or not all(re.fullmatch(r"(blurred_frame|appearance_shift_frame):[0-9]+", x)
                             for x in alerts):
        return result
    return {**result, "verdict": "CONTINUE", "reason": "requires_proxy_review"}


def _screen(plan, protocol, source, reference, candidate, binding, request, *, launch,
            deadline, baseline=False):
    stage = ("screen-baseline-" if baseline else "screen-") + request["id"]
    scratch = candidate / (stage + "-scratch")
    argv = vbench_context.scorer_command(
        protocol, ("--protocol", str(protocol), "--reference", str(reference / request["media"]),
                   "--candidate", str(candidate / request["media"]), "--reference-result",
                   str(reference / "steps" / ("generate-" + request["id"]) / "result.json"),
                   "--candidate-result",
                   str(candidate / "steps" / ("generate-" + request["id"]) / "result.json"),
                   "--result", "{result}"),
        python=plan["scorer_python"], scratch=scratch, entry="screen.py")
    run_stage(source, binding, candidate, stage, argv, protocol=protocol, launch=launch,
              deadline=deadline, environment=vbench_context.worker_environment(plan, scratch))
    return _pair(plan, reference, candidate, binding, request, baseline=baseline)


def inspect_baseline(plan, directory, binding):
    ids = [r["id"] for r in plan["requests"]]
    record = _inspect_manifest(directory, "media-completed.json", binding,
                               _required(plan, ids, baseline=True)
                               + [r["media"] for r in plan["requests"]])
    if record.get("request_ids") != ids:
        raise ValueError("Incomplete immutable baseline media")
    _generated(plan, directory, binding, ids)
    for request in plan["requests"]:
        if _pair(plan, directory, directory, binding, request, baseline=True)["verdict"] != "PASS":
            raise ValueError("Baseline media fails output validation")


def _requires_score(plan, binding):
    policy = plan.get("require_vbench")
    if policy is None:
        return False
    if policy not in ("always", "final") or binding.get("phase") not in ("search", "final"):
        raise ValueError("Invalid frozen scoring policy or candidate phase")
    return policy == "always" or binding["phase"] == "final"


def assess(plan, baseline, candidate, baseline_binding, candidate_binding):
    """No model, decoder, process, or network execution during assessment."""
    base = {"verdict": "INCONCLUSIVE", "quality_passed": None,
            "assessment_basis": MODE, "evaluation_scope": plan["evaluation_scope"],
            "target_sha256": vbench.digest(plan),
            "statistical_risk": {"status": "not_used", "spent": 0},
            "planned": vbench.planned_coverage(plan)}
    try:
        if plan["evaluator_identity"] != vbench.evaluator_identity():
            raise ValueError("Quality evaluator differs from frozen implementation")
        if (baseline_binding["protocol_sha256"] != vbench.digest(plan)
                or candidate_binding["protocol_sha256"] != vbench.digest(plan)):
            raise ValueError("Different frozen protocol")
        inspect_baseline(plan, baseline, baseline_binding)
        completion = _inspect_manifest(candidate, "completed.json", candidate_binding)
        if completion.get("mode") != MODE:
            raise ValueError("Missing rule-gate completion")
        ids = completion["request_ids"]
        _generated(plan, candidate, candidate_binding, ids)
        required = _required(plan, ids) + [r["media"] for r in plan["requests"][:len(ids)]
                                          if (candidate / r["media"]).is_file()]
        _inspect_manifest(candidate, "completed.json", candidate_binding, required)
        results = [_pair(plan, baseline, candidate, candidate_binding, request)
                   for request in plan["requests"][:len(ids)]]
        failures = [i for i, result in enumerate(results) if result["verdict"] == "FAIL"]
        alerts = {key: result["defects"] for key, result in zip(ids, results)
                  if result["reason"] == "requires_proxy_review"}
        if alerts:
            base["proxy_alerts"] = alerts
        coverage = {"videos": len(ids), "dimensions": 0}
        if completion["route"] == "reject":
            if not failures or failures != [len(ids) - 1]:
                raise ValueError("No first-defect stopping evidence")
            return {**base, "verdict": "FAIL", "quality_passed": False,
                    "reason": "output_defect", "completed": coverage,
                    "defects": results[-1]["defects"]}
        if failures or len(ids) != len(plan["requests"]):
            raise ValueError("Pixel/VBench acceptance requires every selected request")
        required = _requires_score(plan, candidate_binding)
        if completion["route"] == "pixels":
            if required:
                raise ValueError("Frozen policy requires VBench for this phase")
            if any(name in completion["evidence"] or (candidate / name).exists()
                   for name in ("observations.json", "steps/score/result.json",
                                "steps/score/execution.json")):
                raise ValueError("Pixel route conflicts with retained VBench scoring evidence")
            if any(result["verdict"] != "PASS" for result in results):
                raise ValueError("Incomplete pixel-similarity acceptance")
            return {**base, "verdict": "PASS", "quality_passed": True,
                    "reason": "all_outputs_within_pixel_gates", "completed": coverage,
                    "vbench_status": "not_performed", "relative_loss_pct": None}
        if completion["route"] != "vbench":
            raise ValueError("Unknown output-gate route")
        # The ordinary inspectors verify complete original scorer evidence.
        reference = vbench.inspect_run(plan, baseline, baseline_binding)
        measured = vbench.inspect_run(plan, candidate, candidate_binding)
        result = vbench.compare_aggregates(plan, reference, measured)
        base["pixel_shortcut_eligible"] = all(r["verdict"] == "PASS" for r in results)
        if alerts:
            result["vbench_verdict"] = result["verdict"]
            if result["verdict"] == "PASS":
                result.update(verdict="INCONCLUSIVE", quality_passed=None,
                              reason="proxy_review_required")
        return {**base, **result, "vbench_status": "performed",
                "completed": {"videos": len(ids),
                              "dimensions": len(measured["available_dimensions"])}}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return {**base, "reason": "incomplete_or_invalid_quality_evidence", "detail": str(error)}


def _retain(directory, label, source, name):
    document = vbench.read_object(source / name)
    files = {**document["evidence"], name: sha256(source / name)}
    retained = {}
    for relative, expected in files.items():
        target = directory / label / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(source / relative, target)
            except OSError:
                shutil.copyfile(source / relative, target)
        if sha256(target) != expected:
            raise ValueError("Retained output-gate evidence changed")
        retained[label + "/" + relative] = expected
    return retained


def evaluate(plan, protocol, candidate, baseline, directory, cache, *, phase, baseline_binding,
             candidate_binding, launch, deadline, python=None, force_full=False):
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / "context-probes" / uuid.uuid4().hex
    probe_context(plan, protocol, probe, launch=launch, deadline=deadline)
    reference = cache / vbench.digest(baseline_binding)
    shared = plan.get("generation_mode") == "per_side"
    if (reference / "media-completed.json").is_file():
        inspect_baseline(plan, reference, baseline_binding)
    else:
        if shared:
            from .video_quality_generation import execute as generate_side

            ids = generate_side(plan, protocol, baseline, reference, reference, baseline_binding,
                                launch=launch, deadline=deadline, python=python, baseline=True)
            if ids != [r["id"] for r in plan["requests"]]:
                raise ValueError("Baseline output violates the frozen output gates")
        for request in ([] if shared else plan["requests"]):
            generate_request(plan, protocol, baseline, reference, baseline_binding, request,
                             launch=launch, deadline=deadline, python=python)
            result = _screen(plan, protocol, baseline, reference, reference, baseline_binding,
                             request, launch=launch, deadline=deadline, baseline=True)
            if result["verdict"] != "PASS":
                raise ValueError("Baseline output violates the frozen output gates")
        _manifest(reference, "media-completed.json", baseline_binding,
                  request_ids=[r["id"] for r in plan["requests"]])
        inspect_baseline(plan, reference, baseline_binding)
    if phase == "baseline":
        result = {"verdict": "PASS", "quality_passed": True, "reason": "baseline_media_ready",
                  "assessment_basis": "baseline_media_validation", "completed": {
                      "videos": len(plan["requests"]), "dimensions": 0}}
        target, name = reference, "media-completed.json"
    else:
        force_full = _requires_score(plan, candidate_binding) or force_full
        target, name = directory / "candidate-quality", "completed.json"
        if not (target / name).is_file():
            similar = True
            generated = []
            requests = plan["requests"]
            if shared:
                from .video_quality_generation import execute as generate_side

                ids = generate_side(plan, protocol, candidate, reference, target, candidate_binding,
                                    launch=launch, deadline=deadline, python=python)
                requests = plan["requests"][:len(ids)]
            for request in requests:
                if not shared:
                    generate_request(plan, protocol, candidate, target, candidate_binding, request,
                                     launch=launch, deadline=deadline, python=python)
                measured = (_pair(plan, reference, target, candidate_binding, request) if shared
                            else _screen(plan, protocol, candidate, reference, target,
                                         candidate_binding, request, launch=launch,
                                         deadline=deadline))
                generated.append(request["id"])
                if measured["verdict"] == "FAIL":
                    _manifest(target, name, candidate_binding, mode=MODE, route="reject",
                              request_ids=generated)
                    break
                similar &= measured["verdict"] == "PASS"
            else:
                if similar and not force_full:
                    _manifest(target, name, candidate_binding, mode=MODE, route="pixels",
                              request_ids=generated)
                else:
                    execute(plan, protocol, baseline, reference, baseline_binding,
                            launch=launch, deadline=deadline, python=python)
                    execute(plan, protocol, candidate, target, candidate_binding,
                            launch=launch, deadline=deadline, python=python,
                            completion_fields={"mode": MODE, "route": "vbench",
                                               "request_ids": generated})
        elif force_full and vbench.read_object(target / name).get("route") == "pixels":
            raise ValueError("Use a new attempt for forced VBench validation")
        result = assess(plan, reference, target, baseline_binding, candidate_binding)
    check_assets(plan)
    after = directory / "context-probes" / uuid.uuid4().hex
    probe_context(plan, protocol, after, launch=launch, deadline=deadline)
    actual = vbench.executable_files_identity(protocol)
    actual.pop("resources.json", None)
    if actual != vbench.read(protocol / "resources.json"):
        raise ValueError("Frozen video-quality resources changed during execution")
    retained = {}
    for item in (probe, after):
        retained.update({"context-probes/" + item.name + "/" + key: value
                         for key, value in vbench.files_identity(item).items()})
        retained["context-probes/" + item.name + ".launch.json"] = sha256(
            item.with_suffix(".launch.json"))
    baseline_name = ("completed.json" if result.get("vbench_status") == "performed"
                     else "media-completed.json")
    retained.update(_retain(directory, "baseline-evidence", reference, baseline_name))
    retained.update(_retain(directory, "candidate-evidence", target, name))
    return {**result, "dataset": "vbench-fixed-target-v1", "unit": "boolean",
            "relative_loss_unit": "percent",
            "evaluation_scope": plan["evaluation_scope"], "target_sha256": vbench.digest(plan),
            "statistical_risk": {"status": "not_used", "spent": 0},
            "retained_evidence": retained, "baseline_evidence": str(reference / baseline_name),
            "candidate_evidence": str(target / name), "baseline_identity": baseline_binding,
            "candidate_identity": baseline_binding if phase == "baseline" else candidate_binding}
