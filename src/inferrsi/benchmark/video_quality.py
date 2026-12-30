"""VBench worker recipe with an injected Harness executor and retained completions."""

import os
import shutil
import sys
import uuid

from .artifacts import atomic_write_json, sha256, write_json
from .validators import vbench, vbench_context, vbench_device


def probe_context(plan, protocol, step, *, launch, deadline):
    """Qualify the real scoring process before looking up any cached baseline."""
    scratch = step / "scratch"
    command = vbench_context.scorer_command(
        protocol, ("--protocol", str(protocol), "--probe", "--result", "{result}"),
        python=plan["scorer_python"], scratch=scratch)
    record = launch(command, protocol, step, deadline, None,
                    environment=vbench_context.worker_environment(plan, scratch),
                    include_cleanup=True, launch_path=step.with_suffix(".launch.json"))
    if (record.get("status") != "completed" or record.get("returncode") != 0
            or record.get("cleanup_verified") is not True):
        raise ValueError("Scoring context probe did not complete with confirmed cleanup")
    context = vbench.read(step / "result.json")
    if not isinstance(context, dict) or set(context) != {"runtime", "artifacts"}:
        raise ValueError("Invalid actual scoring context probe")
    if plan.get("scoring_context") is not None and context != plan["scoring_context"]:
        raise ValueError("Actual scoring runtime/artifacts differ from the frozen context")
    return context


def source_identity(source):
    return vbench.digest(vbench.executable_files_identity(source))


def identity(plan, source, *, phase, attempt):
    return {"protocol_sha256": vbench.digest(plan), "source_sha256": source_identity(source),
            "phase": phase, "attempt": attempt}


def run_stage(source, binding, directory, stage, argv, *, protocol, launch, deadline,
              environment):
    """One supervised stage; never automatically redispatch an unconfirmed launch."""
    step = directory / "steps" / stage
    receipt = step / "execution.json"
    if receipt.exists():
        record = vbench.read(receipt)
    elif step.exists():
        raise ValueError("Unconfirmed quality launch; use session recovery/new attempt")
    else:
        if source_identity(source) != binding["source_sha256"]:
            raise ValueError("Generation source changed")
        record = launch(tuple(argv), protocol, step, deadline, None,
                        environment=environment, include_cleanup=True,
                        launch_path=directory / ("launch-" + stage + ".json"))
    if (record.get("status") != "completed" or record.get("returncode") != 0
            or record.get("cleanup_verified") is not True):
        raise ValueError("Quality worker did not complete with confirmed cleanup")
    if source_identity(source) != binding["source_sha256"]:
        raise ValueError("Generation source changed during execution")


def generate_request(plan, protocol, source, directory, binding, request, *, launch, deadline,
                     python=None):
    """One frozen request; completed receipts resume without redispatch."""
    directory.mkdir(parents=True, exist_ok=True)
    identity_path = directory / "identity.json"
    if not identity_path.exists():
        atomic_write_json(identity_path, binding)
    elif vbench.read(identity_path) != binding:
        raise ValueError("Cannot reuse another quality execution identity")
    stage = "generate-" + request["id"]
    path = directory / (stage + ".json")
    payload = {**request, "generation": plan["generation"], "identity": binding,
               "output": str((directory / request["media"]).resolve())}
    if not path.exists():
        atomic_write_json(path, payload)
    elif vbench.read(path) != payload:
        raise ValueError("Frozen generation request changed")
    (directory / request["media"]).parent.mkdir(parents=True, exist_ok=True)
    run_stage(source, binding, directory, stage,
              [python or sys.executable, str(protocol / "adapter/generate.py"), "--candidate",
               str(source), "--request", str(path), "--result", "{result}"],
              protocol=protocol, launch=launch, deadline=deadline,
              environment={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})

    result = vbench.read_object(directory / "steps" / stage / "result.json")
    vbench_device.validate_generation(plan, result, binding)


def execute(plan, protocol, source, directory, binding, *, launch, deadline, python=None,
            completion_fields=None):
    """Execute only this identity's pending stages; unknown launches are not retried.

    Harness supervises every call. A completed baseline can be reused only after
    the same offline inspection used for candidate evidence. Candidate paths are
    owned by the enclosing session attempt, including its independent final.
    """
    python = python or sys.executable
    if directory.exists():
        if vbench.read(directory / "identity.json") != binding:
            raise ValueError("Cannot reuse another quality execution identity")
        if (directory / "completed.json").is_file():
            vbench.inspect_run(plan, directory, binding)
            return
    else:
        directory.mkdir(parents=True)
        write_json(directory / "identity.json", binding)
    metadata = []
    for entry in plan["metadata"]:
        metadata.append({**entry, "video_list": [str((directory / r["media"]).resolve())
                                                for r in plan["requests"]
                                                if r["prompt"] == entry["prompt_en"]]})
    write_json(directory / "metadata.json", metadata)
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    stages = []
    shared = plan.get("generation_mode") == "per_side"
    if shared:
        from .video_quality_generation import execute as generate_side

        ids = generate_side(plan, protocol, source, directory, directory, binding,
                            launch=launch, deadline=deadline, python=python)
        if ids != [r["id"] for r in plan["requests"]]:
            raise ValueError("Incomplete full-target generation")
    for request in ([] if shared else plan["requests"]):
        stage = "generate-" + request["id"]
        request_path = directory / (stage + ".json")
        payload = {**request, "generation": plan["generation"], "identity": binding,
                   "output": str((directory / request["media"]).resolve())}
        if request_path.exists() and vbench.read(request_path) != payload:
            raise ValueError("Frozen generation request changed")
        write_json(request_path, payload)
        (directory / request["media"]).parent.mkdir(parents=True, exist_ok=True)
        stages.append((stage, [python, str(protocol / "adapter/generate.py"),
                               "--candidate", str(source), "--request", str(request_path),
                               "--result", "{result}"]))
    score_scratch = directory / "scorer-scratch"
    stages.append(("score", vbench_context.scorer_command(
        protocol, ("--protocol", str(protocol), "--run", str(directory), "--result", "{result}"),
        python=plan["scorer_python"], scratch=score_scratch)))
    for stage, argv in stages:
        run_stage(source, binding, directory, stage, argv, protocol=protocol,
                  launch=launch, deadline=deadline,
                  environment=(vbench_context.worker_environment(plan, score_scratch)
                               if stage == "score" else environment))
        if stage.startswith("generate-"):
            result = vbench.read_object(directory / "steps" / stage / "result.json")
            vbench_device.validate_generation(plan, result, binding)
    write_json(directory / "observations.json",
               vbench.canonical_observations(plan, directory, binding))
    evidence = vbench.files_identity(directory)
    # Bind every media file, request, raw score and execution receipt before
    # publishing a completion; a crash before this commit is never a PASS.
    atomic_write_json(directory / "completed.json", {"identity": binding, "evidence": evidence,
                                                    **(completion_fields or {})})
    vbench.inspect_run(plan, directory, binding)


def evaluate(protocol, candidate, baseline, directory, cache, *, phase, attempt,
             launch, deadline, python=None, allocate_risk=None, force_full=False):
    plan, resources = _frozen_inputs(protocol)
    baseline_binding = identity(plan, baseline, phase="baseline_cache",
                                attempt="immutable_baseline")
    candidate_binding = identity(plan, candidate, phase=phase, attempt=attempt)
    if (phase == "baseline"
            and candidate_binding["source_sha256"] != baseline_binding["source_sha256"]):
        raise ValueError("A baseline-side quality check requires the same baseline source")
    if plan.get("quality_mode") == "gates":
        from . import video_quality_gates

        return video_quality_gates.evaluate(
            plan, protocol, candidate, baseline, directory, cache, phase=phase,
            baseline_binding=baseline_binding, candidate_binding=candidate_binding,
            launch=launch, deadline=deadline, python=python, force_full=force_full)
    probe = directory / "context-probes" / uuid.uuid4().hex
    probe_context(plan, protocol, probe,
                  launch=launch, deadline=deadline)
    baseline_dir = cache / vbench.digest(baseline_binding)
    execute(plan, protocol, baseline, baseline_dir, baseline_binding,
            launch=launch, deadline=deadline, python=python)
    # Baseline-side checks reuse only the independently checked baseline cache.
    if (candidate_binding["source_sha256"] == baseline_binding["source_sha256"]
            and phase == "baseline"):
        candidate_dir, candidate_binding = baseline_dir, baseline_binding
    else:
        candidate_dir = directory / "candidate-quality"
        if "sequential" in plan and not force_full:
            from . import video_quality_qualification as qualification
            from .validators.vbench_sequential import layout
            from .video_quality_sequential import execute_sequential

            if layout(plan)[2]:
                qualified, _ = qualification.qualify(
                    plan, protocol, baseline, baseline_dir, cache, launch=launch, deadline=deadline)
                qualification.retain(qualified, candidate_dir / "scorer-qualification")
            execute_sequential(plan, protocol, candidate, candidate_dir, candidate_binding,
                               baseline_dir, allocate_risk=allocate_risk,
                               launch=launch, deadline=deadline, python=python)
        else:
            execute(plan, protocol, candidate, candidate_dir, candidate_binding,
                    launch=launch, deadline=deadline, python=python)
    assessment = vbench.assess(plan, baseline_dir, candidate_dir,
                              baseline_binding, candidate_binding)
    if (candidate_dir / "scorer-qualification/completed.json").is_file():
        from . import video_quality_qualification as qualification

        assessment["scorer_batching_qualification"] = qualification.inspect(
            plan, baseline_dir, candidate_dir / "scorer-qualification")
    check_assets(plan)
    after = vbench.executable_files_identity(protocol)
    after.pop("resources.json", None)
    if after != resources:
        raise ValueError("Frozen video-quality protocol resources changed during execution")
    retained = {"context-probes/" + probe.name + "/" + name: checksum
                for name, checksum in vbench.files_identity(probe).items()}
    retained["context-probes/" + probe.name + ".launch.json"] = sha256(
        probe.with_suffix(".launch.json"))
    for label, source in (("baseline-evidence", baseline_dir),
                          ("candidate-evidence", candidate_dir)):
        completed = vbench.read(source / "completed.json")
        for name, expected in {**completed["evidence"],
                               "completed.json": sha256(source / "completed.json")}.items():
            target = directory / label / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    os.link(source / name, target)
                except OSError:
                    shutil.copyfile(source / name, target)
            if sha256(target) != expected:
                raise ValueError("Retained quality evidence changed")
            retained[label + "/" + name] = expected
    return {**assessment, "dataset": "vbench-fixed-target-v1", "unit": "boolean",
            "relative_loss_unit": "percent",
            "retained_evidence": retained,
            "baseline_evidence": str(baseline_dir / "completed.json"),
            "candidate_evidence": str(candidate_dir / "completed.json"),
            "baseline_evidence_sha256": sha256(baseline_dir / "completed.json"),
            "candidate_evidence_sha256": sha256(candidate_dir / "completed.json")}


def check_assets(plan):
    for asset in plan["assets"]:
        if sha256(asset["path"]) != asset["sha256"]:
            raise ValueError("External model/scorer asset changed from the frozen protocol")


def _frozen_inputs(protocol):
    """Check every frozen quality input before any worker or performance preflight."""
    plan = vbench.read(protocol / "quality.json")
    resources = vbench.read(protocol / "resources.json")
    actual = vbench.executable_files_identity(protocol)
    actual.pop("resources.json", None)
    if actual != resources:
        raise ValueError("Frozen video-quality protocol resources changed")
    if vbench.protocol_resources_identity(protocol) != plan["resource_identity"]:
        raise ValueError("Quality resource identity differs from the frozen protocol")
    if plan["evaluator_identity"] != vbench.evaluator_identity():
        raise ValueError("Quality evaluator differs from the frozen implementation")
    check_assets(plan)
    return plan, resources


def frozen_plan(protocol):
    return _frozen_inputs(protocol)[0]
