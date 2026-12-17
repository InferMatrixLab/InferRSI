"""Collect once from an immutable private job snapshot. Only 'output' may leave it."""

import re
from uuid import UUID

from a2_review import (
    BENCH,
    TASK,
    EvidenceError,
    _decode,
    _digest,
    _encode,
    _require,
    _validate_source,
    prepare,
    report_bytes,
    trial,
)

from inferrsi.apps.cli import campaign_intake, intake_contract, task_intake


def _effective_job(jobs, step, field):
    # Buildkite's default build view contains only the latest execution of each step.
    _require(isinstance(step, str) and step.strip(), field)
    matches = [job for job in jobs if job.get("step_key") == step]
    _require(len(matches) == 1, field)
    job = matches[0]
    _require(sum(row.get("id") == job["id"] for row in jobs) == 1, "build.jobs")
    _require(job["type"] == "script" and job["state"] == "passed"
             and job["soft_failed"] is False and type(job["exit_status"]) is int
             and job["exit_status"] == 0 and job["retried"] is False
             and job["retried_in_job_id"] is None and str(UUID(job["id"])) == job["id"], field)
    retries = job["retries_count"]
    _require(retries is None or (type(retries) is int and retries >= 0), field)
    return job["id"], (retries or 0) + 1


def _verify_launch(session, record, source, baseline):
    # Evaluate the retained values in memory. Never reopen a path supplied by the intake.
    view = intake_contract.evaluate(record, task_intake.load_spec("task-performance"))
    _require(view["complete"] and view["brief_review"] == "approved", "launch.approval")
    brief = view["task_brief"]
    conditions, launch = brief["conditions"], brief["campaign_launch"]
    _require(campaign_intake._launch_digest(conditions, launch) == source["launch_sha256"],
             "launch.sha256")
    _require(conditions["acceptance.baseline_revision"] == source["baseline_revision"]
             and launch["baseline_identity"] == baseline, "launch.baseline")
    _require(conditions["environment.device_model"] == TASK["device"]["model"]
             and conditions["environment.backend"] == TASK["intake"]["environment.backend"]
             and conditions["optimization.model"] == TASK["model"]["repo_id"]
             and conditions["optimization.model_revision"] == TASK["model"]["revision"]
             and conditions["environment.repetitions"] == TASK["session"]["repetitions"],
             "launch.environment")
    auth = record["ci_authorization"]
    if "launch_scope_sha256" in auth:
        scope = campaign_intake._rolling_launch_digest(conditions, launch)
        _require(scope and scope == auth["launch_scope_sha256"]
                 and auth["upstream_ref"] == "refs/heads/main"
                 and auth["upstream_revision"] == source["baseline_revision"], "launch.scope")

    def frozen(name):
        raw = trial.protocol_path(session, "frozen/protocol/" + name).read_bytes()
        _require(_digest(raw) == launch["frozen_files"]["protocol/" + name], "launch.frozen")
        return _decode(raw)

    _require(_encode(frozen("omni-bench.json")) == _encode(BENCH), "launch.benchmark")
    profile = {**TASK["profiling"], "cadence": "before_each_round"}
    _require(_encode(frozen("diagnostic-profiling.json")) == _encode(profile), "launch.profiling")
    workload = {}
    for case in frozen("upstream-omni/cases.json"):
        params, = case["benchmark_params"]
        concurrency, = params["max_concurrency"]
        count, = params["num_prompts"]
        load = f"{case['test_name']}.c{concurrency}"
        _require(load not in workload, "launch.loads")
        workload[load] = {"num_prompts": count, "configured_warmups": params["num_warmups"]}
    _require(_encode(workload) == _encode(source["workload"]), "launch.workload")


def resolve(authorization, build, origin, *, receipts, export, session):
    """Resolve current protected inputs, never Check output, to a reader pin and report.

    The caller authenticates the active grant, fresh Buildkite response and independent
    dispatcher record. All three must be refreshed together, including after a retry.
    """
    try:
        grant = authorization["source"]
        pipeline = authorization["pipeline"]
        _require(authorization["active"] is True and isinstance(authorization["id"], str)
                 and authorization["id"] and authorization["id"] == origin["authorization_id"]
                 and origin["repository"] == grant["repository"] and type(origin["pr"]) is int
                 and origin["pr"] == grant["pr"], "authorization")
        _require(re.fullmatch(r"[\w.-]+/[\w.-]+", pipeline, re.ASCII)
                 and build["web_url"] == origin["build_url"]
                 == f"https://buildkite.com/{pipeline}/builds/{grant['build']}"
                 and type(build["number"]) is int and build["number"] == grant["build"],
                 "build.identity")
        _require(origin["definition_ref"] == "refs/heads/main"
                 and origin["definition_sha"] == grant["verifier"], "build.definition")
        _require(build["commit"] == origin["buildkite_commit"] == grant["head"], "build.commit")
        _require(origin["checkout_sha"] == grant["head"] and origin["clean"] is True,
                 "build.checkout")
        _require(build["state"] == "passed" and build["blocked"] is False
                 and build["env"].get("NIGHTLY") == "1"
                 and build["env"].get("INFERRSI_E2E_PREPARE_INTAKE") != "1", "build.mode")
        job, attempt = _effective_job(build["jobs"], "qwen-image-agent-a2", "build.experiment")
        publisher, _ = _effective_job(build["jobs"], authorization["publisher_step"],
                                      "build.publisher")
        _require(job != publisher and job == origin["job"] and publisher == origin["publisher_job"]
                 and type(origin["attempt"]) is int and attempt == origin["attempt"], "build.jobs")
        _require("job" not in grant and "attempt" not in grant, "authorization.source")
        source = {**grant, "job": job, "attempt": attempt}
        _validate_source(source)
        _require(all(type(n) is int and n > 0 for n in (authorization["app_id"], origin["run_id"])),
                 "publisher.identity")
        output, originals = collect(source, receipts=receipts, export=export, session=session)
        manifest = {name: _digest(raw) for name, raw in originals.items()}
        _require(_digest(_encode(manifest).encode()) == origin["originals_sha256"],
                 "snapshot.sha256")
        pin = {
            "source": source, "pipeline": pipeline, "app_id": authorization["app_id"],
            "publisher_job": publisher, "run_id": origin["run_id"], "build_commit": build["commit"],
            "definition_ref": origin["definition_ref"], "definition_sha": origin["definition_sha"],
            "report_sha256": _digest(report_bytes(output)),
        }
        return pin, output, originals
    except EvidenceError:
        raise
    except (OSError, ValueError, TypeError, LookupError, ArithmeticError, AttributeError,
            RecursionError):
        raise EvidenceError("protected.inputs") from None


def collect(source, *, receipts, export, session):
    """Return (public Check output, private originals) after the caller authenticates the job.

    The caller owns the three roots. Keep the private byte map in restricted storage.
    Never feed it to a GitHub Check, a PR comment or a public CI artifact glob.
    """
    originals = {}

    def read(root, name):
        raw = trial.protocol_path(root, name).read_bytes()
        originals[name] = raw
        return raw

    launch = _decode(read(receipts, "ci-authorization.json"))
    retest = _decode(read(receipts, "final-retest.json"))
    campaign = read(export, "campaign-result.json")
    intake = trial.protocol_path(session, "intake.json").read_bytes()
    record = _decode(intake)
    _require(_digest(intake) == launch["intake_sha256"] and
             _encode(record["ci_authorization"]) == _encode(launch["authorization"]),
             "launch.intake")
    state = _decode(trial.protocol_path(session, "state.json").read_bytes())
    initial = state["initial_reference"]
    finals = [a for a in state["attempts"] if a["kind"] == "final"]
    _require(state["state"] == "completed" and not state["pending"] and finals
             and not state.get("integrity_error") and _encode(state["final"]) == _encode(finals[-1])
             and state["final"]["attempt_id"] == finals[-1]["attempt_id"]
             == retest["final_attempt_id"], "session.final")

    def retained(kind, attempt, side):
        _require(re.fullmatch("[a-f0-9]{32}", attempt), "session.attempt")
        record, = [a for a in state["attempts"] if a["attempt_id"] == attempt]
        directory = f"{kind}/attempt-{attempt}"
        path = f"{directory}/observation.json"
        _require(record["path"] == directory and record["kind"] == kind, "session.path")
        if kind == "baseline":
            _require(initial["observation"] == path, "initial.observation")
        raw = read(session, path)
        _require(_digest(raw) == record["observation_sha256"], "observation.sha256")
        observation = _decode(raw)
        _require(observation["attempt_id"] == attempt and observation["kind"] == kind
                 and observation["path"] == directory, "observation.attempt")
        _require(_encode(observation) == _encode({k: v for k, v in record.items()
                                                   if k != "observation_sha256"}), "session.record")
        files = {}
        count = TASK["session"]["repetitions"] if kind == "baseline" else 1
        for index in range(1, count + 1):
            name = f"execution/measurement-{index:03d}-{side}/result.json"
            files[name] = read(session, f"{directory}/{name}")
        return observation, files

    baseline, base_files = retained("baseline", initial["attempt_id"], "baseline")
    final, candidate = retained("final", retest["final_attempt_id"], "candidate")
    report = _decode(campaign)
    _verify_launch(session, record, source, report["baseline"]["fingerprint"])
    check, = [c for c in report["checks"]
              if c["name"] == "frozen_assessment" and c["phase"] == "final"]
    _require(baseline["candidate_sha256"] == initial["sha256"]
             == report["baseline"]["fingerprint"] and _encode(final["initial"]) == _encode(initial),
             "baseline.binding")
    execution = baseline["execution"]
    _require(execution["status"] == "completed" and type(execution["returncode"]) is int
             and execution["returncode"] == 0 and baseline["assessment"]["verdict"] == "PASS",
             "baseline.execution")
    _require(_encode(final["execution"]) == _encode(report["final"]["execution"])
             and final["candidate_sha256"] == report["final"]["fingerprint"], "final.observation")
    for field in ("status", "verdict", "quality_passed", "evidence_files"):
        _require(_encode(final["assessment"][field]) == _encode(check["observation"][field]),
                 "final.assessment")
    output = prepare(source, launch=launch, retest=retest, campaign=campaign,
                     baseline_digests=baseline["assessment"]["evidence_files"],
                     baseline=base_files, candidate=candidate)
    return output, originals
