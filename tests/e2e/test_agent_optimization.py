"""Run a real optimization agent against an approved project task."""

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread

import pytest
from agent_measurement import codex_command, codex_usage, run_agent
from optimization_artifacts import metric_prefix, optimization_metrics, record_metrics
from qwen_accuracy import check_turbo

from inferrsi.benchmark.omni_http.trial import performance_gate
from inferrsi.benchmark.omni_http.upstream_omni import freeze_runner

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_OMNI_CHECKOUT = Path("/workspace/vllm-omni")


OPTIMIZATION_GUIDANCE = (
    "Before editing, diagnose the retained source using the current profile and measurements. "
    "Cite the profile ID or name, a kernel duration or call count and the expected effect. "
    "Consider at least three distinct approaches grounded in the trace. If one is already "
    "enabled or unsupported, inspect another. Implement the safest viable hypothesis as a "
    "minimal reversible patch for measurement. The driver tests the hypothesis. You need "
    "not prove the gain before submitting. Never submit a dummy change. If no safe change "
    "exists, explain which paths you ruled out and why. End with a concise summary of "
    "changes, exclusions and the next direction."
)


def _private_log_values():
    return sorted({
        part for key, value in os.environ.items()
        if any(word in key.upper() for word in (
            "TOKEN", "KEY", "PASSWORD", "SECRET", "CREDENTIAL", "CI_POLICY",
        ))
        for part in value.splitlines() if part
    }, key=len, reverse=True)


def _redact_log_line(text, private_values):
    from inferrsi.harness.records.evidence import sanitized_text

    for value in private_values:
        text = text.replace(value, "[redacted]")
    return sanitized_text(text, default="", limit=None)


def _turn_summary(log, offset, private_values):
    """Only carry bounded, redacted agent messages, never tool output."""
    messages = []
    with log.open("rb") as stream:
        stream.seek(offset)
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("type") != "item.completed":
                continue
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                messages.append(_redact_log_line(str(item.get("text", "")), private_values))
    return "\n".join(messages)[-2400:]


def _save_agent_log(log, artifact_directory, *, private_values=None):
    if log.is_symlink() or not log.is_file():
        return
    artifact_directory.mkdir(parents=True, exist_ok=True)
    if private_values is None:
        private_values = _private_log_values()
        encoded_values = {json.dumps(value, ensure_ascii=False)[1:-1] for value in private_values}
        private_values = sorted(set(private_values) | encoded_values, key=len, reverse=True)
    with log.open(encoding="utf-8", errors="replace") as source, (
        artifact_directory / "agent.log"
    ).open("w", encoding="utf-8") as destination:
        for line in source:
            destination.write(_redact_log_line(line, private_values))


def _save_codex_usage(log, artifact_directory, prefix):
    usage = codex_usage(log)
    usage["model"] = os.environ.get("INFERRSI_CODEX_MODEL")
    (artifact_directory / f"{prefix}agent-usage.json").write_text(
        json.dumps(usage, indent=2) + "\n", encoding="utf-8",
    )
    return usage


def _stream_upstream_logs(campaign, *attempt_patterns):
    patterns = [
        f"{pattern}/execution/{suffix}"
        for pattern in attempt_patterns
        for suffix in ("*/*/pytest.log", "*/stderr.log")
    ]
    return _stream_measurement_logs(campaign, patterns, _private_log_values())


@contextmanager
def _stream_measurement_logs(campaign, patterns, private_values, *, profile_errors=None):
    campaign = campaign.resolve()
    offsets = {}
    stop = Event()

    def drain(*, complete=False):
        for pattern in patterns:
            for log in sorted(campaign.glob(pattern)):
                try:
                    if (log.is_symlink() or not log.is_file()
                            or not log.resolve().is_relative_to(campaign)):
                        continue
                    with log.open("rb") as stream:
                        stream.seek(offsets.get(log, 0))
                        while line := stream.readline():
                            if not complete and not line.endswith(b"\n"):
                                break
                            if log not in offsets:
                                print(f"\nMeasurement log 路 {log.relative_to(campaign)}")
                            text = line.decode("utf-8", errors="replace")
                            clean = _redact_log_line(text, private_values)
                            print(clean, end="", flush=True)
                            retry = log.relative_to(campaign).parts[0] == "retry"
                            warning = "profiler.py:" in text and (
                                "[ERROR]" in text or "[WARNING]" in text
                            )
                            if profile_errors and (retry or warning):
                                with profile_errors.open("a", encoding="utf-8") as errors:
                                    errors.write(f"{log.relative_to(campaign)} {clean}")
                            offsets[log] = stream.tell()
                except OSError:
                    continue

    def monitor():
        while not stop.wait(1):
            drain()

    reader = Thread(target=monitor, daemon=True)
    reader.start()
    try:
        yield
    finally:
        stop.set()
        reader.join()
        drain(complete=True)


def _verified_task(config_path, token):
    """Bind the signed job identity to the pipeline and task at its Buildkite commit."""
    import jwt
    import yaml

    issuer = "https://agent.buildkite.com"
    keys = jwt.PyJWKClient(issuer + "/.well-known/jwks", timeout=15)
    claims = jwt.decode(
        token, keys.get_signing_key_from_jwt(token).key, algorithms=["RS256"],
        issuer=issuer, audience="inferrsi-omni", options={"require": ["exp", "iat"]},
    )
    expected = {
        "organization_slug": "infermatrixlab", "pipeline_slug": "inferrsi",
        "job_id": os.environ["BUILDKITE_JOB_ID"], "build_id": os.environ["BUILDKITE_BUILD_ID"],
        "step_key": os.environ["BUILDKITE_STEP_KEY"],
        "build_commit": os.environ["BUILDKITE_COMMIT"],
        "build_branch": os.environ["BUILDKITE_BRANCH"],
    }
    if any(not value or claims.get(key) != value for key, value in expected.items()):
        raise ValueError("Buildkite job identity mismatch")
    git = ["git", "-c", f"safe.directory={REPOSITORY}", "-C", str(REPOSITORY)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != expected["build_commit"]:
        raise ValueError("Buildkite commit differs from checkout")

    def committed(path):
        return subprocess.check_output([*git, "show", f"{head}:{path}"])

    groups = yaml.safe_load(committed(".buildkite/test-nightly.yml"))["steps"]
    step, = [step for group in groups for step in group["steps"]
             if step["key"] == expected["step_key"] and step.get("agent_sandbox")]
    path = config_path.relative_to(REPOSITORY).as_posix()
    if step["env"]["INFERRSI_TEST_AGENT_TASK"] != path:
        raise ValueError("Unexpected task for this Buildkite step")
    content = committed(path)
    if config_path.read_bytes() != content:
        raise ValueError("Task changed after checkout")
    return json.loads(content), {**expected, "expires": claims["exp"],
                                 "task_sha256": hashlib.sha256(content).hexdigest()}


def _find_omni_checkout():
    configured = os.environ.get("INFERRSI_E2E_PROJECT")
    if configured:
        candidates = (Path(configured).expanduser(),)
    else:
        candidates = (
            DEFAULT_OMNI_CHECKOUT,
            Path.cwd() / "vllm-omni",
            REPOSITORY / "vllm-omni",
            REPOSITORY.parent / "vllm-omni",
        )
    for candidate in candidates:
        if (candidate / ".git").exists() and (candidate / "vllm_omni").is_dir():
            return candidate.resolve()
    checked = ", ".join(str(path) for path in dict.fromkeys(candidates))
    raise FileNotFoundError(
        f"No vLLM-Omni Git checkout found at {checked}. Set INFERRSI_E2E_PROJECT to its path."
    )


def _model_environment(model):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo_id = model["repo_id"]
    revision = model.get("revision")
    try:
        weights = snapshot_download(repo_id, revision=revision, local_files_only=True)
    except LocalEntryNotFoundError:
        weights = snapshot_download(repo_id, revision=revision)
    snapshot = Path(weights).resolve(strict=True)
    return {"INFERRSI_E2E_MODEL_SNAPSHOT": str(snapshot)}


def _managed_session_options(config):
    session = config["session"]
    return {
        "--instructions": session["instructions"],
        "--comparison": "reference_then_candidate",
        "--metric-key": "performance_gate.score",
        "--metric-unit": "ratio",
        "--direction": "maximize",
        "--quality-key": "quality.passed",
        "--scope": f"{session['workload']} C{config['omni_bench']['concurrency']}",
        "--repetitions": session["repetitions"],
        "--warmups": session.get("warmups", 0),
        # Exploratory mode requires strict progress over the parent, with no step floor.
        "--min-improvement-pct": 0,
        "--rounds": session["rounds"],
        "--max-minutes": session["max_minutes"],
        "--evaluation-timeout-seconds": session["evaluation_timeout_seconds"],
        "--final-reserve-seconds": session["final_reserve_seconds"],
    }


def _generate_intake(config, options, project, directory, cli, environment, measure, quality):
    intake = directory / "intake.json"
    gate = directory / "acceptance.yaml"
    baseline = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=project, text=True,
    ).strip()
    acceptance = {
        "reference": str(gate), "baseline_revision": baseline,
        "metric_key": options["--metric-key"], "metric_unit": options["--metric-unit"],
        "direction": options["--direction"],
        "min_improvement_pct": float(options["--min-improvement-pct"]),
    }
    # JSON is accepted as YAML and produces stable bytes across both invocations.
    gate_text = json.dumps({"schema_version": 1, "acceptance": acceptance}, indent=2) + "\n"
    gate.write_text(gate_text, encoding="utf-8")
    fields = {
        **config["intake"],
        "acceptance.reference": str(gate),
        "optimization.repository": str(project),
        "optimization.workload": options["--scope"],
        "optimization.model": config["model"]["repo_id"],
        "optimization.model_revision": Path(environment["INFERRSI_E2E_MODEL_SNAPSHOT"]).name,
        "environment.device_model": config["device"]["model"].strip(),
        "protocol.comparison": options["--comparison"],
        "protocol.execution_protocol": "task_protocol",
        "protocol.profiling": "yes" if config.get("profiling") is not None else "no",
        "protocol.target_kind": "relative_improvement_pct",
        "protocol.quality_comparator": "at_least",
        "protocol.quality_limit": 1,
        "protocol.quality_unit": "boolean",
        "protocol.quality_failure_policy": "revert_candidate",
        "protocol.reference_guard": config["reference_guard"],
        "protocol.quality_benchmark": config["omni_bench"]["dataset_id"],
        "protocol.quality_metric": options["--quality-key"],
        "protocol.timing_boundary": options["--scope"],
        "protocol.target_value": config["omni_bench"]["performance_gate"]["min_improvement_pct"],
        "environment.repetitions": options["--repetitions"],
        "environment.rounds": options["--rounds"],
        "environment.max_minutes": options["--max-minutes"],
        "environment.baseline_command": measure,
        "environment.candidate_command": measure,
        "environment.quality_command": quality,
    }
    command = [*cli, "task", "intake", "evaluate", "--task", "task-performance",
               "--record", str(intake), "--frozen", str(gate), "--source", "prompt", "--json"]
    for key, value in fields.items():
        command.extend(["--set", f"{key}={value if isinstance(value, str) else json.dumps(value)}"])
    result = subprocess.run(command, env=environment, text=True, capture_output=True, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return intake


def test_agent_optimization(tmp_path):
    config_path = os.environ.get("INFERRSI_TEST_AGENT_TASK")
    if not config_path:
        pytest.skip("set INFERRSI_TEST_AGENT_TASK to an approved task JSON")
    config_path = Path(config_path).resolve(strict=True)
    token = os.environ.pop("INFERRSI_JOB_OIDC", None)
    if not token:
        raise ValueError("Automatic Omni startup requires a signed Buildkite job")
    config, job = _verified_task(config_path, token)
    del token
    metrics_prefix = metric_prefix(config_path)
    metrics = {"benchmark": "omni-http-e2e", "verdict": "INCONCLUSIVE"}
    path = Path("buildkite-artifacts") / f"{metrics_prefix}optimization-metrics.json"
    with record_metrics(path, metrics) as stage:
        _run_project(tmp_path, config_path, config, job, metrics_prefix, metrics, stage)


def _run_project(tmp_path, config_path, config, job, metrics_prefix, metrics, stage):
    artifact_directory = Path("buildkite-artifacts")
    if platform := config.get("platform"):
        assert sys.platform == platform, f"this task requires platform {platform}"
    project = _find_omni_checkout()
    source_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=project, text=True,
    ).strip()
    pinned = os.getenv("INFERRSI_E2E_OMNI_COMMIT")
    if pinned:
        assert source_revision == pinned.lower(), "Image checkout differs from the pinned commit"
    task_prompt = config["prompt"]
    assert isinstance(task_prompt, str) and task_prompt.strip()
    upstream_pr = config.get("upstream_pr")
    contributor_intent = (upstream_pr or {}).get("contributor_intent")
    if upstream_pr:
        assert isinstance(contributor_intent, str) and contributor_intent.strip(), (
            "Set upstream_pr.contributor_intent to the human contributor's explicit answers "
            "before starting this upstream optimization"
        )
    agent_command = config["agent_command"]
    session = config["session"]
    options = _managed_session_options(config)
    includes = session["include"]
    assert isinstance(includes, list) and includes
    assert all(isinstance(path, str) and path.strip() for path in includes)
    start_args = ["--exploratory-target"]
    for path in includes:
        start_args.extend(["--include", path])
    for flag, value in options.items():
        start_args.extend([flag, str(value)])
    timeout = config.get("agent_timeout_seconds", session["max_minutes"] * 60)
    assert isinstance(agent_command, list) and agent_command
    assert all(isinstance(arg, str) and arg for arg in agent_command)
    agent_command = codex_command(agent_command, os.environ)
    assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0
    omni_config = config["omni_bench"]
    assert omni_config["dataset_id"], "Set omni_bench.dataset_id to the approved dataset ID"
    gate_config = omni_config["performance_gate"]
    tolerance = gate_config["max_regression_pct"]
    primary_metric = gate_config["primary_metric"]
    minimum_gain = gate_config["min_improvement_pct"]
    assert primary_metric in omni_config["metrics"]
    assert type(minimum_gain) in (int, float) and math.isfinite(minimum_gain) and minimum_gain >= 0
    assert type(tolerance) in (float, int) and math.isfinite(tolerance) and tolerance >= 0
    assert omni_config["metrics"] and set(omni_config["metrics"].values()) <= {
        "minimize", "maximize",
    }
    staged = tmp_path / "protocol"
    device = config["device"]
    model, count = device["model"], device["count"]
    assert isinstance(model, str) and model.strip(), "Set device.model to a device model"
    assert type(count) is int and count > 0, "Set device.count to a positive integer"
    device_scope = f"{count} x {model.strip()}"
    objective = config["intake"]["optimization.objective"]
    requirement = (
        f"at least {minimum_gain:g}% improvement" if minimum_gain else "strict improvement"
    )
    task_prompt = (
        f"Optimize {config['model']['repo_id']} on {device_scope}. "
        f"Run {options['--scope']}. {objective}. "
        f"Final retest requires {requirement} in {primary_metric} "
        "in every scenario. Smaller gains can be retained during search. Keep improving "
        "the retained version until the target is reached or the search budget runs out. "
        f"No comparison may regress by more than {tolerance:g}%.\n{task_prompt.strip()}"
    )
    profiling = config.get("profiling")
    if profiling is not None:
        assert isinstance(profiling, dict), "Set profiling to an object"
        requests = profiling.get("requests")
        assert type(requests) is int and requests > 0, "profiling.requests must be positive"
    guard = tmp_path / "reference-guard.json"
    guard.write_text(json.dumps(config["reference_guard"]), encoding="utf-8")
    staged.mkdir(exist_ok=True)
    if profiling is not None:
        (staged / "diagnostic-profiling.json").write_text(
            json.dumps({**profiling, "cadence": "before_each_round"}), encoding="utf-8",
        )
    if contributor_intent:
        (staged / "contributor-intent.md").write_text(
            contributor_intent.strip() + "\n", encoding="utf-8",
        )
    start_args.extend([
        "--protocol", str(staged), "--reference-guard", str(guard),
        "--quality-benchmark", omni_config["dataset_id"],
        "--device-scope", device_scope,
    ])
    instructions_index = start_args.index("--instructions") + 1
    start_args[instructions_index] = str(project / start_args[instructions_index])
    (staged / "omni-bench.json").write_text(json.dumps(omni_config), encoding="utf-8")
    freeze_runner(
        project, staged / "upstream-omni", omni_config["upstream_cases"],
        config["model"]["repo_id"], serve_args=omni_config.get("serve_args"),
        concurrency=omni_config.get("concurrency"),
        deploy_updates=omni_config.get("deploy_updates"),
        expected_params=omni_config.get("expected_params"),
    )

    campaign = tmp_path / "campaign"
    export = tmp_path / "delivery"
    cli = [sys.executable, "-X", "utf8", "-m", "inferrsi"]
    pythonpath = [str(REPOSITORY / "src")]
    if inherited := os.environ.get("PYTHONPATH"):
        pythonpath.append(inherited)
    agent_keys = {"CODEX_API_KEY", "OPENAI_API_KEY", "INFERRSI_CODEX_API_KEY", "YIBU_API_KEY"}
    environment = {
        **{key: value for key, value in os.environ.items() if key not in {
            "BUILDKITE_API_TOKEN", "BUILDKITE_AGENT_JOB_API_TOKEN",
            "BUILDKITE_AGENT_JOB_API_SOCKET",
            "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
            "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN",
            "INFERRSI_PR_GIT_NAME", "INFERRSI_PR_GIT_EMAIL",
        } | agent_keys},
        "PYTHONPATH": os.pathsep.join(pythonpath),
    }
    benchmark = [*cli, "benchmarks", "run", "omni-http-e2e"]
    benchmark_options = ["--campaign", str(campaign)]
    measure = shlex.join([
        *benchmark, "measure-snapshot", "{result}", "--snapshot", "{candidate}",
        "--protocol", "{protocol}", *benchmark_options,
        "--reference", "{baseline}",
    ])
    quality = shlex.join([
        *benchmark, "validate-snapshot", "{result}", "--snapshot", "{candidate}",
        "--reference", "{baseline}", "--protocol", "{protocol}", *benchmark_options,
    ])
    environment.update(_model_environment(config["model"]))
    intake = _generate_intake(
        config, options, project, tmp_path, cli, environment, measure, quality,
    )
    start_args.extend(["--intake", str(intake)])
    start = [
        *cli, "session", "start", "project", "--repo", str(project),
        "--directory", str(campaign), "--measure-command", measure,
        "--quality-command", quality, *start_args,
    ]
    prepared = json.loads(subprocess.check_output(
        [*start, "--prepare-intake"], cwd=config_path.parent, env=environment,
    ))

    ci_rule = job["job_id"]
    scope = prepared["ci_launch_scope_sha256"]
    if not scope or job["expires"] <= time.time():
        raise ValueError("Missing launch scope or expired Buildkite job")
    policy = {"schema_version": 1, "rules": {ci_rule: {
        "enabled": True,
        "expires_at": datetime.fromtimestamp(job["expires"], timezone.utc).isoformat(),
        "launch_scope_sha256": scope,
        "upstream_repository": "https://github.com/vllm-project/vllm-omni.git",
        "upstream_ref": "refs/heads/main",
    }}}
    policy_file = tmp_path / "ci-policy.json"
    policy_file.touch(mode=0o600, exist_ok=False)
    try:
        policy_file.write_text(json.dumps(policy), encoding="utf-8")
        subprocess.run(
            [*start, "--ci-policy", str(policy_file), "--ci-rule", ci_rule],
            cwd=config_path.parent, env=environment, check=True,
        )
    finally:
        policy_file.unlink(missing_ok=True)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    plan = json.loads((campaign / "plan.json").read_text(encoding="utf-8"))
    receipt = json.loads(
        (campaign / plan["intake_receipt"]).read_text(encoding="utf-8"),
    )
    intake_bytes = (campaign / "intake.json").read_bytes()
    assert hashlib.sha256(intake_bytes).hexdigest() == receipt["sha256"]
    authorization = json.loads(intake_bytes)["ci_authorization"]
    assert authorization["rule"] == ci_rule
    (artifact_directory / "ci-authorization.json").write_text(
        json.dumps({
            "baseline_revision": source_revision,
            "intake_sha256": receipt["sha256"],
            "authorization": authorization,
            "buildkite": job,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    deadline = time.monotonic() + session["max_minutes"] * 60
    with stage("baseline"), _stream_upstream_logs(campaign, "baseline/attempt-*"):
        subprocess.run(
            [*cli, "session", "baseline", "--directory", str(campaign)],
            cwd=config_path.parent, env=environment, check=True,
        )
    def profile_retained(evidence_id, remaining):
        from inferrsi.harness.manager import read_session_records

        _, state, _ = read_session_records(campaign)
        retained = state["comparison_parent"]
        snapshot = (campaign / retained["path"]).resolve(strict=True)
        assert snapshot.is_relative_to(campaign.resolve())
        output = tmp_path / "round-profiling" / evidence_id
        output.mkdir(parents=True)
        profile_result = output / "summary.json"
        with stage("profile"), _stream_measurement_logs(
            output, ["*/pytest.log", "retry/*/pytest.log"], _private_log_values(),
            profile_errors=artifact_directory / f"profile-{evidence_id}.log",
        ):
            subprocess.run(
                [*benchmark, "profile-snapshot", str(profile_result), "--snapshot", str(snapshot),
                 "--protocol", str(staged), "--timeout-seconds", str(remaining)],
                cwd=config_path.parent, env=environment, check=True, timeout=remaining,
            )
        summary = json.loads(profile_result.read_text(encoding="utf-8"))
        summary.update(evidence_id=evidence_id, snapshot_sha256=retained["sha256"],
                       retained_score=retained["score"])
        summary_text = json.dumps(summary, indent=2) + "\n"
        (artifact_directory / f"{metrics_prefix}round-profile-{evidence_id}.json").write_text(
            summary_text, encoding="utf-8",
        )
        baseline_profile = artifact_directory / f"{metrics_prefix}baseline-profile-summary.json"
        if retained["kind"] == "baseline" and not baseline_profile.exists():
            baseline_profile.write_text(summary_text, encoding="utf-8")
        return summary
    prompt = (
        f"{task_prompt.strip()}\n\n"
        f"Campaign directory: {campaign}\n"
        "Use the committed local baseline to diagnose the bottleneck. Record the diagnosis with "
        "session diagnose before submitting a candidate. Edit within the frozen source scope. "
        "Use recorded feedback to iterate within the approved budget. "
        "Request independent final retesting. Keep the frozen "
        "protocol, request inputs and gates intact. Report evidence even if the goal is missed.\n"
    )
    if contributor_intent:
        prompt += (
            "\nHuman contributor intent for the upstream gate (frozen for this campaign):\n"
            f"{contributor_intent.strip()}\n"
        )
    agent_environment = {**environment, **{key: os.environ[key] for key in agent_keys
                                          if key in os.environ}}
    using_codex = Path(agent_command[0]).stem == "codex"
    if using_codex:
        if "--json" not in agent_command:
            agent_command.insert(agent_command.index("exec") + 1, "--json")
        runtime_home = tmp_path / "agent-home"
        runtime_home.mkdir(exist_ok=True)
        agent_environment.setdefault("CODEX_HOME", str(Path.home() / ".codex"))
        agent_environment["HOME"] = str(runtime_home)
        mailbox = tmp_path / "agent-measurement"
        writable_roots = json.dumps(
            [str(campaign), str(runtime_home), str(mailbox)], ensure_ascii=False,
        )
        agent_command = [
            agent_command[0], "-c", 'sandbox_mode="workspace-write"',
            "-c", f"sandbox_workspace_write.writable_roots={writable_roots}",
            *agent_command[1:],
        ]
        plugin = tmp_path / "agent-plugin"
        subprocess.run(
            [sys.executable, "-m", "tools.plugins.build_codex_plugin",
             "--output", str(plugin)],
            cwd=REPOSITORY, env=environment, check=True, capture_output=True,
        )
        launcher = (plugin / "skills/inferrsi/scripts/inferrsi.py").resolve(strict=True)
        prefix = shlex.join([sys.executable, str(launcher)])
        prompt += (
            f"Use the bundled InferRSI launcher for this session: {prefix} session ... "
            f"--session {shlex.quote(str(campaign))} for status and diagnosis. "
            "Keep diagnosis evidence concise.\n"
        )
    relay = shlex.join([sys.executable, str(Path(__file__).with_name("agent_measurement.py")),
                        str(tmp_path / "agent-measurement")])
    if profiling is not None:
        prompt += (
            f"Before editing in every round, restore the retained source and run {relay} profile. "
            f"{OPTIMIZATION_GUIDANCE}\n"
            "Include the returned evidence ID in your round hypothesis. Repeated profile "
            "requests on the same retained source before submission reuse the trace. "
            "Profile replay is separate from scored timing.\n"
        )
    prompt += (
        f"Submit revisions with {relay} round --hypothesis '<your hypothesis>'. "
        "If a candidate blocks the session with a tensor device mismatch, inspect the "
        "failure and undo only the failed edits to restore the exact comparison parent. "
        f"Use {relay} resume --reason '<diagnosis and changes reverted>'. "
        "If resume succeeds, keep the failed round in the budget, profile the retained "
        "source again before any new edit, and try a different hypothesis. If no search "
        "budget remains, request final for the retained candidate. Stop on other blocks. "
        f"Request independent retesting with {relay} final --reason '<why search stopped>'. "
        "These commands run the approved measurements on the NPU outside your shell sandbox.\n"
    )
    (tmp_path / "agent-prompt.txt").write_text(prompt, encoding="utf-8")
    agent_log = tmp_path / "agent.log"
    usage = None
    agent_failure = None
    final_initiators = {}
    try:
        with stage("optimization"), _stream_upstream_logs(
            campaign, "rounds/round-*/attempt-*", "final/attempt-*",
        ):
            search_summary, final_initiators = run_agent(
                agent_command, tmp_path / "agent-prompt.txt", agent_log, project,
                environment, agent_environment, timeout, cli, campaign,
                stage=stage,
                profile=profile_retained if profiling is not None else None,
                minimum_score=1 + minimum_gain / 100,
                summarize_turn=_turn_summary if using_codex else None,
                private_values=_private_log_values(),
            )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as failure:
        agent_failure = failure
        if isinstance(failure, subprocess.TimeoutExpired):
            print("Optimization search stopped: agent or measurement timed out.", flush=True)
    finally:
        _save_agent_log(agent_log, artifact_directory)
        if using_codex and agent_log.is_file():
            usage = _save_codex_usage(agent_log, artifact_directory, metrics_prefix)

    try:
        with stage("export"):
            subprocess.run(
                [*cli, "export", "--input", str(campaign), "--output", str(export)],
                cwd=config_path.parent,
                env=environment,
                check=True,
            )
    except subprocess.CalledProcessError as export_error:
        if agent_failure is not None:
            raise agent_failure from export_error
        raise
    report_bytes = (export / "campaign-result.json").read_bytes()
    report = json.loads(report_bytes)
    final = report["final"]
    final_id = final["attempt_id"] if final else None
    initiator = final_initiators.get(final_id)
    selected = report["selected_candidate"]
    accuracy = None
    if config.get("final_accuracy") and report["acceptance"]["delivery_accepted"]:
        assert config["final_accuracy"] == "turbo-t2i"
        assert final and final["binding"]["verified"] and selected["verified"]
        snapshot = (campaign / selected["path"]).resolve(strict=True)
        assert snapshot.is_relative_to(campaign.resolve())
        with stage("accuracy"):
            accuracy = check_turbo(
                snapshot, environment["INFERRSI_E2E_MODEL_SNAPSHOT"], tmp_path / "accuracy",
                artifact_directory / f"{metrics_prefix}accuracy.json",
                deadline - time.monotonic(),
            )
        if accuracy != "PASS":
            report = {**report, "acceptance": {
                **report["acceptance"], "delivery_accepted": False, "verdict": accuracy,
            }}
    (artifact_directory / f"{metrics_prefix}final-retest.json").write_text(
        json.dumps({
            "baseline_revision": source_revision,
            "campaign_result_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "final_attempt_id": final_id,
            "final_retest_initiator": initiator,
            "attempt_initiators": final_initiators,
            "binding_verified": bool(final and final["binding"]["verified"]),
            "accuracy_verdict": accuracy,
            "verdict": report["acceptance"]["verdict"],
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics.update(optimization_metrics(
        campaign, report,
        source_revision=source_revision, dataset=omni_config["dataset_id"],
        primary_metric=primary_metric, usage=usage,
    ))
    if agent_failure is not None:
        raise agent_failure
    assert accuracy in (None, "PASS"), f"Turbo T2I accuracy: {accuracy}"
    assert selected and selected.get("kind") == "candidate", (
        search_summary or "No optimized candidate was selected.", report["acceptance"],
    )
    assert final and final["binding"]["verified"], report["acceptance"]
    assert initiator in ("agent", "pytest_fallback"), "Final retest has no recorded initiator"
    assert report["acceptance"]["delivery_accepted"], report["acceptance"]
    primary = next(
        metric for metric in report["metrics"]
        if metric["phase"] == "final" and metric["name"] == "performance_gate.score"
    )
    assert primary["comparability"]["comparable"] and primary["baseline"] == 1.0, primary
    assert primary["direction"] == "maximize" and primary["candidate"] > 1.0, primary
    assessment = next(
        check["observation"] for check in report["checks"]
        if check["phase"] == "final" and check["name"] == "frozen_assessment"
    )
    attempt = (campaign / report["final"]["assessment_ref"].removeprefix("source:")).parent
    receipts = {
        name: digest for name, digest in assessment["evidence_files"].items()
        if name.startswith("execution/measurement-") and name.endswith("-candidate/result.json")
    }
    assert receipts, "Final retest has no candidate measurement receipts"
    final_measurements = []
    for name, digest in sorted(receipts.items()):
        raw = (attempt / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        measurement = json.loads(raw)
        gate = measurement["performance_gate"]
        checked_gate = performance_gate(
            measurement["comparison"], tolerance,
            primary_metric=primary_metric, min_improvement_pct=minimum_gain,
            no_regression_metrics=gate_config.get("no_regression_metrics", ()),
        )
        assert gate == checked_gate and checked_gate["passed"], checked_gate
        final_measurements.append({
            "receipt_sha256": digest,
            "comparison": measurement["comparison"],
        })
    assert report["baseline"]["verified"] and selected["verified"]
    pr_source = tmp_path / "upstream-pr"
    pr_source.mkdir()
    for name, entry in (("baseline", report["baseline"]), ("candidate", selected)):
        snapshot = (campaign / entry["path"]).resolve(strict=True)
        assert snapshot.is_relative_to(campaign.resolve())
        shutil.copytree(snapshot, pr_source / name)
    patch = subprocess.run(
        ["git", "-c", "core.quotePath=false", "diff", "--no-index", "--binary",
         "--no-ext-diff", "--no-textconv", "--", "baseline", "candidate"],
        cwd=pr_source, capture_output=True,
    )
    assert patch.returncode == 1 and patch.stdout, patch.stderr
    subprocess.run(
        ["git", "apply", "--check", "-p2", "-"], input=patch.stdout,
        cwd=pr_source / "baseline",
        env={**environment, "GIT_CEILING_DIRECTORIES": str(pr_source.resolve())},
        check=True,
    )
    patch_file = export / "vllm-omni-optimization.patch"
    patch_file.write_bytes(patch.stdout)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(patch_file, artifact_directory / patch_file.name)
    if config.get("upstream_pr"):
        (artifact_directory / "publication.json").write_text(
            json.dumps({
                "schema_version": 2,
                "metrics_prefix": metrics_prefix,
                "baseline_revision": source_revision,
                "patch_sha256": hashlib.sha256(patch.stdout).hexdigest(),
                "final_attempt_id": final_id,
                "final_retest_initiator": initiator,
                "final_measurements": final_measurements,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
