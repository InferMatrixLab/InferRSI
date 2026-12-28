"""Run one independent packaged benchmark arm on an allocated worker."""

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from agent_measurement import (
    candidate_feedback,
    check_python_change,
    checked_status,
    codex_command,
    codex_usage,
    private_log_values,
    save_redacted_log,
    stream_measurement_logs,
)
from benchmark_profile import profile_retained
from optimization_artifacts import (
    metric_prefix,
    packaged_attempt,
    packaged_metrics,
    packaged_reason,
    record_metrics,
)

from inferrsi.benchmark import registry
from inferrsi.harness.manager import read_session_records

QWEN_HTTP = "vllm-omni-qwen-image-npu"
MAX_BOTTLENECK_CHARS = 4096  # session diagnose accepts characters, not UTF-8 bytes.
RESPONSE_ATTEMPTS = 3
MAX_DIRECTIONS = 3
AGENT_STAGE_SECONDS = 3600


class NoEngineChanges(ValueError):
    """The agent left the tree unchanged or reverted to the original baseline."""

    def __init__(self, plans=()):
        super().__init__("No new engine changes. Edit the retained files in the workspace.")
        self.plans = plans


def prepare_http(root, manifest, repo, model):
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True)
    if head.strip() != manifest["revision"]:
        raise ValueError("Agent source does not match the packaged HTTP baseline")
    reference = root / "reference"
    args = ["--repo", str(repo), "--model", str(model), "--cpu-offload"]
    subprocess.run([sys.executable, "-m", "inferrsi", "benchmarks", "run", QWEN_HTTP,
                    *args, "--output-dir", str(reference)], check=True, timeout=5400)
    summary = (reference / "performance/summary.json").read_text(encoding="utf-8")
    return shlex.join([*args, "--reference", str(reference)]), summary, repo


def prepare(task, root, environment, report, repo):
    if not registry.has_iterative_protocol(task):
        raise ValueError(f"{task} does not provide iterative evaluation")
    bypass = environment.get("no_proxy") or environment.get("NO_PROXY", "")
    environment["no_proxy"] = environment["NO_PROXY"] = ",".join(
        filter(None, (bypass, "localhost", "127.0.0.1"))
    )
    if task == QWEN_HTTP:
        from huggingface_hub import snapshot_download

        manifest = registry.describe_task(task)["manifest"]
        token = os.environ.pop("HF_TOKEN", None)
        model = snapshot_download(manifest["model"], revision=manifest["model_revision"],
                                  allow_patterns=list(manifest["model_sha256"]), token=token)
        return prepare_http(root, manifest, repo, Path(model).resolve())
    if task == "qwen4-35b-ttft-npu":
        image = environment["QWEN4_TTFT_IMAGE"]
        if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image):
            raise ValueError("QWEN4_TTFT_IMAGE must identify an immutable image by digest")
        revision = Path("/opt/inferrsi/vllm-ascend.commit").read_text(encoding="ascii").strip()
        gates = json.loads((Path(__file__).parent / "qwen4_ttft/acceptance.json").read_bytes())
        report.update(baseline_revision=revision, image_digest=image.split("@")[1], gates=gates)
        model = environment.get("QWEN4_TTFT_MODEL", "/opt/hf-cache/Qwen4-35B-A3B-w4a8")
        reference = root / "reference"
        args = ["--repo", str(repo), "--model-path", str(Path(model).resolve(strict=True))]
        subprocess.run([
            sys.executable, "-m", "inferrsi", "benchmarks", "run", task, "prepare-baseline",
            *args, "--output-dir", str(reference), "--profile", "a2",
            "--image-digest", report["image_digest"],
            "--baseline-vllm-ascend-commit", revision,
            "--concurrency", "1", "--warmups", "1",
            "--min-improvement-pct", str(gates["min_improvement_pct"]),
            "--max-tpot-regression-pct", str(gates["max_tpot_regression_pct"]),
            "--min-needle-recall", str(gates["min_needle_recall"]),
        ], check=True)
        args.extend([
            "--prepared", str(reference / "prepared"),
            "--reference-trial", str(reference / "baseline"),
            "--reference-identity", str(reference / "baseline-identity.json"),
        ])
        return shlex.join(args), (reference / "verified.json").read_text(encoding="utf-8"), repo
    raise ValueError(f"No preparation adapter for {task}")


def _sandbox_command():
    # Keep the provider key in Codex only. Expose the image's Python and system tools.
    path = os.pathsep.join((str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin"))
    return ["codex", "-c", 'shell_environment_policy.inherit="none"',
            "-c", f"shell_environment_policy.set.PATH={json.dumps(path)}"]


def _check_sandbox(repo, home, log):
    # Use the actual Codex launcher without a provider, credentials or an API call.
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
    env["CODEX_HOME"] = str(home)
    with log.open("ab") as stream:
        check = subprocess.run(
            [*_sandbox_command(), "-c", 'sandbox_mode="read-only"', "sandbox", "--",
             "/bin/bash", "--noprofile", "--norc", "-ec",
             "ls pyproject.toml; head -c 1 pyproject.toml; find . -maxdepth 0; "
             "git rev-parse --is-inside-work-tree; python --version; python3 --version"],
            cwd=repo, env=env, stdout=subprocess.DEVNULL, stderr=stream, timeout=30,
        )
    if check.returncode:
        raise RuntimeError("Codex sandbox failed the checkout or tool check. See the agent log.")


def _validated_reply(response, fields, evidence_id=None):
    try:
        reply = json.loads(response.read_bytes())
    except (FileNotFoundError, ValueError):
        raise ValueError("Return a valid JSON object matching the schema.") from None
    if not isinstance(reply, dict):
        raise ValueError("Return a JSON object.")
    for field in fields:
        value = reply.get(field)
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"Provide a non-blank string for {field}.")
    if "bottleneck" in fields:
        analysis = reply["bottleneck"].strip()
        if len(analysis) > MAX_BOTTLENECK_CHARS:
            raise ValueError(f"Shorten the diagnosis to at most {MAX_BOTTLENECK_CHARS} characters.")
        markers = ("diff --git ", "*** Begin Patch", "+++ b/", "```")
        if any(marker in analysis for marker in markers):
            raise ValueError("Return a plain-text diagnosis without code blocks or patches.")
        if evidence_id and evidence_id not in analysis:
            raise ValueError(f"Cite {evidence_id} in the bottleneck analysis.")
        reply["bottleneck"] = analysis
    return reply


def _propose(repo, retained, scope, run_agent, deadline):
    # Only the disposable work tree is writable by the agent. Keep Git metadata outside it.
    with tempfile.TemporaryDirectory(prefix="candidate-") as scratch:
        project = Path(scratch) / "work"
        project.mkdir()

        def git(*args, data=None):
            return subprocess.run(
                ["git", "-c", "core.autocrlf=false", *args], cwd=project, input=data,
                capture_output=True, check=True,
                timeout=max(0, deadline - time.monotonic()),
            ).stdout

        git("clone", "--quiet", "--shared", "--no-checkout", "--separate-git-dir",
            str(Path(scratch) / "metadata"), "--", str(repo.resolve()), ".")
        # Always address the trusted Git directory even if the agent replaces the .git link.
        metadata = Path(scratch) / "metadata"

        def index(*args, data=None):
            return git(f"--git-dir={metadata}", f"--work-tree={project}", *args, data=data)

        index("read-tree", "HEAD")
        if retained:
            index("apply", "--cached", "--whitespace=nowarn", "-", data=retained)
        start = index("write-tree")
        index("checkout-index", "--all")
        run_agent(project)
        index("add", "--all", "--", ".")
        proposed = index("write-tree")
        if proposed in (start, index("rev-parse", "HEAD^{tree}")):
            raise NoEngineChanges()
        names = index("diff", "--cached", "--no-renames", "--name-only", "-z", "HEAD")
        if any(not name.startswith(scope.encode()) for name in names.split(b"\0") if name):
            raise ValueError(f"Only change files under {scope}.")
        parent = start.decode().strip()
        changed = index("diff", "--cached", "--no-renames", "--diff-filter=AMT",
                        "--name-status", "-z", parent).split(b"\0")[:-1]
        for status, path in zip(changed[::2], changed[1::2], strict=True):
            if path.endswith(b".py"):
                name = path.decode("utf-8")
                previous = None if status == b"A" else index("show", f"{parent}:{name}")
                check_python_change(name, index("show", ":" + name), previous, deadline)
        patch = index("diff", "--cached", "--no-renames", "--no-ext-diff", "--no-textconv", "HEAD")
        index("read-tree", "HEAD")
        try:
            index("apply", "--cached", "--check", "--whitespace=nowarn", "-", data=patch)
            return repr(patch.decode("utf-8"))
        except (subprocess.CalledProcessError, UnicodeDecodeError):
            raise ValueError("Return an applicable text-only engine change.") from None


def ask(root, cwd, prompt, fields, command, environment, deadline, *,
        retained=None, evidence_id=None, scope=None):
    schema = root / "schema.json"
    response = root / "reply.json"
    properties = {field: {"type": "string", "minLength": 1} for field in fields}
    if "bottleneck" in fields:
        properties["bottleneck"]["maxLength"] = MAX_BOTTLENECK_CHARS
    schema.write_text(json.dumps({
        "type": "object", "additionalProperties": False, "required": fields,
        "properties": properties,
    }), encoding="utf-8")
    # Retries share the original call budget and never submit a session round.
    deadline = min(deadline, time.monotonic() + AGENT_STAGE_SECONDS)
    feedback = ""
    plans = []
    with (root / "agent.jsonl").open("ab") as log:
        for attempt in range(1, RESPONSE_ATTEMPTS + 1):
            response.unlink(missing_ok=True)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, AGENT_STAGE_SECONDS)

            def run_agent(project):
                subprocess.run(
                    [*command, "--output-schema", str(schema),
                     "--output-last-message", str(response), "-"],
                    input=(prompt + feedback).encode(), stdout=log, stderr=subprocess.STDOUT,
                    cwd=project, check=True, timeout=max(0, deadline - time.monotonic()),
                    env=environment,
                )

            try:
                if retained is None:
                    run_agent(cwd)
                    return _validated_reply(response, fields, evidence_id)
                source = _propose(cwd, retained, scope, run_agent, deadline)
                return {**_validated_reply(response, fields), "source": source}
            except subprocess.CalledProcessError as error:
                if error.cmd[0] != command[0]:
                    raise
                message = (f"Codex attempt {attempt}/{RESPONSE_ATTEMPTS} "
                           f"exited with code {error.returncode}")
                print(message, flush=True)
                log.write(f"\n[pytest] {message}\n".encode())
                log.flush()
                if attempt == RESPONSE_ATTEMPTS or error.returncode < 0:
                    raise
                continue
            except ValueError as error:
                message = f"Agent response {attempt}/{RESPONSE_ATTEMPTS} rejected: {error}"
                print(message, flush=True)
                log.write(f"\n[pytest] {message}\n".encode())
                log.flush()
                if isinstance(error, NoEngineChanges):
                    # Keep unmeasured ideas out of the measurement history and metrics.
                    try:
                        reply = _validated_reply(response, fields)
                        plans.append({field: reply[field][:400] for field in fields})
                    except ValueError:
                        plans.append({})
                    if len(plans) == RESPONSE_ATTEMPTS:
                        raise NoEngineChanges(plans) from None
                    feedback = (
                        f"\n{error} Previous unimplemented plans: {json.dumps(plans)}\n"
                        "A fresh workspace starts at the retained version. A clean Git status "
                        "is expected on the baseline. Make a real edit now. If one approach "
                        "is unsafe, choose a different, smaller change that preserves semantics."
                    )
                    if attempt < RESPONSE_ATTEMPTS:
                        continue
                if attempt == RESPONSE_ATTEMPTS:
                    raise
                feedback = f"\nPrevious response rejected. {error} Return all required fields."
                if retained is not None:
                    feedback += " Reapply your corrected edit to a fresh copy of the retained code."


def _export_metrics(cli, session, stage, report):
    delivery = session.parent / "delivery"
    with stage("export"):
        cli("export", "--input", str(session), "--output", str(delivery))
    result = json.loads((delivery / "campaign-result.json").read_bytes())
    report.update(benchmark_metrics=result["benchmark_metrics"], outcome=result["outcome"])


def _settle(cli, session, stage, report):
    binding = ["--session", str(session)]
    state = cli("session", "status", *binding)
    if state.get("pending") and not state.get("cleanup_unconfirmed"):
        with stage("resume"):
            cli("session", "recover", *binding)
            state = cli("session", "status", *binding)
    report["session_state"] = state["state"]
    previous = report.get("rounds", 0)
    report["rounds"] = state.get("completed_rounds", previous)
    # Keep settled rounds even if a later profile, final retest or export fails.
    last = state.get("latest_observation") or {}
    if report["rounds"] > previous and last.get("assessment"):
        profiles = report.get("profiles", [])
        report.setdefault("attempts", []).append(packaged_attempt(
            last, report["rounds"], profiles[-1] if profiles else None,
        ))
    unsettled = state.get("pending") or state.get("cleanup_unconfirmed")
    if unsettled or state["state"] == "blocked":
        report["stop_reason"] = "session_requires_recovery"
        reason = (last.get("assessment") or {}).get("reason") or state.get("next_action")
        if not unsettled:
            # Preserve checked steps without replaying a blocked round or running final.
            try:
                _export_metrics(cli, session, stage, report)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
                print(f"Blocked session export failed: {type(error).__name__}", flush=True)
        raise RuntimeError(f"Session cannot safely continue: {reason}")
    return state


def search(task, mode, root, report, stage, codex_home, artifacts, prefix):
    if mode not in ("rsi", "direct"):
        raise ValueError("Expected rsi or direct")
    # Keep provider credentials out of every measurement and candidate process.
    key = os.environ.pop("YIBU_API_KEY")
    agent_env = {name: os.environ[name] for name in (
        "PATH", "HOME", "LANG", "INFERRSI_CODEX_BASE_URL", "INFERRSI_CODEX_MODEL",
    ) if name in os.environ}
    agent_env.update(YIBU_API_KEY=key, CODEX_HOME=codex_home)
    scope = "vllm_omni/" if task == QWEN_HTTP else "vllm_ascend/"
    source = ("/opt/source" if task == QWEN_HTTP else
              os.environ.get("QWEN4_TTFT_REPO", "/workspace/vllm-ascend"))
    repo = Path(source).resolve(strict=True)
    report["sandbox_verified"] = False
    _check_sandbox(repo, codex_home, root / "agent.jsonl")
    report["sandbox_verified"] = True
    if mode == "rsi":
        # Exercise the mounted checkout before model download or NPU work.
        # Keep this offline probe outside the session and discard its results.
        print(task, mode, "knowledge preflight", flush=True)
        try:
            subprocess.run(
                [sys.executable, "-m", "inferrsi", "find", task,
                 "--no-external", "--limit", "1", "--json"],
                stdout=subprocess.DEVNULL, check=True, timeout=120,
            )
        except (OSError, subprocess.SubprocessError):
            report["stop_reason"] = "knowledge_preflight_failed"
            raise
    with stage("baseline"):
        args, evidence, cwd = prepare(task, root, os.environ, report, repo)
    session = root / "session"
    deadline = time.monotonic() + 600 * 60

    def cli(*argv, until=deadline):
        print(task, mode, argv[0], argv[1] if argv[0] == "session" else "", flush=True)
        command = [sys.executable, "-m", "inferrsi", *argv]
        timeout = until - time.monotonic()
        if timeout <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        if argv[:2] in (("session", "status"), ("session", "final")):
            # A rejected final can return a committed, blocked session with exit 2.
            return checked_status(subprocess.run(command, stdout=subprocess.PIPE, timeout=timeout))
        output = subprocess.check_output(command, timeout=timeout)
        return json.loads(output)

    def request(prompt, fields, until, *, retained=None, evidence_id=None):
        sandbox = "read-only" if retained is None else "workspace-write"
        command = codex_command([
            *_sandbox_command(),
            "-c", "sandbox_workspace_write.exclude_slash_tmp=true",
            "-c", "sandbox_workspace_write.exclude_tmpdir_env_var=true",
            "exec", "--json", "--skip-git-repo-check", "--sandbox", sandbox,
        ], agent_env)
        return ask(root, cwd, prompt, fields, command, agent_env, until,
                   retained=retained, evidence_id=evidence_id, scope=scope)

    binding = ["--session", str(session)]

    def propose(context, patch, evidence_id, summary, number):
        fields = ["bottleneck"] + (["query"] if mode == "rsi" else [])
        instruction = (
            "\nDiagnosis only. Inspect the read-only checkout with the retained "
            "changes above. Do not output code, a patch or a candidate. "
            "Describe the retained implementation's bottleneck in plain text in at most "
            f"{MAX_BOTTLENECK_CHARS} characters. Cite "
            f"{evidence_id} and operator names and times from this replay in "
            "bottleneck. Distinguish startup from steady-state costs. Identify a specific "
            "operation and a safe implementation change in the engine."
        )
        if mode == "rsi":
            instruction += (
                " Provide a query naming the bottleneck and a specific optimization "
                "technique. The controller will search the knowledge base using this query."
            )
        until = deadline - 5400
        for direction in range(1, MAX_DIRECTIONS + 1):
            diagnosis = request(context + instruction, fields, until, evidence_id=evidence_id)
            cli("session", "diagnose", *binding, f"--bottleneck={diagnosis['bottleneck']}",
                "--evidence", str(summary), until=until)
            refs = []
            prompt = context + "\nDiagnosis: " + diagnosis["bottleneck"]
            if mode == "rsi":
                hits = cli("find", diagnosis["query"], *binding, "--limit", "1", until=until)
                if hits["items"]:
                    read = cli(*hits["items"][0]["read_args"], until=until)
                    refs = ["--knowledge-ref", read["reference"]["path"]]
                    prompt += "\nRetrieved guidance: " + json.dumps(read["content"])
            # A new direction shares the original edit budget and the same unchanged source.
            if direction == 1:
                until = min(until, time.monotonic() + AGENT_STAGE_SECONDS)
            try:
                proposed = request(
                    prompt + f"\nEdit the writable workspace under {scope} now. The current "
                    "files already represent the retained version, even with an empty patch. "
                    "Implement one concrete optimization. If the first idea is unsafe, choose "
                    "another measured cost. Preserve correctness and the task constraints. "
                    "The evaluator will test speed and quality, so an uncertain gain is fine. "
                    "Verify your actual source edit before replying. Do not stage, commit, "
                    "output a patch or make cosmetic edits. Return the hypothesis and strategy "
                    "for the change you actually implemented.",
                    ["hypothesis", "strategy"], until, retained=patch,
                )
                return proposed, refs
            except NoEngineChanges as error:
                if not error.plans:
                    raise
                report.setdefault("empty_proposals", []).append({
                    "round": number, "direction": direction, "profile_id": evidence_id,
                    "attempts": len(error.plans),
                })
                if direction == MAX_DIRECTIONS:
                    print(f"Round {number}: no engine changes after {direction} directions. "
                          "No candidate submitted.", flush=True)
                    raise
                print(f"Round {number}: no edit after {len(error.plans)} attempts. "
                      f"Reanalyzing {evidence_id} for direction {direction + 1}/{MAX_DIRECTIONS}.",
                      flush=True)
                context += (
                    f"\nDirection {direction} produced no code changes. Nothing was measured. "
                    f"Previous diagnosis: {json.dumps(diagnosis)}\n"
                    f"Unimplemented ideas: {json.dumps(error.plans)}\n"
                    "Reanalyze the same profile and choose a different optimization direction. "
                    "Do not repeat those plans. Use a new query if a query is required."
                )

    # Allow a shorter session only for interruption recovery. A target hit never stops search.
    state = cli("session", "start", "benchmark", task, *binding, "--condition", mode,
                "--knowledge", "on" if mode == "rsi" else "off",
                "--evaluation-args", args, "--round-mode", "up_to", "--rounds", "4",
                "--max-minutes", "600",
                "--evaluation-timeout-seconds", "5400")
    instructions = Path(state["task_instructions"]).read_text(encoding="utf-8")
    candidate = Path(state["working_candidate"])
    history = []
    report["profiles"] = []
    for index in range(state["round_limit"]):
        print(f"{task} {mode} round {index + 1}", flush=True)
        try:
            snapshot = session / state["best"]["path"]
            artifact = artifacts / f"{prefix}round-profile-{index + 1}.json"
            with stage("profile"):
                profile = profile_retained(task, args, snapshot, index + 1, artifact,
                                           deadline - 5400)
            report["profiles"].append(profile["evidence_id"])
            with stage("optimization"):
                retained = snapshot.read_text(encoding="utf-8")
                trace = json.dumps(profile["kernels"])
                context = (
                    "Optimize only the supplied task. The evaluator handles all measurements. "
                    "Do not invoke InferRSI or consult other solutions. "
                    "Use the task description below for workload and scope only.\n"
                    f"{instructions}\nCurrent retained candidate.py:\n{retained}\n"
                    f"Current diagnostic msprof replay {profile['evidence_id']} (includes startup, "
                    f"not acceptance timing). Operator counts and summed microseconds: {trace}\n"
                    f"Measured baseline:\n{evidence}\nPrevious attempts:\n{json.dumps(history)}"
                )
                summary = root / "measurement.txt"
                measurement = {"baseline": evidence, "history": history, "profile": profile}
                summary.write_text(json.dumps(measurement), encoding="utf-8")
                patch = (ast.literal_eval(retained).encode("utf-8")
                         if state["best"]["kind"] == "candidate" else b"")
                proposed, refs = propose(context, patch, profile["evidence_id"], summary, index + 1)
                candidate.write_text(proposed["source"], encoding="utf-8")
        except (subprocess.SubprocessError, TimeoutError, ValueError) as error:
            state = _settle(cli, session, stage, report)
            report["stop_reason"] = ("no_engine_changes" if isinstance(error, NoEngineChanges)
                                     else f"search_interrupted:{type(error).__name__}")
            if not state["can_finalize"] or state["best"]["kind"] != "candidate":
                raise
            print("Search interrupted. Independently retesting the retained candidate.", flush=True)
            break
        before = state["completed_rounds"]
        try:
            with stage("round"):
                cli("session", "round", *binding, "--candidate", str(candidate),
                    "--hypothesis", proposed["hypothesis"],
                    "--strategy", proposed["strategy"], *refs)
        except (subprocess.SubprocessError, json.JSONDecodeError):
            state = _settle(cli, session, stage, report)
            if state["completed_rounds"] == before:
                report["stop_reason"] = "round_not_committed"
                if not state["can_finalize"] or state["best"]["kind"] != "candidate":
                    raise
                break
        else:
            state = _settle(cli, session, stage, report)
        observation = state["latest_observation"]
        assessment = observation.get("assessment") or {}
        entry = {"hypothesis": proposed["hypothesis"], "result": observation}
        if assessment.get("status") == "candidate_failure":
            detail = assessment.get("diagnostic") or assessment["reason"]
            entry["feedback"] = candidate_feedback(detail)
            print(entry["feedback"], flush=True)
            report.setdefault("rejected_candidates", []).append({
                "round": state["completed_rounds"], "diagnostic": detail,
            })
        history.append(entry)
    else:
        report["stop_reason"] = "round_budget_exhausted"
    print(f"Search stopped: {report['stop_reason']}", flush=True)
    with stage("final"):
        settled = cli("session", "final", *binding, "--reason", report["stop_reason"])
    report["session_state"] = settled["state"]
    _, records, _ = read_session_records(session)
    final = (records.get("final") or {}).get("assessment") or {}
    report["final"] = packaged_metrics(final)
    if reason := packaged_reason(final):
        report["final"]["reason"] = reason
    _export_metrics(cli, session, stage, report)
    if (settled["state"] != "completed" or report["outcome"]["kind"] != "improved"
            or final.get("verdict") != "PASS" or final.get("target_met") is False):
        report["status"] = "FAIL" if final.get("verdict") == "FAIL" else "INCONCLUSIVE"
        raise RuntimeError(
            f"No independently verified improvement (session={settled['state']}, "
            f"verdict={report['status']}, reason={reason or 'unavailable'})"
        )
    report["status"] = "improved"


def test_benchmark_optimization():
    if not any(os.getenv(key) for key in ("BENCHMARK_TASK", "BENCHMARK_MODE")):
        if os.getenv("BUILDKITE_STEP_KEY"):
            pytest.fail("Missing BENCHMARK_TASK and BENCHMARK_MODE")
        pytest.skip("Set BENCHMARK_TASK and BENCHMARK_MODE for a packaged benchmark")
    task = os.environ["BENCHMARK_TASK"]
    mode = os.environ["BENCHMARK_MODE"]
    output = Path("buildkite-artifacts")
    output.mkdir(exist_ok=True)
    prefix = metric_prefix(task)
    path = output / f"{prefix}optimization-metrics.json"
    secrets = private_log_values()
    report = {"task": task, "mode": mode, "requested_model": os.environ["INFERRSI_CODEX_MODEL"],
              "status": "inconclusive", "attempts": []}
    if task == QWEN_HTTP:
        report["profile"] = "910B4_1-cpu-offload"
    # Codex refuses to create its Linux sandbox helpers under /tmp.
    with (
        record_metrics(path, report) as stage,
        tempfile.TemporaryDirectory() as directory,
        tempfile.TemporaryDirectory(dir=Path.home(), prefix=".codex-ci-") as codex_home,
    ):
        root = Path(directory)
        try:
            patterns = ["**/server.log", "**/stdout.log", "**/stderr.log", "**/pytest.log"]
            with stream_measurement_logs(root, patterns, secrets):
                search(task, mode, root, report, stage, codex_home, output, prefix)
        finally:
            log = root / "agent.jsonl"
            save_redacted_log(log, output / f"{prefix}agent.log", private_values=secrets)
            report["codex_usage"] = codex_usage(log)
