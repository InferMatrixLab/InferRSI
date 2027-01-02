"""Run one independent packaged benchmark arm on an allocated worker."""

import ast
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from agent_measurement import (
    candidate_feedback,
    check_python_change,
    checked_status,
    codex_command,
    codex_failure_summary,
    codex_usage,
    private_log_values,
    save_redacted_log,
    stream_measurement_logs,
)
from benchmark_profile import profile_retained
from optimization_artifacts import (
    h3_final_status,
    h3_usage,
    metric_prefix,
    packaged_attempt,
    packaged_metrics,
    packaged_reason,
    record_metrics,
)

from inferrsi.benchmark import registry
from inferrsi.benchmark.omni_http.omni_profile import KernelTimingError
from inferrsi.harness.manager import read_session_records

QWEN_HTTP = "vllm-omni-qwen-image-npu"
H3 = "minimax-h3-t2va"
MAX_BOTTLENECK_CHARS = 4096  # session diagnose accepts characters, not UTF-8 bytes.
RESPONSE_ATTEMPTS = 3
MAX_DIRECTIONS = 3
AGENT_STAGE_SECONDS = 3600
H3_PROPOSAL_SECONDS = 1800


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


def _h3_directory(environment, name):
    value = environment.get(name, "")
    if not value.strip() or not Path(value).is_dir():
        raise ValueError(f"{name} must be an existing local directory")
    return Path(value).resolve(strict=True)


def h3_budget(rounds, minutes, seconds, profile_seconds, manifest):
    if not 1 <= rounds <= manifest["max_rounds"]:
        raise ValueError(f"H3_ROUNDS must be in 1..{manifest['max_rounds']}")
    if min(seconds, profile_seconds) <= 0:
        raise ValueError("H3 profile and evaluation timeouts must be positive")
    per_round = seconds + profile_seconds + H3_PROPOSAL_SECONDS
    if minutes * 60 < rounds * per_round + seconds + 60:
        raise ValueError("Budget must cover all profiles, proposals, evaluations and final")
    return rounds, minutes, seconds


def h3_provider_names(environment):
    return {key for key in environment if key.upper().startswith((
        "INFERRSI_CODEX_", "YIBU_", "CODEX_", "OPENAI_", "ANTHROPIC_", "AZURE_OPENAI_",
    )) or key.upper().endswith(("_API_KEY", "_AUTH_TOKEN", "_ACCESS_TOKEN"))}


def h3_provider(environment):
    model = environment.get("INFERRSI_CODEX_MODEL", "")
    url = environment.get("INFERRSI_CODEX_BASE_URL", "")
    keys = ("INFERRSI_CODEX_API_KEY", "YIBU_API_KEY")
    key = next((k for k in keys if environment.get(k)), None)
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./:-]{0,127}", model)
            or not key or re.search(r"\s", environment[key])):
        raise ValueError("Expected an H3 model identifier and a provider key")
    endpoint = urlsplit(url)
    local = endpoint.hostname in ("localhost", "127.0.0.1", "::1")
    if (not endpoint.hostname or endpoint.username is not None or re.search(r"[\s?#\\]", url)
            or endpoint.port == 0 or not (endpoint.scheme == "https"
                                          or (endpoint.scheme == "http" and local))):
        raise ValueError("Expected a provider HTTPS URL without credentials, query or fragment")
    return {k: environment[k] for k in ("INFERRSI_CODEX_MODEL", "INFERRSI_CODEX_BASE_URL", key)}


@contextmanager
def _h3_environment():
    # Ordinary CLI, profiler and Git calls inherit the controller's environment.
    provider = {k: os.environ.pop(k) for k in h3_provider_names(os.environ)}
    try:
        yield
    finally:
        os.environ.update(provider)


def h3_inputs(repo, environment, revision):
    model = _h3_directory(environment, "H3_MODEL")
    if not (model / "FL2VA").is_dir():
        raise ValueError("H3_MODEL must contain FL2VA/")
    git = ["git", "--no-optional-locks", "-C", str(repo)]
    top = subprocess.check_output([*git, "rev-parse", "--show-toplevel"], text=True, timeout=30)
    if Path(top.strip()).resolve() != repo:
        raise ValueError("H3_REPO must be the root of the engine checkout")
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, timeout=30)
    if head.strip() != revision:
        raise ValueError("H3_REPO must be checked out at the packaged revision")
    if subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=normal"],
                               timeout=30):
        raise ValueError("H3_REPO must be a clean checkout")
    return model


def _prepare_h3(environment, report, repo):
    # Only the supervised matrix controller creates the shared reference.
    reference = _h3_directory(environment, "H3_REFERENCE")
    manifest = registry.describe_task(H3)["manifest"]
    if environment.get("H3_TIER", "strict") != "strict":
        raise ValueError("Manual H3 evaluation requires strict quality")
    target = environment.get("H3_TARGET_SPEEDUP")
    if target is not None and not 1 < float(target) < math.inf:
        raise ValueError("H3_TARGET_SPEEDUP must be finite and greater than one")
    model = h3_inputs(repo, environment, manifest["revision"])
    args = ["--repo", str(repo), "--model", str(model), "--tier", "strict",
            "--reference", str(reference)]
    # Session start verifies the complete reference. Send only the two medians to Codex.
    raw = (reference / "reference.json").read_bytes()
    medians = json.loads(raw)["e2e"]
    if target is not None:
        args.extend(["--target-speedup", target])
    report.update(baseline_revision=manifest["revision"], tier="strict",
                  reference_sha256=hashlib.sha256(raw).hexdigest())
    return shlex.join(args), json.dumps({"e2e": medians}), repo


def prepare(task, root, environment, report, repo):
    if not registry.has_iterative_protocol(task):
        raise ValueError(f"{task} does not provide iterative evaluation")
    bypass = environment.get("no_proxy") or environment.get("NO_PROXY", "")
    environment["no_proxy"] = environment["NO_PROXY"] = ",".join(
        filter(None, (bypass, "localhost", "127.0.0.1"))
    )
    if task == H3:
        return _prepare_h3(environment, report, repo)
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


RECEIPT_FIELDS = ("knowledge_refs",)


def _validated_reply(response, fields, evidence_id=None):
    try:
        reply = json.loads(response.read_bytes())
    except (FileNotFoundError, ValueError):
        raise ValueError("Return a valid JSON object matching the schema.") from None
    if not isinstance(reply, dict):
        raise ValueError("Return a JSON object.")
    for field in fields:
        value = reply.get(field)
        if field in RECEIPT_FIELDS:
            if (not isinstance(value, list)
                    or any(not isinstance(ref, str) or not ref.strip() or "\x00" in ref
                           for ref in value)):
                raise ValueError(f"Provide a list of non-blank strings for {field}.")
            if len(set(value)) != len(value):
                raise ValueError(f"List each receipt once in {field}.")
            continue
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


def _interrupted(error):
    return isinstance(error, (subprocess.TimeoutExpired, TimeoutError)) or (
        isinstance(error, subprocess.CalledProcessError) and not 0 <= error.returncode < 128
    )


def session_receipts(session):
    """Return the session's verified deliveries a proposer may select, with labels."""
    from inferrsi.harness.records.knowledge_capture import delivered_contexts, read_retained

    if not (session / "state.json").is_file():
        return []
    _, state, _ = read_session_records(session)
    offered = []
    for entry in state.get("contexts", ()):
        kind, path = entry.get("kind"), entry.get("path")
        if kind == "external_read":
            offered.append((path, "external read"))
        elif kind == "delivered_context":
            capture = read_retained(session, entry)
            titles = {item["ref"]: item.get("title") or item["ref"]
                      for item in capture["items"]}
            offered.append((path, "delivered context"))
            for context in delivered_contexts(capture):
                offered.append((f"{path}#{context['ref']}",
                                titles.get(context["ref"], context["ref"])))
    return offered


def selected_receipts(reply, offered):
    """Require the proposer to choose only among the receipts it was offered."""
    allowed = {ref for ref, _ in offered}
    chosen = reply.get("knowledge_refs")
    if (not isinstance(chosen, list)
            or any(not isinstance(ref, str) or ref not in allowed for ref in chosen)
            or len(set(chosen)) != len(chosen)):
        raise ValueError("Select unique knowledge_refs only from the offered session receipts.")
    return chosen


def knowledge_arguments(chosen):
    """Build the round's explicit declaration from the proposer's selection."""
    if chosen:
        return [part for ref in chosen for part in ("--knowledge-ref", ref)]
    return ["--no-knowledge-ref"]


def ask(root, cwd, prompt, fields, command, environment, deadline, *,
        retained=None, evidence_id=None, scope=None, stop_on_signal=False, validate=None):
    schema = root / "schema.json"
    response = root / "reply.json"
    properties = {
        field: ({"type": "array", "items": {"type": "string", "minLength": 1}}
                if field in RECEIPT_FIELDS else {"type": "string", "minLength": 1})
        for field in fields
    }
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
    with (root / "agent.jsonl").open("a+b") as log:
        for attempt in range(1, RESPONSE_ATTEMPTS + 1):
            offset = log.tell()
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
                    reply = _validated_reply(response, fields, evidence_id)
                else:
                    source = _propose(cwd, retained, scope, run_agent, deadline)
                    reply = {**_validated_reply(response, fields), "source": source}
                if validate is not None:
                    validate(reply)
                return reply
            except subprocess.CalledProcessError as error:
                if error.cmd[0] != command[0]:
                    raise
                detail = codex_failure_summary(log, offset)
                message = (f"Codex attempt {attempt}/{RESPONSE_ATTEMPTS} "
                           f"exited with code {error.returncode}: {detail}")
                error.cmd = command[:1]
                print(message, flush=True)
                log.write(f"\n[pytest] {message}\n".encode())
                log.flush()
                if (attempt == RESPONSE_ATTEMPTS or error.returncode < 0
                        or (stop_on_signal and _interrupted(error))):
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
                        plans.append({field: reply[field][:400] for field in fields
                                      if isinstance(reply[field], str)})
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


def _h3_unsettled(state, report):
    pending = state.get("pending") is not None if "pending" in state else None
    gate = state.get("cleanup_unconfirmed") is not None
    report.update(pending=pending, cleanup_unconfirmed=True if gate else
                  False if pending is False else None)
    return pending is not False or gate


def _settle(cli, session, stage, report):
    binding = ["--session", str(session)]
    state = cli("session", "status", *binding)
    h3 = report.get("task") == H3
    if not h3 and state.get("pending") and not state.get("cleanup_unconfirmed"):
        with stage("resume"):
            cli("session", "recover", *binding)
            state = cli("session", "status", *binding)
    report["session_state"] = state["state"]
    previous = report.get("rounds", 0)
    report["rounds"] = state.get("completed_rounds", previous)
    # Keep settled rounds even if a later profile, final retest or export fails.
    last = state.get("latest_observation") or {}
    assessment = last.get("assessment") or {}
    if report["rounds"] > previous and assessment:
        profiles = report.get("profiles", [])
        report.setdefault("attempts", []).append(packaged_attempt(
            last, report["rounds"], profiles[-1] if profiles else None,
        ))
    if h3:
        unsettled = _h3_unsettled(state, report)
        inconclusive = (assessment.get("verdict") == "INCONCLUSIVE" or
                        assessment.get("status") in ("infrastructure_failure", "interrupted"))
    else:
        unsettled = state.get("pending") or state.get("cleanup_unconfirmed")
        inconclusive = False
    if unsettled or state["state"] == "blocked" or inconclusive:
        report["stop_reason"] = ("round_inconclusive" if inconclusive
                                 else "session_requires_recovery")
        reason = packaged_reason(assessment) if h3 else assessment.get("reason")
        reason = reason or state.get("next_action")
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
    agent_env = {name: os.environ[name] for name in (
        "PATH", "HOME", "LANG", "INFERRSI_CODEX_BASE_URL", "INFERRSI_CODEX_MODEL",
    ) if name in os.environ}
    agent_env["CODEX_HOME"] = codex_home
    if task == H3:
        agent_env.update(h3_provider(os.environ))
    else:
        agent_env["YIBU_API_KEY"] = os.environ.pop("YIBU_API_KEY")
    with _h3_environment() if task == H3 else nullcontext():
        _run_session(task, mode, root, report, stage, agent_env, artifacts, prefix)


def _run_session(task, mode, root, report, stage, agent_env, artifacts, prefix):
    h3 = task == H3
    knowledge = "on" if mode == "rsi" else "off"
    effort = []
    if h3:
        if "H3_EFFORT" in os.environ:
            requested = os.environ["H3_EFFORT"]
            if requested not in ("low", "medium", "high", "xhigh"):
                raise ValueError("H3_EFFORT must be low, medium, high or xhigh")
            report["requested_effort"] = requested
            effort = ["-c", f"model_reasoning_effort={json.dumps(requested)}"]
        report.update(task=task, knowledge=knowledge, isolation="unknown", status="INCONCLUSIVE")
        repo = _h3_directory(os.environ, "H3_REPO")
        rounds, minutes, timeout = h3_budget(
            int(os.getenv("H3_ROUNDS", "2")), int(os.getenv("H3_MAX_MINUTES", "420")),
            int(os.getenv("H3_EVALUATION_TIMEOUT_SECONDS", "4800")),
            int(os.getenv("H3_PROFILE_TIMEOUT_SECONDS", "2400")),
            registry.describe_task(task)["manifest"],
        )
    else:
        rounds, minutes, timeout = 4, 600, 5400
        source = ("/opt/source" if task == QWEN_HTTP else
                  os.environ.get("QWEN4_TTFT_REPO", "/workspace/vllm-ascend"))
        repo = Path(source).resolve(strict=True)
    scope = "vllm_omni/" if task in (QWEN_HTTP, H3) else "vllm_ascend/"
    report["sandbox_verified"] = False
    _check_sandbox(repo, agent_env["CODEX_HOME"], root / "agent.jsonl")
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
        if h3:
            evidence = json.loads(evidence)
    session = root / "session"
    deadline = time.monotonic() + minutes * 60
    search_deadline = deadline - timeout

    def cli(*argv, until=deadline):
        print(task, mode, argv[0], argv[1] if argv[0] == "session" else "", flush=True)
        command = [sys.executable, "-m", "inferrsi", *argv]
        timeout = until - time.monotonic()
        if timeout <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        if argv[:2] in (("session", "status"), ("session", "final")):
            # A rejected final or a blocked session can return status with exit 2.
            return checked_status(subprocess.run(command, stdout=subprocess.PIPE, timeout=timeout))
        output = subprocess.check_output(command, timeout=timeout)
        return json.loads(output)

    def request(prompt, fields, until, *, retained=None, evidence_id=None, validate=None):
        sandbox = "read-only" if retained is None else "workspace-write"
        command = codex_command([
            *_sandbox_command(), *effort,
            "-c", "sandbox_workspace_write.exclude_slash_tmp=true",
            "-c", "sandbox_workspace_write.exclude_tmpdir_env_var=true",
            "exec", "--json", "--skip-git-repo-check", "--sandbox", sandbox,
        ], agent_env)
        return ask(root, cwd, prompt, fields, command, agent_env, until,
                   retained=retained, evidence_id=evidence_id, scope=scope,
                   stop_on_signal=h3, validate=validate)

    binding = ["--session", str(session)]

    def propose(context, patch, evidence_id, summary, number, until):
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
        if h3 and evidence_id is None:
            instruction = (
                "\nDiagnosis only. The profile is unavailable; operator costs are unknown. "
                "Do not invent timings or attribute a measured bottleneck. Use only the "
                "read-only source and measured HTTP evidence to propose a testable hypothesis. "
                "State the uncertainty explicitly in bottleneck. Do not output code or patches."
            )
        if mode == "rsi":
            instruction += (
                " Provide a query naming the bottleneck and a specific optimization "
                "technique. The controller will search the knowledge base using this query."
            )
        for direction in range(1, MAX_DIRECTIONS + 1):
            diagnosis = request(context + instruction, fields, until, evidence_id=evidence_id)
            cli("session", "diagnose", *binding, f"--bottleneck={diagnosis['bottleneck']}",
                "--evidence", str(summary), until=until)
            offered, validate = [], None
            prompt = context + "\nDiagnosis: " + diagnosis["bottleneck"]
            if mode == "rsi":
                hits = cli("find", diagnosis["query"], *binding, "--limit", "1", until=until)
                if hits["items"]:
                    read = cli(*hits["items"][0]["read_args"], until=until)
                    prompt += "\nRetrieved guidance: " + json.dumps(read["content"])
                offered = session_receipts(session)
                validate = partial(selected_receipts, offered=offered)
                prompt += (
                    "\nSession receipts available to cite:\n"
                    + ("\n".join(f"- {ref} ({label})" for ref, label in offered) or "- none")
                    + "\nReturn knowledge_refs as the exact list of these receipts this change "
                    "used; return [] when none applies."
                )
            # A new direction shares the original edit budget and the same unchanged source.
            if direction == 1:
                until = min(until, time.monotonic() + AGENT_STAGE_SECONDS)
            try:
                edit_fields = ["hypothesis", "strategy"] + (
                    ["knowledge_refs"] if mode == "rsi" else [])
                proposed = request(
                    prompt + f"\nEdit the writable workspace under {scope} now. The current "
                    "files already represent the retained version, even with an empty patch. "
                    "Implement one concrete optimization. If the first idea is unsafe, choose "
                    "another measured cost. Preserve correctness and the task constraints. "
                    "The evaluator will test speed and quality, so an uncertain gain is fine. "
                    "Verify your actual source edit before replying. Do not stage, commit, "
                    "output a patch or make cosmetic edits. Return the hypothesis and strategy "
                    "for the change you actually implemented.",
                    edit_fields, until, retained=patch, validate=validate,
                )
                refs = knowledge_arguments(proposed["knowledge_refs"]) if mode == "rsi" else []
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
                    f"Reanalyze the same {'profile' if evidence_id else 'evidence'} and choose "
                    "a different optimization direction. "
                    "Do not repeat those plans. Use a new query if a query is required."
                )

    # Allow a shorter session only for interruption recovery. A target hit never stops search.
    reserve = ["--final-reserve-seconds", str(timeout)] if h3 else []
    state = cli("session", "start", "benchmark", task, *binding, "--condition", mode,
                "--knowledge", knowledge,
                "--evaluation-args", args, "--round-mode", "up_to", "--rounds", str(rounds),
                "--max-minutes", str(minutes),
                "--evaluation-timeout-seconds", str(timeout), *reserve)
    instructions = Path(state["task_instructions"]).read_text(encoding="utf-8")
    if h3:
        report["session_state"] = state["state"]
        instructions += (
            "\nThis run requires strict quality. Only edit vllm_omni/ in the disposable "
            "workspace; the optional serve override is not allowed. Analyze both scenario "
            "medians (seconds) and any request_failures or quality rejections. The diagnostic "
            "combines ranks and startup with one full request per scenario; summed operator "
            "times are not HTTP latencies. Neither scenario may regress."
        )
        if target := os.environ.get("H3_TARGET_SPEEDUP"):
            instructions += (f" Target speedup: {target}x on the geometric mean of both "
                             "reference-to-candidate speedups.")
    candidate = Path(state["working_candidate"])
    history = []
    report["profiles"] = []
    for index in range(state["round_limit"]):
        print(f"{task} {mode} round {index + 1}", flush=True)
        try:
            snapshot = session / state["best"]["path"]
            artifact = artifacts / f"{prefix}round-profile-{index + 1}.json"
            with stage("profile"):
                try:
                    profile = profile_retained(task, args, snapshot, index + 1, artifact,
                                               search_deadline)
                except KernelTimingError:
                    if not h3:
                        raise
                    profile = None  # A completed replay without complete timings is not a score.
            evidence_id = profile["evidence_id"] if profile is not None else None
            report["profiles"].append(evidence_id)
            with stage("optimization"):
                until = search_deadline
                if h3:
                    # Diagnosis, retrieval, edits and all retries share one proposal budget.
                    until = min(until, time.monotonic() + H3_PROPOSAL_SECONDS)
                retained = snapshot.read_text(encoding="utf-8")
                context = (
                    "Optimize only the supplied task. The evaluator handles all measurements. "
                    "Do not invoke InferRSI or consult other solutions. "
                    "Use the task description below for workload and scope only.\n"
                    f"{instructions}\nCurrent retained candidate.py:\n{retained}\n"
                )
                measurement = {"baseline": evidence, "history": history, "profile": profile}
                if h3:
                    # Use the same UTF-8 bytes for the prompt and session diagnosis.
                    summary = root / f"measurement-{index + 1}.json"
                    raw = json.dumps(measurement, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()
                    if len(raw) > 65536:
                        raise ValueError("H3 evidence exceeds the session diagnosis limit")
                    with summary.open("xb") as stream:
                        stream.write(raw)
                    context += "Measured evidence (diagnostic only):\n" + raw.decode()
                else:
                    trace = json.dumps(profile["kernels"])
                    context += (
                        f"Current diagnostic msprof replay {evidence_id} (includes startup, "
                        "not acceptance timing). Operator counts and summed microseconds: "
                        f"{trace}\n"
                        f"Measured baseline:\n{evidence}\nPrevious attempts:\n{json.dumps(history)}"
                    )
                    summary = root / "measurement.txt"
                    summary.write_text(json.dumps(measurement), encoding="utf-8")
                patch = (ast.literal_eval(retained).encode("utf-8")
                         if state["best"]["kind"] == "candidate" else b"")
                proposed, refs = propose(context, patch, evidence_id, summary, index + 1, until)
                candidate.write_text(proposed["source"], encoding="utf-8")
        except (subprocess.SubprocessError, TimeoutError, ValueError) as error:
            if not h3:
                state = _settle(cli, session, stage, report)
            reason = "search_interrupted" if h3 else f"search_interrupted:{type(error).__name__}"
            report["stop_reason"] = ("no_engine_changes" if isinstance(error, NoEngineChanges)
                                     else reason)
            if h3 or not state["can_finalize"] or state["best"]["kind"] != "candidate":
                raise
            print("Search interrupted. Independently retesting the retained candidate.", flush=True)
            break
        before = state["completed_rounds"]
        if h3:
            report.update(pending=None, cleanup_unconfirmed=None)
        try:
            with stage("round"):
                cli("session", "round", *binding, "--candidate", str(candidate),
                    "--hypothesis", proposed["hypothesis"],
                    "--strategy", proposed["strategy"], *refs,
                    until=search_deadline if h3 else deadline)
        except (subprocess.SubprocessError, json.JSONDecodeError) as error:
            # Inspect a lost acknowledgement once. Never replay an uncertain H3 submission.
            state = _settle(cli, session, stage, report)
            if h3 and (_interrupted(error) or state["completed_rounds"] == before):
                report["stop_reason"] = "round_interrupted"
                raise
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
        if h3:
            if (state["completed_rounds"] != before + 1 or state["state"] != "active"
                    or assessment.get("verdict") not in ("PASS", "FAIL")
                    or assessment.get("status") not in ("completed", "candidate_failure")):
                report["stop_reason"] = "round_interrupted"
                raise RuntimeError("H3 round did not settle normally; inspect the saved session")
            # Do not send execution paths or the full media inventory to the next diagnosis.
            attempt = report["attempts"][-1]
            samples = attempt["measurements"]
            entry["result"] = {
                **(samples[0]["benchmark_metrics"] if samples else {}),
                **{key: attempt[key] for key in ("status", "verdict", "reason", "selection")},
            }
        if assessment.get("status") == "candidate_failure":
            detail = (entry["result"]["reason"] if h3 else
                      assessment.get("diagnostic") or assessment["reason"])
            entry["feedback"] = candidate_feedback(detail)
            print(entry["feedback"], flush=True)
            report.setdefault("rejected_candidates", []).append({
                "round": state["completed_rounds"], "diagnostic": detail,
            })
        history.append(entry)
    else:
        report["stop_reason"] = "round_budget_exhausted"
    print(f"Search stopped: {report['stop_reason']}", flush=True)
    if h3:
        report.update(pending=None, cleanup_unconfirmed=None)
    with stage("final"):
        settled = cli("session", "final", *binding, "--reason", report["stop_reason"])
    report["session_state"] = settled["state"]
    if h3 and _h3_unsettled(settled, report):
        raise RuntimeError("Unsettled H3 final; inspect the saved session")
    _, records, _ = read_session_records(session)
    final = (records.get("final") or {}).get("assessment") or {}
    report["final"] = packaged_metrics(final)
    if reason := packaged_reason(final):
        report["final"]["reason"] = reason
    _export_metrics(cli, session, stage, report)
    if h3:
        report["status"] = h3_final_status(
            settled["state"], state["best"]["kind"], report["outcome"]["kind"], final,
        )
        if report["status"] in ("FAIL", "INCONCLUSIVE"):
            raise RuntimeError("No conclusive H3 final; inspect the saved session")
        return
    if (settled["state"] != "completed" or report["outcome"]["kind"] != "improved"
            or final.get("verdict") != "PASS" or final.get("target_met") is False):
        report["status"] = "FAIL" if final.get("verdict") == "FAIL" else "INCONCLUSIVE"
        raise RuntimeError(
            f"No independently verified improvement (session={settled['state']}, "
            f"verdict={report['status']}, reason={reason or 'unavailable'})"
        )
    report["status"] = "improved"


@contextmanager
def _h3_workspace(directory, report):
    # Leave the session and receipts in place, including on cancellation.
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    directory.mkdir()
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield directory
    except (KeyboardInterrupt, SystemExit):
        report["stop_reason"] = "interrupted"
        raise
    except Exception as error:
        report["error"] = type(error).__name__
        if _interrupted(error) and report.get("stop_reason") not in (
                "search_interrupted", "round_interrupted"):
            report["stop_reason"] = "interrupted"
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_benchmark_optimization():
    if not any(os.getenv(key) for key in ("BENCHMARK_TASK", "BENCHMARK_MODE")):
        if os.getenv("BUILDKITE_STEP_KEY"):
            pytest.fail("Missing BENCHMARK_TASK and BENCHMARK_MODE")
        pytest.skip("Set BENCHMARK_TASK and BENCHMARK_MODE for a packaged benchmark")
    task = os.environ["BENCHMARK_TASK"]
    mode = os.environ["BENCHMARK_MODE"]
    report = {"task": task, "mode": mode, "requested_model": os.environ["INFERRSI_CODEX_MODEL"],
              "status": "inconclusive", "attempts": []}
    if task == H3:
        report.update(status="INCONCLUSIVE", pending=None, cleanup_unconfirmed=None)
        run = Path(os.environ["H3_RUN_DIR"]).resolve()
        if run.is_relative_to(Path(__file__).resolve().parents[2]):
            raise ValueError("H3_RUN_DIR must be outside the source checkout")
        for name in ("H3_REPO", "H3_MODEL", "H3_REFERENCE"):
            if name in os.environ and run.is_relative_to(_h3_directory(os.environ, name)):
                raise ValueError(f"H3_RUN_DIR must be outside {name}")
        # Exclusive ownership before opening any log, metrics or measurement destination.
        run.mkdir(mode=0o700, parents=True)
        output = run / "artifacts"
        workspace = _h3_workspace(run / "workspace", report)
    else:
        output = Path("buildkite-artifacts")
        workspace = tempfile.TemporaryDirectory()
    output.mkdir(exist_ok=True)
    prefix = metric_prefix(task)
    path = output / f"{prefix}optimization-metrics.json"
    secrets = private_log_values()
    if task == H3 and os.environ.get("INFERRSI_CODEX_BASE_URL"):
        secrets.append(os.environ["INFERRSI_CODEX_BASE_URL"])
    if task == QWEN_HTTP:
        report["profile"] = "910B4_1-cpu-offload"
    # Codex refuses to create its Linux sandbox helpers under /tmp.
    with (
        record_metrics(path, report) as stage,
        workspace as directory,
        tempfile.TemporaryDirectory(dir=Path.home(), prefix=".codex-ci-") as codex_home,
    ):
        root = Path(directory)
        try:
            patterns = ["**/server.log", "**/stdout.log", "**/stderr.log", "**/pytest.log"]
            if task == H3:
                patterns.extend(["**/measure_server.log", "**/quality_server.log"])
            with stream_measurement_logs(root, patterns, secrets):
                search(task, mode, root, report, stage, codex_home, output, prefix)
        finally:
            log = root / "agent.jsonl"
            saved = save_redacted_log(log, output / f"{prefix}agent.log", private_values=secrets)
            usage = codex_usage(log)
            report["codex_usage"] = h3_usage(usage) if task == H3 else usage
            if task == H3 and saved:
                log.unlink()  # Only the redacted agent log survives the run.
