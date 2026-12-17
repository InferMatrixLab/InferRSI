"""Run one independent packaged benchmark arm on an allocated worker."""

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
from agent_measurement import codex_command, codex_usage, private_log_values, save_agent_log
from optimization_artifacts import metric_prefix, record_metrics

from inferrsi.benchmark import registry
from inferrsi.harness.manager import read_session_records

QWEN_HTTP = "vllm-omni-qwen-image-npu"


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


def prepare(task, root, environment, report):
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
        return prepare_http(root, manifest, Path("/opt/source"), Path(model).resolve())
    if task == "qwen4-35b-ttft-npu":
        image = environment["QWEN4_TTFT_IMAGE"]
        if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image):
            raise ValueError("QWEN4_TTFT_IMAGE must identify an immutable image by digest")
        source = environment.get("QWEN4_TTFT_REPO", "/workspace/vllm-ascend")
        repo = Path(source).resolve(strict=True)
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


def _validated_reply(response, fields, retained):
    try:
        reply = json.loads(response.read_bytes())
    except (FileNotFoundError, ValueError):
        raise ValueError("Return a valid JSON object matching the schema.") from None
    if not isinstance(reply, dict):
        raise ValueError("Return a JSON object.")
    for field in fields:
        value = reply.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Provide a non-blank string for {field}.")
    if retained is not None and reply["source"].strip() == retained.strip():
        raise ValueError("The candidate is unchanged. Return a modified implementation.")
    return reply


def ask(root, cwd, prompt, fields, command, environment, deadline, *, retained=None):
    schema = root / "schema.json"
    response = root / "reply.json"
    schema.write_text(json.dumps({
        "type": "object", "additionalProperties": False, "required": fields,
        "properties": {field: {"type": "string", "minLength": 1} for field in fields},
    }), encoding="utf-8")
    # Retries share the original call budget and never submit a session round.
    deadline = min(deadline, time.monotonic() + 3600)
    feedback = ""
    with (root / "agent.jsonl").open("ab") as log:
        for attempt in range(1, 4):
            response.unlink(missing_ok=True)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, 3600)
            subprocess.run(
                [*command, "--output-schema", str(schema), "--output-last-message", str(response),
                 "-"],
                input=(prompt + feedback).encode(), stdout=log, stderr=subprocess.STDOUT,
                cwd=cwd, check=True, timeout=remaining, env=environment,
            )
            try:
                return _validated_reply(response, fields, retained)
            except ValueError as error:
                message = f"Agent response {attempt}/3 rejected: {error}"
                print(message, flush=True)
                log.write(f"\n[pytest] {message}\n".encode())
                log.flush()
                if attempt == 3:
                    raise
                feedback = f"\nPrevious response rejected. {error} Return all required fields."


def search(task, mode, root, report, stage):
    if mode not in ("rsi", "direct"):
        raise ValueError("Expected rsi or direct")
    # Keep provider credentials out of every measurement and candidate process.
    key = os.environ.pop("YIBU_API_KEY")
    agent_env = {name: os.environ[name] for name in (
        "PATH", "HOME", "LANG", "INFERRSI_CODEX_BASE_URL", "INFERRSI_CODEX_MODEL",
    ) if name in os.environ}
    agent_env.update(YIBU_API_KEY=key, CODEX_HOME=str(root / "codex"))
    (root / "codex").mkdir()
    command = codex_command([
        "codex", "-c", 'shell_environment_policy.inherit="none"', "exec",
        "--json", "--skip-git-repo-check", "--sandbox", "read-only",
    ], agent_env)
    with stage("baseline"):
        args, evidence, cwd = prepare(task, root, os.environ, report)
    session = root / "session"
    deadline = time.monotonic() + 600 * 60

    def cli(*argv):
        print(task, mode, argv[0], argv[1] if argv[0] == "session" else "", flush=True)
        output = subprocess.check_output(
            [sys.executable, "-m", "inferrsi", *argv], timeout=deadline - time.monotonic()
        )
        return json.loads(output)

    def request(prompt, fields, *, retained=None):
        return ask(root, cwd, prompt, fields, command, agent_env, deadline - 5400,
                   retained=retained)

    binding = ["--session", str(session)]
    state = cli("session", "start", "benchmark", task, *binding, "--condition", mode,
                "--knowledge", "on" if mode == "rsi" else "off",
                "--evaluation-args", args, "--rounds", "4", "--max-minutes", "600",
                "--evaluation-timeout-seconds", "5400")
    instructions = Path(state["task_instructions"]).read_text(encoding="utf-8")
    candidate = Path(state["working_candidate"])
    history = []
    for index in range(state["round_limit"]):
        print(f"{task} {mode} round {index + 1}", flush=True)
        with stage("optimization"):
            retained = (session / state["best"]["path"]).read_text(encoding="utf-8")
            context = (
                "Optimize only the supplied task. The evaluator handles all measurements. "
                "Do not invoke InferRSI or consult other solutions. "
                "Inspect target source as needed.\n"
                f"{instructions}\nCurrent retained candidate.py:\n{retained}\n"
                f"Measured baseline:\n{evidence}\nPrevious attempts:\n{json.dumps(history)}"
            )
            fields = ["bottleneck"] + (["query"] if mode == "rsi" else [])
            instruction = "\nIdentify the current bottleneck citing measurements."
            if mode == "rsi":
                instruction += (
                    " Provide a non-empty query naming the bottleneck and a specific optimization "
                    "technique. The controller will search the knowledge base using this query."
                )
            diagnosis = request(context + instruction, fields)
            summary = root / "measurement.txt"
            summary.write_text(evidence + "\n" + json.dumps(history), encoding="utf-8")
            cli("session", "diagnose", *binding, "--bottleneck", diagnosis["bottleneck"],
                "--evidence", str(summary))
            refs = []
            context += "\nDiagnosis: " + diagnosis["bottleneck"]
            if mode == "rsi":
                hits = cli("find", diagnosis["query"], *binding, "--limit", "1")
                if hits["items"]:
                    read = cli(*hits["items"][0]["read_args"])
                    refs = ["--knowledge-ref", read["reference"]["path"]]
                    context += "\nRetrieved guidance: " + json.dumps(read["content"])
            proposed = request(context + "\nReturn the complete new candidate.py as source, "
                               "including all retained changes. "
                               "Follow the task's encoding exactly.",
                               ["source", "hypothesis", "strategy"], retained=retained)
            candidate.write_text(proposed["source"], encoding="utf-8")
        with stage("round"):
            cli("session", "round", *binding, "--candidate", str(candidate),
                "--hypothesis", proposed["hypothesis"], "--strategy", proposed["strategy"], *refs)
        state = cli("session", "status", *binding)
        history.append({"hypothesis": proposed["hypothesis"],
                        "result": state["latest_observation"]})
        report["rounds"] = state["completed_rounds"]
    with stage("final"):
        cli("session", "final", *binding)
    delivery = root / "delivery"
    with stage("export"):
        cli("export", "--input", str(session), "--output", str(delivery))
    result = json.loads((delivery / "campaign-result.json").read_bytes())
    report.update(benchmark_metrics=result["benchmark_metrics"], outcome=result["outcome"])
    _, records, _ = read_session_records(session)
    final = (records.get("final") or {}).get("assessment") or {}
    report["final"] = {name: final[name] for name in (
        "verdict", "speedup", "baseline_s", "candidate_s", "reduction_pct", "target_met",
        "quality_passed", "ssim", "psnr_db", "revision",
    ) if name in final}
    if (result["outcome"]["kind"] != "improved" or final.get("verdict") != "PASS"
            or final.get("target_met") is False):
        report["status"] = final.get("verdict", "INCONCLUSIVE")
        raise RuntimeError("No independently verified improvement")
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
              "status": "inconclusive"}
    if task == QWEN_HTTP:
        report["profile"] = "910B4_1-cpu-offload"
    with record_metrics(path, report) as stage, tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        try:
            search(task, mode, root, report, stage)
        finally:
            log = root / "agent.jsonl"
            save_agent_log(log, output / f"{prefix}agent.log", private_values=secrets)
            report["codex_usage"] = codex_usage(log)
