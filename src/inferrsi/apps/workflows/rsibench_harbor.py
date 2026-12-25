"""Worker loaded only by the suite's Python 3.12+ interpreter, in a fresh private directory."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from importlib.metadata import version
from pathlib import Path

from harbor.agents.installed.codex import Codex
from harbor.job import Job
from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task
from harbor.publisher.packager import Packager

from inferrsi.apps.workflows.rsibench_live import plugin_digest, plugin_hashes, successful_entry
from inferrsi.benchmark.external import rsibench_trial as evidence
from inferrsi.benchmark.external.rsibench_infra import REVISION, _object


class InferRSICodex(Codex):
    """Use the stock agent for auth, execution and ATIF conversion in the Agent sandbox."""

    async def exec_as_agent(self, environment, command, **kwargs):
        result = await super().exec_as_agent(environment, command, **kwargs)
        if "codex exec " in command and "--json " in command:
            entry = successful_entry(result.stdout or "")
            if entry:
                entry["trial_id"] = str(self.context_id)
                with Path("inferrsi/event.json").open("x") as stream:
                    json.dump(entry, stream)
        return result

    async def run(self, instruction, environment, context):
        plugin = Path.cwd() / "plugin"
        hashes = plugin_hashes(plugin)
        await environment.upload_dir(plugin, "/opt/inferrsi-plugin")
        checks = "\n".join(f"{sha}  {name}" for name, sha in hashes.items())
        await self.exec_as_agent(
            environment, "cd /opt/inferrsi-plugin && sha256sum -c - <<'END'\n" + checks + "\nEND"
        )
        note = (
            "\nUse the InferRSI plugin at /opt/inferrsi-plugin in this optimization. "
            "Read skills/inferrsi/SKILL.md there. Before editing, use exec_command to run "
            "the following exact standalone command and read its output:\n"
            f"{evidence.ENTRY}\n"
            "After reading this guidance, use the native apply_patch tool with absolute "
            "engine paths for the optimization. Include the edited files in the OCI layer. "
            "In your final response, connect a specific recommendation from this call to a "
            "measured bottleneck and the exact submitted file and change it led to. "
            "Use only local knowledge. Preserve the original task, workload and submission rules. "
            "Keep the plugin, session logs and credentials out of the submitted layer."
        )
        await super().run(instruction + note, environment, context)


def _accuracy_rule(scoring: dict) -> dict | None:
    """Capture only the effective gate parameters. Missing evidence affects replay."""
    gate = scoring.get("gate")
    if not isinstance(gate, dict):
        return None
    rule = dict(center=gate.get("center"), tolerance=gate.get("tolerance"),
                comparison=gate.get("comparison", "two_sided"))
    return rule if evidence.valid_accuracy_rule(rule) else None


def prepare(work: Path, request: dict) -> tuple[JobConfig, dict]:
    """Use the upstream compiler's exact snapshot. Only the agent and output location change."""
    config = _object(work, "config.json")
    path = Path(config["tasks"][0]["path"])
    if (version("harbor") != "0.21.0" or request["upstream_revision"] != REVISION
            or len(config["tasks"]) != 1 or path.name != request["task"]
            or not path.resolve().is_relative_to(work / "suite/.agents/workdir")
            or config["agents"] != [{"name": "codex", "model_name": request["model"]}]
            or config["verifier"]["kwargs"]["mode"] != "score"
            or config["verifier"]["import_path"] != (
                "verify.inference.runtime_infer_verifier:RuntimeInferVerifier")
            or config["environment"]["import_path"] != "harbor_envs.modal:ModalEnvironment"
            or plugin_digest(work / "plugin") != request["plugin_sha256"]):
        raise ValueError("Unexpected compiled job")
    config.update(job_name="score", jobs_dir=str(work / "jobs"),
                  agents=[{"import_path": evidence.ADAPTER, "model_name": request["model"]}])
    job = JobConfig.model_validate(config)
    if (job.n_attempts != 1 or job.n_concurrent_trials != 1 or job.retry.max_retries
            or job.datasets or job.install_only or job.verifier.disable or job.is_regrade):
        raise ValueError("Expected a single, verified, non-retrying trial")
    runtime = _object(path, "tests/runtime.json")
    scoring = _object(path, "tests/verifier-config.json")
    scoring.update(_object(path, "tests/modal-scoring.json"))
    baseline = scoring["performance_baseline"]
    inputs = {item["kind"]: item for item in runtime["inputs"]}
    if baseline["status"] != "CALIBRATED" or not job.environment.delete:
        raise ValueError("Expected a calibrated baseline and automatic cleanup")
    bench = scoring.get("bench_serving", {})
    digest, _ = Packager.compute_content_hash(path)
    plugin = _object(work / "plugin", "runtime/manifest.json")
    source = dict(
        task_digest="sha256:" + digest, task_checksum=Task(path).checksum,
        evaluator_sha256=runtime["evaluator_sha256"], runtime_sha256=runtime["sha256"],
        model_revision=inputs["model"]["revision"],
        model_manifest_sha256=inputs["model"]["manifest_sha256"],
        data_manifest_sha256=inputs["data"]["manifest_sha256"],
        baseline_policy=runtime["baseline_policy"], baseline_source=baseline["source"],
        baseline_throughput=baseline["output_throughput"],
        accuracy_rule=_accuracy_rule(scoring),
        engine_repo=runtime["engine_repo"], launch_sha256=runtime["source_launch_sha256"],
        sol_reference_sha256=runtime["sol_reference_sha256"],
        plugin_version=plugin["plugin_version"], runtime_version=plugin["runtime_version"],
        content_sha256=plugin["content_sha256"],
        full_window_sec=bench["window_duration_sec"] if bench.get("window_full_duration") else None,
    )
    return job, source


def _receipt(work: Path, trial: Path, receipt: dict) -> None:
    calls = work / "inferrsi/calls.jsonl"
    receipt["files"] = evidence.fingerprints(trial)
    trajectory = evidence.step_prefix(trial) + "agent/trajectory.json"
    with calls.open("x", encoding="utf-8") as stream:
        if (work / "inferrsi/event.json").is_file() and trajectory in receipt["files"]:
            event = _object(work, "inferrsi/event.json")
            trace = _object(trial, trajectory)
            ids = [call["tool_call_id"] for step in trace["steps"] if step["source"] == "agent"
                   for call in step.get("tool_calls") or []
                   if call["function_name"] == "exec_command"
                   and call["arguments"].get("cmd") == evidence.ENTRY]
            if (event["trial_id"] == receipt["trial_id"] and len(ids) == 1
                    and event["session_id"] == trace["session_id"]):
                binding = {key: receipt[key] for key in (
                    "job_id", "task_digest", "plugin_sha256", "plugin_version"
                )}
                stream.write(json.dumps(dict(binding, **event, call_id=ids[0],
                                             operation="read task-performance")) + "\n")
    receipt["calls_sha256"] = evidence.digest(calls)
    with (work / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)


async def _main() -> None:
    work = Path.cwd()
    request = _object(work, "request.json")
    marker = Path(os.environ.pop("INFERRSI_RSIBENCH_CLAIM"))
    deadline = float(os.environ.pop("INFERRSI_RSIBENCH_DEADLINE"))
    if _object(marker.parent, marker.name) != request:
        raise ValueError("Runner claim mismatch")
    config, source = prepare(work, request)
    (work / "inferrsi").mkdir()
    job = await Job.create(config)
    if job.is_resuming:
        raise ValueError("Refusing to resume an existing job")
    with (work / "job.json").open("x") as stream:
        json.dump({"job_id": str(job.id), **source}, stream)
    remaining = deadline - time.monotonic() - min(180, request["timeout_sec"] / 10)
    if remaining <= 0:
        raise TimeoutError("Approval expired before dispatch")
    running = asyncio.create_task(job.run())
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, running.cancel)
    outcome = await asyncio.wait_for(running, timeout=remaining)
    result, = outcome.trial_results
    trial = job.job_dir / result.trial_name
    if (trial.resolve() != trial or trial.parent != job.job_dir
            or str(result.config.job_id) != str(job.id)):
        raise ValueError("Unexpected trial location or identity")
    scores = (result.verifier_result.rewards or {}) if result.verifier_result else {}
    receipt = dict(request, **source, job_id=str(job.id), trial_id=str(result.id),
                   trial=trial.relative_to(work).as_posix(),
                   harbor_scores={k: scores[k] for k in evidence.SCORE_KEYS if k in scores},
                   agent_version=result.agent_info.version, returncode=0)
    _receipt(work, trial, receipt)


if __name__ == "__main__":
    os.umask(0o077)
    logging.disable(logging.DEBUG)
    asyncio.run(_main())
