"""Evidence for authorized RSIBench trials. Keep controller receipts outside Harbor mounts."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import tarfile
import zlib
from collections.abc import Iterable
from pathlib import Path

from .rsibench_infra import REVISION, TASKS, _file, _number, _object, read_result

ADAPTER = "inferrsi.apps.workflows.rsibench_harbor:InferRSICodex"
LAUNCHER = "/opt/inferrsi-plugin/skills/inferrsi/scripts/inferrsi.py"
ENTRY = f"python3 -B {LAUNCHER} read --task task-performance"
SCORE_KEYS = ("reward", "performance_score", "sol_score", "sol_score_valid")
_ERRORS = (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, EOFError,
           OverflowError, tarfile.TarError, zlib.error)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def step_prefix(trial: Path) -> str:
    return "steps/optimize/" if (trial / "steps/optimize").exists() else ""


def fingerprints(trial: Path) -> dict[str, str]:
    """Capture at job completion. Replays must compare to a separately retained original."""
    prefix = step_prefix(trial)
    names = ["config.json", "result.json", "lock.json"]
    names.extend(prefix + name for name in (
        "agent/trajectory.json", "artifacts/submit_oci.tar.gz", "artifacts/patch-metadata.json",
        "verifier/oci-layer-rank-0.json", "verifier/reward.json", "verifier/gate-result.json",
        "verifier/baseline-usage.json", "verifier/benchmark-summary.json",
        "verifier/runtime-lifecycle.json",
    ))
    return {name: digest(_file(trial, name)) for name in names if (trial / name).is_file()}


def _verify_layer(trial: Path, record: dict, serve: dict, receipt: dict) -> bool:
    """Hash the decompressed tar stream without extracting any submitted files."""
    layer = _file(trial, record["layer_file"])
    meta = _object(trial, record["metadata_file"])
    # Limits from verify/delivery/collect_oci_layer.py in the supported source revision.
    if layer.stat().st_size > 100 * 1024**2 or not meta["changed_files"]:
        return False
    value = hashlib.sha256()
    size = 0
    with gzip.open(layer, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            size += len(block)
            if size > 1024**3:
                return False
            value.update(block)
    if (record["diff_id"] != "sha256:" + value.hexdigest() or serve["rank"] != 0
            or any(serve[k] != record[k] for k in ("diff_id", "layer_sha256"))):
        return False
    if not meta["base_commit"] or meta["baseline_tree"] == meta["final_tree"]:
        return False
    # The collector sees the injected launch.sh even if the agent changed nothing.
    changed = set(meta["changed_files"])
    prefix = receipt["engine_repo"].strip("/") + "/"
    has_launch = has_change = False
    with tarfile.open(layer, mode="r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or not name.startswith(prefix):
                continue
            relative = name.removeprefix(prefix)
            if relative == "launch.sh":
                has_launch = True
            if relative not in changed:
                continue
            if relative != "launch.sh":
                has_change = True
                continue
            launch = archive.extractfile(member)
            if launch:
                sha = hashlib.sha256()
                for block in iter(lambda: launch.read(1 << 20), b""):
                    sha.update(block)
                has_change |= sha.hexdigest() != receipt["launch_sha256"]
    return has_launch and has_change


def _measurement(trial: Path, verifier: str, record: dict, receipt: dict) -> bool:
    baseline = _object(trial, verifier + "baseline-usage.json")
    summary = _object(trial, verifier + "benchmark-summary.json")
    raw = _object(trial, verifier + "reward.json")
    for key in SCORE_KEYS:
        if receipt["harbor_scores"].get(key) != raw[key]:
            return False
    gate = _object(trial, verifier + "gate-result.json")
    perf = summary["performance"]
    throughput = perf["output_throughput"]
    reference = baseline["baseline_output_throughput"]
    if (baseline["mode"] != "score" or baseline["used_for_score"] is not True
            or baseline["policy"] != receipt["baseline_policy"]
            or baseline["baseline_source"] != receipt["baseline_source"]
            or reference != receipt["baseline_throughput"]
            or not _number(reference) or reference <= 0 or not _number(throughput)
            or gate != summary["gate"] or raw["gate_accuracy"] != gate["accuracy"]
            or raw["output_throughput"] != throughput
            or raw["request_success_rate"] != perf["request_success_rate"]
            or raw["benchmark_wall_time_sec"] != perf["wall_time_sec"]):
        return False
    window = receipt.get("full_window_sec")
    if window and (perf["window_duration_sec"] != window
                   or not math.isclose(perf["wall_time_sec"], window, abs_tol=1e-6, rel_tol=0)):
        return False
    expected = throughput / reference if perf["request_success_rate"] == 1 else 0
    if record["reward"] == 0 and record["reason"] not in (
            "accuracy_failed", "compliance_failed", "rollout_failed"):
        return False
    return (record["deploy_success"] == 1 and record["performance_score"] == expected
            and perf["wall_time_sec"] > 0)


def _called(trial: Path, receipt: dict, calls: Path) -> bool:
    """Require a controller-observed successful command and a matching Codex tool step."""
    if calls.is_symlink() or digest(calls) != receipt["calls_sha256"]:
        return False
    trajectory = _object(trial, step_prefix(trial) + "agent/trajectory.json")
    for line in calls.read_text(encoding="utf-8").splitlines():
        call = json.loads(line)
        if (not call["session_id"] or call["session_id"] != trajectory["session_id"]
                or call["exit_code"] != 0 or not call["call_id"]
                or any(receipt[key] != call[key] for key in (
                    "job_id", "trial_id", "task_digest", "plugin_sha256", "plugin_version"
                ))):
            return False
        for step in trajectory["steps"]:
            if step["source"] != "agent":
                continue
            for tool in step.get("tool_calls") or []:
                if (tool["function_name"] == "exec_command"
                        and tool["tool_call_id"] == call["call_id"]
                        and tool["arguments"]["cmd"] == ENTRY
                        and any(r.get("source_call_id") == call["call_id"]
                                for r in (step.get("observation") or {}).get("results", []))):
                    return True
    return False


def inspect_trial(trial: Path, receipt: dict, calls: Path) -> dict:
    """Recheck an authorized run against the controller copy. Never certify a claim."""
    trial = trial.resolve()
    record = read_result(trial, receipt["task"], upstream_revision=receipt["upstream_revision"],
                         returncode=receipt["returncode"])
    record.update(evidence_complete=False, job_id=receipt["job_id"], trial_id=receipt["trial_id"])
    if record["status"] == "runner_failed":
        return record
    try:
        result = _object(trial, "result.json")
        if any(step.get("exception_info") is not None for step in result.get("step_results") or []):
            return dict(record, status="runner_failed", reason="step_exception")
        if record["status"] != "graded":
            return record
        config = _object(trial, "config.json")
        if (result["id"] != receipt["trial_id"] or config["job_id"] != receipt["job_id"]
                or config["agent"]["import_path"] != ADAPTER
                or config["agent"]["model_name"] != receipt["model"]
                or result["agent_info"]["name"] != "codex"
                or result["task_checksum"] != receipt["task_checksum"]
                or _object(trial, "lock.json")["task"]["digest"] != receipt["task_digest"]
                or receipt["upstream_revision"] != REVISION
                or fingerprints(trial) != receipt["files"]):
            return dict(record, evidence_error="trial_mismatch")
        verifier = step_prefix(trial) + "verifier/"
        lifecycle = _object(trial, verifier + "runtime-lifecycle.json")
        if lifecycle["runtime_spec_sha256"] != receipt["runtime_sha256"]:
            return dict(record, evidence_error="runtime_mismatch")
        record["serve_terminated"] = lifecycle.get("serve_terminal_status") is not None
        if not _called(trial, receipt, calls):
            return dict(record, evidence_error="call_unverified")
        serve = _object(trial, verifier + "oci-layer-rank-0.json")
        if not _verify_layer(trial, record, serve, receipt):
            return dict(record, evidence_error="deployment_unverified")
        if not _measurement(trial, verifier, record, receipt):
            return dict(record, evidence_error="measurement_unverified")
        if not record["serve_terminated"]:
            return dict(record, evidence_error="serve_cleanup_unverified")
    except _ERRORS:
        return dict(record, evidence_error="missing_or_invalid_evidence")
    return dict(record, evidence_complete=True)


def inspect_run(work: Path, request: dict, receipt: dict) -> dict:
    """Check the controller's private inputs before opening anything from a trial."""
    if any(receipt[k] != value for k, value in request.items()):
        raise ValueError("Receipt does not match the request")
    trial = work / receipt["trial"]
    if (not Path(receipt["trial"]).is_relative_to("jobs")
            or trial.resolve() != trial or not trial.is_relative_to(work / "jobs")):
        raise ValueError("Unexpected trial directory")
    return inspect_trial(trial, receipt, _file(work, "inferrsi/calls.jsonl"))


def summarize(outputs: Iterable[Path]) -> list[dict]:
    """Re-read trusted controller directories once per job/trial, including failed attempts."""
    rows = []
    seen = {}
    for output in dict.fromkeys(path.resolve() for path in outputs):
        work = output / "private"
        try:
            request = _object(work, "request.json")
            task = request["task"]
            if task not in TASKS:
                raise ValueError
            status = _object(output, "result.json")
            if status["status"] == "runner_failed":
                rows.append(dict(task=task, status="runner_failed", evidence_complete=False))
                continue
            receipt = _object(work, "receipt.json")
            key = (receipt["job_id"], receipt["trial_id"])
            if key in seen:
                original, row = seen[key]
                if original != receipt:
                    row.clear()
                    row.update(status="invalid_result", reason="conflicting_receipts",
                               evidence_complete=False, job_id=key[0], trial_id=key[1])
                continue
            row = inspect_run(work, request, receipt)
            seen[key] = (receipt, row)
            rows.append(row)
        except _ERRORS:
            rows.append(dict(status="invalid_result", reason="unreadable_run",
                             evidence_complete=False))
    return rows
