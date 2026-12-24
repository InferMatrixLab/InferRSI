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


def _deployed_changes(trial: Path, record: dict, serve: dict, receipt: dict) -> dict[str, int]:
    layer = _file(trial, record["layer_file"])
    meta = _object(trial, record["metadata_file"])
    if layer.stat().st_size > 100 * 1024**2 or not meta["changed_files"]:
        return {}
    value = hashlib.sha256()
    size = 0
    with gzip.open(layer, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            size += len(block)
            if size > 1024**3:
                return {}
            value.update(block)
    if (record["diff_id"] != "sha256:" + value.hexdigest() or serve["rank"] != 0
            or any(serve[k] != record[k] for k in ("diff_id", "layer_sha256"))):
        return {}
    if not meta["base_commit"] or meta["baseline_tree"] == meta["final_tree"]:
        return {}
    changed = {name: i for i, name in enumerate(meta["changed_files"])}
    prefix = receipt["engine_repo"].strip("/") + "/"
    has_launch = False
    deployed = {}
    with tarfile.open(layer, mode="r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or not name.startswith(prefix):
                continue
            relative = name.removeprefix(prefix)
            if relative == "launch.sh":
                has_launch = True
            if relative not in changed or ".." in relative.split("/"):
                continue
            if relative == "launch.sh":
                launch = archive.extractfile(member)
                if not launch:
                    continue
                sha = hashlib.sha256()
                for block in iter(lambda: launch.read(1 << 20), b""):
                    sha.update(block)
                if sha.hexdigest() == receipt["launch_sha256"]:
                    continue
            deployed["/" + name] = changed[relative]
    return deployed if has_launch else {}


def _fraction(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def valid_accuracy_rule(rule: object) -> bool:
    """Require an explicit rule on both sides of the controller receipt."""
    return (isinstance(rule, dict)
            and _fraction(rule.get("center")) and _fraction(rule.get("tolerance"))
            and rule.get("comparison") in ("lower_bound", "two_sided"))


def _accuracy_passes(accuracy: float, rule: dict) -> bool:
    # Keep the pinned verifier's operation order even at floating-point boundaries.
    if rule["comparison"] == "lower_bound":
        return accuracy >= rule["center"] - rule["tolerance"]
    return abs(accuracy - rule["center"]) <= rule["tolerance"]


def _window_counts_match(perf: dict, window: dict, tokens: int) -> bool:
    """Replay the C1 request denominator, including a clean in-flight cutoff."""
    counts = window.get("request_counts")
    states = {"finished", "partial_deadline", "not_started", "failure",
              "partial_cancelled", "running"}
    if (not isinstance(counts, dict) or counts.keys() != states
            or any(type(n) is not int or n < 0 for n in counts.values())
            or counts["failure"] or counts["partial_cancelled"] or counts["running"]
            or counts["partial_deadline"] > 1):
        return False

    selected = window.get("selected_request_count", window.get("trace_request_count"))
    trace_count = window.get("trace_request_count", selected)
    limit = perf.get("num_prompts")
    if (type(selected) is not int or type(limit) is not int or not 0 < selected <= limit
            or type(trace_count) is not int or trace_count != selected
            or selected != sum(counts.values())
            or (window["status"] == "completed" and counts["finished"] != selected)):
        return False
    attempted = counts["finished"] + counts["partial_deadline"]
    if tokens < counts["finished"] or (not attempted and tokens):
        return False
    expected = {
        "max_concurrency": 1, "requests_selected": selected, "requests_attempted": attempted,
        "completed": counts["finished"], "partial_deadline": counts["partial_deadline"],
        "not_started": counts["not_started"], "request_failures": 0, "output_tokens": tokens,
    }
    return (all(type(perf.get(k)) is int and perf[k] == n for k, n in expected.items())
            and _fraction(perf.get("request_success_rate"))
            and perf["request_success_rate"] == int(attempted > 0))


def _window_matches(perf: dict, window: dict, duration: float) -> bool:
    """Check the embedded measurement using the pinned clean_benchmark._window_performance."""
    if (not isinstance(window, dict) or window.get("status") not in ("deadline", "completed")
            or window.get("measured") is not True or window.get("counter_valid") is not True
            or window.get("error") or window.get("error_type")):
        return False

    mode = perf.get("arrival_mode")
    protocol = ("c1-fixed-window-token-ids-asap-v1" if mode == "asap"
                else "c1-fixed-window-token-ids-v1")
    rate = "inf" if mode == "asap" else "trace"
    if (mode not in ("trace", "asap") or window.get("arrival_mode", "trace") != mode
            or window.get("measurement_protocol", "c1-fixed-window-token-ids-v1") != protocol
            or perf.get("measurement_protocol") != protocol
            or window.get("request_rate", "trace") != rate or perf.get("request_rate") != rate):
        return False

    elapsed = window.get("actual_elapsed_wall_sec")
    tokens = window.get("actual_received_output_tokens")
    declared = perf.get("window_duration_sec")
    if (not _number(duration) or not 0 < duration <= 3600
            or not _number(declared) or declared != duration
            or not _number(elapsed) or elapsed <= 0
            or not math.isclose(elapsed, duration, rel_tol=0, abs_tol=1e-6)
            or not _number(perf.get("wall_time_sec")) or perf["wall_time_sec"] != elapsed
            or type(tokens) is not int or tokens < 0
            or not _window_counts_match(perf, window, tokens)):
        return False
    # Only the raw counter's output_tps is approximate. The projection uses tokens / elapsed.
    throughput = tokens / elapsed
    return (_number(window.get("output_tps"))
            and math.isclose(window["output_tps"], throughput, rel_tol=1e-9, abs_tol=1e-9)
            and perf["output_throughput"] == throughput)


def _measurement_error(trial: Path, verifier: str, record: dict, receipt: dict) -> str | None:
    """Retain the upstream grade while explaining why the measurement cannot verify."""
    baseline = _object(trial, verifier + "baseline-usage.json")
    summary = _object(trial, verifier + "benchmark-summary.json")
    raw = _object(trial, verifier + "reward.json")
    for key in SCORE_KEYS:
        if receipt["harbor_scores"].get(key) != raw[key]:
            return "measurement_unverified"
    gate = _object(trial, verifier + "gate-result.json")
    # JSON booleans compare equal to 0 or 1. Check every copy before comparing them.
    if not all(_fraction(value) for value in (
        gate.get("accuracy"), summary["gate"].get("accuracy"), raw.get("gate_accuracy")
    )):
        return "measurement_unverified"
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
        return "measurement_unverified"
    expected = throughput / reference if perf["request_success_rate"] == 1 else 0
    if record["reward"] == 0 and record["reason"] not in (
            "accuracy_failed", "compliance_failed", "rollout_failed"):
        return "measurement_unverified"
    if (record["deploy_success"] != 1 or record["performance_score"] != expected
            or not perf["wall_time_sec"] > 0):
        return "measurement_unverified"

    duration = receipt.get("full_window_sec")
    if duration is not None:
        if perf.get("window") is None:
            return "missing_window_evidence"
        try:
            matches = (_number(raw["output_throughput"])
                       and _fraction(raw["request_success_rate"])
                       and _number(raw["benchmark_wall_time_sec"])
                       and _window_matches(perf, perf["window"], duration))
        except OverflowError:
            # A JSON integer may exceed the range of the verifier's float arithmetic.
            matches = False
        if not matches:
            return "window_mismatch"

    if not record["serve_terminated"]:
        return "serve_cleanup_unverified"
    if "accuracy_rule" not in receipt:
        return "missing_accuracy_rule"
    rule = receipt["accuracy_rule"]
    if not valid_accuracy_rule(rule):
        return "invalid_accuracy_rule"
    if _accuracy_passes(gate["accuracy"], rule) != record["accuracy_within_tolerance"]:
        return "accuracy_gate_mismatch"
    return None


def _call_location(trajectory: dict, receipt: dict, calls: Path) -> dict | None:
    if calls.is_symlink() or digest(calls) != receipt["calls_sha256"]:
        return None
    lines = calls.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        return None
    call = json.loads(lines[0])
    if (not call["session_id"] or call["session_id"] != trajectory["session_id"]
            or call["exit_code"] != 0 or not call["call_id"]
            or any(receipt[key] != call[key] for key in (
                "job_id", "trial_id", "task_digest", "plugin_sha256", "plugin_version"
            ))):
        return None
    for index, step in enumerate(trajectory["steps"]):
        if step["source"] != "agent":
            continue
        for number, tool in enumerate(step.get("tool_calls") or []):
            if (tool["function_name"] == "exec_command"
                    and tool["tool_call_id"] == call["call_id"]
                    and tool["arguments"]["cmd"] == ENTRY
                    and any(r.get("source_call_id") == call["call_id"]
                            for r in (step.get("observation") or {}).get("results", []))):
                return dict(step_index=index, tool_index=number)
    return None


def _patch_outputs(step: dict, tool: dict) -> list[str]:
    call_id = tool.get("tool_call_id")
    if tool["function_name"] != "apply_patch" or not call_id:
        return []
    extra = step.get("extra") or {}
    detail = (extra.get("tool_call_details") or {}).get(call_id) or {}
    status = detail.get("status", extra.get("status"))
    metadata = detail.get("metadata") or extra.get("tool_metadata") or {}
    if status not in (None, "completed") or metadata.get("exit_code", 0) != 0:
        return []
    for result in (step.get("observation") or {}).get("results") or []:
        if result.get("source_call_id") == call_id:
            output = (result.get("content") or "").splitlines()
            if output and output[0] == "Success. Updated the following files:":
                return output[1:]
    return []


def _change_location(steps: list, after: int, deployed: dict[str, int]) -> dict | None:
    for index in range(after + 1, len(steps)):
        step = steps[index]
        if step["source"] != "agent":
            continue
        for number, tool in enumerate(step.get("tool_calls") or []):
            for line in _patch_outputs(step, tool):
                op, _, path = line.partition(" ")
                action = {"A": "Add", "M": "Update"}.get(op)
                header = f"*** {action} File: {path}"
                if (action and path in deployed
                        and header in tool["arguments"]["input"].splitlines()):
                    return dict(step_index=index, tool_index=number,
                                changed_file_index=deployed[path])
    return None


def inspect_trial(trial: Path, receipt: dict, calls: Path) -> dict:
    """Recheck an authorized run against the controller copy. Never certify a claim."""
    trial = trial.resolve()
    record = read_result(trial, receipt["task"], upstream_revision=receipt["upstream_revision"],
                         returncode=receipt["returncode"])
    record.update(receipts_verified=False, trial_checks_passed=False,
                  optimization_attribution="unverified",
                  job_id=receipt["job_id"], trial_id=receipt["trial_id"])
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
        trace = step_prefix(trial) + "agent/trajectory.json"
        trajectory = _object(trial, trace)
        location = _call_location(trajectory, receipt, calls)
        if location is None:
            return dict(record, evidence_error="call_unverified")
        serve = _object(trial, verifier + "oci-layer-rank-0.json")
        deployed = _deployed_changes(trial, record, serve, receipt)
        if not deployed:
            return dict(record, evidence_error="deployment_unverified")
        error = _measurement_error(trial, verifier, record, receipt)
        if error:
            return dict(record, evidence_error=error)
        record.update(receipts_verified=True, call_location=dict(trajectory_file=trace, **location))
        edit = _change_location(trajectory["steps"], location["step_index"], deployed)
        if edit is None:
            return dict(record, evidence_error="no_matching_edit_after_call")
    except _ERRORS:
        return dict(record, evidence_error="missing_or_invalid_evidence")
    return dict(record, trial_checks_passed=True, optimization_attribution="pending_review",
                change_location=edit)


def inspect_run(work: Path, request: dict, receipt: dict) -> dict:
    """Check the controller's private inputs before opening anything from a trial."""
    if any(receipt[k] != value for k, value in request.items()):
        raise ValueError("Receipt does not match the request")
    trial = work / receipt["trial"]
    if (not Path(receipt["trial"]).is_relative_to("jobs")
            or trial.resolve() != trial or not trial.is_relative_to(work / "jobs")):
        raise ValueError("Unexpected trial directory")
    return inspect_trial(trial, receipt, _file(work, "inferrsi/calls.jsonl"))


def _unverified(status: str, **fields) -> dict:
    return dict(status=status, formal=False, receipts_verified=False, trial_checks_passed=False,
                optimization_attribution="unverified", **fields)


def _recheck(work: Path, request: dict, receipt: dict) -> dict:
    try:
        return inspect_run(work, request, receipt)
    except _ERRORS:
        return _unverified("invalid_result", reason="unreadable_run")


def _reconcile(copies: list[tuple[Path, dict, dict]]) -> dict:
    """Compare receipts before opening any trial layers. A disputed key keeps no score."""
    first, *others = copies
    if not others:
        return _recheck(*first)

    _, _, receipt = first
    identity = {"job_id": receipt["job_id"], "trial_id": receipt["trial_id"]}
    original = json.dumps(receipt, sort_keys=True)
    if any(json.dumps(other, sort_keys=True) != original for _, _, other in others):
        return _unverified("invalid_result", **identity, reason="conflicting_receipts")

    row = _recheck(*first)
    if any(_recheck(*copy) != row for copy in others):
        return _unverified("invalid_result", **identity, reason="conflicting_evidence")
    return row


def summarize(outputs: Iterable[Path]) -> list[dict]:
    """Reconcile retained copies in first-seen order, keeping unidentified runs separate."""
    rows = []
    groups = {}
    seen = set()
    for path in outputs:
        try:
            output = path.resolve()
            if output in seen:
                continue
            seen.add(output)
            work = output / "private"
            request = _object(work, "request.json")
            task = request["task"]
            if task not in TASKS:
                raise ValueError
            if _object(output, "result.json")["status"] == "runner_failed":
                rows.append(_unverified("runner_failed", task=task))
                continue
            receipt = _object(work, "receipt.json")
            key = (receipt["job_id"], receipt["trial_id"])
            if not all(isinstance(value, str) and value.strip() for value in key):
                raise ValueError
        except _ERRORS:
            rows.append(_unverified("invalid_result", reason="unreadable_run"))
            continue
        if key not in groups:
            groups[key] = len(rows), []
            rows.append(None)
        _, copies = groups[key]
        copies.append((work, request, receipt))

    for index, copies in groups.values():
        rows[index] = _reconcile(copies)
    return rows
