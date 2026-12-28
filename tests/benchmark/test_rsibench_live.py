"""Offline negative and positive controls. No Harbor, GPU or service credentials required."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
import tarfile
from argparse import Namespace

import pytest

from inferrsi.apps.workflows import external_benchmark, rsibench_live, rsibench_preview
from inferrsi.benchmark.external import rsibench_infra as lite
from inferrsi.benchmark.external import rsibench_trial as evidence

TASK = "infer-qwen3p8-27b"


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def update(path, **fields):
    write(path, json.loads(path.read_bytes()) | fields)


def record_accuracy(verifier, accuracy, **fields):
    gate = {"accuracy": accuracy}
    write(verifier / "gate-result.json", gate)
    update(verifier / "benchmark-summary.json", gate=gate)
    update(verifier / "reward.json", gate_accuracy=accuracy, **fields)


def arguments(tmp_path):
    return Namespace(external_action="run", suite=lite.SUITE, mode="agent", task=TASK,
                     agent="codex", model="example", inferrsi_plugin=tmp_path / "plugin",
                     live=True, print_config=False, output=tmp_path / "out",
                     root=tmp_path / "suite")


@pytest.mark.parametrize("invalid", [
    {"print_config": True}, {"agent": "oracle"}, {"agent": "other"}, {"mode": "oracle"},
    {"model": "model && other"}, {"model": "-v"}, {"inferrsi_plugin": None}, {"task": ""},
    {"runner_arg": ["--help"]}, {"agent_env": ["NAME"]}, {"external_action": "list"},
    {"suite": "openrsi"}, {"suite": "phibench"}, {"live": False, "print_config": True},
])
def test_live_rejected_before_inspect(tmp_path, monkeypatch, invalid):
    args = arguments(tmp_path)
    vars(args).update(invalid)
    monkeypatch.setattr(rsibench_preview, "_inspect", lambda *_: pytest.fail("reached inspect"))
    with pytest.raises(ValueError):
        external_benchmark.command(args)
    assert not args.output.exists()


def test_event_is_execution_not_an_install_or_a_mention():
    def event(command, code=0, kind="command_execution"):
        return "\n".join((
            "unexpected text",
            json.dumps(dict(type="thread.started", thread_id="session")),
            json.dumps(dict(type="item.completed", item=dict(
                command=command, status="completed", exit_code=code, type=kind, id="event"
            ))),
        ))

    entry = evidence.ENTRY
    assert rsibench_live.successful_entry(event(f"/bin/bash -lc '{entry}'")) == {
        "event_id": "event", "session_id": "session", "exit_code": 0,
    }
    for log in [event(f"echo {entry}"), event(entry, 1), event(entry, kind="agent_message"),
                event(entry + " || true"), event(entry.replace("read --task task-performance",
                                                               "--plugin-info"))]:
        assert rsibench_live.successful_entry(log) is None


def plugin_files(plugin):
    for name in rsibench_live._PLUGIN:
        write(plugin / name, "synthetic")
    write(plugin / "plugin.json", dict(name="inferrsi", version="test"))
    write(plugin / "runtime/manifest.json", dict(
        plugin_version="test", host="codex",
        launcher_sha256=evidence.digest(plugin / "runtime/launcher.py"),
        payload_sha256=evidence.digest(plugin / "runtime/payload.zip"),
    ))
    write(plugin / ".env", "SYNTHETIC_UNRELATED_MATERIAL")


def test_single_use_grant_and_private_run(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    plugin_files(args.inferrsi_plugin)
    monkeypatch.setattr(rsibench_live.sys, "platform", "linux")
    monkeypatch.setattr(rsibench_preview, "_inspect", lambda root: {
        "tasks": [dict(task=TASK, effective_resources={})],
    })
    key = "INFERRSI_RSIBENCH_APPROVAL"
    monkeypatch.delenv(key, raising=False)
    for name in rsibench_live._REQUIRED:
        monkeypatch.setenv(name, "FAKE_" + name)
    grant = tmp_path / "approval"
    with pytest.raises(ValueError, match="approval"):
        external_benchmark.command(args)
    write(grant, dict(decision="https://github.com/example/demo/issues/1#issuecomment-1",
                      upstream_revision=lite.REVISION, task="wrong", model=args.model,
                      plugin_sha256=rsibench_live.plugin_digest(args.inferrsi_plugin),
                      timeout_sec=60, inputs_and_budget_verified=True))
    monkeypatch.setenv(key, str(grant))
    with pytest.raises(ValueError, match="approval"):
        external_benchmark.command(args)
    update(grant, task=TASK)
    assert not args.output.exists()

    def compile_job(root, work, args):
        assert not (work / "plugin/.env").exists()

    def timeout(argv, work, env, stdout, stderr, deadline):
        if argv[0] == "/usr/bin/unshare":
            assert argv[-3:] == ["read", "--task", "task-performance"]
            assert not (set(env) & set(rsibench_live._REQUIRED))
            assert env["TMPDIR"] != str(work)
            write(stdout, dict(name="task-performance", instructions="Synthetic instructions"))
            return dict(status="completed", returncode=0, domain_empty=True)
        assert env["HOME"] == str(work / "home") and env["HARBOR_TELEMETRY"] == "0"
        assert "FAKE_" not in str(argv) and "PRIVATE_OTHER" not in env
        return dict(status="timeout", returncode=None, domain_empty=True)

    monkeypatch.setenv("PRIVATE_OTHER", "FAKE_OTHER")
    monkeypatch.setattr(rsibench_preview, "_compile", compile_job)
    monkeypatch.setattr(rsibench_live, "_supervise", timeout)
    record, code = external_benchmark.command(args)
    assert code == 1 and record["status"] == "runner_failed"
    assert record["runner_status"] == "timeout" and not record["trial_checks_passed"]
    assert "FAKE_" not in (args.output / "result.json").read_text()
    args.output = tmp_path / "retry"
    with pytest.raises(ValueError, match="already claimed"):
        external_benchmark.command(args)
    write(args.inferrsi_plugin / "runtime/payload.zip", "different")
    with pytest.raises(ValueError, match="approval"):
        external_benchmark.command(args)


def window_performance():
    """A complete C1 window with one in-flight request at the deadline."""
    counts = dict(finished=1, partial_deadline=1, not_started=1,
                  failure=0, partial_cancelled=0, running=0)
    protocol = dict(arrival_mode="asap", request_rate="inf",
                    measurement_protocol="c1-fixed-window-token-ids-asap-v1")
    window = dict(**protocol, status="deadline", measured=True, counter_valid=True,
                  request_counts=counts, selected_request_count=3, trace_request_count=3,
                  actual_elapsed_wall_sec=60, actual_received_output_tokens=120, output_tps=2)
    return dict(**protocol, window=window, max_concurrency=1, num_prompts=3,
                requests_selected=3, requests_attempted=2, completed=1, partial_deadline=1,
                not_started=1, request_failures=0, output_tokens=120, output_throughput=2,
                request_success_rate=1, window_duration_sec=60, wall_time_sec=60)


def make_trial(tmp, task, step, *, changed="engine.py"):
    trial = tmp / "trial"
    p = trial / "steps/optimize" if step else trial
    write(trial / "config.json", dict(job_id="job", task=dict(path="tasks/" + task),
                                     agent=dict(import_path=evidence.ADAPTER, model_name="example"),
                                     verifier=dict(kwargs=dict(mode="score"))))
    write(trial / "result.json", dict(id="trial", task_name=task, task_checksum="checksum",
                                     agent_info=dict(name="codex")))
    write(trial / "lock.json", dict(task=dict(digest="task-digest")))
    tool = dict(function_name="exec_command", tool_call_id="call",
                arguments=dict(cmd=evidence.ENTRY))
    observation = dict(results=[dict(source_call_id="call", content="SYNTHETIC_PRIVATE_TRACE")])
    patch = ("*** Begin Patch\n*** Update File: /work/engine/engine.py\n@@\n"
             "-batch_size = 1\n+batch_size = 2\n*** End Patch")
    edit = dict(function_name="apply_patch", tool_call_id="edit", arguments=dict(input=patch))
    edited = dict(source_call_id="edit", content=(
        "Success. Updated the following files:\nM /work/engine/engine.py\n"))
    write(p / "agent/trajectory.json", dict(session_id="s", steps=[
        dict(source="agent", tool_calls=[tool], observation=observation),
        dict(source="agent", tool_calls=[edit], observation=dict(results=[edited]),
             extra=dict(tool_call_details={"edit": dict(status="completed",
                                                        metadata=dict(exit_code=0))}))]))
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as tar:
        tar.addfile(tarfile.TarInfo("work/engine/launch.sh"))
        member = tarfile.TarInfo("work/engine/" + changed)
        content = b"Release notes\n" if changed == "README.md" else b"batch_size = 2\n"
        member.size = len(content)
        tar.addfile(member, io.BytesIO(content))
    layer = gzip.compress(blob.getvalue())
    digests = dict(layer_sha256="sha256:" + hashlib.sha256(layer).hexdigest(),
                   diff_id="sha256:" + hashlib.sha256(blob.getvalue()).hexdigest())
    write(p / "artifacts/patch-metadata.json", dict(
        **digests, base_commit="base", baseline_tree="clean", final_tree="modified",
        changed_files=[changed], layer_artifact="submit_oci.tar.gz"))
    (p / "artifacts/submit_oci.tar.gz").write_bytes(layer)
    write(p / "verifier/oci-layer-rank-0.json", dict(rank=0, **digests))
    write(p / "verifier/runtime-lifecycle.json", dict(runtime_spec_sha256="runtime",
                                                      serve_terminal_status=0))
    write(p / "verifier/baseline-usage.json", dict(
        mode="score", used_for_score=True, baseline_output_throughput=2,
        policy="reuse_resources", baseline_source="test"))
    gate = {"accuracy": 0.9}
    write(p / "verifier/gate-result.json", gate)
    perf = (window_performance() if task in (TASK, "infer-museglimmer-30b") else
            dict(output_throughput=2, request_success_rate=1, wall_time_sec=60))
    write(p / "verifier/benchmark-summary.json", dict(gate=gate, performance=perf))
    write(p / "verifier/reward.json", dict(
        gate_accuracy=0.9, output_throughput=2, request_success_rate=1, benchmark_wall_time_sec=60,
        deploy_success=1, performance_score=1, reward=1, accuracy_within_tolerance=1,
        grm_succ_quality=1, sol_score=0.5, sol_score_valid=1, sol_score_status="computed"))
    identity = dict(job_id="job", trial_id="trial", task_digest="task-digest",
                    plugin_sha256="build", plugin_version="test")
    calls = tmp / "inferrsi/calls.jsonl"
    write(calls, dict(**identity, call_id="call", session_id="s", exit_code=0))
    receipt = dict(**identity, task=task, upstream_revision=lite.REVISION, returncode=0,
                   task_checksum="checksum", model="example", calls_sha256=evidence.digest(calls),
                   engine_repo="/work/engine", launch_sha256="original",
                   baseline_policy="reuse_resources", baseline_source="test", baseline_throughput=2,
                   accuracy_rule=dict(center=0.8, tolerance=0.05, comparison="lower_bound"),
                   harbor_scores=dict(performance_score=1, reward=1, sol_score=0.5,
                                      sol_score_valid=1),
                   full_window_sec=perf.get("window_duration_sec"), runtime_sha256="runtime",
                   files=evidence.fingerprints(trial))
    return trial, p, receipt, calls


@pytest.mark.parametrize("task", lite.TASKS)
@pytest.mark.parametrize("step", [True, False])
def test_receipt_bound_to_one_trial(tmp_path, task, step):
    trial, p, receipt, calls = make_trial(tmp_path, task, step)
    result = evidence.inspect_trial(trial, receipt, calls)
    assert result["trial_checks_passed"] and result["status"] == "graded" and not result["formal"]
    assert result["optimization_attribution"] == "pending_review"
    assert result["receipts_verified"] is True
    assert result["change_location"] == dict(step_index=1, tool_index=0, changed_file_index=0)
    assert result["call_location"] == dict(
        trajectory_file=(p / "agent/trajectory.json").relative_to(trial).as_posix(),
        step_index=0, tool_index=0)
    assert "SYNTHETIC_PRIVATE_TRACE" not in json.dumps(result)
    reward = p / "verifier/reward.json"
    record_accuracy(p / "verifier", 0.5, reward=0, sol_score=0, accuracy_within_tolerance=0)
    wrong = evidence.inspect_trial(trial, receipt, calls)
    assert wrong["status"] == "graded" and wrong["evidence_error"] == "trial_mismatch"
    receipt.update(files=evidence.fingerprints(trial))
    assert not evidence.inspect_trial(trial, receipt, calls)["trial_checks_passed"]
    receipt["harbor_scores"].update(reward=0, sol_score=0)
    zero = evidence.inspect_trial(trial, receipt, calls)
    assert zero["trial_checks_passed"] and zero["reward"] == 0
    update(reward, grm_error="SYNTHETIC_JUDGE_ERROR")
    missing = evidence.inspect_trial(trial, receipt, calls)
    assert missing["status"] == "ungraded" and not missing["trial_checks_passed"]
    assert "SYNTHETIC_JUDGE_ERROR" not in json.dumps(missing)


@pytest.mark.parametrize("case", [
    "unrelated_submission", "read_only", "edit_before_read", "failed_patch",
    "wrong_tool_id", "mentioned_only", "wrong_patch_path", "wrong_output_path",
    "same_step", "failed_status",
])
def test_successful_read_does_not_establish_attribution(tmp_path, case):
    changed = "README.md" if case == "unrelated_submission" else "engine.py"
    trial, p, receipt, calls = make_trial(tmp_path, TASK, True, changed=changed)
    trace = p / "agent/trajectory.json"
    steps = json.loads(trace.read_bytes())["steps"]
    steps[0]["observation"]["results"][0]["content"] = "Tune the engine's batching policy."
    tool = steps[1]["tool_calls"][0]
    observation = steps[1]["observation"]["results"][0]
    if case == "read_only":
        steps.pop()
    elif case == "edit_before_read":
        steps.reverse()
    elif case == "failed_patch":
        steps[1]["extra"]["tool_call_details"]["edit"]["metadata"]["exit_code"] = 1
    elif case == "failed_status":
        steps[1]["extra"]["tool_call_details"]["edit"]["status"] = "failed"
    elif case == "same_step":
        steps[0]["tool_calls"].append(tool)
        steps[0]["observation"]["results"].append(observation)
        steps.pop()
    elif case == "wrong_tool_id":
        observation["source_call_id"] = "other"
    elif case == "mentioned_only":
        steps[1] = dict(source="agent", message="I edited /work/engine/engine.py.")
    elif case == "wrong_patch_path":
        tool["arguments"]["input"] = tool["arguments"]["input"].replace("engine.py", "other.py")
    elif case == "wrong_output_path":
        observation["content"] = observation["content"].replace("engine.py", "other.py")
    update(trace, steps=steps)
    receipt["files"] = evidence.fingerprints(trial)
    result = evidence.inspect_trial(trial, receipt, calls)
    assert result["receipts_verified"] and result["status"] == "graded"
    assert not result["trial_checks_passed"]
    assert result["evidence_error"] == "no_matching_edit_after_call"
    assert result["optimization_attribution"] == "unverified"
    assert not result["formal"] and "evidence_complete" not in result
    assert "batching policy" not in json.dumps(result)


@pytest.mark.parametrize("change", [
    "no_call", "other_session", "other_plugin", "other_job", "other_snapshot", "other_model",
    "oracle", "failed_call", "missing_deploy", "diff_id", "deployment_failed", "short_window",
    "service_mismatch", "summary_mismatch", "missing_trajectory", "malformed_layer",
    "cleanup_missing", "runtime_mismatch", "zero_without_veto", "baseline_mismatch",
    "unchanged_launch", "unknown_file",
])
def test_missing_or_contradictory_at_collection(tmp_path, change):
    trial, p, receipt, calls = make_trial(tmp_path, TASK, False)
    verifier = p / "verifier"
    if change == "no_call":
        calls.write_bytes(b"")
    elif change == "other_session":
        update(calls, session_id="different")
    elif change == "cleanup_missing":
        update(verifier / "runtime-lifecycle.json", serve_terminal_status=None)
    elif change == "runtime_mismatch":
        receipt["runtime_sha256"] = "different"
    elif change == "baseline_mismatch":
        update(verifier / "baseline-usage.json", baseline_source="different")
    elif change == "unchanged_launch":
        receipt["launch_sha256"] = hashlib.sha256(b"").hexdigest()
        update(p / "artifacts/patch-metadata.json", changed_files=["launch.sh"])
    elif change == "unknown_file":
        update(p / "artifacts/patch-metadata.json", changed_files=["unrelated.py"])
    elif change == "zero_without_veto":
        receipt["harbor_scores"].update(reward=0, sol_score=0, performance_score=0)
        update(verifier / "reward.json", performance_score=0, reward=0, sol_score=0,
               output_throughput=0)
        perf = window_performance()
        perf.update(output_tokens=0, output_throughput=0, completed=0, not_started=2,
                    requests_attempted=1)
        perf["window"].update(actual_received_output_tokens=0, output_tps=0)
        perf["window"]["request_counts"].update(finished=0, not_started=2)
        update(verifier / "benchmark-summary.json", performance=perf)
    elif change == "other_plugin":
        update(calls, plugin_sha256="different")
    elif change == "other_job":
        update(trial / "config.json", job_id="different")
    elif change == "other_snapshot":
        update(trial / "lock.json", task=dict(digest="different"))
    elif change == "other_model":
        receipt["model"] = "different"
    elif change == "oracle":
        update(trial / "result.json", agent_info=dict(name="oracle"))
    elif change == "failed_call":
        update(calls, exit_code=1)
    elif change == "missing_deploy":
        (verifier / "oci-layer-rank-0.json").unlink()
    elif change == "diff_id":
        wrong = "sha256:" + "b" * 64
        update(p / "artifacts/patch-metadata.json", diff_id=wrong)
        update(verifier / "oci-layer-rank-0.json", diff_id=wrong)
    elif change == "deployment_failed":
        receipt["harbor_scores"].update(reward=0, sol_score=0, performance_score=0)
        update(verifier / "reward.json", deploy_success=0, performance_score=0,
               reward=0, sol_score=0)
    elif change == "short_window":
        receipt["full_window_sec"] = 120
    elif change == "service_mismatch":
        update(verifier / "oci-layer-rank-0.json", layer_sha256="different")
    elif change == "summary_mismatch":
        update(verifier / "gate-result.json", accuracy=0)
    elif change == "missing_trajectory":
        (p / "agent/trajectory.json").unlink()
    elif change == "malformed_layer":
        layer = p / "artifacts/submit_oci.tar.gz"
        layer.write_bytes(b"malformed")
        update(p / "artifacts/patch-metadata.json", layer_sha256="sha256:" + evidence.digest(layer))
    receipt.update(files=evidence.fingerprints(trial), calls_sha256=evidence.digest(calls))
    result = evidence.inspect_trial(trial, receipt, calls)
    assert not result["trial_checks_passed"] and result["formal"] is False
    assert result["optimization_attribution"] == "unverified"
    assert result["status"] == "graded" and result["evidence_error"]


def test_summary_isolates_failures_and_rejects_conflicting_replays(tmp_path):
    out = tmp_path / "out"
    private = out / "private"
    trial, _, receipt, calls = make_trial(private / "jobs", TASK, True)
    dest = private / "inferrsi/calls.jsonl"
    dest.parent.mkdir()
    calls.rename(dest)
    write(out / "result.json", dict(status="graded"))
    write(private / "request.json", dict(task=TASK))
    write(private / "receipt.json", dict(receipt, trial="jobs/trial"))
    replay = tmp_path / "replay"
    shutil.copytree(out, replay)
    invalid = tmp_path / "missing"
    failed = tmp_path / "failed"
    write(failed / "private/request.json", dict(task=TASK))
    write(failed / "result.json", dict(status="runner_failed"))
    rows = evidence.summarize([invalid, out, failed, replay, out])
    assert [row["status"] for row in rows] == ["invalid_result", "graded", "runner_failed"]
    assert rows[1]["trial_checks_passed"]
    assert rows[1]["optimization_attribution"] == "pending_review"
    update(replay / "private/receipt.json", plugin_sha256="another")
    conflict, = evidence.summarize([out, replay])
    assert conflict["reason"] == "conflicting_receipts" and "reward" not in conflict
    update(trial / "result.json", step_results=[{"exception_info": {"type": "timeout"}}])
    row = evidence.inspect_trial(trial, receipt, dest)
    assert row["status"] == "runner_failed" and not row["trial_checks_passed"]


def test_undefined_sol_with_zero_is_invalid(tmp_path):
    trial, step, receipt, calls = make_trial(tmp_path, TASK, False)
    update(step / "verifier/reward.json", reward=0, accuracy_within_tolerance=0,
           sol_score=None, sol_score_valid=0,
           sol_score_status="undefined_nonpositive_or_nonfinite_denominator")
    row = evidence.inspect_trial(trial, receipt, calls)
    assert row["status"] == "invalid_result" and not row["trial_checks_passed"]
