"""End-to-end managed CPU acceptance tests for Issue #883 (ordinary & service_reuse)."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.benchmark import registry
from inferrsi.harness import evaluator
from inferrsi.harness.evaluator import _l1_gate as l1_gate
from inferrsi.harness.evaluator import _static_check as static_check
from inferrsi.harness.executor.candidates import identity
from inferrsi.harness.manager import (
    StartBenchmarkSession,
    _l1_worker,
    _round_worker,
    _static_round,
    run_session,
)
from inferrsi.harness.manager import _state as optimization
from inferrsi.harness.records.artifact_primitives import file_lock
from inferrsi.harness.records.atomic_json import atomic_write_json
from inferrsi.knowledge.ranking_policy import managed_ranking_policy
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.service_reuse import begin, call, submit
from tests.fixtures.service_reuse import campaign as campaign  # noqa: F401

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Pre-check uses Git snapshots")


def _make_dir_project(tmp_path: Path, baseline_files: dict[str, str]):
    repo = tmp_path / "proj"
    repo.mkdir()
    for rel, content in baseline_files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    protocol = tmp_path / "protocol"
    protocol.mkdir()
    (protocol / "measure.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "cand = Path(sys.argv[1])\n"
        "side = cand.name\n"
        "flag = (cand / 'scheduler/FAIL_DOWNSTREAM').exists()\n"
        "out = Path(sys.argv[2])\n"
        "out.write_text(json.dumps({'latency_ms': 10.0 if side == 'baseline' else (20.0 if flag else 5.0)}))\n",
        encoding="utf-8",
    )
    (protocol / "quality.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "cand = Path(sys.argv[1])\n"
        "flag = (cand / 'scheduler/FAIL_DOWNSTREAM').exists()\n"
        "Path(sys.argv[2]).write_text(json.dumps({'accuracy': not flag, 'dataset': 'synth'}))\n",
        encoding="utf-8",
    )
    instructions = tmp_path / "INSTRUCTIONS.md"
    instructions.write_text("# Instructions\n", encoding="utf-8")
    return repo, protocol, instructions


def _start_abba_args(
    session_dir: Path, repo: Path, protocol: Path, proto_md: Path, instructions: Path,
    include: list[str], extra: list[str],
):
    args = [
        "session", "start", "project",
        "--session", str(session_dir),
        "--repo", str(repo),
        "--protocol", str(proto_md),
        "--instructions", str(instructions),
        "--rounds", "3",
        "--max-minutes", "5",
        "--evaluation-timeout-seconds", "15",
        "--evaluation-mode", "abba",
        "--metric-key", "latency_ms",
        "--metric-unit", "ms",
        "--quality-key", "accuracy",
        "--quality-benchmark", "synth",
        "--scope", "op",
        "--direction", "minimize",
        "--min-improvement-pct", "10",
        "--repetitions", "2",
        "--warmups", "0",
        "--measure-command", f"python3 {protocol / 'measure.py'} {{result}}",
        "--quality-command", f"python3 {protocol / 'quality.py'} {{result}}",
    ]
    for pattern in include:
        args += ["--include", pattern]
    return args + extra


def _make_benchmark_task(tmp_path: Path, monkeypatch):
    library = tmp_path / "library"
    task = library / "precheck-bench"
    task.mkdir(parents=True)
    (library / "index.json").write_text(
        json.dumps({"schema_version": 1, "packages": [task.name]}), encoding="utf-8"
    )
    (task / "TASK.md").write_text("Synthetic benchmark\n", encoding="utf-8")
    (task / "baseline.py").write_text("FACTOR = 1\n", encoding="utf-8")
    (task / "optimization.py").write_text(
        "import json\n"
        "def validate_arguments(args):\n    assert not args\n    return {}\n"
        "def arguments(candidate, output, settings):\n    return [str(candidate), str(output)]\n"
        "def assess(directory, settings, execution):\n"
        "    return json.loads((directory / 'measurement/result.json').read_text())\n",
        encoding="utf-8",
    )
    (task / "benchmark.py").write_text(
        "import json, runpy, sys\nfrom pathlib import Path\n"
        "value = runpy.run_path(sys.argv[1])['FACTOR']\n"
        "output = Path(sys.argv[2])\noutput.mkdir()\n"
        "with Path('calls.log').open('a') as stream:\n    stream.write(str(value) + '\\n')\n"
        "ok = value > 0\n"
        "result = {'status': 'completed' if ok else 'candidate_failure',\n"
        "          'verdict': 'PASS' if ok else 'FAIL', 'score': value if ok else None}\n"
        "(output / 'result.json').write_text(json.dumps(result))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(registry, "_library_root", lambda: library)
    return task


def _start_benchmark_cli(task, root: Path, capsys, extra: list[str]):
    assert main([
        "benchmarks", "session", "start", task.name,
        "--session", str(root),
        "--rounds", "3",
        "--max-minutes", "5",
        "--evaluation-timeout-seconds", "15",
        "--condition", "test-cond",
        "--evaluation-args", "",
        *extra,
    ]) == 0
    capsys.readouterr()
    assert main(diagnosis_args(root, "benchmarks", "session")) == 0
    capsys.readouterr()


def test_level_selection_invalid_rejection_and_legacy_plan_compatibility(
    tmp_path, capsys, monkeypatch
):
    task = _make_benchmark_task(tmp_path, monkeypatch)

    # CLI invalid value fails before session creation.
    bad_root = tmp_path / "bad-cli"
    with pytest.raises(SystemExit) as exc:
        main([
            "benchmarks", "session", "start", task.name,
            "--session", str(bad_root), "--rounds", "2", "--max-minutes", "5",
            "--evaluation-timeout-seconds", "10", "--condition", "c",
            "--evaluation-args", "", "--candidate-pre-check", "l2",
        ])
    assert exc.value.code == 2
    assert not bad_root.exists()

    # Python invalid value and conflict fail before attempt/session creation.
    bad_py = tmp_path / "bad-py"
    for kwargs in (
        {"candidate_pre_check": "l2"},
        {"candidate_pre_check": "l1", "candidate_static_check": True},
        {"l1_probe_timeout_seconds": 30.0},
    ):
        with pytest.raises(ValueError):
            run_session(
                StartBenchmarkSession(
                    session=bad_py, task=task.name, evaluation_args="",
                    rounds=2, max_minutes=5, evaluation_timeout_seconds=10,
                    condition="c", **kwargs,
                ),
                    ranking_policy_for=managed_ranking_policy,
                    assess_packaged=lambda *a, **kw: {},
                task_source=task,
            )
        assert not bad_py.exists()

    # Disabled mode writes zero pre_check_report.json and makes zero static/L1 calls.
    off_calls: list[str] = []
    monkeypatch.setattr(_static_round, "scan", lambda *a: off_calls.append("l0"))
    monkeypatch.setattr(_static_round, "scan_handoff", lambda *a, **kw: off_calls.append("l0h"))
    monkeypatch.setattr(_l1_worker, "dispatch", lambda *a: off_calls.append("l1"))
    off_root = tmp_path / "off-session"
    _start_benchmark_cli(task, off_root, capsys, [])
    (off_root / "work/candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
    assert main([
        "benchmarks", "session", "round", "--session", str(off_root),
        "--candidate", str(off_root / "work/candidate.py"), "--hypothesis", "off",
    ]) == 0
    off_res = json.loads(capsys.readouterr().out)
    assert not off_calls
    assert not (off_root / off_res["latest_observation"]["path"] / "pre_check_report.json").exists()

    # Legacy plan without candidate_pre_check: enabled -> l0, disabled -> off.
    legacy_root = tmp_path / "legacy-enabled"
    _start_benchmark_cli(task, legacy_root, capsys, ["--candidate-static-check"])
    plan_path = legacy_root / "plan.json"
    plan = json.loads(plan_path.read_bytes())
    plan.pop("candidate_pre_check", None)
    assert _static_round.effective_level(plan) == "l0"
    assert _static_round.effective_level({}) is None


def test_l1_report_contract_l0_reject_short_circuit_and_syntax_diagnostic(
    tmp_path, capsys, monkeypatch
):
    repo, protocol, instructions = _make_dir_project(
        tmp_path,
        {
            "operators/scale.py": "def scale(x):\n    return x\n",
            "kernels/reduce.cu": "__global__ void k() {}\n",
            "models/layer.py": "def forward(x):\n    return x\n",
            "scheduler/sched.py": "def pick(n):\n    return n\n",
        },
    )
    sess = tmp_path / "abba-l1"
    include = ["operators", "kernels", "models", "scheduler"]
    from inferrsi.harness.manager import StartProjectSession

    run_session(
        StartProjectSession(
            session=sess, repo=repo, include=include, protocol=protocol,
            instructions=instructions, rounds=4, max_minutes=5,
            evaluation_timeout_seconds=15, condition="c",
            evaluation_mode="abba",
            measure_command='"{python}" "{protocol}/measure.py" "{candidate}" "{result}"',
            quality_command='"{python}" "{protocol}/quality.py" "{candidate}" "{result}"',
            metric_key="latency_ms", metric_unit="ms", quality_key="accuracy",
            quality_benchmark="synth", scope="op", direction="minimize",
            min_improvement_pct=10.0, repetitions=2, warmups=0,
            candidate_pre_check="l1",
        ),
        ranking_policy_for=managed_ranking_policy,
        assess_packaged=lambda *a, **kw: {},
    )
    assert main(diagnosis_args(sess, "session")) == 0
    capsys.readouterr()

    l1_calls: list[str] = []
    downstream_calls: list[str] = []
    monkeypatch.setattr(_l1_worker, "dispatch", lambda *a: (l1_calls.append("l1"), ("finished", None))[1])
    orig_round_dispatch = _round_worker.dispatch

    def tracked_downstream(root, pending, deadline):
        downstream_calls.append(pending["attempt_id"])
        return orig_round_dispatch(root, pending, deadline)

    monkeypatch.setattr(_round_worker, "dispatch", tracked_downstream)

    # 1) A+B candidate with L0 BLOCK -> immediate FAIL, 0 L1 calls, 0 downstream calls, 1 round.
    (repo / "kernels/reduce.cu").write_text(
        "__global__ void k(int seq_len) { if (seq_len == 463) {} }\n", encoding="utf-8"
    )
    (repo / "models/layer.py").write_text("def forward(x):\n    return x + 1\n", encoding="utf-8")
    assert main([
        "session", "round", "--session", str(sess), "--candidate", str(repo),
        "--hypothesis", "A+B blocked at L0",
    ]) == 0
    r1 = json.loads(capsys.readouterr().out)
    assert r1["completed_rounds"] == 1
    assert r1["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert not l1_calls and not downstream_calls
    att1 = sess / r1["latest_observation"]["path"]
    rep1 = json.loads((att1 / "pre_check_report.json").read_bytes())
    assert set(rep1) == {"candidate_pre_check", "verdict", "feedback"}
    assert rep1["candidate_pre_check"] == "l1" and rep1["verdict"] == "FAIL"
    assert not (att1 / "static-check.json").exists()
    assert not list(att1.glob("static-report-*.json"))
    # Recover must still leave L1/downstream calls at zero.
    assert main(["session", "recover", "--session", str(sess)]) == 0
    capsys.readouterr()
    assert not l1_calls and not downstream_calls

    # 2) Python syntax error at L0 -> exact diagnostic in pre_check_report.json, 0 L1 calls.
    (repo / "kernels/reduce.cu").write_text("__global__ void k() {}\n", encoding="utf-8")
    (repo / "models/layer.py").write_text("def forward(x):\n    return x\n", encoding="utf-8")
    (repo / "operators/scale.py").write_text("def scale(x)\n    return x\n", encoding="utf-8")
    assert main([
        "session", "round", "--session", str(sess), "--candidate", str(repo),
        "--hypothesis", "Syntax error",
    ]) == 0
    r2 = json.loads(capsys.readouterr().out)
    att2 = sess / r2["latest_observation"]["path"]
    rep2 = json.loads((att2 / "pre_check_report.json").read_bytes())
    assert rep2 == {
        "candidate_pre_check": "l1",
        "verdict": "FAIL",
        "feedback": "operators/scale.py:1:13：语法错误，函数定义末尾缺少冒号。",
    }
    assert not l1_calls and not downstream_calls

    # 3) Clean pure R2 candidate -> static_only PASS, 0 L1 device calls, downstream runs!
    (repo / "operators/scale.py").write_text("def scale(x):\n    return x\n", encoding="utf-8")
    (repo / "scheduler/sched.py").write_text("def pick(n):\n    return n + 1\n", encoding="utf-8")
    assert main([
        "session", "round", "--session", str(sess), "--candidate", str(repo),
        "--hypothesis", "Clean R2 static-only PASS",
    ]) == 0
    r3 = json.loads(capsys.readouterr().out)
    assert not l1_calls
    assert len(downstream_calls) == 1
    assert r3["latest_observation"]["pre_check"] == {
        "candidate_pre_check": "l1",
        "verdict": "PASS",
        "feedback": l1_gate.L1_FEEDBACK["PASS"],
        "pre_check_status": "预检通过",
        "downstream_status": "下游评测通过",
    }
    att3 = sess / r3["latest_observation"]["path"]
    rep3_bytes = (att3 / "pre_check_report.json").read_bytes()
    assert json.loads(rep3_bytes) == {
        "candidate_pre_check": "l1",
        "verdict": "PASS",
        "feedback": l1_gate.L1_FEEDBACK["PASS"],
    }

    # 4) Clean R2 PASS + downstream FAIL -> separate labels, pre_check_report.json bytes unchanged!
    (repo / "scheduler/sched.py").write_text("def pick(n):\n    return n + 2\n", encoding="utf-8")
    (repo / "scheduler/FAIL_DOWNSTREAM").write_text("1", encoding="utf-8")
    assert main([
        "session", "round", "--session", str(sess), "--candidate", str(repo),
        "--hypothesis", "R2 PASS but downstream fails",
    ]) == 0
    r4 = json.loads(capsys.readouterr().out)
    att4 = sess / r4["latest_observation"]["path"]
    rep4_bytes = (att4 / "pre_check_report.json").read_bytes()
    assert json.loads(rep4_bytes)["verdict"] == "PASS"
    assert r4["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert r4["latest_observation"]["pre_check"]["pre_check_status"] == "预检通过"
    assert r4["latest_observation"]["pre_check"]["downstream_status"] == "下游验证失败"
    assert (att4 / "pre_check_report.json").read_bytes() == rep4_bytes


def test_l1_compile_fail_private_sentinel_isolation_and_l0_timeout_stages(
    tmp_path, capsys, monkeypatch
):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    sess = tmp_path / "bench-l1"
    _start_benchmark_cli(
        task, sess, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/reduce.cpp",
         "--static-check-timeout-seconds", "0.5", "--l1-probe-timeout-seconds", "1.0"],
    )

    # 1) Compile error at L1 -> FAIL with exact diagnostic, 0 downstream calls, no private leak.
    def fake_handoff(inputs, deadline, cancellation, *, options):
        return {
            "handoff_version": 1,
            "attempt_id": options["attempt_id"],
            "baseline_id": inputs[2],
            "snapshot_id": inputs[3],
            "workload_id": options["workload_id"],
            "rules_version": inputs[4],
            "deadline": deadline,
            "raw_status": "PASS",
            "passed": True,
            "block_count": 0,
            "warn_count": 1,
            "coverage_errors": [],
            "verification_id": "v1",
            "policy_id": "p1",
            "gate_id": "g1",
            "candidate_files": ["kernels/reduce.cpp"],
            "route": {
                "matched_buckets": ["R1_kernel"],
                "escalated_by_reverse_dep": [],
                "suggested_stages": ["L1_microbench", "GPU/NPU实测"],
                "suggested_cache_mode": "overlay_kernel_only",
                "file_buckets": {"kernels/reduce.cpp": ["R1_kernel"]},
                "suggested_invalidate_artifacts": ["kernel"],
            },
            "findings": [{
                "file": "kernels/reduce.cpp", "line": 2, "lang": "cpp_cuda_ascend",
                "rule_id": "CPP_SHAPE_BRANCH", "severity": "WARN",
                "risk_category": "shape", "message": "PRIVATE_SENTINEL_MSG",
                "critic_hint": "PRIVATE_SENTINEL_HINT",
            }],
            "suggested_checks": ["completed_work_timing", "reference_correctness"],
            "production_complexity_increases": {},
            "added_branch_complexity": 0,
            "source_diagnostic": None,
        }

    def fake_l1_compile_fail(root, pending, l1_deadline, eval_deadline):
        directory = root / pending["path"]
        receipt = {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["pre_check"]["snapshot_id"],
            "status": "finished",
            "cleanup_verified": True,
            "finished_at": time.time(),
            "evidence": {
                "status": "compile_failed",
                "compile_error": {
                    "stderr": (
                        "kernels/reduce.cpp:2:10: error: 'tile_width' was not declared\n"
                        "/private/eval/secret.cpp:9:1: note: PRIVATE_SENTINEL_STDERR\n"
                    ),
                    "candidate_root": str(directory),
                },
                "device_executed": False,
                "cleanup_verified": True,
            },
        }
        atomic_write_json(directory / _l1_worker.FINISHED, receipt)
        return "finished", receipt

    with monkeypatch.context() as hook:
        hook.setattr(_static_round, "scan_handoff", fake_handoff)
        hook.setattr(_l1_worker, "dispatch", fake_l1_compile_fail)
        (sess / "work/candidate.py").write_text("FACTOR = 3\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess),
            "--candidate", str(sess / "work/candidate.py"), "--hypothesis", "compile fail",
        ]) == 0
        out_raw = capsys.readouterr().out
        for sentinel in ("PRIVATE_SENTINEL_MSG", "PRIVATE_SENTINEL_HINT", "PRIVATE_SENTINEL_STDERR"):
            assert sentinel not in out_raw
        res = json.loads(out_raw)
        assert res["latest_observation"]["assessment"]["verdict"] == "FAIL"
        assert res["latest_observation"]["pre_check"]["feedback"] == (
            "kernels/reduce.cpp:2:10：编译错误，标识符 tile_width 未声明。"
        )
        assert not (sess / "calls.log").exists()

    # 2) L0 static timeout under L1 -> downstream in_progress, pass, and fail stage labels!
    for factor, expected_ds_label, expected_verdict in (
        (4, "下游评测通过", "PASS"),
        (-1, "下游评测失败", "FAIL"),
    ):
        sess_t = tmp_path / f"bench-l0-to-{factor}"
        _start_benchmark_cli(
            task, sess_t, capsys,
            ["--candidate-pre-check", "l1", "--static-check-timeout-seconds", "0.05"],
        )
        l1_called: list[str] = []
        monkeypatch.setattr(_l1_worker, "dispatch", lambda *a: l1_called.append("l1"))

        def slow_incomplete(*args, **kwargs):
            time.sleep(0.08)
            return {"status": "waiting", "coverage_gaps": 1}

        orig_dispatch = _round_worker.dispatch
        seen_in_progress: list[dict] = []

        def inspect_in_progress(root, pending, deadline):
            seen_in_progress.append(optimization.status(root))
            return orig_dispatch(root, pending, deadline)

        with monkeypatch.context() as hook:
            hook.setattr(_static_round, "scan_handoff", slow_incomplete)
            hook.setattr(_round_worker, "dispatch", inspect_in_progress)
            (sess_t / "work/candidate.py").write_text(f"FACTOR = {factor}\n", encoding="utf-8")
            assert main([
                "benchmarks", "session", "round", "--session", str(sess_t),
                "--candidate", str(sess_t / "work/candidate.py"), "--hypothesis", "l0 timeout",
            ]) == 0
            out = json.loads(capsys.readouterr().out)
        assert not l1_called
        assert len(seen_in_progress) == 1
        assert seen_in_progress[0]["pending"]["pre_check"]["pre_check_status"] == "预检超时"
        assert seen_in_progress[0]["pending"]["pre_check"]["downstream_status"] == "下游评测进行中"
        obs = out["latest_observation"]
        assert obs["assessment"]["verdict"] == expected_verdict
        assert obs["pre_check"]["pre_check_status"] == "预检超时"
        assert obs["pre_check"]["downstream_status"] == expected_ds_label
        rep_path = sess_t / obs["path"] / "pre_check_report.json"
        assert json.loads(rep_path.read_bytes()) == {
            "candidate_pre_check": "l1",
            "verdict": "timeout",
            "feedback": static_check.FEEDBACK["timeout"],
        }


def test_l1_probe_timeout_missing_assets_cleanup_and_recovery_service_and_ordinary(
    campaign, tmp_path, capsys, monkeypatch  # noqa: F811
):
    # Service-reuse path: L1 enabled, R1 candidate hits missing_assets -> INCONCLUSIVE -> downstream runs!
    campaign["start"] += ["--candidate-pre-check", "l1", "--l1-probe-timeout-seconds", "0.5"]
    begin(campaign)
    root = campaign["root"]
    repo = campaign["repo"]
    # Touch a file matching R1_kernel (csrc/op.cu) to trigger L1_A probe.
    (repo / "csrc").mkdir(exist_ok=True)
    (repo / "csrc/op.cu").write_text("__global__ void f() {}\n", encoding="utf-8")
    # Also ensure candidate_includes includes csrc/** in the fixture? Check fixture:
    # Fixture includes engine.py only -> let's edit engine.py (unclassified fallback = R3_model_graph -> L1_B!).
    (repo / "engine.py").write_text(
        "CONFIG = {'version':'r3-missing-assets','a':80,'b':80,'quality':1}\n", encoding="utf-8"
    )
    r1 = call(campaign, "round", "--candidate", repo, "--hypothesis", "R3 missing assets")
    row1 = r1["latest_observation"]
    assert row1["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert row1["pre_check"]["feedback"] == l1_gate.L1_FEEDBACK["INCONCLUSIVE"]
    assert row1["pre_check"]["pre_check_status"] == "预检未形成结论"
    assert row1["pre_check"]["downstream_status"] == "下游评测通过"
    assert row1["assessment"]["verdict"] == "PASS"
    rep1_path = root / row1["path"] / "pre_check_report.json"
    rep1_bytes = rep1_path.read_bytes()

    # Delete pre_check_report.json and recover -> reconstructed byte-for-byte without rerunning L0/L1.
    rep1_path.unlink()
    # Recover on settled attempt (via retain_record or explicit recovery on pending settled state).
    _static_round.retain_record(root, json.loads((root / row1["path"] / "observation.json").read_bytes()))
    assert rep1_path.read_bytes() == rep1_bytes

    # Simulate interruption AFTER L1 probe accepted without FINISHED (unconfirmed cleanup!).
    (repo / "engine.py").write_text(
        "CONFIG = {'version':'r3-crash-cleanup','a':60,'b':60,'quality':1}\n", encoding="utf-8"
    )
    with monkeypatch.context() as hook:
        def crash_mid_l1(root_dir, pending, l1_deadline, eval_deadline):
            directory = root_dir / pending["path"]
            atomic_write_json(directory / _l1_worker.ACCEPTED, {
                "attempt_id": pending["attempt_id"],
                "snapshot_id": pending["pre_check"]["snapshot_id"],
                "accepted_at": time.time(),
            })
            return "unconfirmed_cleanup", None

        hook.setattr(_l1_worker, "dispatch", crash_mid_l1)
        downstream_launched: list[str] = []
        hook.setattr(_round_worker, "dispatch", lambda *a: downstream_launched.append("ds") or "running")
        blocked_res = call(campaign, "round", "--candidate", repo, "--hypothesis", "crash during L1", expected=2)
    assert blocked_res["state"] == "blocked"
    assert not downstream_launched
    pending_att = blocked_res["pending"]

    # Recover without cleanup receipt must STILL block downstream.
    still_blocked = call(campaign, "recover", expected=2)
    assert still_blocked["state"] == "blocked" and not downstream_launched

    # Supply valid cleanup receipt -> confirms cleanup, settles L1 as INCONCLUSIVE, dispatches downstream once!
    proof_path = root / "l1-cleanup.json"
    atomic_write_json(proof_path, {
        "attempt_id": pending_att["attempt_id"],
        "observed_at": time.time(),
        "reason": "L1 probe process exited cleanly",
        "cleanup_complete": True,
        "services": [],
    })
    recovered = call(campaign, "recover", "--cleanup-receipt", proof_path)
    assert recovered["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert recovered["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert recovered["latest_observation"]["pre_check"]["downstream_status"] == "下游评测通过"

    # Interrupt AFTER downstream accepted before local sync -> recover tracks existing execution without 2nd dispatch!
    (repo / "engine.py").write_text(
        "CONFIG = {'version':'r3-ds-accepted','a':40,'b':40,'quality':1}\n", encoding="utf-8"
    )
    ds_dispatches: list[str] = []
    orig_accept = _round_worker.accept

    def interrupt_after_ds_accept(root_dir, pending, deadline):
        ds_dispatches.append(pending["attempt_id"])
        directory = root_dir / pending["path"]
        orig_accept(root_dir, directory, pending["path"])
        return "running"

    with monkeypatch.context() as hook:
        hook.setattr(_round_worker, "dispatch", interrupt_after_ds_accept)
        pending_ds = call(campaign, "round", "--candidate", repo, "--hypothesis", "ds accepted before sync")["pending"]
    assert len(ds_dispatches) == 1
    rep_ds_path = root / pending_ds["path"] / "pre_check_report.json"
    rep_ds_bytes = rep_ds_path.read_bytes()

    # Recover tracks existing execution without re-running L0/L1 or launching a second downstream!
    monkeypatch.setattr(_static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0"))
    monkeypatch.setattr(_l1_worker, "dispatch", lambda *a: pytest.fail("Must not rerun L1"))
    rec_ds = call(campaign, "recover")
    assert rec_ds["latest_observation"]["attempt_id"] == pending_ds["attempt_id"]
    assert rec_ds["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert rep_ds_path.read_bytes() == rep_ds_bytes
    assert call(campaign, "recover")["latest_observation"] == rec_ds["latest_observation"]
    assert rep_ds_path.read_bytes() == rep_ds_bytes


def test_ordinary_l1_probe_timeout_outer_cutoff_and_uncommitted_report_guard(
    tmp_path, capsys, monkeypatch
):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    sess = tmp_path / "bench-l1-probe-timeout"
    _start_benchmark_cli(
        task, sess, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py",
         "--l1-probe-timeout-seconds", "0.05"],
    )

    # 1) L1 probe timeout -> verdict == "timeout", L1 timeout text, downstream runs once.
    def timeout_l1(root, pending, l1_deadline, eval_deadline):
        directory = root / pending["path"]
        receipt = {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["pre_check"]["snapshot_id"],
            "status": "timeout",
            "cleanup_verified": True,
            "finished_at": l1_deadline + 0.01,
            "evidence": {"status": "timeout", "cleanup_verified": True},
        }
        atomic_write_json(directory / _l1_worker.FINISHED, receipt)
        return "timeout", receipt

    with monkeypatch.context() as hook:
        hook.setattr(_l1_worker, "dispatch", timeout_l1)
        (sess / "work/candidate.py").write_text("FACTOR = 5\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess),
            "--candidate", str(sess / "work/candidate.py"), "--hypothesis", "l1 timeout",
        ]) == 0
        res = json.loads(capsys.readouterr().out)
    obs = res["latest_observation"]
    assert obs["pre_check"]["verdict"] == "timeout"
    assert obs["pre_check"]["feedback"] == l1_gate.L1_FEEDBACK["TIMEOUT_L1"]
    assert obs["pre_check"]["pre_check_status"] == "预检超时"
    assert obs["pre_check"]["downstream_status"] == "下游评测通过"
    assert obs["assessment"]["verdict"] == "PASS"

    # 2) On-disk pre_check_report.json WITHOUT committed private terminal state must NOT dispatch!
    sess_neg = tmp_path / "bench-uncommitted-report"
    _start_benchmark_cli(task, sess_neg, capsys, ["--candidate-pre-check", "l1"])
    with monkeypatch.context() as hook:
        hook.setattr(optimization, "continue_static_round", lambda root, view, assess: view)
        (sess_neg / "work/candidate.py").write_text("FACTOR = 6\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess_neg),
            "--candidate", str(sess_neg / "work/candidate.py"), "--hypothesis", "uncommitted report",
        ]) == 0
        pending = json.loads(capsys.readouterr().out)["pending"]
    att_dir = sess_neg / pending["path"]
    # Plant a forged PASS pre_check_report.json while state.json is still l0_waiting.
    atomic_write_json(att_dir / "pre_check_report.json", {
        "candidate_pre_check": "l1",
        "verdict": "PASS",
        "feedback": l1_gate.L1_FEEDBACK["PASS"],
    })
    # Expire outer deadline before recover -> zero dispatch and zero rounds charged!
    state = json.loads((sess_neg / "state.json").read_bytes())
    state["pending"]["pre_check"]["evaluation_deadline"] = time.time() - 10
    state["pending"]["pre_check"]["search_deadline"] = time.time() - 10
    atomic_write_json(sess_neg / "state.json", state)
    ds_called: list[str] = []
    monkeypatch.setattr(_round_worker, "dispatch", lambda *a: ds_called.append("ds"))
    assert main(["benchmarks", "session", "recover", "--session", str(sess_neg)]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert not ds_called
    assert rec["completed_rounds"] == 0
    assert rec["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"


def test_l0_pre_check_report_and_recovery_from_l0_committed_and_before_downstream_accept(
    tmp_path, capsys, monkeypatch
):
    task = _make_benchmark_task(tmp_path, monkeypatch)

    # 1) L0 mode writes pre_check_report.json with candidate_pre_check='l0' and diagnostic exception.
    sess_l0 = tmp_path / "bench-l0"
    _start_benchmark_cli(
        task, sess_l0, capsys,
        ["--candidate-pre-check", "l0", "--candidate-target-path", "operators/scale.py"],
    )
    (sess_l0 / "work/candidate.py").write_text("def scale(x)\n    return x\n", encoding="utf-8")
    assert main([
        "benchmarks", "session", "round", "--session", str(sess_l0),
        "--candidate", str(sess_l0 / "work/candidate.py"), "--hypothesis", "l0 syntax",
    ]) == 0
    res_l0 = json.loads(capsys.readouterr().out)
    obs_l0 = res_l0["latest_observation"]
    assert obs_l0["static_check"]["status"] == "rejected"
    assert obs_l0["static_check"]["feedback"] == "operators/scale.py:1:13：语法错误，函数定义末尾缺少冒号。"
    rep_l0 = json.loads((sess_l0 / obs_l0["path"] / "pre_check_report.json").read_bytes())
    assert rep_l0 == {
        "candidate_pre_check": "l0",
        "status": "rejected",
        "feedback": "operators/scale.py:1:13：语法错误，函数定义末尾缺少冒号。",
    }

    # 2) Interrupt after L0 committed (l0_committed) -> recover runs L1 without rerunning L0!
    sess_rec = tmp_path / "bench-l1-rec"
    _start_benchmark_cli(
        task, sess_rec, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py"],
    )
    with monkeypatch.context() as hook:
        def interrupt_at_l1_dispatch(root, pending, l1_deadline, eval_deadline):
            raise RuntimeError("simulated coordinator crash before L1 launch")

        hook.setattr(_l1_worker, "dispatch", interrupt_at_l1_dispatch)
        (sess_rec / "work/candidate.py").write_text("FACTOR = 7\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="simulated coordinator crash"):
            main([
                "benchmarks", "session", "round", "--session", str(sess_rec),
                "--candidate", str(sess_rec / "work/candidate.py"), "--hypothesis", "l0 committed crash",
            ])
    state = json.loads((sess_rec / "state.json").read_bytes())
    assert state["pending"]["pre_check"]["phase"] in ("l0_committed", "l1_running")
    with monkeypatch.context() as hook:
        hook.setattr(_static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0"))
        assert main(["benchmarks", "session", "recover", "--session", str(sess_rec)]) == 0
        rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["completed_rounds"] == 1
    assert rec_out["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert rec_out["latest_observation"]["assessment"]["verdict"] == "PASS"

    # 3) Pre-check settled (allow_downstream=True) interrupted BEFORE downstream accepted -> 1st dispatch on recover.
    sess_ds = tmp_path / "bench-pre-ds-crash"
    _start_benchmark_cli(
        task, sess_ds, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "scheduler/sched.py"],
    )
    with monkeypatch.context() as hook:
        hook.setattr(
            _round_worker, "dispatch",
            lambda *a: (_ for _ in ()).throw(RuntimeError("crash before runtime-accepted")),
        )
        (sess_ds / "work/candidate.py").write_text("FACTOR = 8\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="crash before runtime-accepted"):
            main([
                "benchmarks", "session", "round", "--session", str(sess_ds),
                "--candidate", str(sess_ds / "work/candidate.py"), "--hypothesis", "pre-ds crash",
            ])
    att_ds = sess_ds / json.loads((sess_ds / "state.json").read_bytes())["pending"]["path"]
    assert not (att_ds / _round_worker.ACCEPTED).exists()
    rep_bytes = (att_ds / "pre_check_report.json").read_bytes()
    assert json.loads(rep_bytes)["verdict"] == "PASS"
    assert main(["benchmarks", "session", "recover", "--session", str(sess_ds)]) == 0
    rec_ds = json.loads(capsys.readouterr().out)
    assert rec_ds["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert (att_ds / "pre_check_report.json").read_bytes() == rep_bytes
