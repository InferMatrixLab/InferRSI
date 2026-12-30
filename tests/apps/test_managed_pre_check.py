"""End-to-end managed CPU acceptance tests for Issue #883 (ordinary & service_reuse)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.views.dashboard import dashboard_snapshot, render_dashboard
from inferrsi.benchmark import registry
from inferrsi.harness.evaluator import _l1_gate as l1_gate
from inferrsi.harness.evaluator import _static_check as static_check
from inferrsi.harness.manager import (
    EvaluateSessionRound,
    RecoverSession,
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
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.l1_probe import finish_measurement
from tests.fixtures.service_reuse import begin, call, settings
from tests.fixtures.service_reuse import campaign as campaign  # noqa: F401
from tests.fixtures.target_review import calibrated_request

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
        "latency = 10.0 if side == 'baseline' else (20.0 if flag else 5.0)\n"
        "out.write_text(json.dumps({'latency_ms': latency}))\n",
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


@pytest.mark.parametrize("overlap", [False, True])
def test_multistage_benchmark_precision_uses_frozen_logical_path(
    tmp_path, capsys, monkeypatch, overlap,
):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    if overlap:
        (task / "task.json").write_text(json.dumps({"round_execution": {
            "adapter": "python_worker", "box": "off", "async_overlap": True,
        }}))
    root = tmp_path / "session"
    path = "scheduler/policy.py"
    policy = {"version": 1, "allow": [{"path": path, "setting": "quantization", "value": "awq"}]}
    (task / "s0-precision.json").write_text(json.dumps(policy))
    _start_benchmark_cli(task, root, capsys, [
        "--multistage", "--candidate-target-path", path,
    ])
    candidate = root / "work/candidate.py"
    for value, expected in [("awq", "PASS"), ("int4", "FAIL")]:
        candidate.write_text(f"FACTOR = 2\nquantization = '{value}'\n")
        assert main([
            "benchmarks", "session", "round", "--session", str(root),
            "--candidate", str(candidate), "--hypothesis", "Change weight storage",
        ]) == 0
        receipt = json.loads(capsys.readouterr().out)
        if overlap and expected == "PASS" and not receipt.get("authoritative"):
            assert receipt["status"] == "submitted"
            assert main(["session", "wait", "--session", str(root),
                         "--attempt", receipt["attempt_id"]]) == 0
            receipt = json.loads(capsys.readouterr().out)
        observation = receipt["latest_observation"]
        assert observation["pre_check"]["verdict"] == expected
        assert (observation["execution"] is not None) == (expected == "PASS")
        assert "S0_PRECISION" not in json.dumps(observation["pre_check"])


@pytest.mark.parametrize(("marker", "interrupt"), [
    ("input_changed", False), ("input_changed", True), ("version_changed", False),
    ("worker_baseline_drift", True),
])
def test_l1_worker_refusal_is_terminal_before_dispatch(
    tmp_path, capsys, monkeypatch, marker, interrupt,
):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    root = tmp_path / "session"
    _start_benchmark_cli(task, root, capsys, [
        "--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py",
    ])

    def refuse_scan(inputs, *args, **kwargs):
        if marker == "input_changed":
            inputs[1].write_text("FACTOR = 3\n")
        return {"status": marker}

    if marker == "worker_baseline_drift":
        def refuse_worker(root, pending, *deadlines):
            plan = json.loads((root / "plan.json").read_bytes())
            (root / plan["baseline_path"]).unlink()
            _l1_worker.accept(root, root / pending["path"], pending["path"])
            raise RuntimeError("interrupted after worker refusal")

        monkeypatch.setattr(_l1_worker, "dispatch", refuse_worker)
    else:
        monkeypatch.setattr(_static_round, "scan_handoff", refuse_scan)
        monkeypatch.setattr(_l1_worker, "dispatch", lambda *a: pytest.fail("L1 dispatched"))
    monkeypatch.setattr(_round_worker, "dispatch", lambda *a: pytest.fail("Downstream dispatched"))
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n")
    command = ["benchmarks", "session"]
    submit = [*command, "round", "--session", str(root), "--candidate", str(candidate),
              "--hypothesis", "Change factor"]
    recover = [*command, "recover", "--session", str(root)]
    if marker == "worker_baseline_drift":
        with pytest.raises(RuntimeError, match="worker refusal"):
            main(submit)
        assert main(recover) == 2
    elif interrupt:
        def after_commit(*args):
            raise RuntimeError("interrupted after gate commit")

        with monkeypatch.context() as patch:
            patch.setattr(optimization, "_stop_static_round", after_commit)
            with pytest.raises(RuntimeError, match="after gate commit"):
                main(submit)
        assert main(recover) == 2
    else:
        assert main(submit) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["pending"] is None
    assert view["state"] == "blocked" and view["integrity_error"]
    state = json.loads((root / "state.json").read_bytes())
    assert not state["rounds"]
    observation, = state["unrun_attempts"]
    assert observation["pre_check"]["verdict"] == "INCONCLUSIVE"
    report = root / observation["path"] / "pre_check_report.json"
    before = report.read_bytes()
    assert main(recover) == 2
    assert json.loads(capsys.readouterr().out)["pending"] is None
    assert report.read_bytes() == before


def test_level_selection_invalid_rejection_and_legacy_plan_compatibility(
    tmp_path, capsys, monkeypatch
):
    task = _make_benchmark_task(tmp_path, monkeypatch)

    # CLI invalid value fails before session creation.
    bad_root = tmp_path / "bad-cli"
    for flags in (["--candidate-pre-check", "l2"], ["--candidate-pre-check=multistage"],
                  ["--multistage", "--candidate-pre-check=l1"]):
        with pytest.raises(SystemExit) as exc:
            main([
                "benchmarks", "session", "start", task.name,
                "--session", str(bad_root), "--rounds", "2", "--max-minutes", "5",
                "--evaluation-timeout-seconds", "10", "--condition", "c",
                "--evaluation-args", "", *flags,
            ])
        assert exc.value.code == 2
        assert not bad_root.exists()

    # Python invalid value and conflict fail before attempt/session creation.
    bad_py = tmp_path / "bad-py"
    for kwargs in (
        {"candidate_pre_check": "l2"},
        {"candidate_pre_check": "multistage"},
        {"multistage": 1},
        {"multistage": True, "candidate_pre_check": "l0"},
        {"multistage": True, "candidate_static_check": True},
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
    _static_round.require_version(plan)

    l1_settings = _static_round.configuration(False, None, pre_check="l1")
    del l1_settings["l1_rules_version"]
    with pytest.raises(ValueError, match="L1 pre-check rules"):
        _static_round.require_version({
            "candidate_pre_check": "l1", "candidate_static_check": l1_settings,
        })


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

    run_session(
        calibrated_request(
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
    monkeypatch.setattr(
        _l1_worker, "dispatch", lambda *a: (l1_calls.append("l1"), ("finished", None))[1]
    )
    orig_round_dispatch = _round_worker.dispatch

    def tracked_downstream(root, pending, deadline):
        downstream_calls.append(pending["attempt_id"])
        return orig_round_dispatch(root, pending, deadline)

    monkeypatch.setattr(_round_worker, "dispatch", tracked_downstream)

    # 1) A+B candidate with L0 BLOCK -> immediate FAIL, 0 L1 calls, 0 downstream calls, 1 round.
    (repo / "kernels/reduce.cu").write_text(
        "__global__ void k(int seq_len) { if (seq_len == 463) { return; } }\n", encoding="utf-8"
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
    report_path = att1 / "pre_check_report.json"
    report_bytes = report_path.read_bytes()
    rep1 = json.loads(report_bytes)
    assert set(rep1) == {"candidate_pre_check", "verdict", "feedback"}
    assert rep1["candidate_pre_check"] == "l1" and rep1["verdict"] == "FAIL"
    assert not (att1 / "static-check.json").exists()
    assert not list(att1.glob("static-report-*.json"))
    attempt_id = r1["latest_observation"]["attempt_id"]
    audit = _static_round.read_private_audit(sess, attempt_id)
    l0_receipt = json.loads(_static_round.private_l0_handoff_path(sess, attempt_id).read_bytes())
    assert audit["handoff"] == l0_receipt["handoff"]
    assert audit["basis"] == "l0_reject" and audit["device_executed"] is False
    assert "probe_receipt" not in audit
    assert ("CPP_SHAPE_MAGIC_BRANCH", "BLOCK") in {
        (finding["rule_id"], finding["severity"]) for finding in audit["handoff"]["findings"]
    }

    # Recover from retained evidence without rescanning or dispatching.
    report_path.unlink()
    with monkeypatch.context() as hook:
        hook.setattr(
            _static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0")
        )
        assert main(["session", "recover", "--session", str(sess)]) == 0
    capsys.readouterr()
    assert report_path.read_bytes() == report_bytes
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
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/reduce.cpp"],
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
            "completed_at": time.time(),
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
                "unclassified_files": [],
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
        atomic_write_json(directory / _l1_worker.ACCEPTED, {
            "attempt_id": pending["attempt_id"], "snapshot_id": pending["pre_check"]["snapshot_id"],
            "accepted_at": time.time(),
        })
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
                },
                "device_executed": False,
                "cleanup_verified": True,
            },
        }
        return "finished", finish_measurement(root, directory, receipt)

    with monkeypatch.context() as hook:
        hook.setattr(_static_round, "scan_handoff", fake_handoff)
        hook.setattr(_l1_worker, "dispatch", fake_l1_compile_fail)
        (sess / "work/candidate.py").write_text(
            "int reduce() {\n  return tile_width;\n}\n", encoding="utf-8"
        )
        assert main([
            "benchmarks", "session", "round", "--session", str(sess),
            "--candidate", str(sess / "work/candidate.py"), "--hypothesis", "compile fail",
        ]) == 0
        out_raw = capsys.readouterr().out
        sentinels = (
            "PRIVATE_SENTINEL_MSG", "PRIVATE_SENTINEL_HINT", "PRIVATE_SENTINEL_STDERR",
            "handoff", "l1_plan", "probe_receipt",
        )
        for sentinel in sentinels:
            assert sentinel not in out_raw
        res = json.loads(out_raw)
        assert res["latest_observation"]["assessment"]["verdict"] == "FAIL"
        assert res["latest_observation"]["pre_check"]["feedback"] == (
            "kernels/reduce.cpp:2:10：编译错误，标识符 tile_width 未声明。"
        )
        assert not (sess / "calls.log").exists()
        # Public observation.json and state.json must not leak private handoff/stderr/hints.
        obs_path = sess / res["latest_observation"]["path"] / "observation.json"
        obs_raw = obs_path.read_text(encoding="utf-8")
        state_raw = (sess / "state.json").read_text(encoding="utf-8")
        for sentinel in sentinels:
            assert sentinel not in obs_raw
            assert sentinel not in state_raw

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
            return None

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
        # Round 1 latest_observation must also project the in-progress downstream attempt.
        live_obs = seen_in_progress[0]["latest_observation"]
        assert live_obs is not None
        assert live_obs["pre_check"]["pre_check_status"] == "预检超时"
        assert live_obs["pre_check"]["downstream_status"] == "下游评测进行中"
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


def _setup_service_classified_r3(service):
    repo = service["repo"]
    (repo / "models").mkdir(exist_ok=True)
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'baseline', 'a': 100, 'b': 100, 'quality': 1}\n", encoding="utf-8",
    )
    (repo / "engine.py").write_text(
        "from models.layer import CONFIG\n", encoding="utf-8", newline="\n"
    )
    for args in (
        ("add", "engine.py", "models/layer.py"),
        (
            "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "Add classified R3 model file",
        ),
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    service["start"] += ["--include", "models/layer.py"]


@pytest.mark.parametrize("refusal", [
    "input_changed", "version_changed", "worker_drift", "interrupted_baseline_drift",
])
def test_service_integrity_refusal_survives_recovery(campaign, monkeypatch, refusal):  # noqa: F811
    _setup_service_classified_r3(campaign)
    campaign["start"] += ["--candidate-pre-check", "l1"]
    begin(campaign)
    repo, root = campaign["repo"], campaign["root"]
    (repo / "models/layer.py").write_text("CONFIG = {}\n")
    if refusal == "interrupted_baseline_drift":
        def interrupt_after_refusal(root, pending, *deadlines):
            plan = json.loads((root / "plan.json").read_bytes())
            baseline = root / plan["baseline_path"]
            baseline.rename(baseline.with_name("missing-baseline"))
            _l1_worker.accept(root, root / pending["path"], pending["path"])
            raise RuntimeError("interrupted after worker refusal")

        monkeypatch.setattr(_l1_worker, "dispatch", interrupt_after_refusal)
    elif refusal == "worker_drift":
        dispatch = _l1_worker.dispatch

        def change_before_accept(root, pending, *deadlines):
            plan = json.loads((root / "plan.json").read_bytes())
            snapshot = root / pending["path"] / plan["candidate_name"]
            (snapshot / "models/layer.py").write_text("CONFIG = None\n")
            return dispatch(root, pending, *deadlines)

        monkeypatch.setattr(_l1_worker, "dispatch", change_before_accept)
    else:
        monkeypatch.setattr(_static_round, "scan_handoff", lambda *a, **kw: {"status": refusal})
        monkeypatch.setattr(_l1_worker, "dispatch", lambda *a: pytest.fail("L1 dispatched"))
    monkeypatch.setattr(_round_worker, "dispatch", lambda *a: pytest.fail("Downstream dispatched"))
    submit = ("round", "--candidate", repo, "--hypothesis", "test drift")
    if refusal == "interrupted_baseline_drift":
        with pytest.raises(RuntimeError, match="worker refusal"):
            call(campaign, *submit)
        view = call(campaign, "recover", expected=2)
    else:
        view = call(campaign, *submit, expected=2)
    assert view["state"] == "blocked" and view["integrity_error"] and view["pending"] is None
    saved = json.loads((root / "state.json").read_bytes())
    attempt, = saved["unrun_attempts"]
    assert not saved["rounds"]
    directory = root / attempt["path"]
    report = json.loads((directory / "pre_check_report.json").read_bytes())
    assert report["verdict"] == "INCONCLUSIVE"
    assert not (directory / _l1_worker.ACCEPTED).exists()
    for action in ("recover", "status"):
        assert call(campaign, action, expected=2)["integrity_error"] == view["integrity_error"]
    with pytest.raises(SystemExit):
        call(campaign, "resume", "--reason", "investigated")
    assert not (directory / _round_worker.ACCEPTED).exists()


def test_l1_probe_timeout_missing_assets_cleanup_and_recovery_service_and_ordinary(
    campaign, tmp_path, capsys, monkeypatch  # noqa: F811
):
    # Service-reuse path: L1 enabled, R3 classified file hits missing_assets -> INCONCLUSIVE -> DS!
    _setup_service_classified_r3(campaign)
    campaign["start"] += ["--candidate-pre-check", "l1"]
    begin(campaign)
    root = campaign["root"]
    repo = campaign["repo"]
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'r3-missing-assets', 'a': 80, 'b': 80, 'quality': 1}\n"
        "def general(x):\n    return (x * 2, None)\n"
        "def fast(x):\n    return (x + x, None)\n"
        "def forward(x, num_tokens):\n"
        "    output = general(x)\n"
        "    if num_tokens in {16, 64}:\n"
        "        return fast(x)[0]\n"
        "    return output[0]\n",
        encoding="utf-8",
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
    attempt_id = row1["attempt_id"]
    audit = _static_round.read_private_audit(root, attempt_id)
    l0_receipt = json.loads(_static_round.private_l0_handoff_path(root, attempt_id).read_bytes())
    assert audit["handoff"] == l0_receipt["handoff"]
    assert ("PY_SHAPE_MAGIC_SET", "WARN") in {
        (finding["rule_id"], finding["severity"]) for finding in audit["handoff"]["findings"]
    }
    assert audit["l1_plan"]["required_probes"] == ["L1_B", "shape_domain_sweep"]
    probe_receipt = audit["probe_receipt"]
    assert probe_receipt == json.loads((rep1_path.parent / _l1_worker.FINISHED).read_bytes())
    assert probe_receipt["attempt_id"] == l0_receipt["attempt_id"] == attempt_id
    assert probe_receipt["snapshot_id"] == l0_receipt["snapshot_id"]
    assert probe_receipt["evidence"]["status"] == "missing_assets"
    assert probe_receipt["evidence"]["device_executed"] is False

    # Public summary.json, observation.json, and exported Dashboard HTML must not leak private data.
    summary_raw = (root / "summary.json").read_text(encoding="utf-8")
    obs1_raw = (root / row1["path"] / "observation.json").read_text(encoding="utf-8")
    html = render_dashboard(dashboard_snapshot(root))
    for secret_key in ("handoff", "l1_plan", "probe_receipt", "private_reason"):
        assert secret_key not in summary_raw
        assert secret_key not in obs1_raw
        assert secret_key not in html

    # Delete pre_check_report.json and run REAL CLI recover -> rebuilt byte-for-byte without L0/L1.
    rep1_path.unlink()
    with monkeypatch.context() as hook:
        hook.setattr(
            _static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0")
        )
        hook.setattr(_l1_worker, "dispatch", lambda *a: pytest.fail("Must not rerun L1"))
        call(campaign, "recover")
    assert rep1_path.read_bytes() == rep1_bytes

    # Simulate interruption AFTER L1 probe accepted without FINISHED (unconfirmed cleanup!).
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'r3-crash-cleanup', 'a': 60, 'b': 60, 'quality': 1}\n",
        encoding="utf-8",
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
        hook.setattr(
            _round_worker, "dispatch",
            lambda *a: downstream_launched.append("ds") or "running",
        )
        blocked_res = call(
            campaign, "round", "--candidate", repo, "--hypothesis", "crash during L1", expected=2
        )
    assert blocked_res["state"] == "blocked"
    assert not downstream_launched
    pending_att = blocked_res["pending"]

    # Recover without cleanup receipt must STILL block downstream.
    still_blocked = call(campaign, "recover", expected=2)
    assert still_blocked["state"] == "blocked" and not downstream_launched

    # Valid cleanup receipt confirms cleanup, settles L1 as INCONCLUSIVE, and dispatches DS once.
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

    # Interrupt AFTER DS accepted before sync -> recover tracks execution without 2nd dispatch.
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'r3-ds-accepted', 'a': 40, 'b': 40, 'quality': 1}\n",
        encoding="utf-8",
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
        pending_ds = call(
            campaign, "round", "--candidate", repo, "--hypothesis", "ds accepted before sync"
        )["pending"]
    assert pending_ds["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert pending_ds["pre_check"]["downstream_status"] == "下游评测进行中"
    assert len(ds_dispatches) == 1
    rep_ds_path = root / pending_ds["path"] / "pre_check_report.json"
    rep_ds_bytes = rep_ds_path.read_bytes()

    # Recover tracks existing execution without re-running L0/L1 or launching a second downstream!
    monkeypatch.setattr(
        _static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0")
    )
    monkeypatch.setattr(_l1_worker, "dispatch", lambda *a: pytest.fail("Must not rerun L1"))
    rec_ds = call(campaign, "recover")
    assert rec_ds["latest_observation"]["attempt_id"] == pending_ds["attempt_id"]
    assert rec_ds["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert rep_ds_path.read_bytes() == rep_ds_bytes
    assert call(campaign, "recover")["latest_observation"] == rec_ds["latest_observation"]
    assert rep_ds_path.read_bytes() == rep_ds_bytes


def test_live_l1_worker_lock_defers_downstream_until_timeout_receipt_releases(
    campaign, monkeypatch  # noqa: F811
):
    _setup_service_classified_r3(campaign)
    campaign["start"] += ["--candidate-pre-check", "l1", "--l1-probe-timeout-seconds", "5"]
    begin(campaign)
    repo = campaign["repo"]
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'r3-live-l1-lock', 'a': 70, 'b': 70, 'quality': 1}\n",
        encoding="utf-8",
    )
    captured: dict[str, object] = {}
    ds_dispatches: list[str] = []
    with ExitStack() as stack:
        def hold_live_l1_lock(root_dir, pending, l1_deadline, eval_deadline):
            directory = root_dir / pending["path"]
            stack.enter_context(file_lock(directory / _l1_worker.LOCK))
            captured.update(
                directory=directory,
                attempt_id=pending["attempt_id"],
                snapshot_id=pending["pre_check"]["snapshot_id"],
                l1_deadline=l1_deadline,
            )
            return "running", None

        with monkeypatch.context() as hook:
            hook.setattr(_l1_worker, "dispatch", hold_live_l1_lock)
            hook.setattr(
                _round_worker, "dispatch",
                lambda *a: ds_dispatches.append("ds") or "running",
            )
            pending_view = call(
                campaign, "round", "--candidate", repo, "--hypothesis", "live l1 lock"
            )
            assert pending_view["pending"]["pre_check"]["verdict"] == "waiting"
            assert pending_view["pending"]["pre_check"]["pre_check_status"] == "预检进行中"
            assert pending_view["pending"]["pre_check"]["downstream_status"] == "未开始"
            assert not ds_dispatches
            hook.setattr(_l1_worker, "dispatch", lambda *a: pytest.fail("Must not rerun L1"))
            hook.setattr(
                _l1_worker, "time", SimpleNamespace(time=lambda: captured["l1_deadline"] + 0.01)
            )
            still_waiting = call(campaign, "recover")
            assert still_waiting["pending"]["pre_check"]["verdict"] == "waiting"
            assert not ds_dispatches

    atomic_write_json(captured["directory"] / _l1_worker.FINISHED, {
        "attempt_id": captured["attempt_id"],
        "snapshot_id": captured["snapshot_id"],
        "status": _l1_worker.TIMEOUT,
        "cleanup_verified": True,
        "finished_at": captured["l1_deadline"] + 0.01,
        "evidence": {"status": "timeout", "cleanup_verified": True},
    })
    orig_ds = _round_worker.dispatch
    with monkeypatch.context() as hook:
        hook.setattr(
            _static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0")
        )
        hook.setattr(_l1_worker, "dispatch", lambda *a: pytest.fail("Must not rerun L1"))
        hook.setattr(
            _round_worker, "dispatch",
            lambda *a: ds_dispatches.append("ds") or orig_ds(*a),
        )
        recovered = call(campaign, "recover")
    assert len(ds_dispatches) == 1
    obs = recovered["latest_observation"]
    assert obs["pre_check"]["verdict"] == "timeout"
    assert obs["pre_check"]["pre_check_status"] == "预检超时"
    assert obs["pre_check"]["downstream_status"] == "下游评测通过"
    assert obs["assessment"]["verdict"] == "PASS"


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
            "--candidate", str(sess_neg / "work/candidate.py"), "--hypothesis", "uncommitted",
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

    # 1) L0 mode writes pre_check_report.json with candidate_pre_check='l0' and diagnostic.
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
    rep_l0_path = sess_l0 / obs_l0["path"] / "pre_check_report.json"
    rep_l0 = json.loads(rep_l0_path.read_bytes())
    assert rep_l0 == {
        "candidate_pre_check": "l0",
        "status": "rejected",
        "feedback": "operators/scale.py:1:13：语法错误，函数定义末尾缺少冒号。",
    }
    assert obs_l0["static_check"]["feedback"] == rep_l0["feedback"]
    # Formal CLI recover rebuilds missing pre_check_report.json on settled attempt.
    rep_l0_bytes = rep_l0_path.read_bytes()
    rep_l0_path.unlink()
    assert main(["benchmarks", "session", "recover", "--session", str(sess_l0)]) == 0
    capsys.readouterr()
    assert rep_l0_path.read_bytes() == rep_l0_bytes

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
                "--candidate", str(sess_rec / "work/candidate.py"), "--hypothesis", "l0 crash",
            ])
    state = json.loads((sess_rec / "state.json").read_bytes())
    assert state["pending"]["pre_check"]["phase"] in ("l0_committed", "l1_running")
    with monkeypatch.context() as hook:
        hook.setattr(
            _static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0")
        )
        assert main(["benchmarks", "session", "recover", "--session", str(sess_rec)]) == 0
        rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["completed_rounds"] == 1
    assert rec_out["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert rec_out["latest_observation"]["assessment"]["verdict"] == "PASS"

    # 3) Pre-check settled (allow_downstream=True) crashed before DS accept -> dispatches once.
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


def test_service_reference_guard_runs_before_service_launch_after_pre_check(
    campaign, monkeypatch  # noqa: F811
):
    _setup_service_classified_r3(campaign)
    cfg = settings()
    cfg["reference_guard"] = {"max_rounds_without_refresh": 1}
    campaign["config"].write_text(json.dumps(cfg), encoding="utf-8")
    campaign["start"] += ["--candidate-pre-check", "l1"]
    begin(campaign)
    repo = campaign["repo"]

    # Round 1 succeeds and consumes the 1-round reference guard budget.
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'r1', 'a': 80, 'b': 80, 'quality': 1}\n", encoding="utf-8",
    )
    r1 = call(campaign, "round", "--candidate", repo, "--hypothesis", "round 1")
    assert r1["latest_observation"]["assessment"]["verdict"] == "PASS"

    # Round 2 passes pre-check, then reference_guard MUST block BEFORE launching any service!
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'r2', 'a': 70, 'b': 70, 'quality': 1}\n", encoding="utf-8",
    )
    r2 = call(campaign, "round", "--candidate", repo, "--hypothesis", "round 2", expected=2)
    obs2 = r2["latest_observation"]
    assert obs2["assessment"]["verdict"] == "INCONCLUSIVE"
    assert obs2["assessment"]["reason"] == "reference_rounds_exceeded"
    assert obs2["execution"]["steps"] == []
    assert not (campaign["root"] / obs2["path"] / "service").exists()


def test_service_cleanup_receipt_preserves_timely_finished_l1_fail(
    campaign, monkeypatch  # noqa: F811
):
    _setup_service_classified_r3(campaign)
    campaign["start"] += ["--candidate-pre-check", "l1", "--l1-probe-timeout-seconds", "5"]
    begin(campaign)
    root = campaign["root"]
    repo = campaign["repo"]

    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'timely-fail', 'a': 60, 'b': 60, 'quality': 1}\n", encoding="utf-8",
    )

    def timely_fail_unverified_cleanup(root_dir, pending, l1_deadline, eval_deadline):
        directory = root_dir / pending["path"]
        atomic_write_json(directory / _l1_worker.ACCEPTED, {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["pre_check"]["snapshot_id"],
            "accepted_at": time.time(),
        })
        receipt = {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["pre_check"]["snapshot_id"],
            "status": "finished",
            "cleanup_verified": False,
            "finished_at": l1_deadline - 1.0,
            "evidence": {
                "status": "completed",
                "executed_probes": ["L1_B"],
                "device_executed": True,
                "precision_ok": False,
                "cleanup_verified": False,
            },
        }
        return "finished", finish_measurement(root_dir, directory, receipt)

    downstream_called: list[str] = []
    with monkeypatch.context() as hook:
        hook.setattr(_l1_worker, "dispatch", timely_fail_unverified_cleanup)
        hook.setattr(
            _round_worker, "dispatch", lambda *a: downstream_called.append("ds") or "running"
        )
        blocked = call(
            campaign, "round", "--candidate", repo, "--hypothesis", "timely fail", expected=2
        )
    assert blocked["state"] == "blocked"
    pending_att = blocked["pending"]
    proof_path = root / "timely-fail-cleanup.json"
    atomic_write_json(proof_path, {
        "attempt_id": pending_att["attempt_id"],
        "observed_at": time.time(),
        "reason": "L1 probe stopped cleanly",
        "cleanup_complete": True,
        "services": [],
    })
    with monkeypatch.context() as hook:
        hook.setattr(
            _round_worker, "dispatch", lambda *a: downstream_called.append("ds") or "running"
        )
        res = call(campaign, "recover", "--cleanup-receipt", proof_path)
    assert not downstream_called
    assert res["completed_rounds"] == 1
    assert res["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert res["latest_observation"]["pre_check"]["verdict"] == "FAIL"


def test_default_one_shot_sequential_project_supports_l0_and_l1_cli_and_python(
    tmp_path, capsys
):
    # Test BOTH CLI (l0 & l1) and Python API (l1) on default reference_then_candidate projects.
    for level, via_python in (("l0", False), ("l1", False), ("l1", True)):
        sub = tmp_path / f"seq-{level}-{'py' if via_python else 'cli'}"
        sub.mkdir()
        repo, protocol, instructions = _make_dir_project(
            sub,
            {"scheduler/sched.py": "def pick(n):\n    return n\n"},
        )
        sess = sub / "session"
        guard_file = sub / "reference_guard.json"
        guard_obj = {"max_rounds_without_refresh": 5}
        guard_file.write_text(json.dumps(guard_obj), encoding="utf-8")
        measure_cmd = '"{python}" "{protocol}/measure.py" "{candidate}" "{result}"'
        quality_cmd = '"{python}" "{protocol}/quality.py" "{candidate}" "{result}"'
        if via_python:
            start_out = run_session(
                calibrated_request(
                    session=sess, repo=repo, include=["scheduler"],
                    protocol=protocol, instructions=instructions,
                    rounds=2, max_minutes=5, evaluation_timeout_seconds=15,
                    condition="seq-py",
                    reference_guard=guard_obj,
                    measure_command=measure_cmd, quality_command=quality_cmd,
                    metric_key="latency_ms", metric_unit="ms",
                    quality_key="accuracy", quality_benchmark="synth",
                    scope="op", direction="minimize", min_improvement_pct=10.0,
                    repetitions=2, warmups=0, candidate_pre_check=level,
                ),
                ranking_policy_for=managed_ranking_policy,
                assess_packaged=lambda *a, **kw: {},
            )
            assert start_out["comparison"]["protocol"] == "reference_then_candidate"
        else:
            args = approved_start([
                "session", "start", "project",
                "--session", str(sess), "--repo", str(repo),
                "--include", "scheduler",
                "--protocol", str(protocol), "--instructions", str(instructions),
                "--rounds", "2", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
                "--reference-guard", str(guard_file),
                "--metric-key", "latency_ms", "--metric-unit", "ms",
                "--quality-key", "accuracy", "--quality-benchmark", "synth",
                "--scope", "op", "--direction", "minimize", "--min-improvement-pct", "10",
                "--repetitions", "2", "--warmups", "0",
                "--measure-command", measure_cmd, "--quality-command", quality_cmd,
                "--candidate-pre-check", level,
            ])
            assert main(args) == 0
            start_out = json.loads(capsys.readouterr().out)
            assert start_out["comparison"]["protocol"] == "reference_then_candidate"

        assert main(["session", "baseline", "--session", str(sess)]) == 0
        capsys.readouterr()
        assert main(diagnosis_args(sess, "session")) == 0
        capsys.readouterr()

        # Round 1: clean R2 change -> pre-check PASS/clear + downstream PASS!
        (repo / "scheduler/sched.py").write_text(
            "def pick(n):\n    return n + 1\n", encoding="utf-8"
        )
        if via_python:
            r1 = run_session(
                EvaluateSessionRound(session=sess, candidate=repo, hypothesis="seq clean R2"),
                ranking_policy_for=managed_ranking_policy,
                assess_packaged=lambda *a, **kw: {},
            )
        else:
            assert main([
                "session", "round", "--session", str(sess),
                "--candidate", str(repo), "--hypothesis", "seq clean R2",
            ]) == 0
            r1 = json.loads(capsys.readouterr().out)
        assert r1["completed_rounds"] == 1
        obs1 = r1["latest_observation"]
        assert obs1["assessment"]["verdict"] == "PASS"
        rep1_path = sess / obs1["path"] / "pre_check_report.json"
        rep1_bytes = rep1_path.read_bytes()
        assert json.loads(rep1_bytes)["candidate_pre_check"] == level

        # Formal recover rebuilds deleted pre_check_report.json on sequential project too.
        rep1_path.unlink()
        if via_python:
            run_session(
                RecoverSession(session=sess),
                ranking_policy_for=managed_ranking_policy,
                assess_packaged=lambda *a, **kw: {},
            )
        else:
            assert main(["session", "recover", "--session", str(sess)]) == 0
            capsys.readouterr()
        assert rep1_path.read_bytes() == rep1_bytes

        # Round 2: L0 BLOCK -> FAIL without downstream execution, charges 1 round.
        (repo / "scheduler/sched.py").write_text(
            "def pick(seq_len):\n    if seq_len in {463, 777}:\n        return 0\n    return 1\n",
            encoding="utf-8",
        )
        assert main([
            "session", "round", "--session", str(sess),
            "--candidate", str(repo), "--hypothesis", "seq l0 block",
        ]) == 0
        r2 = json.loads(capsys.readouterr().out)
        assert r2["completed_rounds"] == 2
        obs2 = r2["latest_observation"]
        assert obs2["assessment"]["verdict"] == "FAIL"
        assert obs2["execution"] is None


def test_ordinary_l1_budget_incomplete_wait_late_receipt_cleanup_and_cancel(
    tmp_path, capsys, monkeypatch
):
    task = _make_benchmark_task(tmp_path, monkeypatch)

    # 1) Candidate budget (evaluation_timeout_seconds) exceeded during pre-check -> 0 downstream!
    sess_budget = tmp_path / "bench-budget"
    evaluation_budget = 0.30
    assert main([
        "benchmarks", "session", "start", task.name,
        "--session", str(sess_budget), "--rounds", "2", "--max-minutes", "5",
        "--evaluation-timeout-seconds", str(evaluation_budget), "--condition", "budget-test",
        "--evaluation-args", "", "--candidate-pre-check", "l1",
        "--candidate-target-path", "kernels/op.py",
        "--static-check-timeout-seconds", "0.10", "--l1-probe-timeout-seconds", "0.10",
    ]) == 0
    capsys.readouterr()
    assert main(diagnosis_args(sess_budget, "benchmarks", "session")) == 0
    capsys.readouterr()

    ds_budget: list[str] = []
    now = time.time()
    evaluation_deadline = now + evaluation_budget
    with monkeypatch.context() as hook:
        def expire_during_scan(*args, **kwargs):
            nonlocal now
            now = evaluation_deadline
            return None

        # Keep the L0 deadline from elapsing before the simulated scan starts.
        hook.setattr(optimization, "time", SimpleNamespace(
            time=lambda: now, monotonic=time.monotonic, sleep=time.sleep,
        ))
        hook.setattr(_static_round, "scan_handoff", expire_during_scan)
        hook.setattr(_round_worker, "dispatch", lambda *a: ds_budget.append("ds"))
        (sess_budget / "work/candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess_budget),
            "--candidate", str(sess_budget / "work/candidate.py"), "--hypothesis", "over budget",
        ]) == 0
        out_budget = json.loads(capsys.readouterr().out)
    assert now == evaluation_deadline
    assert not ds_budget
    assert out_budget["completed_rounds"] == 0
    assert out_budget["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert out_budget["latest_observation"]["execution"] is None

    # 2) L0 early INCOMPLETE under L1 waits without BlockingIOError deadlock -> timeout -> DS runs!
    sess_inc = tmp_path / "bench-l0-incomplete"
    _start_benchmark_cli(
        task, sess_inc, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py",
         "--static-check-timeout-seconds", "0.15"],
    )

    def early_incomplete(inputs, deadline, cancellation, *, options):
        return {
            "handoff_version": 1, "attempt_id": options["attempt_id"],
            "baseline_id": inputs[2], "snapshot_id": inputs[3],
            "workload_id": options["workload_id"], "rules_version": inputs[4],
            "deadline": deadline, "completed_at": time.time(), "raw_status": "INCOMPLETE",
            "passed": False,
            "block_count": 0, "warn_count": 1, "coverage_errors": ["gap"],
            "verification_id": "v1", "policy_id": "p1", "gate_id": "g1",
            "candidate_files": ["kernels/op.py"], "route": {}, "findings": [],
            "suggested_checks": [], "production_complexity_increases": {},
            "added_branch_complexity": 0, "source_diagnostic": None,
        }

    with monkeypatch.context() as hook:
        hook.setattr(_static_round, "scan_handoff", early_incomplete)
        (sess_inc / "work/candidate.py").write_text("FACTOR = 3\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess_inc),
            "--candidate", str(sess_inc / "work/candidate.py"), "--hypothesis", "l0 incomplete",
        ]) == 0
        out_inc = json.loads(capsys.readouterr().out)
    assert out_inc["completed_rounds"] == 1
    assert out_inc["latest_observation"]["pre_check"]["verdict"] == "timeout"
    assert out_inc["latest_observation"]["assessment"]["verdict"] == "PASS"

    # 3) Late L1 precision FAIL receipt (finished_at >= l1_deadline) -> timeout, NOT FAIL!
    sess_late = tmp_path / "bench-late-fail"
    _start_benchmark_cli(
        task, sess_late, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py",
         "--l1-probe-timeout-seconds", "0.2"],
    )

    def late_fail_dispatch(root, pending, l1_deadline, eval_deadline):
        directory = root / pending["path"]
        atomic_write_json(directory / _l1_worker.ACCEPTED, {
            "attempt_id": pending["attempt_id"], "snapshot_id": pending["pre_check"]["snapshot_id"],
            "accepted_at": time.time(),
        })
        receipt = {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["pre_check"]["snapshot_id"],
            "status": "finished",
            "cleanup_verified": True,
            "finished_at": l1_deadline + 0.05,
            "evidence": {
                "status": "completed",
                "executed_probes": ["L1_A"],
                "device_executed": True,
                "precision_ok": False,
            },
        }
        return "finished", finish_measurement(root, directory, receipt)

    with monkeypatch.context() as hook:
        hook.setattr(_l1_worker, "dispatch", late_fail_dispatch)
        (sess_late / "work/candidate.py").write_text("FACTOR = 4\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess_late),
            "--candidate", str(sess_late / "work/candidate.py"), "--hypothesis", "late fail",
        ]) == 0
        out_late = json.loads(capsys.readouterr().out)
    assert out_late["latest_observation"]["pre_check"]["verdict"] == "timeout"
    assert out_late["latest_observation"]["assessment"]["verdict"] == "PASS"

    # 4) Ordinary L1 unconfirmed cleanup -> valid snapshot, no KeyError('path'), confirm works!
    sess_clean = tmp_path / "bench-l1-cleanup"
    _start_benchmark_cli(
        task, sess_clean, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py"],
    )

    def crash_ordinary_l1(root_dir, pending, l1_deadline, eval_deadline):
        directory = root_dir / pending["path"]
        atomic_write_json(directory / _l1_worker.ACCEPTED, {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["pre_check"]["snapshot_id"],
            "accepted_at": time.time(),
        })
        return "unconfirmed_cleanup", None

    with monkeypatch.context() as hook:
        hook.setattr(_l1_worker, "dispatch", crash_ordinary_l1)
        (sess_clean / "work/candidate.py").write_text("FACTOR = 5\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess_clean),
            "--candidate", str(sess_clean / "work/candidate.py"), "--hypothesis", "cleanup gate",
        ]) == 2
        blocked_clean = json.loads(capsys.readouterr().out)
    assert blocked_clean["state"] == "blocked"
    assert "path" in blocked_clean["cleanup_unconfirmed"]
    assert "recovery_sha256" in blocked_clean["cleanup_unconfirmed"]
    # status returns exit 2 (blocked) cleanly without KeyError('path').
    assert main(["benchmarks", "session", "status", "--session", str(sess_clean)]) == 2
    status_clean = json.loads(capsys.readouterr().out)
    assert status_clean["state"] == "blocked"
    assert status_clean["next_action"] == "confirm_interrupted_process_cleanup"
    # confirm-domain-empty releases gate and completes downstream evaluation.
    assert main([
        "benchmarks", "session", "recover", "--session", str(sess_clean), "--confirm-domain-empty",
    ]) == 0
    res_clean = json.loads(capsys.readouterr().out)
    assert res_clean["completed_rounds"] == 1
    assert res_clean["latest_observation"]["assessment"]["verdict"] == "PASS"

    # 5) Cancel while L1 holds .l1-probe.lock -> persists cancellation, 0 downstream, 0 rounds!
    sess_cancel = tmp_path / "bench-l1-cancel-lock"
    _start_benchmark_cli(
        task, sess_cancel, capsys,
        ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py"],
    )
    with monkeypatch.context() as hook:
        hook.setattr(_l1_worker, "dispatch", lambda *a: ("running", None))
        (sess_cancel / "work/candidate.py").write_text("FACTOR = 6\n", encoding="utf-8")
        assert main([
            "benchmarks", "session", "round", "--session", str(sess_cancel),
            "--candidate", str(sess_cancel / "work/candidate.py"), "--hypothesis", "cancel lock",
        ]) == 0
        pending_cancel = json.loads(capsys.readouterr().out)["pending"]
    att_cancel = sess_cancel / pending_cancel["path"]
    pc = json.loads((sess_cancel / "state.json").read_bytes())["pending"]["pre_check"]
    atomic_write_json(att_cancel / _l1_worker.ACCEPTED, {
        "attempt_id": pending_cancel["attempt_id"], "snapshot_id": pc["snapshot_id"],
        "accepted_at": time.time(),
    })
    with file_lock(att_cancel / _l1_worker.LOCK):
        assert main([
            "benchmarks", "session", "recover", "--session", str(sess_cancel),
            "--cancel-static-check", "Stop during active L1 probe",
        ]) == 0
        capsys.readouterr()
        assert (att_cancel / "static-cancellation.json").is_file()
    # Probe finishes after cancellation -> MUST settle cancelled INCONCLUSIVE, 0 DS, 0 rounds!
    finish_measurement(sess_cancel, att_cancel, {
        "attempt_id": pending_cancel["attempt_id"],
        "snapshot_id": json.loads((sess_cancel / "state.json").read_bytes())[
            "pending"
        ]["pre_check"]["snapshot_id"],
        "status": "finished",
        "cleanup_verified": True,
        "finished_at": time.time(),
        "evidence": {"status": "completed", "executed_probes": ["L1_A"], "device_executed": True},
    })
    assert main(["benchmarks", "session", "recover", "--session", str(sess_cancel)]) == 0
    res_cancel = json.loads(capsys.readouterr().out)
    assert res_cancel["completed_rounds"] == 0
    assert res_cancel["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert res_cancel["latest_observation"]["execution"] is None
    assert not (sess_cancel / "calls.log").exists()


def test_l1_timely_block_survives_late_lock_reacquire_and_distinguishes_late_or_missing(
    tmp_path, monkeypatch, capsys
):
    """Lock reacquisition past static cutoff rejects timely BLOCK and distinguishes late/missing."""
    task = _make_benchmark_task(tmp_path, monkeypatch)

    def _prepare_waiting_session(name: str):
        sess = tmp_path / name
        _start_benchmark_cli(
            task, sess, capsys,
            ["--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py",
             "--static-check-timeout-seconds", "10.0", "--l1-probe-timeout-seconds", "5.0"],
        )
        (sess / "work/candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
        with monkeypatch.context() as hook:
            # Stop right after submit so pending stays in phase=l0_waiting.
            hook.setattr(optimization, "continue_static_round", lambda root, view, *a, **kw: view)
            assert main([
                "benchmarks", "session", "round", "--session", str(sess),
                "--candidate", str(sess / "work/candidate.py"), "--hypothesis", name,
            ]) == 0
            capsys.readouterr()
        state_path = sess / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        pending = state["pending"]
        pc = pending[_static_round.PRE_CHECK]
        base_t = pending["started_at"]
        deadline = base_t + 10.0
        outer = base_t + 20.0
        pending["evaluation_deadline"] = outer
        pc["deadline"] = deadline
        pc["candidate_deadline"] = deadline
        pc["evaluation_deadline"] = outer
        pc["search_deadline"] = outer + 100.0
        atomic_write_json(state_path, state)
        plan, reloaded = optimization._control(sess)
        return sess, plan, reloaded, reloaded["pending"], base_t

    def _block_handoff(pending: dict, *, completed_at: object, attempt_id: str | None = None):
        pc = pending[_static_round.PRE_CHECK]
        doc = {
            "handoff_version": 1,
            "attempt_id": pending["attempt_id"] if attempt_id is None else attempt_id,
            "baseline_id": pc["baseline_id"],
            "snapshot_id": pc["snapshot_id"],
            "workload_id": pc["workload_id"],
            "rules_version": pc["rules_version"],
            "deadline": pc["deadline"],
            "raw_status": "BLOCK",
            "passed": False,
            "block_count": 1,
            "warn_count": 0,
            "coverage_errors": [],
            "verification_id": "v1",
            "policy_id": "p1",
            "gate_id": "g1",
            "candidate_files": ["kernels/op.py"],
            "route": {
                "matched_buckets": ["R1_kernel"],
                "escalated_by_reverse_dep": [],
                "suggested_stages": ["L1_microbench"],
                "suggested_cache_mode": "overlay_kernel_only",
                "file_buckets": {"kernels/op.py": ["R1_kernel"]},
                "unclassified_files": [],
                "suggested_invalidate_artifacts": ["kernel"],
            },
            "findings": [{
                "file": "kernels/op.py", "line": 1, "lang": "python",
                "rule_id": "SYNTAX_ERROR", "severity": "BLOCK",
                "risk_category": "comparison", "message": "PRIVATE_BLOCK_MSG",
                "critic_hint": "PRIVATE_BLOCK_HINT",
            }],
            "suggested_checks": [],
            "production_complexity_increases": {},
            "added_branch_complexity": 0,
            "source_diagnostic": None,
        }
        if completed_at is not None:
            doc["completed_at"] = completed_at
        return doc

    # 1) Full _continue_l1_round: scan finishes at +9.95 (< +10.0), lock reacquired at +10.01.
    sess_timely, _, _, pending_timely, t0 = _prepare_waiting_session("timely-block-continue")
    clock_now = [t0 + 9.50]
    l1_calls: list[str] = []
    ds_calls: list[str] = []

    def timely_scan(inputs, deadline, cancellation, *, options):
        # Scan finishes before static deadline (+9.95), then lock reacquisition slips past +10.00.
        clock_now[0] = t0 + 10.01
        return _block_handoff(pending_timely, completed_at=t0 + 9.95)

    with monkeypatch.context() as hook:
        hook.setattr(optimization.time, "time", lambda: clock_now[0])
        hook.setattr(_static_round, "scan_handoff", timely_scan)
        hook.setattr(_l1_worker, "dispatch", lambda *a: l1_calls.append("l1"))
        hook.setattr(_round_worker, "dispatch", lambda *a: ds_calls.append("ds"))
        view = optimization.status(sess_timely)
        result = optimization._continue_l1_round(sess_timely, view)

    assert not l1_calls
    assert not ds_calls
    assert result["completed_rounds"] == 1
    assert result["latest_observation"]["pre_check"]["verdict"] == "FAIL"
    assert result["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert result["latest_observation"]["execution"] is None
    l0_receipt_path = _static_round.private_l0_handoff_path(
        sess_timely, pending_timely["attempt_id"]
    )
    assert l0_receipt_path.is_file()
    l0_receipt = json.loads(l0_receipt_path.read_text(encoding="utf-8"))
    assert l0_receipt["attempt_id"] == pending_timely["attempt_id"]
    assert l0_receipt["completed_at"] == pytest.approx(t0 + 9.95)
    audit = _static_round.read_private_audit(sess_timely, pending_timely["attempt_id"])
    assert audit["basis"] == "l0_reject"
    assert audit["scan_completed_at"] == pytest.approx(t0 + 9.95)

    # 2) Persisted timely BLOCK picked up at +10.01 by another caller with handoff=None.
    sess_persisted, plan_p, state_p, pending_p, tp = _prepare_waiting_session(
        "timely-block-persisted"
    )
    assert _static_round.persist_l0_handoff(
        sess_persisted, pending_p, _block_handoff(pending_p, completed_at=tp + 9.95)
    )
    l1_p: list[str] = []
    ds_p: list[str] = []
    with monkeypatch.context() as hook:
        hook.setattr(optimization.time, "time", lambda: tp + 10.01)
        hook.setattr(_l1_worker, "dispatch", lambda *a: l1_p.append("l1"))
        hook.setattr(_round_worker, "dispatch", lambda *a: ds_p.append("ds"))
        res_p = optimization._advance_l1_round(
            sess_persisted, plan_p, state_p, pending_p, None, handoff=None
        )
    assert not l1_p
    assert not ds_p
    assert res_p["latest_observation"]["pre_check"]["verdict"] == "FAIL"
    assert res_p["latest_observation"]["execution"] is None

    # 3) Truly late BLOCK (completed_at=+10.01 >= +10.00, lock=+10.02, outer=+20.00) -> timeout+DS.
    sess_late, plan_l, state_l, pending_l, tl = _prepare_waiting_session("late-block-timeout")
    l1_l: list[str] = []
    ds_l: list[str] = []
    with monkeypatch.context() as hook:
        hook.setattr(optimization.time, "time", lambda: tl + 10.02)
        hook.setattr(_l1_worker, "dispatch", lambda *a: l1_l.append("l1"))
        hook.setattr(
            optimization, "_dispatch_downstream_after_precheck",
            lambda root, plan, state, pending, assess, outer: (
                ds_l.append("ds") or optimization.status(root)
            ),
        )
        res_l = optimization._advance_l1_round(
            sess_late, plan_l, state_l, pending_l, None,
            handoff=_block_handoff(pending_l, completed_at=tl + 10.01),
        )
    assert not l1_l
    assert ds_l == ["ds"]
    assert res_l["pending"]["pre_check"]["verdict"] == "timeout"
    assert _static_round.read_private_audit(sess_late, pending_l["attempt_id"])[
        "private_reason"
    ] == "l0_late_handoff"

    # 4) Missing handoff (None, no persisted receipt) at +10.01 (< +20.00) -> timeout + DS.
    sess_miss, plan_m, state_m, pending_m, tm = _prepare_waiting_session("missing-handoff-timeout")
    l1_m: list[str] = []
    ds_m: list[str] = []
    with monkeypatch.context() as hook:
        hook.setattr(optimization.time, "time", lambda: tm + 10.01)
        hook.setattr(_l1_worker, "dispatch", lambda *a: l1_m.append("l1"))
        hook.setattr(
            optimization, "_dispatch_downstream_after_precheck",
            lambda root, plan, state, pending, assess, outer: (
                ds_m.append("ds") or optimization.status(root)
            ),
        )
        res_m = optimization._advance_l1_round(
            sess_miss, plan_m, state_m, pending_m, None, handoff=None
        )
    assert not l1_m
    assert ds_m == ["ds"]
    assert res_m["pending"]["pre_check"]["verdict"] == "timeout"

    # 5) Wrong-attempt or missing/pre-start completed_at BLOCK at +10.01 -> INCONCLUSIVE, 0 L1/DS.
    for tag, bad_spec in (
        ("wrong-attempt", lambda tb: {"completed_at": tb + 9.95, "attempt_id": "attempt-other"}),
        ("missing-time", lambda tb: {"completed_at": None}),
        ("pre-start-time", lambda tb: {"completed_at": tb - 0.5}),
    ):
        sess_bad, plan_b, state_b, pending_b, tb = _prepare_waiting_session(f"untrusted-{tag}")
        l1_b: list[str] = []
        ds_b: list[str] = []
        with monkeypatch.context() as hook:
            hook.setattr(optimization.time, "time", lambda: tb + 10.01)
            hook.setattr(_l1_worker, "dispatch", lambda *a: l1_b.append("l1"))
            hook.setattr(_round_worker, "dispatch", lambda *a: ds_b.append("ds"))
            res_b = optimization._advance_l1_round(
                sess_bad, plan_b, state_b, pending_b, None,
                handoff=_block_handoff(pending_b, **bad_spec(tb)),
            )
        assert not l1_b
        assert not ds_b
        assert res_b["completed_rounds"] == 0
        assert res_b["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
        assert res_b["latest_observation"]["execution"] is None

    # 6) Mixed INCOMPLETE + confirmed BLOCK: interrupted before settle -> recover after cutoff
    #    must still reject as FAIL with 0 re-scans, 0 L1 dispatch, and 0 downstream dispatch.
    for tag, block_count, findings in (
        ("block-count", 1, []),
        ("block-finding", 0, [{
            "file": "kernels/op.py", "line": 1, "lang": "python",
            "rule_id": "SYNTAX_ERROR", "severity": "BLOCK",
            "risk_category": "comparison", "message": "PRIVATE_BLOCK_MSG",
            "critic_hint": "PRIVATE_BLOCK_HINT",
        }]),
    ):
        sess_mix, _, _, pending_mix, tmix = _prepare_waiting_session(f"incomplete-block-{tag}")
        plain_inc = {
            **_block_handoff(pending_mix, completed_at=tmix + 9.90),
            "raw_status": "INCOMPLETE", "block_count": 0, "findings": [],
            "coverage_errors": ["gap"],
        }
        assert not _static_round.persist_l0_handoff(sess_mix, pending_mix, plain_inc)
        assert not _static_round.private_l0_handoff_path(
            sess_mix, pending_mix["attempt_id"]
        ).exists()

        mixed_handoff = {
            **_block_handoff(pending_mix, completed_at=tmix + 9.95),
            "raw_status": "INCOMPLETE", "block_count": block_count, "findings": findings,
            "coverage_errors": ["partial_gap"],
        }
        orig_advance = optimization._advance_l1_round

        def interrupt_on_handoff(root, plan, state, pending, assess, *, handoff=None, **kw):
            if handoff is not None:
                raise RuntimeError("interrupted after scan before settle")
            return orig_advance(root, plan, state, pending, assess, handoff=handoff, **kw)

        with monkeypatch.context() as hook:
            hook.setattr(optimization.time, "time", lambda: tmix + 9.95)
            hook.setattr(_static_round, "scan_handoff", lambda *a, **kw: mixed_handoff)
            hook.setattr(optimization, "_advance_l1_round", interrupt_on_handoff)
            view_mix = optimization.status(sess_mix)
            with pytest.raises(RuntimeError, match="interrupted after scan before settle"):
                optimization._continue_l1_round(sess_mix, view_mix)

        receipt_path = _static_round.private_l0_handoff_path(sess_mix, pending_mix["attempt_id"])
        assert receipt_path.is_file()
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert receipt["handoff"]["raw_status"] == "INCOMPLETE"
        assert receipt["completed_at"] == pytest.approx(tmix + 9.95)

        l1_mix: list[str] = []
        ds_mix: list[str] = []
        with monkeypatch.context() as hook:
            hook.setattr(optimization.time, "time", lambda: tmix + 10.01)
            hook.setattr(
                _static_round, "scan_handoff", lambda *a, **kw: pytest.fail("Must not rerun L0")
            )
            hook.setattr(_l1_worker, "dispatch", lambda *a: l1_mix.append("l1"))
            hook.setattr(_round_worker, "dispatch", lambda *a: ds_mix.append("ds"))
            assert main(["benchmarks", "session", "recover", "--session", str(sess_mix)]) == 0
            rec_mix = json.loads(capsys.readouterr().out)

        assert not l1_mix
        assert not ds_mix
        assert rec_mix["completed_rounds"] == 1
        assert rec_mix["latest_observation"]["pre_check"]["verdict"] == "FAIL"
        assert rec_mix["latest_observation"]["assessment"]["verdict"] == "FAIL"
        assert rec_mix["latest_observation"]["execution"] is None
        mix_audit = _static_round.read_private_audit(sess_mix, pending_mix["attempt_id"])
        assert mix_audit["basis"] == "l0_reject"
        assert mix_audit["scan_completed_at"] == pytest.approx(tmix + 9.95)

    # 7a) Concurrent continuation at +10.01 (< outer +20.00) while scanner is paused after
    #     producing a timely BLOCK (+9.95) but BEFORE persisting the L0 receipt: must NOT settle
    #     timeout or dispatch L1/downstream; once scanner resumes, timely BLOCK rejects as FAIL.
    sess_race, _, _, pending_race, tr = _prepare_waiting_session("concurrent-before-receipt")
    race_now = [tr + 9.50]
    before_persist = threading.Event()
    allow_persist = threading.Event()
    race_l1: list[str] = []
    race_ds: list[str] = []
    scanner_out: list[dict] = []
    scanner_err: list[BaseException] = []
    orig_persist_l0 = _static_round.persist_l0_handoff

    def paused_persist_l0(root, pending, handoff):
        if root == sess_race and not before_persist.is_set():
            before_persist.set()
            assert allow_persist.wait(timeout=10)
        return orig_persist_l0(root, pending, handoff)

    def race_scan(inputs, deadline, cancellation, *, options):
        race_now[0] = tr + 10.01
        return _block_handoff(pending_race, completed_at=tr + 9.95)

    def run_scanner(view_arg):
        try:
            scanner_out.append(optimization._continue_l1_round(sess_race, view_arg))
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            scanner_err.append(exc)

    with monkeypatch.context() as hook:
        hook.setattr(optimization.time, "time", lambda: race_now[0])
        hook.setattr(_static_round, "scan_handoff", race_scan)
        hook.setattr(_static_round, "persist_l0_handoff", paused_persist_l0)
        hook.setattr(_l1_worker, "dispatch", lambda *a: race_l1.append("l1"))
        hook.setattr(_round_worker, "dispatch", lambda *a: race_ds.append("ds"))
        view_race = optimization.status(sess_race)
        thread = threading.Thread(target=run_scanner, args=(view_race,))
        thread.start()
        try:
            assert before_persist.wait(timeout=10)
            # Receipt has NOT been written yet, and clock is past static deadline (+10.01 < +20.00).
            assert not _static_round.private_l0_handoff_path(
                sess_race, pending_race["attempt_id"]
            ).exists()
            concurrent_view = optimization._continue_l1_round(sess_race, view_race)
            assert concurrent_view["pending"]["pre_check"]["verdict"] == "waiting"
            assert not race_l1
            assert not race_ds
        finally:
            allow_persist.set()
            thread.join(timeout=10)

    assert not thread.is_alive()
    assert not scanner_err
    assert not race_l1
    assert not race_ds
    assert len(scanner_out) == 1
    assert scanner_out[0]["completed_rounds"] == 1
    assert scanner_out[0]["latest_observation"]["pre_check"]["verdict"] == "FAIL"
    assert scanner_out[0]["latest_observation"]["assessment"]["verdict"] == "FAIL"
    assert scanner_out[0]["latest_observation"]["execution"] is None
    race_audit = _static_round.read_private_audit(sess_race, pending_race["attempt_id"])
    assert race_audit["basis"] == "l0_reject"
    assert race_audit["scan_completed_at"] == pytest.approx(tr + 9.95)

    # 7b) Outer deadline (+20.01 >= +20.00) is still honored even if a scanner holds SCAN_LOCK.
    sess_outer, _, _, pending_outer, to = _prepare_waiting_session("concurrent-past-outer")
    outer_now = [to + 9.50]
    outer_before_persist = threading.Event()
    outer_allow_persist = threading.Event()
    outer_l1: list[str] = []
    outer_ds: list[str] = []
    outer_err: list[BaseException] = []

    def paused_outer_persist(root, pending, handoff):
        if root == sess_outer and not outer_before_persist.is_set():
            outer_before_persist.set()
            assert outer_allow_persist.wait(timeout=10)
        return orig_persist_l0(root, pending, handoff)

    def outer_scan(inputs, deadline, cancellation, *, options):
        outer_now[0] = to + 20.01
        return _block_handoff(pending_outer, completed_at=to + 9.95)

    def run_outer_scanner(view_arg):
        try:
            optimization._continue_l1_round(sess_outer, view_arg)
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            outer_err.append(exc)

    with monkeypatch.context() as hook:
        hook.setattr(optimization.time, "time", lambda: outer_now[0])
        hook.setattr(_static_round, "scan_handoff", outer_scan)
        hook.setattr(_static_round, "persist_l0_handoff", paused_outer_persist)
        hook.setattr(_l1_worker, "dispatch", lambda *a: outer_l1.append("l1"))
        hook.setattr(_round_worker, "dispatch", lambda *a: outer_ds.append("ds"))
        view_outer = optimization.status(sess_outer)
        outer_thread = threading.Thread(target=run_outer_scanner, args=(view_outer,))
        outer_thread.start()
        try:
            assert outer_before_persist.wait(timeout=10)
            ended_view = optimization._continue_l1_round(sess_outer, view_outer)
            assert ended_view["completed_rounds"] == 0
            assert ended_view["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
            assert ended_view["latest_observation"]["execution"] is None
            assert not outer_l1
            assert not outer_ds
        finally:
            outer_allow_persist.set()
            outer_thread.join(timeout=10)

    assert not outer_thread.is_alive()
    assert not outer_err
    assert not outer_l1
    assert not outer_ds
