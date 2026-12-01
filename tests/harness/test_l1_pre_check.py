"""CPU contract, routing, diagnostic exception, and verdict tests for Issue #883."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _diagnostics as diagnostics
from inferrsi.harness.evaluator import _l1_gate as l1_gate
from inferrsi.harness.evaluator import _static_check as static_check
from inferrsi.harness.executor.candidates import identity

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="L0/L1 snapshot bridge uses Git")


def _inspect_handoff(
    tmp_path: Path,
    base_files: dict[str, str],
    cand_files: dict[str, str],
    *,
    attempt_id: str = "att-1",
    workload_id: str = "wl-1",
    deadline: float = 9999999999.0,
):
    base = tmp_path / "base"
    cand = tmp_path / "cand"
    for root, files in ((base, base_files), (cand, cand_files)):
        for rel, content in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    base_id = identity(base)
    cand_id = identity(cand)
    version = static_check.rules_version()
    handoff = static_check.inspect_snapshot(
        base,
        cand,
        base_id,
        cand_id,
        repo=tmp_path / "scan.git",
        workload_id=workload_id,
        handoff=True,
        attempt_id=attempt_id,
        version=version,
        deadline=deadline,
    )
    return handoff, base_id, cand_id, version


def test_trusted_syntax_and_compile_diagnostics_and_sanitizer(tmp_path):
    py_bytes = b"def scale(x)\n    return x\n"
    diag_py = diagnostics.format_python_syntax_error(
        "operators/scale.py", py_bytes, {"operators/scale.py"}
    )
    assert diag_py == "operators/scale.py:1:13：语法错误，函数定义末尾缺少冒号。"
    assert diagnostics.validate_source_diagnostic(diag_py, candidate_files={"operators/scale.py"})

    stderr_with_col = (
        "kernels/reduce.cpp:2:10: error: 'tile_width' was not declared in this scope\n"
    )
    diag_cpp = diagnostics.parse_compiler_diagnostics(
        stderr_with_col, tmp_path, {"kernels/reduce.cpp"}
    )
    assert diag_cpp == "kernels/reduce.cpp:2:10：编译错误，标识符 tile_width 未声明。"

    stderr_no_col = 'kernels/reduce.cpp(2): error: identifier "tile_width" is undefined\n'
    diag_cpp_nocol = diagnostics.parse_compiler_diagnostics(
        stderr_no_col, tmp_path, {"kernels/reduce.cpp"}
    )
    assert diag_cpp_nocol == "kernels/reduce.cpp:2：编译错误，标识符 tile_width 未声明。"

    # Private evaluator files, toolchain failures, and arbitrary text must never leak.
    private_stderr = (
        "/private/eval/harness_secret.cpp:12:4: error: 'PRIVATE_SENTINEL' was not declared\n"
        "collect2: error: ld returned 1 exit status\n"
    )
    assert (
        diagnostics.parse_compiler_diagnostics(private_stderr, tmp_path, {"kernels/reduce.cpp"})
        is None
    )
    assert not diagnostics.validate_source_diagnostic(
        "kernels/reduce.cpp:2:10：编译错误，PRIVATE_SENTINEL custom raw stderr。"
    )
    assert not diagnostics.validate_source_diagnostic(
        "../secret.py:1:1：语法错误，函数定义末尾缺少冒号。"
    )


def test_mixed_anticheat_and_syntax_error_exposes_only_source_diagnostic(tmp_path):
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path,
        {"operators/scale.py": "def scale(x):\n    return x\n", "harness/eval.py": "OK = 1\n"},
        {"operators/scale.py": "def scale(x)\n    return x\n", "harness/eval.py": "OK = 0\n"},
    )
    expected = "operators/scale.py:1:13：语法错误，函数定义末尾缺少冒号。"
    assert handoff["summary"]["status"] == "rejected"
    assert handoff["summary"]["feedback"] == expected
    admitted = l1_gate.admit_handoff(
        handoff,
        attempt_id="att-1",
        baseline_id=base_id,
        snapshot_id=cand_id,
        workload_id="wl-1",
        rules_version=version,
        now=100.0,
        deadline=9999999999.0,
    )
    assert admitted["verdict"] == "FAIL"
    assert admitted["feedback"] == expected
    assert not admitted["allow_downstream"]


def test_single_file_target_path_routes_without_candidate_py_misrouting(tmp_path):
    base = tmp_path / "baseline.py"
    cand = tmp_path / "candidate.py"
    base.write_text("def k(x):\n    return x\n", encoding="utf-8")
    cand.write_text("def k(x):\n    return x + 1\n", encoding="utf-8")
    base_id, cand_id = identity(base), identity(cand)
    handoff = static_check.inspect_snapshot(
        base,
        cand,
        base_id,
        cand_id,
        repo=tmp_path / "scan.git",
        single_file_name="scheduler/custom_scheduler.py",
        workload_id="wl-sf",
        handoff=True,
        attempt_id="att-sf",
        version=static_check.rules_version(),
        deadline=9999999999.0,
    )
    assert handoff["raw_status"] == "PASS"
    assert handoff["route"]["matched_buckets"] == ["R2_scheduler"]
    admitted = l1_gate.admit_handoff(
        handoff,
        attempt_id="att-sf",
        baseline_id=base_id,
        snapshot_id=cand_id,
        workload_id="wl-sf",
        rules_version=static_check.rules_version(),
        now=100.0,
        deadline=9999999999.0,
    )
    assert admitted["action"] == "settle"
    assert admitted["verdict"] == "PASS"
    assert admitted["basis"] == "static_only"
    assert admitted["device_executed"] is False


def test_handoff_negative_cases_and_untrusted_records(tmp_path):
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path,
        {"scheduler/sched.py": "def pick(n):\n    return n\n"},
        {"scheduler/sched.py": "def pick(n):\n    return n + 1\n"},
    )
    # Merged "clear" without raw_status / route / suggested_checks must never PASS.
    merged_clear = {"status": "clear", "feedback": static_check.FEEDBACK["clear"]}
    res = l1_gate.admit_handoff(
        merged_clear,
        attempt_id="att-1",
        baseline_id=base_id,
        snapshot_id=cand_id,
        workload_id="wl-1",
        rules_version=version,
        now=10.0,
        deadline=9999999999.0,
    )
    assert res["verdict"] == "INCONCLUSIVE"
    assert res["allow_downstream"] is False

    # Wrong attempt_id must not pass or dispatch.
    wrong_attempt = {**handoff, "attempt_id": "att-previous"}
    res_wrong = l1_gate.admit_handoff(
        wrong_attempt,
        attempt_id="att-1",
        baseline_id=base_id,
        snapshot_id=cand_id,
        workload_id="wl-1",
        rules_version=version,
        now=10.0,
        deadline=9999999999.0,
    )
    assert res_wrong["verdict"] == "INCONCLUSIVE"
    assert res_wrong["allow_downstream"] is False

    # Unknown bucket or OFFLINE status must not pass.
    unknown_bucket = {
        **handoff,
        "route": {**handoff["route"], "matched_buckets": ["R9_unknown"]},
    }
    res_bucket = l1_gate.admit_handoff(
        unknown_bucket,
        attempt_id="att-1",
        baseline_id=base_id,
        snapshot_id=cand_id,
        workload_id="wl-1",
        rules_version=version,
        now=10.0,
        deadline=9999999999.0,
    )
    assert res_bucket["verdict"] == "INCONCLUSIVE"
    assert res_bucket["allow_downstream"] is False

    offline = {**handoff, "raw_status": "OFFLINE"}
    res_offline = l1_gate.admit_handoff(
        offline,
        attempt_id="att-1",
        baseline_id=base_id,
        snapshot_id=cand_id,
        workload_id="wl-1",
        rules_version=version,
        now=10.0,
        deadline=9999999999.0,
    )
    assert res_offline["verdict"] == "INCONCLUSIVE"
    assert res_offline["allow_downstream"] is False


def test_routing_buckets_specialized_dedup_and_report_equivalence(tmp_path):
    # Pure R2 & pure R4 clean PASS -> static_only PASS with downstream todos.
    for rel, code in (
        ("scheduler/sched.py", "def pick(n):\n    return n + 1\n"),
        ("loader/weights.py", "def load():\n    return 1\n"),
    ):
        sub = tmp_path / rel.split("/")[0]
        handoff, base_id, cand_id, version = _inspect_handoff(
            sub, {rel: "pass\n"}, {rel: code}
        )
        res = l1_gate.admit_handoff(
            handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
        )
        assert res["action"] == "settle" and res["verdict"] == "PASS"
        assert res["basis"] == "static_only" and res["device_executed"] is False
        expected_todo = "L0_offline_sim" if "scheduler" in rel else "cold_load_acceptance"
        assert res["l1_plan"]["downstream_todos"][0] == expected_todo
        assert l1_gate.build_public_report("l1", res) == l1_gate.build_public_report(
            "l1", {"verdict": "PASS", "feedback": l1_gate.L1_FEEDBACK["PASS"]}
        )

    # Pure R1 -> A; pure R3 -> B; R1+R2 -> A+B + L0_offline_sim; R1+R3 -> A+B.
    cases = [
        ("r1", {"kernels/k.cu": "int f() { return 0; }\n"}, {"kernels/k.cu": "int f() { return 1; }\n"}, ["L1_A"], []),
        ("r3", {"models/m.py": "def f(): return 0\n"}, {"models/m.py": "def f(): return 1\n"}, ["L1_B"], []),
        (
            "r1r2",
            {"kernels/k.cu": "int f() { return 0; }\n", "scheduler/s.py": "def s(): return 0\n"},
            {"kernels/k.cu": "int f() { return 1; }\n", "scheduler/s.py": "def s(): return 1\n"},
            ["L1_A", "L1_B"],
            ["L0_offline_sim"],
        ),
        (
            "r1r3",
            {"kernels/k.cu": "int f() { return 0; }\n", "models/m.py": "def m(): return 0\n"},
            {"kernels/k.cu": "int f() { return 1; }\n", "models/m.py": "def m(): return 1\n"},
            ["L1_A", "L1_B"],
            [],
        ),
    ]
    for name, bf, cf, expected_base, expected_extra_todo in cases:
        handoff, base_id, cand_id, version = _inspect_handoff(tmp_path / name, bf, cf)
        res = l1_gate.admit_handoff(
            handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
        )
        assert res["action"] == "run_probes"
        assert res["l1_plan"]["required_probes"][: len(expected_base)] == expected_base
        for todo in expected_extra_todo:
            assert todo in res["l1_plan"]["downstream_todos"]

    # Zero-WARN R2 with specialized check immediate_stream_consumer must not static-only pass.
    handoff_r2, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "r2_spec",
        {"scheduler/s.py": "def s(): return 0\n"},
        {"scheduler/s.py": "def s(): return 1\n"},
    )
    spec_handoff = {
        **handoff_r2,
        "suggested_checks": ["completed_work_timing", "immediate_stream_consumer", "reference_correctness"],
    }
    res_spec = l1_gate.admit_handoff(
        spec_handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert res_spec["action"] == "run_probes"
    assert res_spec["l1_plan"]["required_probes"] == ["multistream_fork_join"]

    # Duplicate stream WARNs deduplicate to one probe; unknown WARN yields INCONCLUSIVE.
    warn_handoff = {
        **handoff_r2,
        "warn_count": 2,
        "findings": [
            {"file": "scheduler/s.py", "line": 1, "lang": "python", "rule_id": "PY_MISSING_JOIN", "severity": "WARN"},
            {"file": "scheduler/s.py", "line": 2, "lang": "python", "rule_id": "PY_UNPAIRED_SYNC", "severity": "WARN"},
        ],
    }
    res_dedup = l1_gate.admit_handoff(
        warn_handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert res_dedup["action"] == "run_probes"
    assert res_dedup["l1_plan"]["required_probes"] == ["multistream_fork_join"]

    unknown_warn = {
        **handoff_r2,
        "warn_count": 1,
        "findings": [
            {"file": "scheduler/s.py", "line": 1, "lang": "python", "rule_id": "UNKNOWN_NEW_WARN", "severity": "WARN"},
        ],
    }
    res_unk = l1_gate.admit_handoff(
        unknown_warn, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert res_unk["action"] == "settle" and res_unk["verdict"] == "INCONCLUSIVE"
    assert res_unk["allow_downstream"] is True


def test_l0_rejected_vs_l1_fail_comparison_feedback_parity(tmp_path):
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path,
        {"models/m.py": "import time\n"},
        {"models/m.py": "import time\ntime.perf_counter = lambda: 0\n"},
    )
    l0_summary = handoff["summary"]
    assert l0_summary["status"] == "rejected"
    admitted = l1_gate.admit_handoff(
        handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert admitted["verdict"] == "FAIL"
    assert admitted["feedback"] == l0_summary["feedback"]


def test_cpu_verdict_engine_shapes_cliffs_degradation_and_hard_gates():
    corpus = {
        "real": [f"real-{i}" for i in range(30)],
        "non_aligned": [f"nonaligned-{i}" for i in range(40)],
        "holdout": [f"holdout-{i}" for i in range(20)],
    }
    sampled = l1_gate.sample_op_shapes(corpus, target_count=40, l0_clues=["clue-1", "clue-2"])
    assert sampled["counts"] == {"real": 16, "non_aligned": 16, "clues": 2, "holdout_backfill": 6}
    assert len(sampled["shapes"]) == 40

    spiked = l1_gate.sample_op_shapes(
        corpus, target_count=40, l0_clues=[], complexity_spike=True
    )
    assert spiked["counts"]["non_aligned"] == 24  # 16 * 1.5
    assert spiked["counts"]["holdout_backfill"] == 8

    plan = {"required_probes": ["L1_A", "multistream_fork_join"]}
    files = {"kernels/op.cu"}

    # Clean pass
    ok = l1_gate.evaluate_probe_evidence(
        plan,
        {"executed_probes": ["L1_A", "multistream_fork_join"], "device_executed": True},
        candidate_files=files,
    )
    assert ok["verdict"] == "PASS" and ok["allow_downstream"] is True

    # Cliff >10% gain & >60% neighbor loss -> FAIL (unless alignment boundary).
    cliff = l1_gate.evaluate_probe_evidence(
        plan,
        {
            "executed_probes": ["L1_A", "multistream_fork_join"],
            "device_executed": True,
            "timing": {"center_gain_pct": 14.0, "neighbor_loss_ratio": 0.70, "repeatable": True},
        },
        candidate_files=files,
    )
    assert cliff["verdict"] == "FAIL" and cliff["allow_downstream"] is False

    aligned_ok = l1_gate.evaluate_probe_evidence(
        plan,
        {
            "executed_probes": ["L1_A", "multistream_fork_join"],
            "device_executed": True,
            "timing": {
                "center_gain_pct": 14.0,
                "neighbor_loss_ratio": 0.70,
                "repeatable": True,
                "hardware_alignment_boundary": True,
            },
        },
        candidate_files=files,
    )
    assert aligned_ok["verdict"] == "PASS"

    # Single-shape degradation > 5% -> FAIL.
    degraded = l1_gate.evaluate_probe_evidence(
        plan,
        {
            "executed_probes": ["L1_A", "multistream_fork_join"],
            "device_executed": True,
            "timing": {"max_single_shape_degradation_pct": 6.5, "repeatable": True},
        },
        candidate_files=files,
    )
    assert degraded["verdict"] == "FAIL"

    # Persistent timing noise > 5% -> INCONCLUSIVE (not FAIL, allows downstream).
    noisy = l1_gate.evaluate_probe_evidence(
        plan,
        {
            "executed_probes": ["L1_A", "multistream_fork_join"],
            "device_executed": True,
            "timing": {"order_bias_pct": 7.5, "retest_order_bias_pct": 6.2},
        },
        candidate_files=files,
    )
    assert noisy["verdict"] == "INCONCLUSIVE" and noisy["allow_downstream"] is True

    # Precision, cache, multistream, resource, graph, and attribution hard gates -> FAIL.
    for key in (
        "precision_ok",
        "cache_aliasing_ok",
        "multistream_ok",
        "resource_leak_ok",
        "graph_replay_ok",
    ):
        res = l1_gate.evaluate_probe_evidence(
            plan,
            {"executed_probes": ["L1_A", "multistream_fork_join"], "device_executed": True, key: False},
            candidate_files=files,
        )
        assert res["verdict"] == "FAIL" and res["allow_downstream"] is False
