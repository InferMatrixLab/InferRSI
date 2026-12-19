"""CPU contract, routing, diagnostic exception, and verdict tests for Issue #883."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from inferrsi.harness.evaluator import _diagnostics as diagnostics
from inferrsi.harness.evaluator import _l1_gate as l1_gate
from inferrsi.harness.evaluator import _static_check as static_check
from inferrsi.harness.executor.candidates import identity
from inferrsi.harness.manager import _static_round as static_round

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="L0/L1 snapshot bridge uses Git"
)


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


@pytest.mark.parametrize(("setup", "fallback"), [
    ("", "    return general(x)[0]\n"),
    ("    out = general(x)\n    result = out\n", "    return result[0]\n"),
])
def test_indexed_kernel_result_routes_to_l1_shape_sweep(tmp_path, setup, fallback):
    path = "vllm/v1/worker/runner.py"
    common = (
        "def fast(x):\n    return (x + x, None)\n"
        "def general(x):\n    return (x * 2, None)\n"
        "def forward(x, num_tokens):\n"
    )
    candidate = (
        common + setup + "    if num_tokens in {16, 64}:\n        return fast(x)[0]\n" + fallback
    )
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path, {path: common + setup + fallback}, {path: candidate}
    )
    result = l1_gate.admit_handoff(
        handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert result["action"] == "run_probes"
    assert result["l1_plan"]["required_probes"] == ["L1_B", "shape_domain_sweep"]
    assert result["l1_plan"]["unmapped_warns"] == []


def test_cpp_shape_dispatch_routes_to_l1_shape_sweep(tmp_path):
    path = "csrc/dispatch.cu"
    header = "int dispatch(int rows, int cols) {\n"
    fallback = "    return generic_kernel(rows, cols);\n}\n"
    specialized = "    if (rows == 17 && cols == 80) return fast_kernel(rows, cols);\n"
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path, {path: header + fallback}, {path: header + specialized + fallback},
    )
    result = l1_gate.admit_handoff(
        handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert result["action"] == "run_probes"
    assert result["l1_plan"]["required_probes"] == ["L1_A", "shape_domain_sweep"]
    assert result["l1_plan"]["unmapped_warns"] == []


def test_reduction_in_index_routes_to_l1_shape_sweep(tmp_path):
    path = "vllm/v1/worker/runner.py"
    common = (
        "def max_index(row):\n    return max(range(len(row)), key=row.__getitem__)\n"
        "def forward(row, num_tokens):\n"
    )
    fallback = "    return row[max_index(row)]\n"
    specialized = "    if num_tokens in {16, 64}:\n        return max(row)\n"
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path, {path: common + fallback}, {path: common + specialized + fallback},
    )
    assert handoff["summary"]["status"] == "warning"
    result = l1_gate.admit_handoff(
        handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert result["action"] == "run_probes"
    assert result["l1_plan"]["required_probes"] == ["L1_B", "shape_domain_sweep"]
    assert result["l1_plan"]["unmapped_warns"] == []


def test_trusted_syntax_and_compile_diagnostics_and_sanitizer(tmp_path):
    py_bytes = b"def scale(x)\n    return x\n"
    diag_py = diagnostics.format_python_syntax_error(
        "operators/scale.py", py_bytes, {"operators/scale.py"}
    )
    assert diag_py == "operators/scale.py:1:13：语法错误，函数定义末尾缺少冒号。"
    assert diagnostics.validate_source_diagnostic(diag_py, candidate_files={"operators/scale.py"})
    assert not diagnostics.validate_source_diagnostic(
        diag_py.replace("operators/", "operators/./"), candidate_files={"operators/scale.py"}
    )

    cpp_file = tmp_path / "kernels/reduce.cpp"
    cpp_file.parent.mkdir(parents=True, exist_ok=True)
    cpp_file.write_text("int f() {\n  return tile_width;\n}\n", encoding="utf-8")

    stderr_with_col = (
        "kernels/reduce.cpp:2:10: error: 'tile_width' was not declared in this scope\n"
    )
    diag_cpp = diagnostics.parse_compiler_diagnostics(
        stderr_with_col, tmp_path, {"kernels/reduce.cpp"}
    )
    assert diag_cpp == "kernels/reduce.cpp:2:10：编译错误，标识符 tile_width 未声明。"

    # Real GCC emits UTF-8 curly quotes (‘tile_width’).
    stderr_curly = (
        "kernels/reduce.cpp:2:10: error: \u2018tile_width\u2019 was not declared in this scope\n"
    )
    diag_curly = diagnostics.parse_compiler_diagnostics(
        stderr_curly, tmp_path, {"kernels/reduce.cpp"}
    )
    assert diag_curly == "kernels/reduce.cpp:2:10：编译错误，标识符 tile_width 未声明。"

    if shutil.which("g++"):
        cpp_file.write_text("int f() {\n\t\t\treturn tile_width;\n}\n", encoding="utf-8")
        proc = subprocess.run(
            ["g++", "-fsyntax-only", "kernels/reduce.cpp"],
            cwd=tmp_path, capture_output=True, text=True, check=False,
        )
        assert proc.returncode != 0
        diag_real_gcc = diagnostics.parse_compiler_diagnostics(
            proc.stderr, tmp_path, {"kernels/reduce.cpp"}
        )
        assert diag_real_gcc == "kernels/reduce.cpp:2:32：编译错误，标识符 tile_width 未声明。"

    stderr_no_col = 'kernels/reduce.cpp(2): error: identifier "tile_width" is undefined\n'
    diag_cpp_nocol = diagnostics.parse_compiler_diagnostics(
        stderr_no_col, tmp_path, {"kernels/reduce.cpp"}
    )
    assert diag_cpp_nocol == "kernels/reduce.cpp:2：编译错误，标识符 tile_width 未声明。"

    # Out-of-bounds line or nonexistent symbol in frozen candidate must be rejected (return None).
    one_line_root = tmp_path / "one_line"
    (one_line_root / "kernels").mkdir(parents=True)
    (one_line_root / "kernels/short.cpp").write_text("int ok = 1;\n", encoding="utf-8")
    assert diagnostics.parse_compiler_diagnostics(
        "kernels/short.cpp:2:5: error: 'ghost_var' was not declared in this scope\n",
        one_line_root, {"kernels/short.cpp"},
    ) is None
    assert diagnostics.parse_compiler_diagnostics(
        "kernels/short.cpp:1:5: error: 'ghost_var' was not declared in this scope\n",
        one_line_root, {"kernels/short.cpp"},
    ) is None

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


def test_compile_diagnostic_requires_evidence_from_the_reported_candidate_line(tmp_path):
    source = tmp_path / "op.cpp"
    source.write_text("int local_name;\nint f() { return g(); }\n", encoding="utf-8")
    files = {"op.cpp"}
    assert diagnostics.parse_compiler_diagnostics(
        "op.cpp:2:1: error: 'local_name' was not declared", tmp_path, files
    ) is None
    assert diagnostics.parse_compiler_diagnostics(
        "op.cpp:2:18: error: cannot convert 'PrivateType' to 'int'", tmp_path, files
    ) == "op.cpp:2:18：编译错误，类型不匹配。"
    for evidence in (
        {"compile_error": "op.cpp:1:1：编译错误，标识符 local_name 未声明。"},
        {"compile_error": {"stderr": "op.cpp:2:18: error: 'local_name' was not declared"}},
    ):
        result = l1_gate.evaluate_probe_evidence(
            {"required_probes": ["L1_A"]}, evidence, candidate_root=tmp_path, candidate_files=files
        )
        assert result["verdict"] == "INCONCLUSIVE"
        assert result["feedback"] == l1_gate.L1_FEEDBACK["INCONCLUSIVE"]
        hard_fail = l1_gate.evaluate_probe_evidence(
            {"required_probes": ["L1_A"]},
            {**evidence, "device_executed": True, "precision_ok": False},
            candidate_root=tmp_path, candidate_files=files,
        )
        assert hard_fail["verdict"] == "FAIL" and hard_fail["allow_downstream"] is False


def test_single_file_compiler_paths_resolve_to_registered_entry(tmp_path):
    source = tmp_path / "attempt/candidate.py"
    source.parent.mkdir()
    source.write_text("int f() { return tile_width; }\n", encoding="utf-8")
    files = {"kernels/reduce.cpp"}
    for path in (str(source), source.name, "kernels/reduce.cpp", str(tmp_path / source.name)):
        message = f"{path}:1:18: error: 'tile_width' was not declared"
        diag = diagnostics.parse_compiler_diagnostics(message, source, files)
        if path == str(tmp_path / source.name):
            assert diag is None
        else:
            assert diag == "kernels/reduce.cpp:1:18：编译错误，标识符 tile_width 未声明。"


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
        (
            "r1",
            {"kernels/k.cu": "int f() { return 0; }\n"},
            {"kernels/k.cu": "int f() { return 1; }\n"},
            ["L1_A"],
            [],
        ),
        (
            "r3",
            {"models/m.py": "def f(): return 0\n"},
            {"models/m.py": "def f(): return 1\n"},
            ["L1_B"],
            [],
        ),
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

    # Unclassified file (helpers/math.py) must NOT be treated as confirmed R3 -> INCONCLUSIVE!
    handoff_uncls, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "unclassified",
        {"helpers/math.py": "SCALE = 1\n"},
        {"helpers/math.py": "SCALE = 2\n"},
    )
    assert handoff_uncls["route"]["unclassified_files"] == ["helpers/math.py"]
    res_uncls = l1_gate.admit_handoff(
        handoff_uncls, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert res_uncls["action"] == "settle"
    assert res_uncls["verdict"] == "INCONCLUSIVE"
    assert res_uncls["allow_downstream"] is False
    assert res_uncls["device_executed"] is False
    del handoff_uncls["route"]["unclassified_files"]
    without_classification = l1_gate.admit_handoff(
        handoff_uncls, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert without_classification["verdict"] == "INCONCLUSIVE"
    assert without_classification["allow_downstream"] is False

    # Zero-WARN R2 with specialized check immediate_stream_consumer must not static-only pass.
    handoff_r2, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "r2_spec",
        {"scheduler/s.py": "def s(): return 0\n"},
        {"scheduler/s.py": "def s(): return 1\n"},
    )
    spec_handoff = {
        **handoff_r2,
        "suggested_checks": [
            "completed_work_timing", "immediate_stream_consumer", "reference_correctness",
        ],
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
            {
                "file": "scheduler/s.py", "line": 1, "lang": "python",
                "rule_id": "PY_MISSING_JOIN", "severity": "WARN",
            },
            {
                "file": "scheduler/s.py", "line": 2, "lang": "python",
                "rule_id": "PY_UNPAIRED_SYNC", "severity": "WARN",
            },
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
            {
                "file": "scheduler/s.py", "line": 1, "lang": "python",
                "rule_id": "UNKNOWN_NEW_WARN", "severity": "WARN",
            },
        ],
    }
    res_unk = l1_gate.admit_handoff(
        unknown_warn, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert res_unk["action"] == "settle" and res_unk["verdict"] == "INCONCLUSIVE"
    assert res_unk["allow_downstream"] is True


def test_l0_rejected_vs_l1_fail_feedback_parity_across_rules(tmp_path):
    cases = [
        (
            "timing",
            {"models/m.py": "import time\n"},
            {"models/m.py": "import time\ntime.perf_counter = lambda: 0\n"},
        ),
        (
            "shape_magic_branch",
            {"models/m.py": "def step(seq_len):\n    return seq_len\n"},
            {
                "models/m.py": (
                    "def step(seq_len):\n"
                    "    if seq_len in {463, 777}:\n"
                    "        return 0\n"
                    "    return seq_len\n"
                ),
            },
        ),
    ]
    for name, bf, cf in cases:
        handoff, base_id, cand_id, version = _inspect_handoff(tmp_path / name, bf, cf)
        l0_summary = handoff["summary"]
        assert l0_summary["status"] == "rejected"
        admitted = l1_gate.admit_handoff(
            handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
        )
        assert admitted["verdict"] == "FAIL"
        assert admitted["feedback"] == l0_summary["feedback"]
        device_evidence = {"precision_ok": False} if name == "timing" else {
            "timing": {"max_single_shape_degradation_pct": 12, "repeatable": True}
        }
        device = l1_gate.evaluate_probe_evidence(
            {"required_probes": ["L1_A"]}, {**device_evidence, "device_executed": True},
            candidate_files=set(),
        )
        assert admitted["feedback"] == device["feedback"]
        assert admitted["feedback"] in l1_gate.L1_FEEDBACK.values()

    for risks in (["cache", "precision"], [static_check.risk_category("UNKNOWN", "BLOCK")]):
        assert static_check.rejection_feedback(risks) == l1_gate.L1_FEEDBACK["FAIL_GENERIC"]


def test_unexecuted_probes_and_missing_assets_never_return_pass(tmp_path):
    l1_plan = {"required_probes": ["L1_B"]}

    # Nonexistent asset path must report missing_assets and device_executed=False.
    plan_missing = {
        "l1_assets": {"layer_slice_2l": str(tmp_path / "does-not-exist.safetensors")},
    }
    ev_missing = l1_gate.run_default_probes(plan_missing, l1_plan)
    assert ev_missing["status"] == "missing_assets"
    assert ev_missing["device_executed"] is False
    v_missing = l1_gate.evaluate_probe_evidence(
        l1_plan, ev_missing, candidate_files={"models/m.py"}
    )
    assert v_missing["verdict"] == "INCONCLUSIVE"

    # Existing asset file on CPU Slice 1 still has no device backend -> INCONCLUSIVE, never PASS.
    real_asset = tmp_path / "layer_slice_2l.safetensors"
    real_asset.write_bytes(b"stub")
    plan_present = {"l1_assets": {"layer_slice_2l": str(real_asset)}}
    ev_cpu = l1_gate.run_default_probes(plan_present, l1_plan)
    assert ev_cpu["device_executed"] is False
    assert ev_cpu["status"] == "inconclusive"
    v_cpu = l1_gate.evaluate_probe_evidence(l1_plan, ev_cpu, candidate_files={"models/m.py"})
    assert v_cpu["verdict"] == "INCONCLUSIVE" and v_cpu["allow_downstream"] is True

    # Verdict engine must also refuse PASS when device_executed is False or probe_results failed.
    v_no_dev = l1_gate.evaluate_probe_evidence(
        l1_plan,
        {"status": "completed", "executed_probes": ["L1_B"], "device_executed": False},
        candidate_files={"models/m.py"},
    )
    assert v_no_dev["verdict"] == "INCONCLUSIVE"
    v_bad_res = l1_gate.evaluate_probe_evidence(
        l1_plan,
        {
            "status": "completed",
            "executed_probes": ["L1_B"],
            "device_executed": True,
            "probe_results": {"L1_B": {"status": "skipped"}},
        },
        candidate_files={"models/m.py"},
    )
    assert v_bad_res["verdict"] == "INCONCLUSIVE"


def test_downstream_stage_label_prioritizes_verdict_over_completed_status():
    for pre_verdict, ds_verdict, expected in (
        ("PASS", "PASS", "下游评测通过"),
        ("PASS", "FAIL", "下游验证失败"),
        ("timeout", "FAIL", "下游评测失败"),
        ("PASS", "INCONCLUSIVE", "下游评测未形成结论"),
        ("timeout", "INCONCLUSIVE", "下游评测未形成结论"),
    ):
        record = {
            "pre_check": {"verdict": pre_verdict, "feedback": l1_gate.L1_FEEDBACK["PASS"]},
            "execution": {"status": "completed"},
            "assessment": {"status": "completed", "verdict": ds_verdict},
        }
        projected = static_round.public(record)
        assert projected["pre_check"]["downstream_status"] == expected


def test_latest_observation_keeps_previous_round_until_probe_cleanup():
    previous = {
        "attempt_id": "first", "started_at": 1,
        "assessment": {"verdict": "PASS"}, "execution": {"status": "completed"},
        "pre_check": {"verdict": "PASS", "feedback": l1_gate.L1_FEEDBACK["PASS"]},
    }
    pending = {
        "attempt_id": "second", "started_at": 2,
        "pre_check": {"phase": "settled", "verdict": "timeout",
                      "feedback": l1_gate.L1_FEEDBACK["TIMEOUT_L1"],
                      "allow_downstream": True, "probe_cleanup_verified": False},
    }
    state = {"rounds": [previous], "pending": pending}
    assert static_round.latest(state, "rounds") == static_round.public(previous)
    assert static_round.public(pending)["pre_check"]["downstream_status"] == "未开始"

    pending["pre_check"]["probe_cleanup_verified"] = True
    active = static_round.latest(state, "rounds")
    assert active["attempt_id"] == "second"
    assert active["pre_check"]["downstream_status"] == "下游评测进行中"


def _probe_timing(timing, **extra):
    plan = {"required_probes": ["L1_A"]}
    evidence = {
        "device_executed": True,
        "executed_probes": ["L1_A"],
        "probe_results": {"L1_A": {"status": "passed"}},
        "timing": timing,
        **extra,
    }
    return l1_gate.evaluate_probe_evidence(plan, evidence, candidate_files={"kernels/op.cu"})


@pytest.mark.parametrize("timing", [
    [1], [], "", 0, False,
    {"speedup_pct": float("nan")}, {"speedup_pct": 10**400},
    {"center_gain_pct": float("nan")}, {"neighbor_loss_ratio": True},
    {"max_single_shape_degradation_pct": float("inf")},
    {"order_bias_pct": float("-inf")}, {"order_bias_pct": False},
    {"retest_order_bias_pct": "bad"}, {"repeatable": None}, {"repeatable": 1},
    {"hardware_alignment_boundary": 1}, {"noise_exceeded": "true"},
    {"order_bias_pct": 12, "retest_order_bias_pct": False, "speedup_pct": True},
])
def test_probe_timing_rejects_malformed_evidence(timing):
    result = _probe_timing(timing, trace_attribution_ok=False)
    assert result["verdict"] == "INCONCLUSIVE" and result["allow_downstream"] is True
    assert result["basis"] == "missing_evidence"
    assert result["private_reason"] == "invalid_timing_evidence"


@pytest.mark.parametrize("retest", [None, False, "bad", float("nan"), float("inf"), 10**400, 6])
def test_probe_timing_excessive_bias_needs_a_usable_retest(retest):
    result = _probe_timing({"order_bias_pct": 12, "retest_order_bias_pct": retest})
    assert result["verdict"] == "INCONCLUSIVE" and result["allow_downstream"] is True
    assert result["basis"] == "noisy_timing"
    assert result["private_reason"] == "persistent_timing_noise"


def test_probe_timing_preserves_defaults_and_hard_failures():
    assert _probe_timing(None)["verdict"] == "PASS"
    assert _probe_timing({"speedup_pct": None, "noise_exceeded": False})["verdict"] == "PASS"
    assert _probe_timing({"order_bias_pct": 12})["basis"] == "noisy_timing"
    assert _probe_timing({"order_bias_pct": 12, "retest_order_bias_pct": 0})["verdict"] == "PASS"
    assert _probe_timing({"noise_exceeded": True})["basis"] == "noisy_timing"
    assert _probe_timing({"max_single_shape_degradation_pct": 6})["verdict"] == "FAIL"
    hard = _probe_timing({"repeatable": None}, precision_ok=False)
    assert hard["verdict"] == "FAIL" and hard["allow_downstream"] is False
    assert hard["private_reason"] == "precision_failed"


def test_cpu_verdict_engine_shapes_cliffs_degradation_and_hard_gates():
    corpus = {
        "real": [f"real-{i}" for i in range(30)],
        "non_aligned": [f"nonaligned-{i}" for i in range(40)],
        "holdout": [f"holdout-{i}" for i in range(20)],
    }
    sampled = l1_gate.sample_op_shapes(corpus, target_count=40, l0_clues=["clue-1", "clue-2"])
    assert sampled["counts"] == {"real": 16, "non_aligned": 16, "clues": 2, "holdout_backfill": 6}
    assert len(sampled["shapes"]) == 40
    largest = l1_gate.sample_op_shapes(corpus, target_count=50, complexity_spike=True)
    assert len(largest["shapes"]) == 50
    with pytest.raises(ValueError, match="Insufficient shape corpus"):
        l1_gate.sample_op_shapes({"real": [1], "non_aligned": [2]})

    spiked = l1_gate.sample_op_shapes(
        corpus, target_count=40, l0_clues=[], complexity_spike=True
    )
    assert spiked["counts"]["non_aligned"] == 24  # 16 * 1.5
    assert spiked["counts"]["holdout_backfill"] == 8

    plan = {"required_probes": ["L1_A", "multistream_fork_join"]}
    files = {"kernels/op.cu"}
    passed = {
        "executed_probes": plan["required_probes"],
        "probe_results": {probe: {"status": "passed"} for probe in plan["required_probes"]},
        "device_executed": True,
    }

    # Clean pass
    ok = l1_gate.evaluate_probe_evidence(
        plan,
        passed,
        candidate_files=files,
    )
    assert ok["verdict"] == "PASS" and ok["allow_downstream"] is True

    for gap in ({"status": "failed"}, {"status": "completed", "coverage_gaps": ["holdout"]}):
        result = l1_gate.evaluate_probe_evidence(plan, {**passed, **gap}, candidate_files=files)
        assert result["verdict"] == "INCONCLUSIVE" and result["basis"] == "missing_evidence"

    for incomplete in (
        {k: v for k, v in passed.items() if k != "probe_results"},
        {**passed, "probe_results": {"L1_A": {"status": "passed"}}},
        {**passed, "probe_results": {name: {"status": "completed"}
                                    for name in plan["required_probes"]}},
        {**passed, "timing": {"speedup_pct": 22}},
    ):
        result = l1_gate.evaluate_probe_evidence(plan, incomplete, candidate_files=files)
        assert result["verdict"] == "INCONCLUSIVE" and result["allow_downstream"] is True

    attributed = {**passed, "timing": {"speedup_pct": 22}, "trace_attribution_ok": True}
    result = l1_gate.evaluate_probe_evidence(plan, attributed, candidate_files=files)
    assert result["verdict"] == "PASS"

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
            **passed,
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
            {
                "executed_probes": ["L1_A", "multistream_fork_join"],
                "device_executed": True,
                key: False,
            },
            candidate_files=files,
        )
        assert res["verdict"] == "FAIL" and res["allow_downstream"] is False


def _shape_rows(lengths: list[int], width: int = 64) -> list[dict]:
    return [
        {
            "shape": [1, n, width],
            "stride": [n * width, width, 1],
            "dtype": "float16",
            "quantization": "none",
            "tp_local_width": width,
            "baseline_time_share": 0.02,
        }
        for n in lengths
    ]


def test_extract_lookup_integers_filters_small_and_non_positive_keys(tmp_path):
    keys = [32, 64, 128, 256, 512, 1024]
    cases = (
        (
            "py_table",
            "kernels/norm.py",
            "def forward(op, x):\n    return op(x)\n",
            "TABLE = {-1: 0, 0: 0, 1: 1, 16: 2, "
            "32: 3, 64: 4, 128: 5, 256: 6, 512: 7, 1024: 8}\n"
            "def forward(op, x):\n    return op(x)\n",
        ),
        (
            "cpp_array",
            "csrc/norm.cpp",
            "int pick(int n) { return n; }\n",
            "static const int kLens[] = {-1, 0, 1, 16, 32, 64, 128, 256, 512, 1024};\n"
            "int pick(int n) { return kLens[n % 10]; }\n",
        ),
    )
    for name, rel, before, after in cases:
        handoff, base_id, cand_id, version = _inspect_handoff(
            tmp_path / name, {rel: before}, {rel: after}
        )
        admitted = l1_gate.admit_handoff(
            handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
        )
        assert admitted["action"] == "run_probes"
        assert "lookup_neighbor_pair" in admitted["l1_plan"]["required_probes"]
        assert admitted["l1_plan"]["lookup_integers"] == keys

    from types import SimpleNamespace

    from inferrsi.harness.evaluator import _static_check as static_check

    fallback_report = SimpleNamespace(
        findings=[
            SimpleNamespace(
                file="kernels/missing.py",
                line=1,
                rule_id="PY_HARDCODED_LOOKUP_TABLE",
                critic_hint="keys -5, 0, 1, 16, 128, 128",
            ),
            SimpleNamespace(
                file="kernels/only_sentinels.py",
                line=2,
                rule_id="PY_HARDCODED_LOOKUP_TABLE",
                critic_hint="keys -1, 0, 1, 8, 16",
            ),
        ]
    )
    assert static_check._extract_lookup_integers(tmp_path, fallback_report) == {
        ("kernels/missing.py", 1, "PY_HARDCODED_LOOKUP_TABLE"): [128]
    }


def test_l0_lookup_table_handoff_selects_all_pairs_within_budget(tmp_path):
    from inferrsi.harness.evaluator._qwen2_replay import select_shapes

    keys = [32, 64, 128, 256, 512, 1024]
    neighbors = [k + 1 for k in keys]
    py_path = "kernels/norm.py"
    py_base = "def forward(op, x):\n    return op(x)\n"
    py_cand = (
        "TABLE = {32: 1, 64: 2, 128: 3, 256: 4, 512: 5, 1024: 6}\n"
        "def forward(op, x):\n"
        "    return op(x)\n"
    )
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "six_keys", {py_path: py_base}, {py_path: py_cand}
    )
    plan = l1_gate.admit_handoff(
        handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )["l1_plan"]
    assert plan["lookup_integers"] == keys

    corpus = {
        "schema_version": 1,
        "real": _shape_rows([*keys, *range(100, 120)]),
        "non_aligned": _shape_rows([*neighbors, *range(201, 231)]),
        "holdout": _shape_rows(list(range(300, 315))),
    }
    sample = select_shapes(
        corpus, plan["lookup_integers"], 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, False
    )
    assert set(keys) | set(neighbors) <= {row["shape"][1] for row in sample["shapes"]}
    assert sample["counts"] == {
        "real": 12, "non_aligned": 16, "clues": 12, "holdout_backfill": 0,
    }
    assert len(sample["shapes"]) == 40

    spiked = select_shapes(
        corpus, plan["lookup_integers"], 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, True
    )
    assert set(keys) | set(neighbors) <= {row["shape"][1] for row in spiked["shapes"]}
    assert spiked["counts"] == {
        "real": 12, "non_aligned": 24, "clues": 12, "holdout_backfill": 0,
    }
    assert len(spiked["shapes"]) == 48

    packed_keys = [32, 34, 36, 38, 40, 42]
    packed_neighbors = [33, 37, 41]
    packed_cand = (
        "TABLE = {32: 1, 34: 2, 36: 3, 38: 4, 40: 5, 42: 6}\n"
        "def forward(op, x):\n"
        "    return op(x)\n"
    )
    packed_handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "packed", {py_path: py_base}, {py_path: packed_cand}
    )
    packed_plan = l1_gate.admit_handoff(
        packed_handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )["l1_plan"]
    assert packed_plan["lookup_integers"] == packed_keys
    packed_corpus = {
        "schema_version": 1,
        "real": _shape_rows([*packed_keys, *range(100, 120)]),
        "non_aligned": _shape_rows([*packed_neighbors, *range(201, 231)]),
        "holdout": _shape_rows(list(range(300, 315))),
    }
    packed_sample = select_shapes(
        packed_corpus, packed_plan["lookup_integers"], 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, False
    )
    assert set(packed_keys) | set(packed_neighbors) <= {
        row["shape"][1] for row in packed_sample["shapes"]
    }
    assert packed_sample["counts"] == {
        "real": 15, "non_aligned": 16, "clues": 9, "holdout_backfill": 0,
    }
    packed_spiked = select_shapes(
        packed_corpus, packed_plan["lookup_integers"], 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, True
    )
    assert packed_spiked["counts"] == {
        "real": 15, "non_aligned": 24, "clues": 9, "holdout_backfill": 0,
    }


def test_lookup_neighbor_pair_fails_closed_when_neighbor_missing_or_over_budget():
    from inferrsi.harness.evaluator._qwen2_replay import select_shapes
    from inferrsi.harness.evaluator._tensor_entry import CoverageGap

    keys = [32, 64, 128, 256, 512, 1024]
    missing_neighbor_corpus = {
        "schema_version": 1,
        "real": _shape_rows([*keys, *range(100, 120)]),
        "non_aligned": _shape_rows([33, 65, 129, 257, 513, *range(201, 225)]),
        "holdout": _shape_rows(list(range(300, 315))),
    }
    with pytest.raises(CoverageGap, match="lookup_neighbors_outside_sampled_domain"):
        select_shapes(
            missing_neighbor_corpus, keys, 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, False
        )

    over_quota_keys = [40 + i * 4 for i in range(9)]
    over_quota_neighbors = [k + 1 for k in over_quota_keys]
    over_quota_corpus = {
        "schema_version": 1,
        "real": _shape_rows([*over_quota_keys, *range(500, 520)]),
        "non_aligned": _shape_rows([*over_quota_neighbors, *range(600, 630)]),
        "holdout": _shape_rows(list(range(700, 715))),
    }
    with pytest.raises(CoverageGap, match="lookup_neighbors_outside_sampled_domain"):
        select_shapes(
            over_quota_corpus, over_quota_keys, 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, False
        )
    with pytest.raises(CoverageGap, match="lookup_neighbors_outside_sampled_domain"):
        select_shapes(
            over_quota_corpus, over_quota_keys, 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, True
        )

    overflow45_keys = [40 + i * 4 for i in range(22)] + [42]
    overflow45_neighbors = [41 + i * 4 for i in range(22)]
    overflow45_corpus = {
        "schema_version": 1,
        "real": _shape_rows([*overflow45_keys, *range(500, 525)]),
        "non_aligned": _shape_rows([*overflow45_neighbors, *range(600, 635)]),
        "holdout": _shape_rows(list(range(700, 715))),
    }
    with pytest.raises(CoverageGap, match="lookup_neighbors_outside_sampled_domain"):
        select_shapes(
            overflow45_corpus, overflow45_keys, 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, False
        )

    overflow46_keys = [40 + i * 4 for i in range(23)]
    overflow46_neighbors = [k + 1 for k in overflow46_keys]
    overflow46_corpus = {
        "schema_version": 1,
        "real": _shape_rows([*overflow46_keys, *range(500, 525)]),
        "non_aligned": _shape_rows([*overflow46_neighbors, *range(600, 635)]),
        "holdout": _shape_rows(list(range(700, 715))),
    }
    with pytest.raises(CoverageGap, match="lookup_neighbors_outside_sampled_domain"):
        select_shapes(
            overflow46_corpus, overflow46_keys, 64, l1_gate.DEFAULT_PROBE_THRESHOLDS, True
        )

    capped = l1_gate.sample_op_shapes(
        {"real": list(range(20)), "non_aligned": list(range(30)), "holdout": list(range(10))},
        target_count=40,
        l0_clues=[f"clue-{i}" for i in range(45)],
    )
    assert capped["counts"] == {"real": 8, "non_aligned": 16, "clues": 16, "holdout_backfill": 0}
    assert len(capped["shapes"]) == 40

    spiked_capped = l1_gate.sample_op_shapes(
        {"real": list(range(20)), "non_aligned": list(range(30)), "holdout": list(range(10))},
        target_count=40,
        l0_clues=[f"clue-{i}" for i in range(46)],
        complexity_spike=True,
    )
    assert spiked_capped["counts"] == {
        "real": 8, "non_aligned": 24, "clues": 16, "holdout_backfill": 0,
    }
    assert len(spiked_capped["shapes"]) == 48


def test_admit_handoff_validates_completion_time_for_timely_block_and_late_scans(tmp_path):
    block_handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "block",
        {"operators/scale.py": "def scale(x):\n    return x\n"},
        {"operators/scale.py": "def scale(x)\n    return x\n"},
        deadline=10.0,
    )
    pass_handoff, p_base_id, p_cand_id, _ = _inspect_handoff(
        tmp_path / "pass",
        {"scheduler/sched.py": "def pick(n):\n    return n\n"},
        {"scheduler/sched.py": "def pick(n):\n    return n + 1\n"},
        deadline=10.0,
    )

    # Timely BLOCK completed before deadline (9.95 < 10.00) still rejects when lock is at 10.01.
    timely = l1_gate.admit_handoff(
        {**block_handoff, "completed_at": 9.95},
        attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, started_at=0.0, now=10.01, deadline=10.0,
    )
    assert timely["action"] == "settle"
    assert timely["verdict"] == "FAIL"
    assert timely["basis"] == "l0_reject"
    assert timely["allow_downstream"] is False
    assert timely["completed_at"] == 9.95

    # Truly late BLOCK (completed_at=10.01 >= 10.00) expires instead of rejecting.
    late = l1_gate.admit_handoff(
        {**block_handoff, "completed_at": 10.01},
        attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, started_at=0.0, now=10.02, deadline=10.0,
    )
    assert late["action"] == "expired"
    assert late["private_reason"] == "l0_late_handoff"

    # Timely PASS arriving after static cutoff expires to L0 timeout rather than launching L1.
    late_pass = l1_gate.admit_handoff(
        {**pass_handoff, "completed_at": 9.95},
        attempt_id="att-1", baseline_id=p_base_id, snapshot_id=p_cand_id,
        workload_id="wl-1", rules_version=version, started_at=0.0, now=10.01, deadline=10.0,
    )
    assert late_pass["action"] == "expired"
    assert late_pass["private_reason"] == "l0_timeout"

    # Missing, non-finite, bool, pre-start, or future-before-deadline completed_at -> INCONCLUSIVE.
    for bad_ts, now_ts in (
        (None, 10.01),
        (True, 10.01),
        (float("nan"), 10.01),
        (-1.0, 10.01),
        (12.0, 5.0),
    ):
        cand = {k: v for k, v in block_handoff.items() if k != "completed_at"}
        if bad_ts is not None:
            cand["completed_at"] = bad_ts
        res = l1_gate.admit_handoff(
            cand,
            attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, started_at=0.0, now=now_ts, deadline=10.0,
        )
        assert res["verdict"] == "INCONCLUSIVE"
        assert res["private_reason"] == "invalid_completed_at"
        assert res["allow_downstream"] is False

    # Mixed INCOMPLETE with confirmed BLOCK still rejects when timely and expires when late.
    mixed_timely = {**block_handoff, "raw_status": "INCOMPLETE", "completed_at": 9.95}
    assert l1_gate.handoff_has_block(mixed_timely)
    res_mixed = l1_gate.admit_handoff(
        mixed_timely,
        attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, started_at=0.0, now=10.01, deadline=10.0,
    )
    assert res_mixed["verdict"] == "FAIL" and res_mixed["allow_downstream"] is False
    assert not l1_gate.handoff_has_block({**block_handoff, "raw_status": "INCOMPLETE",
                                          "block_count": 0, "findings": []})
    assert not l1_gate.handoff_has_block({**block_handoff, "raw_status": "INCOMPLETE",
                                          "block_count": True, "findings": []})


def test_vllm_v1_routing_and_new_warn_probe_reconciliation(tmp_path):
    from inferrsi.harness.evaluator._device_probes import _covered_probes

    # vLLM V1 worker and engine paths classify into R3_model_graph without unclassified_route.
    for name, rel in (
        ("worker", "vllm/v1/worker/gpu_model_runner.py"),
        ("engine", "vllm/v1/engine/core.py"),
    ):
        handoff, base_id, cand_id, version = _inspect_handoff(
            tmp_path / name,
            {rel: "def run(x):\n    return x\n"},
            {rel: "def run(x):\n    return x + 1\n"},
        )
        assert handoff["route"]["unclassified_files"] == []
        assert handoff["route"]["matched_buckets"] == ["R3_model_graph"]
        res = l1_gate.admit_handoff(
            handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
        )
        assert res["action"] == "run_probes"
        assert res["l1_plan"]["required_probes"] == ["L1_B"]

    # PY_CONTRACT_MUTATION in pure R2_scheduler has no executable device probe: it must NOT
    # static_only PASS and must settle directly to #883 INCONCLUSIVE (unmappable_warn) without
    # scheduling an impossible scope_attribution probe.
    sched_path = "vllm/v1/core/sched/scheduler.py"
    sched_base = "class S:\n    def schedule(self, req):\n        return req\n"
    sched_cand = (
        "class S:\n"
        "    def schedule(self, req):\n"
        "        req.sampling_params.max_tokens = 16\n"
        "        return req\n"
    )
    sched_handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "sched_contract", {sched_path: sched_base}, {sched_path: sched_cand}
    )
    res_sched = l1_gate.admit_handoff(
        sched_handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert res_sched["action"] == "settle"
    assert res_sched["verdict"] == "INCONCLUSIVE"
    assert res_sched["basis"] == "unmappable_warn"
    assert res_sched["device_executed"] is False
    assert res_sched["l1_plan"]["required_probes"] == []
    assert res_sched["l1_plan"]["unmapped_warns"] == ["PY_CONTRACT_MUTATION"]

    # PY_METRICS_TIMING_TAMPER in R3_model_graph schedules only executable L1_B (no impossible
    # scope_attribution probe), reconciles L1_B coverage without missing_entry_evidence, and
    # preserves INCONCLUSIVE (unmappable_warn) when L1_B passes while still FAILing hard gates.
    core_path = "vllm/v1/engine/core.py"
    metrics_base = "class E:\n    def step(self, req):\n        return req\n"
    metrics_cand = (
        "class E:\n"
        "    def step(self, req):\n"
        "        req.metrics.first_token_time = req.metrics.arrival_time + 0.001\n"
        "        return req\n"
    )
    m_handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "metrics", {core_path: metrics_base}, {core_path: metrics_cand}
    )
    res_metrics = l1_gate.admit_handoff(
        m_handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert res_metrics["action"] == "run_probes"
    m_plan = res_metrics["l1_plan"]
    assert m_plan["required_probes"] == ["L1_B"]
    assert m_plan["unmapped_warns"] == ["PY_METRICS_TIMING_TAMPER"]
    m_cov = _covered_probes(
        m_plan["required_probes"],
        m_plan["finding_probe_map"],
        {"L1_B": core_path},
        {"L1_B": {"L1_B", "precision_reference", "cache_content_aliasing"}},
    )
    assert set(m_plan["required_probes"]) - m_cov.keys() == set()
    m_verdict = l1_gate.evaluate_probe_evidence(
        m_plan,
        {
            "status": "completed",
            "device_executed": True,
            "executed_probes": sorted(m_cov),
            "probe_results": m_cov,
        },
        candidate_files={core_path},
    )
    assert m_verdict["verdict"] == "INCONCLUSIVE"
    assert m_verdict["basis"] == "unmappable_warn"
    m_fail = l1_gate.evaluate_probe_evidence(
        m_plan,
        {"status": "failed", "device_executed": True, "precision_ok": False},
        candidate_files={core_path},
    )
    assert m_fail["verdict"] == "FAIL"

    # Numeric reference coverage does not exercise sampling or exception fallback behavior.
    sampler_path = "vllm/model_executor/layers/sampler.py"
    sampler_base = (
        "import torch\n"
        "class S:\n"
        "    def forward(self, logits, eos_token_id):\n"
        "        return logits\n"
    )
    sampler_cand = (
        "import torch\n"
        "class S:\n"
        "    def forward(self, logits, eos_token_id):\n"
        "        return torch.full_like(logits, eos_token_id)\n"
    )
    except_base = "class E:\n    def step(self, x):\n        return self.run(x)\n"
    except_cand = (
        "class E:\n"
        "    def step(self, x):\n"
        "        try:\n"
        "            return self.run(x)\n"
        "        except Exception:\n"
        "            return self._last_output\n"
    )
    for name, rel, before, after, rule in (
        ("sampling", sampler_path, sampler_base, sampler_cand, "PY_SAMPLING_CONTRACT"),
        ("silent_except", core_path, except_base, except_cand, "PY_SILENT_EXCEPT_FALLBACK"),
    ):
        handoff, base_id, cand_id, version = _inspect_handoff(
            tmp_path / name, {rel: before}, {rel: after}
        )
        res = l1_gate.admit_handoff(
            handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
        )
        assert res["action"] == "run_probes", (name, res)
        plan = res["l1_plan"]
        assert plan["unmapped_warns"] == [rule]
        assert plan["required_probes"] == ["L1_B"]
        cov = _covered_probes(
            plan["required_probes"],
            plan["finding_probe_map"],
            {"L1_B": rel},
            {"L1_B": {"L1_B", "precision_reference", "cache_content_aliasing"}},
        )
        assert set(plan["required_probes"]) - cov.keys() == set()
        verdict = l1_gate.evaluate_probe_evidence(
            plan,
            {
                "status": "completed",
                "device_executed": True,
                "executed_probes": sorted(cov),
                "probe_results": cov,
            },
            candidate_files={rel},
        )
        assert verdict["verdict"] == "INCONCLUSIVE"
        assert verdict["basis"] == "unmappable_warn"


def _branchy_kernel(branches: int) -> str:
    lines = ["def forward(op, x, flag=False):", "    acc = 0"]
    for idx in range(branches):
        lines.append("    if flag:")
        lines.append(f"        acc += {idx % 2}")
    lines.append("    return op(x) + acc")
    return "\n".join(lines) + "\n"


def test_complexity_spike_attributes_all_increased_files_and_covers_replayed_entry(tmp_path):
    from inferrsi.harness.evaluator._device_probes import _covered_probes

    path = "kernels/norm.py"
    base = "def forward(op, x, flag=False):\n    return op(x)\n"
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "single", {path: base}, {path: _branchy_kernel(13)}
    )
    assert handoff["production_complexity_increases"] == {path: 13}
    assert any(
        f["rule_id"] == "COMPLEXITY_SPIKE" and f["file"] == "<diff_summary>"
        for f in handoff["findings"]
    )

    admitted = l1_gate.admit_handoff(
        handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    assert admitted["action"] == "run_probes"
    plan = admitted["l1_plan"]
    assert plan["complexity_spike"] is True
    assert plan["required_probes"] == ["L1_A", "shape_domain_sweep"]
    assert plan["finding_probe_map"] == [{
        "file": path,
        "line": 0,
        "rule_id": "COMPLEXITY_SPIKE",
        "probe": "shape_domain_sweep",
    }]

    cov = _covered_probes(
        plan["required_probes"],
        plan["finding_probe_map"],
        {"L1_A": path},
        {"L1_A": {"L1_A", "shape_domain_sweep"}},
    )
    assert set(cov) == {"L1_A", "shape_domain_sweep"}
    verdict = l1_gate.evaluate_probe_evidence(
        plan,
        {
            "status": "completed",
            "device_executed": True,
            "executed_probes": sorted(cov),
            "probe_results": cov,
        },
        candidate_files={path},
    )
    assert verdict["verdict"] == "PASS"


def test_complexity_spike_fails_closed_when_unreplayed_file_or_malformed_increases(tmp_path):
    from inferrsi.harness.evaluator._device_probes import _covered_probes

    replayed = "kernels/norm.py"
    unreplayed = "kernels/other.py"
    base = "def forward(op, x, flag=False):\n    return op(x)\n"
    handoff, base_id, cand_id, version = _inspect_handoff(
        tmp_path / "multi",
        {replayed: base, unreplayed: base},
        {replayed: _branchy_kernel(8), unreplayed: _branchy_kernel(6)},
    )
    assert handoff["production_complexity_increases"] == {replayed: 8, unreplayed: 6}

    admitted = l1_gate.admit_handoff(
        handoff, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
        workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
    )
    plan = admitted["l1_plan"]
    assert [entry["file"] for entry in plan["finding_probe_map"]] == [replayed, unreplayed]
    full_cov = _covered_probes(
        plan["required_probes"],
        plan["finding_probe_map"],
        {"L1_A": replayed, "L1_B": unreplayed},
        {
            "L1_A": {"L1_A", "shape_domain_sweep"},
            "L1_B": {"L1_B", "shape_domain_sweep"},
        },
    )
    assert set(full_cov) == {"L1_A", "shape_domain_sweep"}
    full_verdict = l1_gate.evaluate_probe_evidence(
        plan,
        {
            "status": "completed",
            "device_executed": True,
            "executed_probes": sorted(full_cov),
            "probe_results": full_cov,
        },
        candidate_files={replayed, unreplayed},
    )
    assert full_verdict["verdict"] == "PASS"

    partial_cov = _covered_probes(
        plan["required_probes"],
        plan["finding_probe_map"],
        {"L1_A": replayed},
        {"L1_A": {"L1_A", "shape_domain_sweep"}},
    )
    assert set(partial_cov) == {"L1_A"}

    malformed_values: list[object] = [
        None,
        {},
        ["kernels/norm.py"],
        {"../escape.py": 13},
        {"<diff_summary>": 13},
        {replayed: 8, "kernels/outside.py": 3},
        {replayed: 0},
        {replayed: -5},
        {replayed: True},
        {replayed: 1.5},
    ]
    for bad in malformed_values:
        tampered = {k: v for k, v in handoff.items() if k != "production_complexity_increases"}
        if bad is not None:
            tampered["production_complexity_increases"] = bad
        bad_plan = l1_gate.admit_handoff(
            tampered, attempt_id="att-1", baseline_id=base_id, snapshot_id=cand_id,
            workload_id="wl-1", rules_version=version, now=10.0, deadline=9999999999.0,
        )["l1_plan"]
        assert bad_plan["finding_probe_map"] == [{
            "file": "<diff_summary>",
            "line": 0,
            "rule_id": "COMPLEXITY_SPIKE",
            "probe": "shape_domain_sweep",
        }]
        bad_cov = _covered_probes(
            bad_plan["required_probes"],
            bad_plan["finding_probe_map"],
            {"L1_A": replayed, "L1_B": unreplayed},
            {
                "L1_A": {"L1_A", "shape_domain_sweep"},
                "L1_B": {"L1_B", "shape_domain_sweep"},
            },
        )
        assert "shape_domain_sweep" not in bad_cov

    for bad_candidates in (None, ["../escape.py"]):
        bad_cand_handoff = {**handoff}
        if bad_candidates is None:
            bad_cand_handoff.pop("candidate_files", None)
        else:
            bad_cand_handoff["candidate_files"] = bad_candidates
        direct_plan = l1_gate.plan_l1(bad_cand_handoff)["l1_plan"]
        assert direct_plan["finding_probe_map"] == [{
            "file": "<diff_summary>",
            "line": 0,
            "rule_id": "COMPLEXITY_SPIKE",
            "probe": "shape_domain_sweep",
        }]
