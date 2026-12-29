"""Exercise trusted native diagnostics and the single-file replay boundary."""

import json
import shutil
import time
from pathlib import Path

import pytest

from inferrsi.harness.evaluator import _device_probes
from inferrsi.harness.evaluator import _native_probe as native
from inferrsi.harness.evaluator._l1_gate import evaluate_probe_evidence
from inferrsi.harness.executor import cxx_syntax

ENTRY = "kernels/reduce.cpp"
VALID = b"#include <cstdint> // test #123\nstd::int32_t reduce() { return 1; }\n"
INVALID = VALID.replace(b"return 1", b"return tile_width")


@pytest.fixture
def real_compiler(monkeypatch):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("GNU C++ is required for this diagnostic")
    # This test supplies only its own fixed sources to g++, then checks the namespace path below.
    monkeypatch.setattr(cxx_syntax, "_command", lambda work, entry: [
        compiler, "-std=c++17", "-fsyntax-only", "-fdiagnostics-format=json", "./" + entry,
    ])


def test_confirm_candidate_source_using_real_compiler(tmp_path, real_compiler):
    baseline = {ENTRY: VALID}
    assert native.inspect_build(ENTRY, [baseline, baseline], time.time() + 10) is None
    invalid = {ENTRY: INVALID}
    evidence = native.inspect_build(ENTRY, [baseline, invalid], time.time() + 10)
    path = tmp_path / ENTRY
    path.parent.mkdir()
    path.write_bytes(INVALID)
    verdict = evaluate_probe_evidence(
        {}, evidence, candidate_files={ENTRY}, candidate_root=tmp_path)
    assert verdict["verdict"] == "FAIL" and not verdict["allow_downstream"]
    assert verdict["feedback"].startswith("kernels/reduce.cpp:2:")
    assert "tile_width 未声明" in verdict["feedback"]
    assert native.inspect_build(ENTRY, [invalid, invalid], time.time() + 10)["status"] == (
        "inconclusive"
    )


@pytest.mark.parametrize("name,status", [
    ("/work/" + ENTRY, "failed"), ("/usr/include/other.hpp", "inconclusive"),
])
def test_namespace_locations_reach_final_gate(name, status, tmp_path, monkeypatch):
    diagnostic = [{"kind": "error", "message": "'tile_width' was not declared",
                   "locations": [{"caret": {"file": name, "line": 2, "column": 10}}]}]
    results = iter([(0, b"[]"), (1, json.dumps(diagnostic).encode())])
    monkeypatch.setattr(cxx_syntax, "check", lambda *args: next(results))
    evidence = native.inspect_build(ENTRY, [{ENTRY: VALID}, {ENTRY: INVALID}], time.time() + 10)
    assert evidence["status"] == status
    if status == "failed":
        target = tmp_path / "candidate.py"
        target.write_bytes(INVALID)
        verdict = evaluate_probe_evidence({}, evidence, candidate_files={ENTRY},
                                          candidate_root=target)
        assert verdict["verdict"] == "FAIL" and verdict["feedback"].startswith(ENTRY + ":2:")
        assert "/work/" not in str(evidence)


def test_only_complete_single_line_compiler_diagnostics_are_eligible():
    document = [{"kind": "error", "message": "first line\nsecond line",
                 "locations": [{"caret": {"file": ENTRY, "line": 1, "column": 1}}]}]
    for raw in (json.dumps(document).encode(), b"[", b'[{"kind": "error"}]'):
        assert native._unit_error(raw, ENTRY) is None


@pytest.mark.parametrize("declaration", [
    b'#line 1 "reduce.cpp"', b'#include "project.h"', b'#error user_message',
    b'_Pragma("message")', b"#include </private/other.h>",
])
def test_reject_unbound_toolchain_features_before_build(declaration, monkeypatch):
    monkeypatch.setattr(cxx_syntax, "check", lambda *args: pytest.fail("unexpected compilation"))
    source = {ENTRY: declaration + b"\n" + VALID}
    assert native.inspect_build(ENTRY, [source, source], time.time() + 10)["status"] == (
        "inconclusive"
    )


def test_unavailable_sandbox_does_not_compile_on_host(monkeypatch):
    monkeypatch.setattr(cxx_syntax.shutil, "which", lambda tool: None)
    assert native.inspect_build(ENTRY, [{ENTRY: VALID}] * 2, time.time() + 10)["coverage_gaps"] == [
        "standalone_cxx17_build_unavailable"
    ]


def test_sandbox_exposes_only_compiler_headers_and_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(cxx_syntax.shutil, "which", lambda tool: "/usr/bin/bwrap")
    command = cxx_syntax._command(tmp_path, ENTRY)
    assert "--unshare-all" in command and "--clearenv" in command
    assert command[-1] == "/work/" + ENTRY and "-fsyntax-only" in command
    if Path("/usr/include").is_dir():
        assert ["/usr/include", "/usr/include"] == command[
            command.index("/usr/include"):command.index("/usr/include") + 2]
    assert str(Path.home()) not in command and "/etc" not in command


@pytest.mark.parametrize("source,expected", [(INVALID, "failed"), (VALID, "inconclusive")])
def test_single_native_file_reports_build_without_python_replay(
    tmp_path, monkeypatch, real_compiler, source, expected,
):
    baseline, candidate = tmp_path / "baseline.py", tmp_path / "candidate.py"
    adapter = tmp_path / "adapter"
    baseline.write_bytes(VALID)
    candidate.write_bytes(source)
    adapter.write_text(json.dumps({"schema_version": 1, "model": "qwen2", "graph_required": False,
                                   "cxx17_syntax_entry": ENTRY}))
    monkeypatch.setattr(_device_probes, "_load_entry", lambda *args: pytest.fail("C++ in AST"))
    manifest = {"backend": "cuda", "probes": ["L1_A"], "assets": {"adapter": adapter}}
    result = _device_probes.run_device_probes(manifest, {"required_probes": ["L1_A"]},
                                             baseline, candidate, time.time() + 10,
                                             single_file_entry=ENTRY)
    assert result["status"] == expected
    assert not result["device_executed"]
    if expected == "failed":
        assert evaluate_probe_evidence({}, result, candidate_files={ENTRY},
                                       candidate_root=candidate)["verdict"] == "FAIL"
    else:
        assert result["coverage_gaps"] == ["native_runtime_replay_unavailable"]


@pytest.mark.parametrize("source, expected", [(INVALID, "FAIL"), (VALID, "PASS")])
def test_multistage_runs_registered_native_check_without_device_entry(
    tmp_path, real_compiler, source, expected,
):
    from inferrsi.harness.evaluator import _screening
    from inferrsi.harness.executor import candidates
    from inferrsi.harness.manager import _l1_manifest, _s2_host

    baseline, candidate = tmp_path / "baseline", tmp_path / "attempt/candidate"
    candidate.parent.mkdir()
    baseline.write_bytes(VALID)
    candidate.write_bytes(source)
    adapter = {"schema_version": 1, "model": "qwen2", "graph_required": False,
               "cxx17_syntax_entry": ENTRY}
    asset = tmp_path / "adapter.json"
    asset.write_text(json.dumps(adapter))
    config = {"probe_thresholds": {}, "s2_device_skips": {}}
    plan = {"candidate_kind": "file", "candidate_target_path": ENTRY,
            "baseline_path": baseline.name, "candidate_name": candidate.name,
            "candidate_pre_check": "multistage", "candidate_static_check": config}
    manifest = {"probes": ["L1_A"], "assets": {"adapter": asset}}
    _l1_manifest.freeze(tmp_path, plan, manifest, source_root=tmp_path, initialize=lambda *_: None)
    pending = {"path": "attempt", "pre_check": {"baseline_id": candidates.identity(baseline),
                                                "snapshot_id": candidates.identity(candidate)}}
    checks = {"stage": "S2", "base_probes": [], "required_probes": [], "host_files": [ENTRY],
              "device_skips": {"L1_A": config["s2_device_skips"]["L1_A"]}}
    evidence = _s2_host._prepare(tmp_path, plan, pending, manifest, checks, time.time() + 10)
    verdict = _screening.evaluate(checks, dict(evidence, device_executed=False),
                                  candidate_files={ENTRY}, candidate_root=candidate)
    assert verdict["verdict"] == expected and not verdict["device_executed"]
