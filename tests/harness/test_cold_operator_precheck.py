"""Isolate the lease policy tests from opt-in, real OpenCL execution on a CPU device."""

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from stream_pool_operator import kernel, prepare

from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.serving import _attempt, _plan
from inferrsi.harness.manager import (
    BaselineSession,
    DiagnoseSession,
    EvaluateSessionRound,
    StartProjectSession,
    _service_stages,
    run_session,
)
from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy
from tests.fixtures.target_review import service_review

LIVE = pytest.mark.skipif(
    not all(importlib.util.find_spec(name) for name in ("pyopencl", "pocl_binary_distribution")),
    reason="optional PoCL CPU compiler and PyOpenCL",
)


@pytest.mark.parametrize("name", ["box_resident", "box_zygote"])
@pytest.mark.parametrize("option", [None, True, 0])
def test_no_implicit_cold_start(name, option):
    settings = prepare.settings("pocl-cpu")
    _plan.validate_service_settings(settings, new_campaign=True)
    if option is None:
        del settings[name]
    else:
        settings[name] = {"enabled": option}
    with pytest.raises(ValueError, match="opt-out"):
        _plan.validate_service_settings(settings, new_campaign=True)


def test_managed_service_is_excluded_before_launch(tmp_path):
    plan = {"evaluation_settings": prepare.settings("pocl-cpu")}
    with pytest.raises(ValueError, match="independent service"):
        _attempt.execute_service_attempt(tmp_path, tmp_path, plan, {}, 0, managed_search=object())
    with pytest.raises(ValueError, match="manager-provided lease"):
        _attempt.execute_service_attempt(tmp_path, tmp_path, plan, {}, 0)


@pytest.mark.parametrize("clean", [True, False, None])
def test_only_verified_cleanup_releases_the_guard(tmp_path, monkeypatch, clean):
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path))
    device = "pocl-cpu"
    lease = DeviceLease(tmp_path)

    def stages(*args, **kwargs):
        with pytest.raises(LeaseError, match="busy"):
            lease.acquire(device)
        return {"cleanup_verified": clean}

    monkeypatch.setattr(_attempt, "_execute_stages", stages)
    plan = {"evaluation_settings": prepare.settings(device)}
    _service_stages.execute_attempt(tmp_path, tmp_path, plan, {}, 0)
    if clean:
        with lease.acquire(device):
            pass
    else:
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire(device)


def test_missing_write_coverage_cannot_certify_a_result():
    np = pytest.importorskip("numpy")
    x = np.ones(3, dtype=np.float32)
    with pytest.raises(ValueError, match="Incomplete"):
        kernel.verify(x, x, x, x, 0)


@pytest.mark.parametrize("loaded", [b"", b"obsolete executable"])
def test_matching_submission_cannot_override_driver_evidence(monkeypatch, loaded):
    submitted = b"candidate executable"
    program = SimpleNamespace(binaries=[submitted])
    bound = SimpleNamespace(program=SimpleNamespace(binaries=[loaded]))
    driver = SimpleNamespace(
        Program=lambda *args: SimpleNamespace(build=lambda: program),
        Kernel=lambda *args: bound,
    )
    monkeypatch.setitem(sys.modules, "pyopencl", driver)
    with pytest.raises(ValueError, match="expose|differs"):
        kernel.load(SimpleNamespace(devices=[object()]), submitted, {})


@pytest.mark.parametrize("directive", [
    b'#include "other.h"', b'#/**/include <other.h>', b'#inc\\\nlude "other.h"',
    b'%:include "other.h"', b'??=include "other.h"', b'\x00',
])
def test_candidate_cannot_import_sources(tmp_path, directive):
    path = tmp_path / "relu.cl"
    path.write_bytes(directive)
    with pytest.raises(ValueError, match="self-contained"):
        kernel.source(tmp_path)


def test_one_self_contained_source_file(tmp_path):
    path = tmp_path / "relu.cl"
    path.write_bytes(b"// No #include needed\n" + (prepare.HERE / "relu.cl").read_bytes())
    assert kernel.source(tmp_path) == path.read_bytes()
    (tmp_path / "other.cl").touch()
    with pytest.raises(ValueError, match="tree"):
        kernel.source(tmp_path)


@LIVE
@pytest.mark.parametrize("before,after", [
    ("relu(", "other("), ("int offset", "long offset"),
    ("const float *x", "float *x"), ("int offset", "int offset, int extra"),
    ("__kernel", "__kernel void other(void) {}\n__kernel"),
])
def test_compiler_rejects_incompatible_entry_points(monkeypatch, before, after):
    monkeypatch.setenv("INFERRSI_COLD_DEVICE", "pocl-cpu")
    code = (prepare.HERE / "relu.cl").read_text().replace(before, after)
    with pytest.raises(ValueError, match="single relu|ReLU argument"):
        kernel.compile_once(kernel.context("pocl-cpu"), code.encode())


def _git(project, *args):
    return subprocess.check_output(
        ["git", "-C", str(project), "-c", "user.name=Operator test",
         "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
        text=True,
    ).strip()


def _freeze(project):
    _git(project, "init", "-q")
    _git(project, "add", "relu.cl")
    _git(project, "commit", "-qm", "Freeze one operator")
    return _git(project, "rev-parse", "HEAD")


def _alternate(path):
    return path.read_bytes().replace(b"fmax(x[i], 0.0f)", b"x[i] > 0.0f ? x[i] : 0.0f")


def _branched(path):
    return (b"// Independent implementation\n#define ZERO 0.0f\n" +
            path.read_bytes().replace(b"float *x", b"float *restrict input")
            .replace(b"fmax(x[i], 0.0f)", b"value")
            .replace(b"y[i + offset]", b"float value = input[i];\n"
                     b"    if (value < ZERO) value = ZERO;\n    y[i + offset]"))


def _run(root, monkeypatch, fault):
    lease = "pocl-cpu"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(root / "leases"))
    prepare.prepare(root / "frozen", lease)
    project = root / "frozen/project"
    path = project / "relu.cl"
    if fault == "write":
        path.write_text(path.read_text().replace("i + offset", "i + offset + 1"))
    if fault == "value":
        path.write_text(path.read_text().replace("fmax", "fmin"))
    if fault in ("old", "changed"):
        from inferrsi.harness.executor.trials import external

        execute = external.execute_trial
        if fault == "old":
            # Prepare another valid program before the supervised build starts.
            with monkeypatch.context() as env:
                env.setenv("INFERRSI_COLD_DEVICE", lease)
                previous = (project / "relu.cl").read_bytes().replace(b"fmax", b"fmin")
                old_binary = kernel.compile_once(kernel.context(lease), previous)

        def swap(*args, **kwargs):
            result = execute(*args, **kwargs)
            if args[2].name == "precheck":
                assert result["status"] == "completed"
                if fault == "old":
                    assert old_binary != (attempt / "relu.bin").read_bytes()
                    (attempt / "relu.bin").write_bytes(old_binary)
                else:
                    path = attempt / "workspace/relu.cl"
                    replacement = root / "replacement.cl"
                    replacement.write_bytes(_alternate(path))
                    replacement.replace(path)
            return result

        monkeypatch.setattr(external, "execute_trial", swap)
    if fault == "unclassified":
        path.write_text(path.read_text().replace("int offset", "long offset"))
    if fault == "alternate":
        path.write_bytes(_alternate(path))
    if fault == "branched":
        path.write_bytes(_branched(path))
    revision = _freeze(project)
    settings = prepare.settings(lease)
    plan = {
        "python": sys.executable, "baseline_path": "frozen/project",
        "candidate_includes": ["relu.cl"], "baseline_revision": revision,
        "evaluation_prefix": [], "evaluation_timeout_seconds": 120,
        "evaluation_settings": settings, "service_lifetime": {"scope": "attempt"},
    }
    pending = {
        "kind": "baseline", "role": "baseline", "attempt_id": "probe-one",
        "path": "attempt", "revision": revision, "source_repo": str(project),
        "conditions": settings["conditions"], "protocol_path": "frozen/protocol",
    }
    attempt = root / "attempt"
    attempt.mkdir()
    return _service_stages.execute_attempt(root, attempt, plan, pending, time.time() + 120)


@LIVE
@pytest.mark.parametrize("fault,verdict", [
    ("normal", "PASS"), ("alternate", "PASS"), ("branched", "PASS"),
    ("write", "FAIL"), ("value", "FAIL"),
    ("unclassified", "INCONCLUSIVE"), ("old", "INCONCLUSIVE"), ("changed", "INCONCLUSIVE"),
])
def test_compiled_operator_in_supervised_service(tmp_path, monkeypatch, fault, verdict):
    record = _run(tmp_path, monkeypatch, fault)
    assert record["assessment"]["verdict"] == verdict, record["assessment"]
    assert record["cleanup_verified"] is True
    assert not list((tmp_path / "leases").glob("*.quarantined"))
    attempt = tmp_path / "attempt"
    probe = json.loads((attempt / "precheck-operator.json").read_bytes())
    service = attempt / "service-operator.json"
    sample = attempt / "execution/measure-001/result.json"
    if verdict == "PASS":
        actual = json.loads(service.read_bytes())
        assert actual["pid"] != probe["pid"]
        assert actual["loaded"] == probe["loaded"] == probe["build"]
        assert sample.is_file()
    else:
        assert not sample.exists()
        if fault in ("old", "changed"):
            actual = json.loads(service.read_bytes())
            assert actual["verdict"] == "INCONCLUSIVE"
            if fault == "old":
                assert actual["source"] == probe["source"] and "Stale" in actual["reason"]
            else:
                assert "retained revision" in actual["reason"]
        else:
            assert not service.exists()
            assert probe["verdict"] == verdict
            if fault == "write":
                assert probe["reason"] == "Write outside output range"
            if fault == "value":
                assert probe["reason"] == "Incorrect ReLU output"
            if fault == "unclassified":
                assert "argument type" in probe["reason"]
    assert "loaded" not in record["steps"][0].get("result", {})


@LIVE
def test_session_counts_the_probe_and_service_as_one_round(tmp_path, monkeypatch):
    """Use fixed planning samples and observe actual attempts without requiring a speedup."""
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    work, session = tmp_path / "work", tmp_path / "session"
    prepare.prepare(work, "pocl-cpu")
    project, protocol = work / "project", work / "protocol"
    revision = _freeze(project)
    settings = prepare.settings("pocl-cpu")
    review = service_review(session, settings["conditions"], revision, settings, protocol,
                            python=sys.executable, evaluation_prefix=[])
    instructions = work / "TASK.md"
    instructions.write_text("Exercise one compiled ReLU on CPU. No performance claim.")

    def run(request):
        return run_session(request, ranking_policy_for=managed_ranking_policy, assess_packaged=None)

    run(StartProjectSession(
        session=session, repo=project, include=["relu.cl"], protocol=protocol,
        target_review=Path(review), instructions=instructions,
        evaluation_config=work / "evaluation.json", rounds=1, max_minutes=12,
        evaluation_timeout_seconds=180, final_reserve_seconds=30,
        condition="OpenCL CPU smoke", knowledge="off", python=sys.executable,
    ))
    assert run(BaselineSession(session=session))["state"] == "active"
    run(DiagnoseSession(session=session, bottleneck="ReLU arithmetic", evidence=instructions))
    path = project / "relu.cl"
    path.write_bytes(_branched(path))
    _git(project, "commit", "-qm", "Equivalent ReLU", "--", "relu.cl")
    result = run(EvaluateSessionRound(session=session, candidate=project,
                                      hypothesis="Equivalent conditional ReLU", async_round=False))
    assert result["completed_rounds"] == 1
    for directory in (session / "baseline", session / "rounds"):
        receipt, = directory.rglob("execution/execution.json")
        record = json.loads(receipt.read_bytes())
        stages = [step["id"] for step in record["steps"]]
        assert stages.count("precheck") == stages.count("service") == 1
        assert "measure-001" in stages and record["cleanup_verified"] is True
        for name in ("precheck", "service"):
            raw = receipt.parents[1] / f"{name}-operator.json"
            assert json.loads(raw.read_bytes())["verdict"] == "PASS"
