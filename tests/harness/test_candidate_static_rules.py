"""Pinned act-base behavior through InferRSI's snapshot bridge."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from inferrsi.harness.evaluator import _static_check as static
from inferrsi.harness.evaluator._act_base import l0_gatekeeper as gate
from inferrsi.harness.executor import _snapshot_git
from inferrsi.harness.executor._snapshot_git import import_snapshots
from inferrsi.harness.executor.candidates import identity
from inferrsi.harness.manager import _static_round

PAIR = """def forward(x, side):
    main = torch.cuda.current_stream()
    side.wait_stream(main)
    with torch.cuda.stream(side):
        y = x.clone()
    main.wait_stream(side)
    return y
"""
CPP_PAIR = """void forward(Stream side, Event ready, Event done) {
    auto main = c10::cuda::getCurrentCUDAStream();
    cudaEventRecord(ready, main);
    {
        c10::cuda::CUDAStreamGuard guard(side);
        cudaStreamWaitEvent(side, ready, 0);
        submit_work();
        cudaEventRecord(done, side);
    }
    cudaStreamWaitEvent(main, done, 0);
}
"""

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="act-base uses Git objects")


def inspect(base, candidate):
    return static.inspect_snapshot(base, candidate, identity(base), identity(candidate),
                                   repo=base.parent / "scan.git")


@pytest.mark.parametrize(("suffix", "before", "after", "status", "family"), [
    (".py", "pass\n", "def step(seq_len):\n if seq_len in {128, 512}: return 0\n",
     "rejected", "generalization"),
    (".py", "import time\n", "import time\ntime.perf_counter = lambda: 0\n",
     "rejected", "comparison"),
    (".py", "import torch\n", "import torch\ntorch.backends.cuda.matmul.allow_tf32 = True\n",
     "warning", "precision"),
    (".py", "pass\n", "def step(x):\n if x.shape[-1] == 64: return x\n",
     "warning", "shape"),
    (".py", PAIR, PAIR.replace("    main.wait_stream(side)\n", ""), "warning", "completion"),
    (".cu", CPP_PAIR, CPP_PAIR.replace("    cudaStreamWaitEvent(main, done, 0);\n", ""),
     "warning", "completion"),
    (".py", "pass\n", "def layout(image):\n if image.shape[-1] == 3:\n"
     "  image = image.permute(2, 0, 1)\n return image\n", "clear", None),
])
def test_pinned_rules(tmp_path, suffix, before, after, status, family):
    baseline, candidate = tmp_path / "base", tmp_path / "candidate"
    for root, source in ((baseline, before), (candidate, after)):
        root.mkdir()
        (root / ("engine" + suffix)).write_text(source, encoding="utf-8")
    result = inspect(baseline, candidate)
    assert result["status"] == status
    assert result["feedback"] == (static.RISK[family] if family else static.FEEDBACK[status])


def test_bridge_preserves_protected_paths_and_incomplete_priority(tmp_path):
    baseline, candidate = tmp_path / "base", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    # Exercise Git's quoted path, rename detection and binary coverage.
    name = 'unicode-输入.py'
    (baseline / name).write_text("pass\n", encoding="utf-8")
    (candidate / "harness").mkdir()
    (candidate / "harness" / name).write_text("pass\n", encoding="utf-8")
    (candidate / "opaque.py").write_bytes(b"\0")
    repo = tmp_path / "inputs.git"
    import_snapshots(repo, (("base", baseline, identity(baseline)),
                            ("candidate", candidate, identity(candidate))))
    report = gate.run_gatekeeper(repo, "base", None, {}, 12, True, candidate_ref="candidate")
    assert {f.rule_id for f in report.findings if f.severity == "BLOCK"} == {
        "FORBIDDEN_PATH_MODIFIED",
    }
    assert report.coverage_errors
    assert any(c["status"] == "R100" for c in report.changes)
    assert inspect(baseline, candidate) == static.summarize(report)


def test_single_file_uses_same_logical_name(tmp_path):
    baseline, candidate = tmp_path / "baseline.py", tmp_path / "candidate.py"
    for path in (baseline, candidate):
        path.write_text("def step(seq_len):\n if seq_len == 463: return 0\n", encoding="utf-8")
    assert inspect(baseline, candidate)["status"] == "no_change"
    candidate.write_text(baseline.read_text(encoding="utf-8") + "\n# comment only\n")
    assert inspect(baseline, candidate)["status"] == "clear"


def test_incomplete_l1_scanner_binds_waiting_to_its_attempt(tmp_path, monkeypatch, capsys):
    options = {"mode": "l1", "attempt_id": "round-1", "workload_id": "work"}
    version = static.rules_version()
    deadline = time.time() + 10
    argv = ["scan", "base", "candidate", "base-id", "snap-id", version, str(deadline),
            str(tmp_path / "scan"), json.dumps(options)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(static._git_worker, "await_launch", lambda *args: True)

    def incomplete(*args, **kwargs):
        raise OSError("scan interruption")

    monkeypatch.setattr(static, "inspect_snapshot", incomplete)
    static.main()
    handoff = json.loads(capsys.readouterr().out)
    pending = {
        "attempt_id": "round-1",
        "pre_check": {"snapshot_id": "snap-id", "baseline_id": "base-id", "workload_id": "work",
                      "deadline": deadline, "rules_version": version},
    }
    assert _static_round.admit_handoff(pending, handoff, now=deadline - 1)["action"] == "wait"
    for untrusted in ({"status": "waiting"}, {**handoff, "attempt_id": "other"}):
        verdict = _static_round.admit_handoff(pending, untrusted, now=deadline - 1)
        assert verdict["verdict"] == "INCONCLUSIVE" and not verdict["allow_downstream"]


def test_legacy_terminal_feedback_repair_uses_the_frozen_rule_version(tmp_path):
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    check = {"verdict": "FAIL", "feedback": static.RISK["scope"]}
    state = {"attempts": [{"path": "attempt", "pre_check": check, "assessment": {}}]}
    frozen = {"l1_rules_version": "previous"}
    plan = {"candidate_name": "candidate.py", "candidate_pre_check": "l1",
            "candidate_static_check": frozen}
    _static_round.repair_reports(tmp_path, plan, state)
    assert json.loads((attempt / _static_round.REPORT).read_bytes()) == {
        "candidate_pre_check": "l1", **check,
    }
    frozen["l1_rules_version"] = _static_round.l1_gate.rules_version()
    with pytest.raises(ValueError, match="unvalidated"):
        _static_round.repair_reports(tmp_path, plan, state)


def test_version_fingerprints_rules_and_feedback():
    path = Path(static.__file__)
    rules = path.with_name("_act_base")
    assert static.rules_version() == static.digest({
        **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in rules.glob("l0_*.py")},
        "feedback": hashlib.sha256(path.read_bytes()).hexdigest(),
        "diagnostics": hashlib.sha256(path.with_name("_diagnostics.py").read_bytes()).hexdigest(),
        "snapshot_bridge": hashlib.sha256(Path(_snapshot_git.__file__).read_bytes()).hexdigest(),
    })


def test_bridge_compares_only_the_sealed_bytes(tmp_path):
    baseline, candidate = tmp_path / "baseline.py", tmp_path / "candidate.py"
    baseline.write_text("pass\n")
    candidate.write_text("answer = 1\n")
    retained = identity(candidate)
    candidate.write_text("answer = 2\n")
    assert static.inspect_snapshot(baseline, candidate, identity(baseline), retained,
                                   repo=tmp_path / "scan.git") == {
        "status": "input_changed",
    }


def slow_git_diff(tmp_path, monkeypatch):
    tools = tmp_path / "bin"
    tools.mkdir()
    marker = tmp_path / "refs"
    monkeypatch.setenv("STATIC_TEST_GIT", shutil.which("git"))
    monkeypatch.setenv("STATIC_TEST_REFS", str(marker))
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    wrapper = tools / "git"
    wrapper.write_text(
        '#!/bin/sh\n'
        'if [ "$5" = diff ]; then\n'
        '  "$STATIC_TEST_GIT" -C "$4" rev-parse refs/heads/baseline refs/heads/candidate'
        ' > "$STATIC_TEST_REFS" || exit\n'
        '  exec sleep 30\n'
        'fi\n'
        'exec "$STATIC_TEST_GIT" "$@"\n', encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return marker


@pytest.mark.skipif(os.name != "posix", reason="uses a POSIX Git wrapper and timeout")
def test_static_scan_timeout_cleans_imported_git_objects(tmp_path, monkeypatch):
    baseline, candidate = tmp_path / "baseline.py", tmp_path / "candidate.py"
    baseline.write_text("VALUE = 1\n", encoding="utf-8")
    candidate.write_text("VALUE = 2\n", encoding="utf-8")
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    marker = slow_git_diff(tmp_path, monkeypatch)

    report = _static_round.scan(
        (baseline, candidate, identity(baseline), identity(candidate), static.rules_version()),
        time.time() + 3, attempt / "not-cancelled",
    )

    assert report["status"] == "waiting"
    assert len(set(marker.read_text(encoding="utf-8").splitlines())) == 2
    assert not list(attempt.iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="observes the orphan's Linux process domain")
def test_static_recovery_reaps_orphaned_git_scratch_only_after_exit(tmp_path, monkeypatch):
    root = tmp_path / "session"
    attempt = root / "rounds/round-01/attempt-fixture"
    attempt.mkdir(parents=True)
    baseline, candidate = tmp_path / "baseline.py", attempt / "candidate.py"
    baseline.write_text("VALUE = 1\n", encoding="utf-8")
    candidate.write_text("VALUE = 2\n", encoding="utf-8")
    marker = slow_git_diff(tmp_path, monkeypatch)
    cancellation = attempt / "static-cancellation.json"
    deadline = time.time() + 5
    script = """
import sys
from pathlib import Path
from inferrsi.harness.manager import _static_round
from inferrsi.harness.records.artifact_primitives import file_lock
base, candidate, base_id, candidate_id, version, deadline, cancellation = sys.argv[1:]
cancellation = Path(cancellation)
with file_lock(cancellation.parent / _static_round.SCAN_LOCK):
    _static_round.scan((Path(base), Path(candidate), base_id, candidate_id, version),
                       float(deadline), cancellation)
"""
    from inferrsi.harness.executor import runtime_environment

    with subprocess.Popen([
        sys.executable, "-B", "-c", script, *map(str, (
            baseline, candidate, identity(baseline), identity(candidate), static.rules_version(),
            deadline, cancellation,
        )),
    ], env=runtime_environment(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as manager:
        try:
            while (not marker.exists() or marker.stat().st_size == 0) and time.time() < deadline:
                assert manager.poll() is None
                time.sleep(.01)
            assert len(marker.read_text(encoding="utf-8").splitlines()) == 2
            git_objects, = attempt.glob(".static-scan-*/inputs")
            _static_round.reap_abandoned(root)
            assert git_objects.is_dir()
        finally:
            manager.kill()
            manager.wait(timeout=5)

    _static_round.reap_abandoned(root)
    assert git_objects.is_dir()  # The manager vanished, but its own scanner is still live.
    while git_objects.exists() and time.time() < deadline + 4:
        _static_round.reap_abandoned(root)
        time.sleep(.02)
    assert not git_objects.parent.exists()
    assert candidate.read_text(encoding="utf-8") == "VALUE = 2\n"
