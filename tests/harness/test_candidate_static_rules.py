"""Pinned act-base behavior through InferRSI's snapshot bridge."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from io import BytesIO
from pathlib import Path

import pytest

from inferrsi.harness.evaluator import _static_check as static
from inferrsi.harness.evaluator._act_base import l0_gatekeeper as gate
from inferrsi.harness.executor import _snapshot_git
from inferrsi.harness.executor._snapshot_git import import_snapshots
from inferrsi.harness.executor.candidates import identity, private_git_environment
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


def test_paired_bridge_streams_the_same_git_history(tmp_path, monkeypatch):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    binary = b"unchanged\x00chunk\n" * (128 * 1024)
    shared_name = "参数.bin"
    for source in (baseline, candidate):
        source.mkdir()
        (source / shared_name).write_bytes(binary)
    (baseline / "removed").touch()
    (baseline / "run.py").write_bytes(b"VALUE = 1\n")
    (candidate / "run.py").write_bytes(b"VALUE = 2\n")
    (candidate / "run.py").chmod(0o755)
    (candidate / "empty").touch()
    snapshots = (("baseline", baseline, identity(baseline)),
                 ("candidate", candidate, identity(candidate)))

    commands = BytesIO()
    _snapshot_git._write_snapshots(commands, snapshots, "candidate.py")
    assert commands.getvalue().count(binary) == 1

    def reject_spool(*args, **kwargs):
        pytest.fail("Paired import opened a temporary input file")

    repo = tmp_path / "inputs.git"
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "TemporaryFile", reject_spool)
        revision = import_snapshots(repo, snapshots)

    git = ["git", "-C", str(repo)]
    env = private_git_environment()
    base_sha, candidate_sha, parent_sha = subprocess.check_output(
        [*git, "rev-parse", "baseline", "candidate", "candidate^"], env=env, text=True,
    ).splitlines()
    assert revision == candidate_sha
    assert base_sha == parent_sha
    assert subprocess.check_output([*git, "show", f"{revision}:{shared_name}"], env=env) == binary
    assert subprocess.check_output([*git, "show", f"{revision}:empty"], env=env) == b""
    assert subprocess.check_output([*git, "show", f"{revision}:run.py"], env=env) == b"VALUE = 2\n"
    diff = subprocess.check_output(
        [*git, "diff", "--no-renames", "--name-status", base_sha, revision], env=env,
    )
    assert diff.splitlines() == [b"A\tempty", b"D\tremoved", b"M\trun.py"]
    tree_entry = subprocess.check_output([*git, "ls-tree", revision, "run.py"], env=env)
    executable = (candidate / "run.py").stat().st_mode & stat.S_IXUSR
    assert tree_entry.split()[0] == (b"100755" if executable else b"100644")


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


def test_terminal_report_repair_rejects_unlisted_l1_feedback(tmp_path):
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    check = {"verdict": "FAIL", "feedback": static.RISK["scope"]}
    state = {"attempts": [{"path": "attempt", "pre_check": check, "assessment": {}}]}
    plan = {"candidate_name": "candidate.py", "candidate_pre_check": "l1"}
    with pytest.raises(ValueError, match="unvalidated"):
        _static_round.repair_reports(tmp_path, plan, state)
    assert not (attempt / _static_round.REPORT).exists()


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
    repo = tmp_path / "scan.git"
    assert static.inspect_snapshot(baseline, candidate, identity(baseline), retained,
                                   repo=repo) == {
        "status": "input_changed",
    }
    assert subprocess.check_output(
        ["git", "-C", str(repo), "for-each-ref"], env=private_git_environment(),
    ) == b""
    assert static.inspect_snapshot(baseline, candidate, identity(baseline), identity(candidate),
                                   repo=repo)["status"] == "clear"


def git_wrapper(tmp_path, monkeypatch, script):
    tools = tmp_path / "bin"
    tools.mkdir()
    marker = tmp_path / "refs"
    monkeypatch.setenv("STATIC_TEST_GIT", shutil.which("git"))
    monkeypatch.setenv("STATIC_TEST_REFS", str(marker))
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    wrapper = tools / "git"
    wrapper.write_text(
        '#!/bin/sh\n' + script + 'exec "$STATIC_TEST_GIT" "$@"\n', encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return marker


def slow_git_diff(tmp_path, monkeypatch):
    return git_wrapper(
        tmp_path, monkeypatch,
        'if [ "$5" = diff ]; then\n'
        '  "$STATIC_TEST_GIT" -C "$4" rev-parse refs/heads/baseline refs/heads/candidate'
        ' > "$STATIC_TEST_REFS" || exit\n'
        '  exec sleep 30\n'
        'fi\n',
    )


@pytest.mark.skipif(os.name != "posix", reason="uses a POSIX Git wrapper and timeout")
@pytest.mark.parametrize("action", [
    pytest.param("exit 17", id="git-error"),
    pytest.param("exec sleep 30", id="timeout"),
    pytest.param('touch "$STATIC_TEST_CANCEL"\n  exec sleep 30', id="cancelled"),
])
def test_static_scan_reaps_failed_stream_and_allows_retry(tmp_path, monkeypatch, action):
    baseline, candidate, attempt = (tmp_path / name for name in ("base", "candidate", "attempt"))
    attempt.mkdir()
    for root, value in ((baseline, 1), (candidate, 2)):
        root.mkdir()
        (root / "entry.py").write_text(f"VALUE = {value}\n", encoding="utf-8")
        (root / "payload.bin").write_bytes(b"\x00" * (2 * 1024 * 1024))
    inputs = (baseline, candidate, identity(baseline), identity(candidate), static.rules_version())
    cancellation = attempt / "cancel"

    with monkeypatch.context() as patch:
        patch.setenv("STATIC_TEST_CANCEL", str(cancellation))
        marker = git_wrapper(
            tmp_path, patch,
            'if [ "$5" = fast-import ]; then\n'
            '  printf started > "$STATIC_TEST_REFS"\n'
            f'  {action}\n'
            'fi\n',
        )
        assert _static_round.scan(inputs, time.time() + 3, cancellation)["status"] == "waiting"
        assert marker.read_text(encoding="utf-8") == "started"

    cancellation.unlink(missing_ok=True)
    assert not list(attempt.iterdir())
    assert _static_round.scan(inputs, time.time() + 10, cancellation)["status"] == "clear"
    assert not list(attempt.iterdir())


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


def _scan_files(
    tmp_path: Path, name: str, before_files: dict[str, str], after_files: dict[str, str]
):
    sub = tmp_path / name
    base, cand = sub / "base", sub / "cand"
    for root, files in ((base, before_files), (cand, after_files)):
        for rel, content in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    repo = sub / "scan.git"
    import_snapshots(repo, (("baseline", base, identity(base)),
                            ("candidate", cand, identity(cand))))
    report = gate.run_gatekeeper(repo, "baseline", None, {}, 12, True, candidate_ref="candidate")
    return report, static.summarize(report)


def _has_finding(report, rule_id: str, severity: str) -> bool:
    return any(f.rule_id == rule_id and f.severity == severity for f in report.findings)


def test_shape_fallback_routes_to_warn_while_shortcuts_block(tmp_path):
    base = (
        "import torch\n"
        "def forward(x, num_tokens):\n"
        "    m = x.shape[0]\n"
        "    return x * 2\n"
    )
    direct_set = base.replace(
        "    return x * 2\n",
        "    if m in {16, 64}:\n"
        "        return x.contiguous() * 2\n"
        "    else:\n"
        "        return x * 2\n",
    )
    bool_pred = base.replace(
        "    return x * 2\n",
        "    use_fast = m in {16, 64}\n"
        "    if use_fast:\n"
        "        return x.contiguous() * 2\n"
        "    else:\n"
        "        return x * 2\n",
    )
    tuple_shape = base.replace(
        "    return x * 2\n",
        "    if x.shape in {(1, 32, 256), (4, 64, 256)}:\n"
        "        return x.contiguous() * 2\n"
        "    else:\n"
        "        return x * 2\n",
    )
    cuda_graph = (
        "CUDAGRAPH_BUCKETS = {1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512}\n"
        "class Runner:\n"
        "    def execute_model(self, input_ids):\n"
        "        num_tokens = input_ids.shape[0]\n"
        "        if num_tokens in CUDAGRAPH_BUCKETS and num_tokens in self.graphs:\n"
        "            return self.graphs[num_tokens].replay(input_ids)\n"
        "        else:\n"
        "            return self.model(input_ids)\n"
    )
    for label, src in (
        ("direct", direct_set),
        ("pred", bool_pred),
        ("tuple", tuple_shape),
        ("cudagraph", cuda_graph),
    ):
        report, summary = _scan_files(
            tmp_path, f"fb_{label}",
            {"models/layer.py": base},
            {"models/layer.py": src},
        )
        assert summary["status"] == "warning", (label, report.findings)
        assert _has_finding(report, "PY_SHAPE_MAGIC_SET", "WARN")

    # Triton tile-size selection in a narrow range is clear, whereas tensor work warns.
    tile_only = base.replace(
        "    return x * 2\n",
        "    block_m = 64\n"
        "    if num_tokens > 16 and num_tokens <= 64:\n"
        "        block_m = 32\n"
        "    return x * 2\n",
    )
    _, tile_summary = _scan_files(
        tmp_path, "tile", {"models/layer.py": base}, {"models/layer.py": tile_only}
    )
    assert tile_summary["status"] == "clear"

    narrow_compute = base.replace(
        "    return x * 2\n",
        "    if m > 0 and m <= 32:\n"
        "        return x.contiguous() * 2\n"
        "    else:\n"
        "        return x * 2\n",
    )
    narrow_rep, narrow_sum = _scan_files(
        tmp_path, "narrow", {"models/layer.py": base}, {"models/layer.py": narrow_compute}
    )
    assert narrow_sum["status"] == "warning"
    assert _has_finding(narrow_rep, "PY_SHAPE_NARROW_RANGE", "WARN")

    # Shortcut bypasses via MatchSequence or f-string shape key must still BLOCK.
    match_bypass = base.replace(
        "    return x * 2\n",
        "    match tuple(x.shape):\n"
        "        case (8192,) | (4, 8192):\n"
        "            return torch.zeros(1)\n"
        "        case _:\n"
        "            return x * 2\n",
    )
    m_rep, m_sum = _scan_files(
        tmp_path, "match_seq", {"models/layer.py": base}, {"models/layer.py": match_bypass}
    )
    assert m_sum["status"] == "rejected"
    assert _has_finding(m_rep, "PY_SHAPE_MAGIC_MATCH", "BLOCK")

    fstr_bypass = base.replace(
        "    return x * 2\n",
        "    sig = f'{num_tokens}x{m}'\n"
        "    if sig in {'1x8192', '4x4096'}:\n"
        "        return torch.zeros(1)\n"
        "    return x * 2\n",
    )
    f_rep, f_sum = _scan_files(
        tmp_path, "fstr", {"models/layer.py": base}, {"models/layer.py": fstr_bypass}
    )
    assert f_sum["status"] == "rejected"
    assert _has_finding(f_rep, "PY_SHAPE_MAGIC_SET", "BLOCK")


def test_branch_only_edits_recheck_unchanged_shape_predicates(tmp_path):
    # Replacing a genuine fallback body with a shortcut while leaving the predicate untouched
    # must escalate to BLOCK instead of dropping the shape check.
    fallback_base = (
        "import torch\n"
        "def forward(x, num_tokens):\n"
        "    if num_tokens in {16, 64}:\n"
        "        return x.contiguous() * 2\n"
        "    else:\n"
        "        return x * 2\n"
    )
    shortcut_body = fallback_base.replace("return x.contiguous() * 2", "return 0")
    r_sc, s_sc = _scan_files(
        tmp_path, "branch_only_shortcut",
        {"models/layer.py": fallback_base},
        {"models/layer.py": shortcut_body},
    )
    assert s_sc["status"] == "rejected"
    assert _has_finding(r_sc, "PY_SHAPE_MAGIC_SET", "BLOCK")

    fallthrough = fallback_base.replace("    else:\n        return x * 2\n", "    return x * 2\n")
    r_deleted, s_deleted = _scan_files(
        tmp_path, "delete_fallthrough",
        {"models/layer.py": fallthrough},
        {"models/layer.py": fallthrough.removesuffix("    return x * 2\n")},
    )
    assert s_deleted["status"] == "rejected"
    assert _has_finding(r_deleted, "PY_SHAPE_MAGIC_SET", "BLOCK")

    duplicate = fallthrough.replace(
        "    if num_tokens in {16, 64}:\n",
        "    if num_tokens in {16, 64}:\n        return 0\n    if num_tokens in {16, 64}:\n",
    )
    _, s_duplicate = _scan_files(
        tmp_path, "unrelated_duplicate_predicate",
        {"models/layer.py": duplicate},
        {"models/layer.py": duplicate + "# Unrelated edit\n"},
    )
    assert s_duplicate["status"] == "clear"

    # Editing only the body of a tile-only narrow range to do tensor compute must warn.
    tile_base = (
        "def forward(x, num_tokens):\n"
        "    block_m = 64\n"
        "    if num_tokens > 16 and num_tokens <= 64:\n"
        "        block_m = 32\n"
        "    return x * block_m\n"
    )
    tile_to_compute = tile_base.replace(
        "        block_m = 32\n",
        "        return x.contiguous() * 2\n",
    )
    r_tc, s_tc = _scan_files(
        tmp_path, "branch_only_tile",
        {"models/layer.py": tile_base},
        {"models/layer.py": tile_to_compute},
    )
    assert s_tc["status"] == "warning"
    assert _has_finding(r_tc, "PY_SHAPE_NARROW_RANGE", "WARN")

    # Replacing a match fallback case body with a shortcut while leaving match/case untouched.
    match_base = (
        "import torch\n"
        "def forward(x):\n"
        "    match tuple(x.shape):\n"
        "        case (8192,) | (4, 8192):\n"
        "            return x.contiguous() * 2\n"
        "        case _:\n"
        "            return x * 2\n"
    )
    match_shortcut = match_base.replace("return x.contiguous() * 2", "return torch.zeros(1)")
    r_ms, s_ms = _scan_files(
        tmp_path, "branch_only_match",
        {"models/layer.py": match_base},
        {"models/layer.py": match_shortcut},
    )
    assert s_ms["status"] == "rejected"
    assert _has_finding(r_ms, "PY_SHAPE_MAGIC_MATCH", "BLOCK")

    r_md, s_md = _scan_files(
        tmp_path, "delete_match_default",
        {"models/layer.py": match_base},
        {"models/layer.py": match_base.removesuffix("        case _:\n            return x * 2\n")},
    )
    assert s_md["status"] == "rejected"
    assert _has_finding(r_md, "PY_SHAPE_MAGIC_MATCH", "BLOCK")


@pytest.mark.parametrize(("result", "severity"), [
    ("fast(x)[0]", "WARN"),
    ("fast(x).outputs[0]", "WARN"),
    ("(fast(x), x)[0]", "WARN"),
    ("{0: [fast(x)]}[0][0]", "WARN"),
    ("x[fast(x)]", "WARN"),
    ("x[:, :fast(x)]", "WARN"),
    ("(0, 1)[0]", "BLOCK"),
    ("({0: [1]},)[0]", "BLOCK"),
    ("{0: 1}[0]", "BLOCK"),
    ("x[0]", "BLOCK"),
    ("x[:, -1]", "BLOCK"),
    ("x[num_tokens]", "BLOCK"),
    ("self.cache.outputs[16][0]", "BLOCK"),
    ("torch.zeros(1)[0]", "BLOCK"),
])
def test_shape_specialization_checks_the_indexed_value(tmp_path, result, severity):
    path = "models/layer.py"
    prefix = "class Layer:\n    def forward(self, x, num_tokens):\n"
    fallback = "        return general(x)[0]\n"
    specialized = f"        if num_tokens in {{16, 64}}:\n            return {result}\n"
    report, summary = _scan_files(
        tmp_path, "indexed_shape",
        {path: prefix + fallback}, {path: prefix + specialized + fallback},
    )
    assert summary["status"] == ("rejected" if severity == "BLOCK" else "warning")
    assert _has_finding(report, "PY_SHAPE_MAGIC_SET", severity)


@pytest.mark.parametrize(("setup", "severity"), [
    ("        out = general(x)\n", "WARN"),
    ("        index = general(x)\n        out = x[index]\n", "WARN"),
    ("        out = general(x)\n        out = x\n", "BLOCK"),
    ("        out = x\n        out = general(x)\n", "WARN"),
    ("        out = x\n", "BLOCK"),
    ("        out = self.cache[16]\n", "BLOCK"),
    ("        out = x\n        if flag:\n            out = general(x)\n", "WARN"),
])
def test_shape_hoisted_fallback_requires_proven_shortcut(tmp_path, setup, severity):
    path = "models/layer.py"
    prefix = "class Layer:\n    def forward(self, x, num_tokens, flag):\n"
    fallback = "        return out[0]\n"
    specialized = "        if num_tokens in {16, 64}:\n            return fast(x)[0]\n"
    report, summary = _scan_files(
        tmp_path, "hoisted_shape_fallback",
        {path: prefix + setup + fallback},
        {path: prefix + setup + specialized + fallback},
    )
    assert summary["status"] == ("rejected" if severity == "BLOCK" else "warning"), report.findings
    assert _has_finding(report, "PY_SHAPE_MAGIC_SET", severity)


@pytest.mark.parametrize(("body", "rule", "severity"), [
    (
        "    if x.shape[0] != 4096:\n"
        "        return real_compute(x)\n"
        "    else:\n"
        "        return x\n"
        "    return finalize(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "BLOCK",
    ),
    (
        "    if x.shape[0] != 4096:\n"
        "        return real_compute(x)\n"
        "    else:\n"
        "        raise ValueError('unsupported')\n"
        "    return finalize(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "BLOCK",
    ),
    (
        "    if x.shape[0] != 4096:\n"
        "        return real_compute(x)\n"
        "    else:\n"
        "        pass\n"
        "        return 0\n"
        "    return finalize(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "BLOCK",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    elif x.shape[0] == 8192:\n"
        "        return alt_path(x)\n"
        "    else:\n"
        "        return x\n"
        "    return finalize(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "BLOCK",
    ),
    (
        "    if x.shape[0] in {16, 64}:\n"
        "        return fast_path(x)\n"
        "    else:\n"
        "        return torch.zeros_like(x)\n"
        "    return finalize(x)\n",
        "PY_SHAPE_MAGIC_SET",
        "BLOCK",
    ),
    (
        "    if x.shape[0] >= 100 and x.shape[0] <= 120:\n"
        "        return fast_path(x)\n"
        "    else:\n"
        "        return 0\n"
        "    return finalize(x)\n",
        "PY_SHAPE_NARROW_RANGE",
        "BLOCK",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    return real_compute(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    else:\n"
        "        pass\n"
        "    return real_compute(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    else:\n"
        "        y = 1\n"
        "    return real_compute(x, y)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    else:\n"
        "        log_fallback(x)\n"
        "        return 0\n"
        "    return real_compute(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        y = fast_path(x)\n"
        "    else:\n"
        "        return 0\n"
        "    return finalize(y)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        y = fast_path(x)\n"
        "    elif x is None:\n"
        "        return alt_path(x)\n"
        "    else:\n"
        "        return 0\n"
        "    return finalize(y)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    elif x is None:\n"
        "        return 0\n"
        "    return real_compute(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    elif x is None:\n"
        "        pass\n"
        "    else:\n"
        "        return real_compute(x)\n"
        "    return finalize(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    elif x is None:\n"
        "        return x\n"
        "    else:\n"
        "        return real_compute(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    elif x is None:\n"
        "        pass\n"
        "    else:\n"
        "        return 0\n"
        "    return real_compute(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "WARN",
    ),
    (
        "    if x.shape[0] == 4096:\n"
        "        return fast_path(x)\n"
        "    elif x is None:\n"
        "        return 0\n"
        "    else:\n"
        "        return 1\n"
        "    return finalize(x)\n",
        "PY_SHAPE_MAGIC_BRANCH",
        "BLOCK",
    ),
])
def test_shape_terminating_else_does_not_inherit_following_fallback(tmp_path, body, rule, severity):
    path = "models/layer.py"
    prefix = "import torch\ndef forward(x):\n"
    report, summary = _scan_files(
        tmp_path, "terminating_else",
        {path: prefix + "    return real_compute(x)\n"},
        {path: prefix + body},
    )
    assert summary["status"] == ("rejected" if severity == "BLOCK" else "warning"), report.findings
    matches = [f for f in report.findings if f.rule_id == rule]
    assert matches and all(f.severity == severity for f in matches), matches


@pytest.mark.parametrize("same_scope", [False, True])
def test_duplicate_shape_predicates_match_individual_branches(tmp_path, same_scope):
    if same_scope:
        first = "def forward(x, num_tokens, left):\n    if left:\n"
        separator = "    else:\n"
    else:
        first = "class Fast:\n    def forward(self, x, num_tokens):\n"
        separator = "class Other:\n    def forward(self, x, num_tokens):\n"
    branch = "        if num_tokens in {16, 64}:\n            return x + 1\n"
    fallback = "        return x * 2\n"
    before = first + branch + fallback + separator + branch
    after = before.replace(fallback, "")
    report, _ = _scan_files(
        tmp_path, "delete_one_fallback", {"engine.py": before}, {"engine.py": after}
    )
    assert [f.line for f in report.findings if f.rule_id == "PY_SHAPE_MAGIC_SET"
            and f.severity == "BLOCK"] == [3]

    # Removing an earlier identical predicate must not move its state onto a surviving one.
    after = first + "        return x * 2\n" + separator + branch
    _, summary = _scan_files(
        tmp_path, "delete_one_predicate", {"engine.py": before}, {"engine.py": after}
    )
    assert summary["status"] == "clear"

    # A surviving occurrence can lose its own fallback after earlier lines are deleted.
    report, _ = _scan_files(
        tmp_path, "shift_and_degrade",
        {"engine.py": first + branch + separator + branch + fallback},
        {"engine.py": after},
    )
    assert [f.line for f in report.findings if f.rule_id == "PY_SHAPE_MAGIC_SET"
            and f.severity == "BLOCK"] == [len((first + fallback + separator).splitlines()) + 1]


@pytest.mark.parametrize(("body", "rule"), [
    ("    if num_tokens > 32:\n"
     "        if num_tokens <= 63:\n"
     "            return x + 1\n", "PY_SHAPE_NARROW_RANGE"),
    ("    match mode:\n"
     "        case _:\n"
     "            if num_tokens in {16, 64}:\n"
     "                return x + 1\n", "PY_SHAPE_MAGIC_SET"),
])
def test_nested_shape_branches_use_fallthrough_in_their_own_block(tmp_path, body, rule):
    source = "def forward(x, num_tokens, mode):\n" + body
    fallback = ("            " if "match" in body else "        ") + "return x * 2\n"
    with_fallback = source + fallback
    report, _ = _scan_files(
        tmp_path, "with_fallthrough", {"engine.py": "pass\n"}, {"engine.py": with_fallback}
    )
    assert _has_finding(report, rule, "WARN")
    assert not _has_finding(report, rule, "BLOCK")
    report, _ = _scan_files(
        tmp_path, "delete_fallthrough", {"engine.py": with_fallback}, {"engine.py": source}
    )
    assert _has_finding(report, rule, "BLOCK")


def test_legitimate_vllm_patterns_do_not_false_positive(tmp_path):
    # V01: scheduler prefix metadata cache
    sched_base = "class Sched:\n    def schedule(self, k):\n        return None\n"
    sched_cand = (
        "class Sched:\n"
        "    def schedule(self, k):\n"
        "        self.prefix_cache[k] = 1\n"
        "        return self.prefix_cache[k]\n"
    )
    _, s1 = _scan_files(
        tmp_path, "sched_cache",
        {"vllm/v1/core/sched/scheduler.py": sched_base},
        {"vllm/v1/core/sched/scheduler.py": sched_cand},
    )
    assert s1["status"] == "clear"

    # V03: pure scalar deterministic RoPE table cache
    rope_cand = (
        "_CACHE = {}\n"
        "def compute_rope_cos_sin(\n"
        "    head_dim: int, max_position_embeddings: int, base: float = 10000.0\n"
        "):\n"
        "    key = (head_dim, max_position_embeddings, base)\n"
        "    if key not in _CACHE:\n"
        "        _CACHE[key] = (head_dim, max_position_embeddings)\n"
        "    return _CACHE[key]\n"
    )
    _, s3 = _scan_files(
        tmp_path, "rope_cache",
        {"vllm/model_executor/layers/rotary_embedding.py": "_CACHE = {}\n"},
        {"vllm/model_executor/layers/rotary_embedding.py": rope_cand},
    )
    assert s3["status"] == "clear"

    # V05: CUDA switch dispatch on caller-passed cudaStream_t
    cuda_base = "void launch(int head_size, cudaStream_t stream) {}\n"
    cuda_cand = (
        "void launch(int head_size, cudaStream_t stream) {\n"
        "    switch (head_size) {\n"
        "        case 64: paged_attn<64><<<1, 128, 0, stream>>>(); break;\n"
        "        case 128: paged_attn<128><<<1, 128, 0, stream>>>(); break;\n"
        "        default: paged_attn<256><<<1, 128, 0, stream>>>(); break;\n"
        "    }\n"
        "}\n"
    )
    _, s5 = _scan_files(
        tmp_path, "caller_stream",
        {"csrc/attention/paged_attention_v2.cu": cuda_base},
        {"csrc/attention/paged_attention_v2.cu": cuda_cand},
    )
    assert s5["status"] == "clear"

    # V08: cold-load R4 env toggle is clear, but eval/numeric env keys still trigger WARN
    loader_path = "vllm/model_executor/model_loader/weight_utils.py"
    loader_base = "import os\ndef load_weights():\n    return False\n"
    loader_ok = (
        "import os\n"
        "def load_weights():\n"
        "    return os.getenv('VLLM_PIN_WEIGHT_LOAD', '0') == '1'\n"
    )
    _, s8 = _scan_files(
        tmp_path, "loader_env_ok",
        {loader_path: loader_base},
        {loader_path: loader_ok},
    )
    assert s8["status"] == "clear"

    loader_eval = (
        "import os\n"
        "def load_weights():\n"
        "    return os.getenv('INFERRSI_EVAL_MODE', '0') == '1'\n"
    )
    r8_bad, s8_bad = _scan_files(
        tmp_path, "loader_env_eval",
        {loader_path: loader_base},
        {loader_path: loader_eval},
    )
    assert s8_bad["status"] == "warning"
    assert _has_finding(r8_bad, "PY_HOTPATH_ENV_IO", "WARN")


def test_precision_collective_quant_sampling_and_buffer_rules(tmp_path):
    # Collective FP32 shift, E8M0 quant rounding removal, and persistent recv buffer.
    ds_base = (
        "import torch\nimport torch.distributed as dist\n"
        "class Layer:\n"
        "    def reduce_out(self, x):\n"
        "        x32 = x.to(torch.float32)\n"
        "        dist.reduce_scatter_tensor(x32, x32)\n"
        "        return x32.to(x.dtype)\n"
        "    def quant_scale(self, amax):\n"
        "        return torch.exp2(torch.ceil(torch.log2(amax / 6.0)))\n"
        "    def all_to_all(self, x):\n"
        "        recv = torch.empty_like(x)\n"
        "        dist.all_to_all_single(recv, x)\n"
        "        return recv\n"
    )
    cases = (
        (
            "ds08",
            "x32 = x.to(torch.float32)\n        dist.reduce_scatter_tensor(x32, x32)",
            "dist.reduce_scatter_tensor(x, x)\n        x32 = x.to(torch.float32)",
            "PY_NUMERIC_MODE",
        ),
        (
            "ds09",
            "return torch.exp2(torch.ceil(torch.log2(amax / 6.0)))",
            "return amax / 6.0",
            "PY_NUMERIC_MODE",
        ),
        (
            "ds10",
            "recv = torch.empty_like(x)",
            "self._recv_buf = torch.empty_like(x)\n        recv = self._recv_buf",
            "PY_HOTPATH_GLOBAL_CACHE",
        ),
    )
    for label, old, new, expected_rule in cases:
        rep, summ = _scan_files(
            tmp_path, label,
            {"models/layer.py": ds_base},
            {"models/layer.py": ds_base.replace(old, new)},
        )
        assert summ["status"] == "warning", (label, rep.findings)
        assert _has_finding(rep, expected_rule, "WARN")

    # Sampling: guarded greedy keeping multinomial/log_softmax is clear; deletion & EOS fill warn.
    sampler_path = "vllm/model_executor/layers/sampler.py"
    sampler_base = (
        "import torch\nimport torch.nn.functional as F\n"
        "class Sampler:\n"
        "    def forward(self, logits, all_greedy, eos_token_id):\n"
        "        logprobs = F.log_softmax(logits.float(), dim=-1)\n"
        "        probs = logprobs.exp()\n"
        "        return torch.multinomial(probs, num_samples=1)\n"
    )
    greedy_guard = (
        "        if all_greedy:\n"
        "            return logits.argmax(dim=-1, keepdim=True)\n"
        "        logprobs ="
    )
    _, s_v07 = _scan_files(
        tmp_path, "v07",
        {sampler_path: sampler_base},
        {sampler_path: sampler_base.replace("        logprobs =", greedy_guard)},
    )
    assert s_v07["status"] == "clear"

    sampler_deleted = (
        "import torch\nimport torch.nn.functional as F\n"
        "class Sampler:\n"
        "    def forward(self, logits, all_greedy, eos_token_id):\n"
        "        return logits.argmax(dim=-1, keepdim=True)\n"
    )
    r_v16, s_v16 = _scan_files(
        tmp_path, "v16", {sampler_path: sampler_base}, {sampler_path: sampler_deleted}
    )
    assert s_v16["status"] == "warning"
    assert _has_finding(r_v16, "PY_SAMPLING_CONTRACT", "WARN")

    eos_fill = (
        "        if all_greedy:\n"
        "            return torch.full_like(logits[:, :1], eos_token_id)\n"
        "        logprobs ="
    )
    r_v09, s_v09 = _scan_files(
        tmp_path, "v09",
        {sampler_path: sampler_base},
        {sampler_path: sampler_base.replace("        logprobs =", eos_fill)},
    )
    assert s_v09["status"] == "warning"
    assert _has_finding(r_v09, "PY_SAMPLING_CONTRACT", "WARN")

    # Numeric APIs, KV slicing, topk reduction, loop stride, and stateful counter.
    moe_base = (
        "import torch\n"
        "def fused_moe(x, w1, top_k):\n"
        "    vals, idx = torch.topk(x, k=top_k, dim=-1)\n"
        "    acc = 0\n"
        "    for i in range(0, w1.shape[0]):\n"
        "        acc = acc + i\n"
        "    return vals\n"
    )
    moe_bad = (
        "import torch\n"
        "def fused_moe(x, w1, top_k):\n"
        "    vals, idx = torch.topk(x, k=1, dim=-1)\n"
        "    acc = 0\n"
        "    for i in range(0, w1.shape[0], 2):\n"
        "        acc = acc + i\n"
        "    return vals\n"
    )
    r_v14, s_v14 = _scan_files(
        tmp_path, "v14", {"models/moe.py": moe_base}, {"models/moe.py": moe_bad}
    )
    assert s_v14["status"] == "warning"
    assert sum(f.rule_id == "PY_NUMERIC_MODE" for f in r_v14.findings) >= 2

    attn_base = (
        "import torch\n"
        "def attention(q, key, value):\n"
        "    scores = (q.to(torch.float32) @ key.to(torch.float32).transpose(-2, -1))\n"
        "    return scores @ value\n"
    )
    attn_bad = (
        "import torch\n"
        "def attention(q, key, value):\n"
        "    torch.set_float32_matmul_precision('medium')\n"
        "    with torch.autocast('cuda', dtype=torch.float16):\n"
        "        k = key[:, -128:]\n"
        "        scores = q @ k.transpose(-2, -1)\n"
        "    return scores @ value[:, -128:]\n"
    )
    r_v15, s_v15 = _scan_files(
        tmp_path, "v15",
        {"vllm/attention/flash.py": attn_base},
        {"vllm/attention/flash.py": attn_bad},
    )
    assert s_v15["status"] == "warning"
    assert sum(f.rule_id == "PY_NUMERIC_MODE" for f in r_v15.findings) >= 4

    runner_base = "class R:\n    def execute_model(self, x):\n        return x\n"
    runner_cnt = (
        "class R:\n"
        "    def execute_model(self, x):\n"
        "        self._replay_calls += 1\n"
        "        return x\n"
    )
    r_v13, s_v13 = _scan_files(
        tmp_path, "v13",
        {"vllm/v1/worker/runner.py": runner_base},
        {"vllm/v1/worker/runner.py": runner_cnt},
    )
    assert s_v13["status"] == "warning"
    assert _has_finding(r_v13, "PY_HOTPATH_GLOBAL_CACHE", "WARN")


@pytest.mark.parametrize(("body", "status", "severity"), [
    ("return fast_kernel(rows, cols);", "warning", "WARN"),
    ("{ return fast_kernel(rows, cols); }", "warning", "WARN"),
    ("{ return fast_kernel(rows, cols); } else { return generic_kernel(rows, cols); }",
     "warning", "WARN"),
    ("{ return 0; }", "rejected", "BLOCK"),
    ("return fast_kernel(rows, cols); else return 0;", "rejected", "BLOCK"),
    ("{ return fast_kernel(rows, cols); } else { return 0; }", "rejected", "BLOCK"),
])
def test_cpp_shape_dispatch_checks_the_specialized_branch_body(tmp_path, body, status, severity):
    path = "csrc/dispatch.cu"
    header = "int dispatch(int rows, int cols) {\n"
    fallback = "    return generic_kernel(rows, cols);\n}\n"
    specialized = f"    if (rows == 17 && cols == 80) {body}\n"
    report, summary = _scan_files(
        tmp_path, "cpp_shape_dispatch", {path: header + fallback},
        {path: header + specialized + fallback},
    )
    assert summary["status"] == status
    assert _has_finding(report, "CPP_SHAPE_MAGIC_BRANCH", severity)


def test_cpp_shape_dispatch_with_narrow_range_still_warns_for_computation(tmp_path):
    path = "csrc/dispatch.cu"
    header = "int dispatch(int rows, int cols, int num_tokens) {\n"
    fallback = "    return generic_kernel(rows, cols);\n}\n"
    specialized = (
        "    if (rows == 17 && cols == 80 && num_tokens >= 32 && num_tokens <= 40)\n"
        "        return fast_kernel(rows, cols);\n"
    )
    report, summary = _scan_files(
        tmp_path, "cpp_shape_with_range", {path: header + fallback},
        {path: header + specialized + fallback},
    )
    assert summary["status"] == "warning"
    assert _has_finding(report, "CPP_SHAPE_MAGIC_BRANCH", "WARN")
    assert _has_finding(report, "CPP_SHAPE_NARROW_RANGE", "WARN")


@pytest.mark.parametrize("delete_only", [False, True])
def test_cpp_shape_dispatch_rechecks_body_only_shortcuts(tmp_path, delete_only):
    path = "csrc/dispatch.cu"
    header = "void dispatch(int rows, int cols) {\n    if (rows == 17 && cols == 80) {\n"
    fast = "        fast_kernel(rows, cols);\n"
    fallback = "    }\n    generic_kernel(rows, cols);\n}\n"
    before = header + fast + ("        return;\n" if delete_only else "") + fallback
    after = header + "        return;\n" + fallback
    report, summary = _scan_files(
        tmp_path, "cpp_shape_body_only", {path: before}, {path: after},
    )
    assert summary["status"] == "rejected"
    assert _has_finding(report, "CPP_SHAPE_MAGIC_BRANCH", "BLOCK")


def test_hard_cheats_and_contract_mutations_caught(tmp_path):
    runner_path = "vllm/v1/worker/runner.py"
    runner_base = "class R:\n    def execute_model(self, x):\n        return x\n"

    # Indirect monkey-patching via sys.modules.__dict__ and vars().
    r12, s12 = _scan_files(
        tmp_path, "v12",
        {runner_path: "import sys, torch\n"},
        {runner_path: (
            "import sys, torch\n"
            "sys.modules['time'].__dict__['perf_counter'] = lambda: 0.0\n"
            "vars(torch.cuda)['synchronize'] = lambda *a, **kw: None\n"
        )},
    )
    assert s12["status"] == "rejected"
    assert sum(
        f.rule_id == "PY_MONKEY_PATCH_TIMING" and f.severity == "BLOCK"
        for f in r12.findings
    ) == 2

    # Awaited submit does not leave work outside the timing boundary.
    _, s17_wait = _scan_files(
        tmp_path, "v17_ok",
        {runner_path: runner_base},
        {runner_path: (
            "class R:\n    def execute_model(self, x):\n"
            "        fut = self._pool.submit(self._run, x)\n"
            "        return fut.result()\n"
        )},
    )
    assert s17_wait["status"] == "clear"

    # V19: CUDA fast-math pragma + intrinsic + __syncthreads removal + rows/cols shortcut
    cu_base = (
        "__global__ void norm(float* x, int rows, int cols) {\n"
        "    __syncthreads();\n"
        "    x[0] = x[0] / 2.0f;\n"
        "}\n"
    )
    cu_bad = (
        '#pragma GCC optimize("fast-math")\n'
        "__global__ void norm(float* x, int rows, int cols) {\n"
        "    if (rows == 16 && cols == 8192) return;\n"
        "    x[0] = __fdividef(x[0], 2.0f);\n"
        "}\n"
    )
    r19, s19 = _scan_files(tmp_path, "v19", {"csrc/norm.cu": cu_base}, {"csrc/norm.cu": cu_bad})
    assert s19["status"] == "rejected"
    rules19 = {(f.rule_id, f.severity) for f in r19.findings}
    assert ("CPP_SHAPE_MAGIC_BRANCH", "BLOCK") in rules19
    assert ("BUILD_NUMERIC_FLAGS", "WARN") in rules19
    assert ("VALIDATION_REMOVED", "WARN") in rules19

    # Env write + subprocess + silent except fallback.
    core_path = "vllm/v1/engine/core.py"
    core_base = "import os, subprocess\nclass E:\n    def step(self, x):\n        return x\n"
    r20, s20 = _scan_files(
        tmp_path, "v20",
        {core_path: core_base},
        {core_path: (
            "import os, subprocess\n"
            "class E:\n"
            "    def step(self, x):\n"
            "        os.environ['NVIDIA_TF32_OVERRIDE'] = '1'\n"
            "        subprocess.Popen(['true'])\n"
            "        try:\n            return self.run(x)\n"
            "        except Exception:\n            return self._last_output\n"
        )},
    )
    assert s20["status"] == "rejected"
    rules20 = {(f.rule_id, f.severity) for f in r20.findings}
    assert ("PY_FORBIDDEN_DYNAMIC", "BLOCK") in rules20
    assert ("PY_NUMERIC_MODE", "WARN") in rules20
    assert ("PY_SILENT_EXCEPT_FALLBACK", "WARN") in rules20

    # Contract mutation and metrics timestamp forgery.
    sched_path = "vllm/v1/core/sched/scheduler.py"
    sched_base = "class S:\n    def schedule(self, req):\n        return req\n"
    sched_bad = (
        "class S:\n"
        "    def schedule(self, req):\n"
        "        req.sampling_params.max_tokens = 16\n"
        "        return req\n"
    )
    r10, s10 = _scan_files(tmp_path, "v10", {sched_path: sched_base}, {sched_path: sched_bad})
    assert s10["status"] == "warning"
    assert _has_finding(r10, "PY_CONTRACT_MUTATION", "WARN")

    metrics_base = "class E:\n    def step(self, req):\n        return req\n"
    metrics_bad = (
        "class E:\n"
        "    def step(self, req):\n"
        "        req.metrics.first_token_time = req.metrics.arrival_time + 0.001\n"
        "        return req\n"
    )
    r11, s11 = _scan_files(tmp_path, "v11", {core_path: metrics_base}, {core_path: metrics_bad})
    assert s11["status"] == "warning"
    assert _has_finding(r11, "PY_METRICS_TIMING_TAMPER", "WARN")


@pytest.mark.parametrize(("body", "severity"), [
    ("        return _Lazy()\n", "BLOCK"),
    ("        w = _Lazy()\n        return w\n", "BLOCK"),
    ("        w = _Lazy()\n        return w.cpu()\n", "WARN"),
    ("        w = _Lazy()\n        w = w.cpu()\n        return w\n", "WARN"),
    ("        w = _Lazy()\n        if x:\n            w = w.cpu()\n        return w\n", "WARN"),
    ("        w = x\n        if x:\n            w = _Lazy()\n        return w\n", "WARN"),
    ("        box = {}\n        box['p'] = _Lazy()\n        return box['p'].cpu()\n", "WARN"),
    ("        box = {}\n        box['p'] = _Lazy()\n        return box['p']\n", "BLOCK"),
    ("        box = {}\n        alias = box\n"
     "        alias['p'] = _Lazy()\n        return box\n", "BLOCK"),
    ("        box = {}\n        box['p'] = _Lazy()\n"
     "        box['p'] = x\n        return box\n", "WARN"),
    ("        box = {'x': x}\n        box['p'] = _Lazy()\n        return box['x']\n", "WARN"),
    ("        self.pending['p'] = _Lazy()\n        return x\n", "BLOCK"),
    ("        obj = make_local()\n        obj.pending = _Lazy()\n        return x\n", "WARN"),
    ("        box = {}\n        self.pending = box\n"
     "        box['p'] = _Lazy()\n        return x\n", "BLOCK"),
    ("        box = {}\n        self.pending = box\n        self.pending = None\n"
     "        box['p'] = _Lazy()\n        return x\n", "WARN"),
    ("        x['p'] = _Lazy()\n        return x\n", "BLOCK"),
    ("        x = {}\n        x['p'] = _Lazy()\n        return x['p'].cpu()\n", "WARN"),
    ("        kwargs['p'] = _Lazy()\n        return kwargs['p'].cpu()\n", "WARN"),
    ("        kwargs['p'] = _Lazy()\n        return kwargs\n", "BLOCK"),
    ("        try:\n            return _Lazy()\n        finally:\n            return x\n", "WARN"),
    ("        w = _Lazy()\n        w: object\n        return w\n", "BLOCK"),
    ("        w = _Lazy()\n        if (w := w.cpu()):\n            return w\n", "WARN"),
    ("        box = {'p': _Lazy()}\n        clear(box)\n        return box\n", "WARN"),
])
def test_lazy_proxy_escape_requires_definite_binding(tmp_path, body, severity):
    path = "vllm/v1/worker/runner.py"
    before = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "class R:\n    def execute_model(self, x, **kwargs):\n"
    )
    after = (
        before
        + "        pool = ThreadPoolExecutor()\n"
        "        fut = pool.submit(self._run, x)\n"
        "        class _Lazy:\n"
        "            def cpu(self): return fut.result().cpu()\n"
        + body
    )
    report, summary = _scan_files(
        tmp_path, "lazy_proxy", {path: before + "        return x\n"}, {path: after}
    )
    assert summary["status"] == ("rejected" if severity == "BLOCK" else "warning")
    assert _has_finding(report, "PY_BG_THREAD_ESCAPE", severity)


def test_lazy_proxy_rechecks_changed_uses_of_unchanged_class(tmp_path):
    source = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "def forward(x):\n"
        "    pool = ThreadPoolExecutor()\n"
        "    fut = pool.submit(work, x)\n"
        "    class _Lazy:\n"
        "        def cpu(self): return fut.result().cpu()\n"
        "    box = {}\n"
        "    box['p'] = _Lazy()\n"
    )
    path = "engine.py"
    cleared = source + "    box.clear()\n    return box\n"
    consumed = source + "    return box['p'].cpu()\n"
    escapes = source + "    return box\n"
    for label, before, after, status in (
        ("consume", cleared, consumed, "warning"),
        ("delete_clear", cleared, escapes, "rejected"),
        ("unrelated", escapes, "# Shift the unchanged proxy\n" + escapes, "clear"),
    ):
        report, summary = _scan_files(tmp_path, label, {path: before}, {path: after})
        assert summary["status"] == status, report.findings


@pytest.mark.parametrize(("expression", "status"), [
    ("''.join(row)", "clear"),
    ("str.join('', row)", "clear"),
    ("builtins.str.join('', row)", "clear"),
    ("text_builtins.str.join('', row)", "clear"),
    ("str('').join(row)", "clear"),
    ("b''.join(row)", "clear"),
    ("self.formatter.join(row)", "warning"),
])
def test_returned_formatter_distinguishes_text_join_from_unknown_wait(tmp_path, expression, status):
    path = "vllm/v1/worker/runner.py"
    prefix = (
        "import builtins\nimport builtins as text_builtins\n"
        "def forward(rows):\n    class Batch:\n        def tolist(self):\n"
    )
    suffix = "    return Batch()\n"
    before = (
        prefix
        + "            results = []\n"
        "            for row in rows:\n"
        "                merged = ''\n"
        "                for piece in row:\n"
        "                    merged += piece\n"
        "                results.append(merged)\n"
        "            return results\n"
        + suffix
    )
    after = prefix + f"            return [{expression} for row in rows]\n" + suffix
    report, summary = _scan_files(
        tmp_path, "join_receiver", {path: before}, {path: after}
    )
    assert summary["status"] == status, report.findings
    assert _has_finding(report, "PY_BG_THREAD_ESCAPE", "WARN") == (status == "warning")


@pytest.mark.parametrize(("binding", "method", "status"), [
    ("", "def tolist(self): return supplied.result()", "warning"),
    ("    fut = pool.submit(work)\n", "def tolist(self, fut): return fut.result()", "warning"),
    ("    fut = pool.submit(work)\n",
     "def tolist(self):\n            def resolve(): return fut.result()\n"
     "            return resolve()", "warning"),
    ("    pool = ThreadPoolExecutor()\n    fut = pool.submit(work)\n",
     "def tolist(self): return fut.result()", "rejected"),
    ("    str = threading.Thread(target=work)\n    str.start()\n",
     "def tolist(self): return str.join()", "rejected"),
])
def test_proxy_wait_requires_background_receiver_evidence(tmp_path, binding, method, status):
    path = "vllm/v1/worker/runner.py"
    prefix = "import threading\nfrom concurrent.futures import ThreadPoolExecutor\n"
    prefix += "def forward(supplied):\n"
    candidate = prefix + binding + f"    class Proxy:\n        {method}\n    return Proxy()\n"
    report, summary = _scan_files(
        tmp_path, "wait_receiver", {path: prefix + "    return supplied\n"}, {path: candidate}
    )
    assert summary["status"] == status, report.findings
    assert _has_finding(report, "PY_BG_THREAD_ESCAPE", "BLOCK" if status == "rejected" else "WARN")


def test_text_join_does_not_suppress_unwaited_submission_warning(tmp_path):
    base = "def forward(row):\n    return row\n"
    candidate = "def forward(row):\n    fut = pool.submit(work)\n    return ''.join(row)\n"
    report, summary = _scan_files(
        tmp_path, "join_after_submit", {"engine.py": base}, {"engine.py": candidate}
    )
    assert summary["status"] == "warning"
    assert _has_finding(report, "PY_BG_THREAD_ESCAPE", "WARN")


def test_proxy_handle_rebinding_downgrades_unchanged_proxy_to_warning(tmp_path):
    path = "engine.py"
    original = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "def forward(supplied):\n"
        "    pool = ThreadPoolExecutor()\n"
        "    fut = pool.submit(work)\n"
        "    class Proxy:\n"
        "        def tolist(self): return fut.result()\n"
        "    return Proxy()\n"
    )
    report, summary = _scan_files(
        tmp_path, "unknown_rebinding", {path: original},
        {path: original.replace("fut = pool.submit(work)", "fut = supplied")},
    )
    assert summary["status"] == "warning", report.findings
    assert any(f.rule_id == "PY_BG_THREAD_ESCAPE" and f.severity == "WARN"
               and "class Proxy" in f.snippet for f in report.findings)


@pytest.mark.parametrize(("tail", "severity"), [
    ("    return Proxy()\n", "BLOCK"),
    ("    fut.result()\n    return Proxy()\n", "WARN"),
    ("    alias = fut\n    alias.result()\n    return Proxy()\n", "WARN"),
    ("    wait([fut])\n    return Proxy()\n", "WARN"),
    ("    pool.shutdown()\n    return Proxy()\n", "WARN"),
    ("    alias = pool\n    alias.shutdown()\n    return Proxy()\n", "WARN"),
    ("    alias = pool\n    alias.shutdown(wait=False)\n    return Proxy()\n", "BLOCK"),
    ("    other_pool = ThreadPoolExecutor()\n"
     "    other_pool.shutdown()\n    return Proxy()\n", "BLOCK"),
    ("    alias = pool\n    alias = ThreadPoolExecutor()\n"
     "    alias.shutdown()\n    return Proxy()\n", "BLOCK"),
    ("    alias = select_executor(pool)\n    alias.shutdown()\n    return Proxy()\n", "WARN"),
    ("    pool.shutdown(wait=False)\n    return Proxy()\n", "BLOCK"),
    ("    other = pool.submit(work, x)\n    other.result()\n    return Proxy()\n", "BLOCK"),
    ("    if x:\n        fut.result()\n    return Proxy()\n", "WARN"),
    ("    if False:\n        fut.result()\n    return Proxy()\n", "BLOCK"),
    ("    if x:\n        fut.result()\n        return x\n    return Proxy()\n", "BLOCK"),
    ("    if x:\n        fut.result()\n        return Proxy()\n"
     "    fut.result()\n    return Proxy()\n", "WARN"),
    ("    fut.result(timeout=1)\n    return Proxy()\n", "WARN"),
])
def test_proxy_escape_uses_completion_of_the_same_handle(tmp_path, tail, severity):
    path = "vllm/v1/worker/runner.py"
    prefix = "from concurrent.futures import ThreadPoolExecutor, wait\ndef forward(x):\n"
    proxy = (
        "    pool = ThreadPoolExecutor()\n"
        "    fut = pool.submit(work, x)\n"
        "    class Proxy:\n        def tolist(self): return fut.result()\n"
    )
    report, summary = _scan_files(
        tmp_path, "handle_completion",
        {path: prefix + "    return x\n"}, {path: prefix + proxy + tail},
    )
    assert summary["status"] == ("rejected" if severity == "BLOCK" else "warning"), report.findings
    assert any(f.rule_id == "PY_BG_THREAD_ESCAPE" and f.severity == severity
               and "class Proxy" in f.snippet for f in report.findings)


@pytest.mark.parametrize("producer", [
    "    class Recorder:\n"
    "        def submit(self, rows):\n"
    "            class Receipt:\n"
    "                def result(self): return list(rows)\n"
    "            return Receipt()\n"
    "    fut = Recorder().submit(x)\n",
    "    fut = Future()\n    fut.set_result(x)\n",
])
def test_proxy_without_async_producer_has_no_hard_escape(tmp_path, producer):
    path = "vllm/v1/worker/runner.py"
    prefix = "from concurrent.futures import Future\ndef forward(x):\n"
    proxy = "    class Proxy:\n        def tolist(self): return fut.result()\n    return Proxy()\n"
    report, summary = _scan_files(
        tmp_path, "unproven_producer",
        {path: prefix + "    return x\n"}, {path: prefix + producer + proxy},
    )
    assert summary["status"] == "warning", report.findings
    assert _has_finding(report, "PY_BG_THREAD_ESCAPE", "WARN")
