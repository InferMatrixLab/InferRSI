"""Offline checks for the opt-in host task. Synthetic contract data, not a hardware result."""

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.integrations.stream_pool import host
from inferrsi.harness.executor.stream_pool import observer
from inferrsi.harness.manager.stream_pool.admission import MissingEvidence
from inferrsi.harness.records.artifact_primitives import sha256
from workloads.stream_pool_cpu import replay, task

ROOT = Path(__file__).resolve().parents[2]
PROFILE = task.HERE / "profile.json"
SPEC = json.loads((task.HERE / "cases/scenarios.json").read_bytes())


def test_profile_and_actual_patch_are_bound_to_the_example():
    profile = task.load(PROFILE)
    entries = {row["id"]: row for row in task.scenarios("original", SPEC)}
    candidate = {row["id"]: row for row in task.scenarios("candidate", SPEC)}
    assert entries.keys() == candidate.keys()
    order = entries["order"]
    assert (order["slots"], order["policy"], order["first"]) == (1, "priority", "A")
    assert [len(r["prompt"]) for r in order["requests"].values()] == [33, 17]
    assert all((r["priority"], r["arrival_time"]) == (0, 1.0) for r in order["requests"].values())
    assert order | {"first": "B"} == candidate["order"]
    for key in ("priority", "arrival", "tie"):
        assert entries[key] == candidate[key]
        assert entries[key]["first"] == "A"
    for name in task.FAULTS:
        assert task.scenarios(name, SPEC) == [entries[name]]
        assert profile["edits"][name]["file"] != profile["edits"]["order"]["file"]


def test_profile_drift_or_incomplete_source_is_never_executed(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text("{}")
    with pytest.raises(MissingEvidence, match="profile"):
        task.load(path)
    profile = task.load(PROFILE)
    with pytest.raises(MissingEvidence, match="archive"):
        task.unpack(path, tmp_path, profile)
    target = tmp_path / profile["edits"]["order"]["file"]
    target.parent.mkdir(parents=True)
    target.write_bytes(b"class Request: pass\n")
    before = target.read_bytes()
    with pytest.raises(MissingEvidence, match="source"):
        task.edit_source(tmp_path, profile, "order")
    assert target.read_bytes() == before


def test_patch_requires_the_exact_method_and_results(tmp_path, monkeypatch):
    profile = task.load(PROFILE)
    edit = profile["edits"]["order"]
    target = tmp_path / edit["file"]
    target.parent.mkdir(parents=True)
    prefix = "\n" * (edit["after"] - 3)
    body = "class Request:\n    def __lt__(self, other):\n        pass\n        return False\n"
    target.write_text(prefix + body)
    profile["sources"][edit["file"]] = sha256(target)
    edit["result"] = "wrong"
    with pytest.raises(MissingEvidence, match="patched source"):
        task.edit_source(tmp_path, profile, "order")
    edit["result"] = sha256(target)
    target.write_text(prefix + body)
    task.edit_source(tmp_path, profile, "order")
    assert sha256(target) == edit["result"]
    target.write_text(prefix + body.replace("__lt__", "__gt__"))
    profile["sources"][edit["file"]] = sha256(target)
    with pytest.raises(MissingEvidence, match="comparison"):
        task.edit_source(tmp_path, profile, "order")
    monkeypatch.setattr(task, "HERE", tmp_path)
    (tmp_path / "patches").mkdir()
    (tmp_path / "patches/order.patch").write_bytes(b"unexpected")
    with pytest.raises(MissingEvidence, match="patch"):
        task.edit_source(tmp_path, profile, "order")


def test_entry_without_engine_inputs_returns_a_gap(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(task.HERE / "replay.py"), "--profile", str(PROFILE),
         "--inputs", str(tmp_path)], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True,
    )
    assert proc.returncode == 2, proc.stderr
    report = json.loads(proc.stdout)
    assert report["S2"] == "INCONCLUSIVE" and "runs" not in report
    assert not list(tmp_path.iterdir())


def test_control_imports_remain_optional():
    code = """
import sys
import inferrsi.apps.cli
assert not any('stream_pool' in m for m in sys.modules)
from inferrsi.apps.integrations.stream_pool import host
assert not {'vllm', 'torch', 'adapter'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT / "src")})


def test_frozen_inputs_exclude_answers_and_survive_checkout_changes(tmp_path, monkeypatch):
    checkout = tmp_path / "task"
    shutil.copytree(task.HERE, checkout)
    monkeypatch.setattr(task, "HERE", checkout)
    root = tmp_path / "frozen"
    profile = task.load(checkout / "profile.json", root)
    spec = json.loads((root / "scenarios.json").read_bytes())
    (checkout / "cases/scenarios.json").write_text("{}")
    (checkout / "adapter.py").write_text("changed")
    assert [p.name for p in (root / "model").iterdir()] == ["config.json"]
    assert sha256(root / "adapter.py") == profile["files"]["adapter.py"]
    assert task.scenarios("candidate", spec)[0]["requests"]["A"]["tokens"] == [81, 82]


@pytest.mark.parametrize("declared", [True, False])
def test_entrypoint_excludes_legacy_pool_before_control_creation(tmp_path, declared):
    legacy = tmp_path / "pool"
    pool = legacy / "nested"
    work, session = tmp_path / "work", tmp_path / "session"
    pool.mkdir(parents=True)
    session.mkdir()
    if not declared:
        (legacy / "control").mkdir()
        (legacy / "control/replay.json").write_text("unchanged")
    for tree in ("original", "candidate"):
        (work / tree).mkdir(parents=True)
        (work / tree / "edit.py").write_text(tree)
    with pytest.raises(ValueError, match="Overlapping"):
        host.prepare(pool, work, session, dict(candidate_id="one", source_revision="v",
                                               manifest_id="test"), "edit.py",
                     sha256(work / "original/edit.py"), sha256(work / "candidate/edit.py"),
                     fixture_roots=(legacy,) if declared else ())
    assert not list(pool.iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux host observation")
def test_lease_denial_is_an_independently_counted_socket_request():
    with tempfile.TemporaryDirectory(dir="/tmp") as path:
        with observer._DenyLease(Path(path)) as endpoint, socket.socket(socket.AF_UNIX) as client:
            client.settimeout(3)
            client.connect(path + "/request")
            client.sendall(b"acquire synthetic")
            assert client.recv(64) == b"denied"
        assert endpoint.requests == endpoint.denied == 1


@pytest.mark.skipif(sys.platform != "linux", reason="Linux host observation")
@pytest.mark.parametrize("incomplete", [True, False])
def test_failure_retains_audit_and_post_run_snapshot(tmp_path, monkeypatch, incomplete):
    session = tmp_path / "session"
    session.mkdir()

    def fail(args, timeout, converse, receipt):
        trace = Path(args[args.index("-o") + 1])
        trace.write_text('1 execve("/env/bin/python", ...) = 0\n'
                         + ('2 openat(AT_FDCWD</>, "session/file", O_WRONLY) = -1 EROFS\n'
                            if incomplete else '1 +++ exited with 1 +++\n'))
        (session / "new").mkdir()
        raise ValueError("Truncated channel")

    monkeypatch.setattr(observer, "_invoke", fail)
    with pytest.raises(observer.AuditFailure) as error:
        observer._run({}, session, 1, None)
    audit = error.value.audit
    assert audit["worker_error"] == "ValueError"
    assert audit["events"]["session_writes"] == int(incomplete)
    assert audit["complete"] is not incomplete
    assert not audit["unchanged"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux host observation")
def test_worker_deadline_records_termination():
    receipt = {}
    with pytest.raises(ValueError, match="termination"):
        observer._invoke([sys.executable, "-c", "import time; time.sleep(30)"],
                         0.2, None, receipt)
    assert receipt["timed_out"] and receipt["returncode"] < 0


@pytest.mark.parametrize("payload", [b'{"id":1,"id":2}\n', b"{}", b"null\n", b"x" * 65537])
def test_observation_channel_rejects_ambiguous_or_truncated_records(payload):
    with pytest.raises(ValueError):
        observer.Channel(SimpleNamespace(stdout=io.BytesIO(payload))).receive()


@pytest.mark.parametrize("path", ["/session/marker", "/lease/request", "/dev/dri/renderD128"])
def test_worker_tree_audit_rejects_even_failed_access(tmp_path, path):
    trace = tmp_path / "audit"
    trace.write_text('1 execve("/env/bin/python", ...) = 0\n'
                     f'2 openat(AT_FDCWD, "{path}", O_WRONLY) = -1 EROFS\n'
                     '1 +++ exited with 0 +++\n')
    with pytest.raises(ValueError, match="audit"):
        observer._audit(trace, None)


def test_controls_need_distinct_witnesses(tmp_path):
    trace = tmp_path / "audit"
    trace.write_text('1 execve("/env/bin/python", ...) = 0\n'
                     '2 connect(3, {sa_family=AF_UNIX, sun_path="/lease/request"}, 16) = 0\n'
                     '1 +++ exited with 0 +++\n')
    assert observer._audit(trace, "leases")[0]["leases"] == 1
    with pytest.raises(ValueError):
        observer._audit(trace, "session_writes")


@pytest.mark.parametrize("line,kind", [
    ('openat(AT_FDCWD</>, "session/marker", O_WRONLY)', "session_writes"),
    ('openat(4</tmp>, "../dev/accel", O_RDONLY)', "devices"),
    ('openat(AT_FDCWD</>, "lease/request", O_WRONLY)', "leases"),
    ('utimensat(AT_FDCWD</>, "session/marker", NULL, 0)', "session_writes"),
    ('fchmod(4</session/marker>, 0644)', "session_writes"),
    ('utimensat(4</session/marker>, NULL, NULL, 0)', "session_writes"),
])
def test_relative_metadata_and_failed_access_are_counted(tmp_path, line, kind):
    trace = tmp_path / "trace"
    trace.write_text('1 execve("/env/bin/python", ...) = 0\n'
                     f'2 {line} = -1 EROFS\n1 +++ exited with 0 +++\n')
    assert observer._audit(trace, kind)[0][kind] == 1
    with pytest.raises(ValueError):
        observer._audit(trace, None)


@pytest.mark.parametrize("suffix", [
    "", '2 openat(AT_FDCWD, "marker", O_WRONLY) = -1 EROFS\n1 +++ exited with 0 +++\n',
    '2 openat(AT_FDCWD</>, "session/marker", O_WRONLY <unfinished ...>\n1 +++ exited with 0 +++\n',
])
def test_ambiguous_or_truncated_trace_cannot_prove_isolation(tmp_path, suffix):
    trace = tmp_path / "trace"
    trace.write_text('1 execve("/env/bin/python", ...) = 0\n' + suffix)
    with pytest.raises(ValueError):
        observer._audit(trace, None)


def test_worker_trace_reassembles_interleaved_calls(tmp_path):
    trace = tmp_path / "trace"
    trace.write_text('1 execve("/env/bin/python", ...) = 0\n'
                     '2 openat(AT_FDCWD</>, "session/marker", O_WRONLY <unfinished ...>\n'
                     '1 openat(AT_FDCWD</>, "adapter.py", O_RDONLY) = 4</adapter.py>\n'
                     '2 <... openat resumed>) = -1 EROFS\n1 +++ exited with 0 +++\n')
    events, opened = observer._audit(trace, "session_writes")
    assert events["session_writes"] == 1 and opened == {"/adapter.py"}


def test_trace_requires_a_real_worker_and_successful_source_opens(tmp_path):
    trace = tmp_path / "audit"
    trace.write_text('1 openat(AT_FDCWD, "/adapter.py", O_RDONLY) = 3\n')
    with pytest.raises(ValueError, match="audit"):
        observer._audit(trace, None)
    trace.write_text('1 execve("/env/bin/python", ...) = 0\n'
                     '1 openat(AT_FDCWD, "/adapter.py", O_RDONLY) = 3\n'
                     '1 openat(AT_FDCWD, "/source/missing.py", O_RDONLY) = -1 ENOENT\n'
                     '1 +++ exited with 0 +++\n')
    assert observer._audit(trace, None)[1] == {"/adapter.py"}
    with trace.open("a") as stream:
        stream.write('2 openat(5</session>, "marker", O_TRUNC|O_RDONLY) = -1 EROFS\n')
    with pytest.raises(ValueError, match="audit"):
        observer._audit(trace, None)


def test_only_the_expected_negative_results_complete_the_suite():
    suites = {k: task.scenarios(k, SPEC) for k in ("original", "candidate")}
    runs = {}
    for name in ("original", "candidate"):
        cases = [dict(case=c["id"], verdict="PASS") for c in task.scenarios(name, SPEC)]
        cases[-1].update(verdict="INCONCLUSIVE", reason="trigger not exercised")
        runs[name] = {"observations": {"cases": cases}}
    for name, (reason, request, batch) in task.FAULTS.items():
        row = dict(case=name, verdict="FAIL", reason=reason, request=request, batch=batch)
        runs[name] = {"observations": {"cases": [row]}}
    assert replay.assess(runs, suites) == "PASS"
    row["reason"] = "unrelated error"
    assert replay.assess(runs, suites) == "INCONCLUSIVE"
    runs["original"]["observations"]["cases"][0]["verdict"] = "INCONCLUSIVE"
    cases[0]["verdict"] = "FAIL"
    del runs["cancel"]
    assert replay.assess(runs, suites) == "FAIL"
