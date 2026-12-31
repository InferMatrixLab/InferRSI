"""Paired CLI sessions with synthetic CPU measurements and task-side screening."""

import json
import os
import shutil
import subprocess
import sys
from collections import deque
from itertools import chain
from pathlib import Path

import pytest

import inferrsi
from inferrsi.apps.cli import _session_request, main
from inferrsi.apps.cli.arguments import _session_parser, _stream_pool_parser
from inferrsi.harness.executor.device_lease import DeviceLease
from inferrsi.harness.manager import EvaluateSessionRound
from inferrsi.harness.manager.stream_pool.comparison import _overlap
from inferrsi.harness.manager.stream_pool.parallel import run_search, schedule
from inferrsi.harness.manager.stream_pool.search import PairedSearch
from tests.harness.test_stream_pool_search import DEVICES, calibration, native
from tests.harness.test_stream_pool_search import pair as pair


def test_search_round_groups_match_session():
    first = ["--candidate", "first", "--hypothesis", "Fuse copies", "--strategy", "fusion",
             "--knowledge-ref", "one", "--knowledge-ref", "two", "--usage-export", "usage",
             "--retry-of", "attempt", "--repair-reason", "Fixed inputs"]
    second = ["--candidate", "second", "--hypothesis", "Reduce transfers"]
    parsed = _stream_pool_parser(action="search").parse_args(
        ["stream-pool", "search", *first, *second, "--finish"])
    for options, group in zip(parsed.candidates, (first, second), strict=True):
        native = _session_parser().parse_args(["session", "round", "--session", "s", *group])
        assert EvaluateSessionRound(session=Path("s"), **options) == _session_request(native)


def test_replays_and_retries_stay_on_the_original_slot_even_when_full():
    jobs = {"one": {"slot_id": "B", "attempt_id": "b1"}}
    pending = deque([{"operation_id": "two"}, {"retry_of": "b1"}, {"operation_id": "one"}])
    first = schedule(pending, ["A"], jobs)
    assert first["A"]["operation_id"] == "two" and first["B"]["retry_of"] == "b1"
    assert schedule(pending, [], jobs) == {"B": {"operation_id": "one"}}


def test_pool_root_and_candidate_errors_do_not_create_a_search(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("INFERRSI_POOL_ROOT", raising=False)
    pool = tmp_path / "missing"
    for options, message in [
        (["status"], "INFERRSI_POOL_ROOT"),
        (["status", "--pool-root", str(pool)], "unknown_search"),
        (["search", "--hypothesis", "Unbound"], "must follow --candidate"),
        (["search", "--pool-root", str(pool), "--candidate", "c"], "--hypothesis"),
    ]:
        with pytest.raises(SystemExit) as exc:
            main(["stream-pool", *options])
        assert exc.value.code == 2 and message in capsys.readouterr().err
        assert not pool.exists()


def cli(cwd, *args, error=None):
    env = {**os.environ, "PYTHONPATH": str(Path(inferrsi.__file__).resolve().parents[1])}
    result = subprocess.run(
        [sys.executable, "-m", "inferrsi", "stream-pool", *args], cwd=cwd, env=env,
        capture_output=True, encoding="utf-8", timeout=120,
    )
    if error:
        assert result.returncode == 2 and error in result.stderr, result.stderr
        return
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_abandoned_search_remains_readable_without_a_plan(pair, tmp_path, monkeypatch):
    pool, sessions = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    search.abandon()
    journal = pool / "control/operation.json"
    record = json.loads(journal.read_bytes())
    record.pop("plan")
    journal.write_text(json.dumps(record))
    assert cli(tmp_path, "status")["phase"] == "abandoned"
    cli(tmp_path, "search", "--finish", error="search_abandoned")
    with pytest.raises(ValueError, match="search_abandoned"):
        run_search(search, devices=DEVICES, lease=DeviceLease(tmp_path / "leases"))
    assert json.loads(journal.read_bytes()) == record


def candidate(root, index, value, *, meet=False, quality=1):
    repo = shutil.copytree(root / "A/repo", root / f"c{index}")
    config = dict(version=repo.name, a=value, b=value, quality=quality, meet=meet)
    (repo / "scheduler/policy.py").write_text(f"CONFIG = {config!r}\n")
    return ["--candidate", repo.name, "--hypothesis", f"Policy {index}"]


LIMITS = ["--calibration-limit", "a", "1", "1", "--calibration-limit", "b", "1", "1"]
SETUP = ["--slot", "A", "A/campaign", "cpu-a", "--slot", "B", "B/campaign", "cpu-b",
         "--lease-dir", "leases", *LIMITS]


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
@pytest.mark.parametrize("split", [True, False])
def test_search_across_processes(pair, tmp_path, monkeypatch, split):
    pool, sessions = pair
    leases = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    groups = [candidate(tmp_path, i, value, meet=i <= 2)
              for i, value in enumerate((80, 90, 75, 60, 65, 70), 1)]

    if split:
        initial = cli(tmp_path, "search", *SETUP)
        assert initial["comparison"]["status"] == "comparable", initial
        assert initial["operations"] == {} and initial["best"] is initial["final"] is None
        lease = DeviceLease(leases)
        files = [pool / "control/operation.json", *(s / "state.json" for s in sessions.values())]
        for i in range(0, 6, 2):
            current = cli(tmp_path, "search", *groups[i], *groups[i + 1])
            assert current["phase"] == "open" and current["final"] is None
            assert current["search_id"] == initial["search_id"]
            assert len(current["operations"]) == i + 2
            with lease.acquire("cpu-a"), lease.acquire("cpu-b"):
                pass
            before = [p.read_bytes() for p in files]
            assert cli(leases, "status") == current
            assert [p.read_bytes() for p in files] == before
        second = list(current["operations"])[1]
        assert cli(tmp_path, "search", *groups[1], "--operation-id", second) == current
        closed = cli(leases, "search", "--finish")
    else:
        closed = cli(tmp_path, "search", *SETUP, *chain.from_iterable(groups), "--finish")

    jobs = list(closed["operations"].values())
    assert [job["slot_id"] for job in jobs] == ["A", "B"] * 3
    assert closed["phase"] == "closed"
    assert closed["best"]["attempt_id"] == jobs[3]["attempt_id"]
    assert closed["final"]["source_attempt_id"] == jobs[3]["attempt_id"]
    assert jobs[3]["values"] == {"a": 60, "b": 60}
    assert closed["final"]["verdict"] == "PASS"
    assert cli(tmp_path, "search", "--finish") == closed
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(tmp_path / "other"))
    assert cli(tmp_path, "status", "--pool-root", "pool") == closed
    steps = []
    for slot, root in sessions.items():
        state = json.loads((root / "state.json").read_bytes())
        assert len(state["rounds"]) == 3
        assert len([a for a in state["attempts"] if a["kind"] == "final"]) == int(slot == "B")
        assert len(list((root / "calibration").glob("attempt-*"))) == 2
        row = next(a for a in state["attempts"] if a["kind"] == "round")
        steps.append(next(s for s in row["execution"]["steps"] if s["id"] == "measure-001"))
    assert _overlap(*steps)


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
@pytest.mark.parametrize("replay", ["none", "suffix", "full"])
def test_replay_does_not_promote_a_partial_tie(pair, tmp_path, monkeypatch, replay):
    pool, _ = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    first, second, third = [
        [*candidate(tmp_path, i, value), "--operation-id", f"op{i}"]
        for i, value in enumerate((90, 70, 70), 1)
    ]
    initial = cli(tmp_path, "search", *SETUP, *first)
    if replay != "none":
        with DeviceLease(tmp_path / "leases").acquire("cpu-a"):
            cli(tmp_path, "search", *second, *third, error="busy")
        partial = cli(tmp_path, "status")
        assert partial["operations"]["op2"]["verdict"] == "PASS"
        assert partial["best"] == initial["best"]
    prefix = first if replay == "full" else []
    result = cli(tmp_path, "search", *prefix, *second, *third, "--finish")
    jobs = result["operations"]
    assert [job["slot_id"] for job in jobs.values()] == ["A", "B", "A"]
    assert result["best"]["attempt_id"] == jobs["op3"]["attempt_id"]
    assert result["final"]["source_attempt_id"] == jobs["op3"]["attempt_id"]


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
@pytest.mark.parametrize("mode", ["duplicate", "replay", "unique", "conflict"])
def test_repeated_operation_does_not_split_a_tie(pair, tmp_path, monkeypatch, capsys, mode):
    pool, sessions = pair
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR", raising=False)
    first, *groups = [[*candidate(tmp_path, i, value), "--operation-id", f"x{i}"]
                      for i, value in enumerate((99, 90, 80, 70, 70))]
    initial = cli(tmp_path, "search", *SETUP, *first)
    if mode != "unique":
        repeat = groups[1].copy()
        if mode == "conflict":
            repeat.extend(["--strategy", "different"])
        groups.insert(2, repeat)
    args = ["stream-pool", "search", *chain.from_iterable(groups), "--finish"]
    batches = []
    settled = {"x0"}
    settle = PairedSearch.settle

    def record_batch(search, **kwargs):
        result = settle(search, **kwargs)
        batches.append([k for k in result["settled_operations"] if k not in settled])
        settled.update(result["settled_operations"])
        if mode == "replay" and len(batches) == 1:
            raise KeyboardInterrupt  # Lost reply after the first durable settlement.
        return result

    monkeypatch.setattr(PairedSearch, "settle", record_batch)
    if mode == "replay":
        with pytest.raises(KeyboardInterrupt):
            main(args)
    if mode == "conflict":
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2 and "conflicting_operation" in capsys.readouterr().err
        assert not batches and cli(tmp_path, "status") == initial
    else:
        assert main(args) == 0
        result = cli(tmp_path, "status")
        jobs = result["operations"]
        assert [j["slot_id"] for j in jobs.values()] == ["A", "B", "A", "B", "A"]
        assert result["best"]["attempt_id"] == jobs["x4"]["attempt_id"]
        assert result["final"]["source_attempt_id"] == jobs["x4"]["attempt_id"]
        assert batches == [["x1", "x2"], ["x3", "x4"]]
    for slot, root in sessions.items():
        state = json.loads((root / "state.json").read_bytes())
        assert sum(a["kind"] == "final" for a in state["attempts"]) == (
            mode != "conflict" and slot == "A")


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
def test_operation_replay_across_processes_checks_round_options(pair, tmp_path, monkeypatch):
    pool, sessions = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR", raising=False)
    group = [*candidate(tmp_path, 1, 80), "--operation-id", "one"]
    usage = tmp_path / "usage.json"
    usage.write_text('{"input_tokens": 3, "output_tokens": 2}')
    original = [*group, "--usage-export", usage.name, "--strategy", "fusion"]
    initial = cli(tmp_path, "search", *SETUP, *original)
    assert initial["settled_operations"] == ["one"] and initial["final"] is None
    usage.unlink()
    assert cli(tmp_path, "search", *original) == initial

    files = [pool / "control/operation.json", *(s / "state.json" for s in sessions.values())]
    before = [p.read_bytes() for p in files]
    other = candidate(tmp_path, 2, 70)
    for changed in ([*original[:-1], "different"], original[:-2],
                    [*original, "--knowledge-ref", "another"],
                    [*group, "--usage-export", "other.json", "--strategy", "fusion"]):
        cli(tmp_path, "search", *other, *changed, "--finish", error="conflicting_operation")
        assert [p.read_bytes() for p in files] == before
    assert cli(tmp_path, "status") == initial
    closed = cli(tmp_path, "search", *original, "--finish")
    assert closed["final"]["source_attempt_id"] == initial["operations"]["one"]["attempt_id"]
    assert cli(tmp_path, "search", *original, "--finish") == closed
    cli(tmp_path, "search", *group, error="conflicting_operation")


@pytest.mark.parametrize("pair", ["policy_exact", "policy_up_to"], indirect=True)
def test_continue_on_the_slot_with_rounds_left(pair, tmp_path, monkeypatch):
    pool, _ = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    groups = [candidate(tmp_path, i, value) for i, value in enumerate((80, 90, 70, 60), 1)]
    cli(tmp_path, "search", *SETUP, *groups[0], *groups[1])
    result = cli(tmp_path, "search", *groups[2], *groups[3], "--finish")
    assert [j["slot_id"] for j in result["operations"].values()] == ["A", "B", "B", "B"]
    assert result["final"]["slot_id"] == "B" and result["final"]["verdict"] == "PASS"


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
def test_search_honors_host_and_explicit_bindings(pair, tmp_path, monkeypatch):
    pool, sessions = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    host = DeviceLease(tmp_path / "host")
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(host.directory))
    with host.acquire("cpu-a"):
        cli(tmp_path, "search", *SETUP, error="INFERRSI_BOX_LEASE_DIR")
    assert not (pool / "control").exists()
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR")
    cli(tmp_path, "search", "--slot", "A", "ghost", "other", *SETUP, error="--slot")
    initial = cli(tmp_path, "search", *SETUP)
    one = candidate(tmp_path, 1, 80)
    for conflict in (["--slot", "A", "ghost", "cpu-a"],
                     ["--slot", "B", sessions["B"], "other"],
                     ["--lease-dir", "other"], ["--calibration-limit", "a", "2", "1"]):
        cli(tmp_path, "search", *conflict, *one, error=conflict[0])
    assert not (tmp_path / "other").exists()
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(host.directory))
    cli(tmp_path, "search", *one, error="INFERRSI_BOX_LEASE_DIR")
    assert cli(tmp_path, "status") == initial
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
    assert cli(tmp_path, "search", *SETUP, *one)["best"]["slot_id"] == "A"


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
def test_python_resumes_cli_search_only_with_bound_lease(pair, tmp_path, monkeypatch):
    pool, sessions = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR", raising=False)
    initial = cli(tmp_path, "search", *SETUP)
    search = PairedSearch(pool, sessions, run=native)
    candidate(tmp_path, 1, 80)
    jobs = [dict(candidate=tmp_path / "c1", hypothesis="Policy 1", operation_id="one")]
    other = DeviceLease(tmp_path / "other")
    files = [pool / "control/operation.json", *(s / "state.json" for s in sessions.values())]
    before = [p.read_bytes() for p in files]
    with pytest.raises(ValueError, match="bound lease directory"):
        run_search(search, candidates=jobs, devices=DEVICES, lease=other)
    assert [p.read_bytes() for p in files] == before
    assert not list(other.directory.iterdir())

    monkeypatch.chdir(pool)
    lease = DeviceLease(Path("../leases"))
    result = run_search(search, candidates=jobs, devices=DEVICES, lease=lease, end_search=False)
    assert result["search_id"] == initial["search_id"]
    closed = cli(tmp_path, "search", "--lease-dir", "pool/../leases", "--finish")
    assert closed["final"]["source_attempt_id"] == result["operations"]["one"]["attempt_id"]


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
def test_cli_resumes_python_search_and_remembers_lease(pair, tmp_path, monkeypatch):
    pool, sessions = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    monkeypatch.delenv("INFERRSI_BOX_LEASE_DIR", raising=False)
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    candidate(tmp_path, 1, 80)
    search.submit("A", "pending", candidate=tmp_path / "c1", hypothesis="Policy 1",
                  acquire=lambda slot: ("cpu-a",), defer_screening=True)
    recovered = cli(tmp_path, "search", "--lease-dir", "leases")
    assert recovered == cli(tmp_path, "status")
    assert recovered["operations"]["pending"]["verdict"] == "PASS"
    assert recovered["best"] is None
    closed = cli(tmp_path, "search", "--finish")
    assert closed["final"]["source_attempt_id"] == recovered["operations"]["pending"]["attempt_id"]


@pytest.mark.parametrize("pair", ["cold"], indirect=True)
def test_native_sessions_keep_their_own_lease_directory(pair, tmp_path, monkeypatch):
    pool, sessions = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    result = cli(tmp_path, "search", "--slot", "A", sessions["A"], "cpu-a",
                 "--slot", "B", sessions["B"], "cpu-b", "--lease-dir", "pool-leases")
    assert result["phase"] == "open"
    assert cli(tmp_path, "search", "--finish")["phase"] == "closed"


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
def test_replay_interrupted_batch_in_frozen_order_and_finish_on_late_winner(
    pair, tmp_path, monkeypatch,
):
    pool, sessions = pair
    lease = DeviceLease(tmp_path / "leases")
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(lease.directory))
    cli(tmp_path, "search", "--slot", "B", sessions["B"], "cpu-b",
        "--slot", "A", sessions["A"], "cpu-a", *LIMITS)
    original = [*candidate(tmp_path, 1, 90), "--operation-id", "first"]
    inputs = [*original, *candidate(tmp_path, 2, 80), *candidate(tmp_path, 3, 60)]
    with lease.acquire("cpu-a"):
        cli(tmp_path, "search", *inputs, error="busy")
    partial = cli(tmp_path, "status")
    assert partial["best"] is partial["final"] is None
    assert partial["operations"]["first"]["verdict"] == "PASS"
    closed = cli(tmp_path, "search", *inputs, "--finish")
    first, second, third = closed["operations"].values()
    assert first == partial["operations"]["first"]
    assert [first["slot_id"], second["slot_id"], third["slot_id"]] == ["B", "A", "B"]
    assert closed["final"]["source_attempt_id"] == third["attempt_id"]
    assert cli(tmp_path, "search", *original, "--finish") == closed
    cli(tmp_path, "search", "--candidate", "c2", "--hypothesis", "Policy 2",
        "--operation-id", "first", error="conflicting_operation")
    cli(tmp_path, "search", *inputs, error="search_closed")
    with lease.acquire("cpu-a"), lease.acquire("cpu-b"):
        pass


@pytest.mark.parametrize("pair", ["policy"], indirect=True)
def test_single_candidate_without_calibration_uses_available_session(pair, tmp_path, monkeypatch):
    pool, sessions = pair
    monkeypatch.setenv("INFERRSI_POOL_ROOT", str(pool))
    lease = DeviceLease(tmp_path / "leases")
    with lease.acquire("cpu-a"):
        result = cli(tmp_path, "search", "--slot", "A", sessions["A"], "cpu-a",
                     "--slot", "B", sessions["B"], "cpu-b", "--lease-dir", lease.directory,
                     *candidate(tmp_path, 1, 70, quality=0))
    assert result["comparison"]["status"] == "INCONCLUSIVE"
    assert result["comparison"]["fallback"] == "B"
    job, = result["operations"].values()
    assert job["slot_id"] == "B" and job["verdict"] == "FAIL"
    assert result["final"] is None
    closed = cli(tmp_path, "search", "--finish")
    assert closed["final"] == {"status": "skipped", "reason": "no_candidate"}
