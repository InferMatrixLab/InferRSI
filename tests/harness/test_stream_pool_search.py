"""CPU-only paired service searches with synthetic S2 and interference observations."""

import json
import math
import os
import shutil
import statistics
import subprocess
import time

import pytest

from inferrsi.harness import manager
from inferrsi.harness.manager import _service_controller
from inferrsi.harness.manager.stream_pool import comparison
from inferrsi.harness.manager.stream_pool import search as paired
from inferrsi.harness.manager.stream_pool.final_evidence import Conflict
from inferrsi.harness.manager.stream_pool.search import PairedSearch
from inferrsi.harness.records.stream_pool.observation import root_id
from inferrsi.knowledge.ranking_policy import managed_ranking_policy
from tests.fixtures.service_reuse import begin, settings
from tests.harness.test_screening_replay import (
    _install_device_probe_dispatch,
    _make_manifest,
    _make_service_campaign,
)
from tests.harness.test_stream_pool_settlement import _state, _store

DEVICES = {"A": "cpu-a", "B": "cpu-b"}


def calibration(sessions):
    def control(start):
        return {"revision": "control", "started_at": start, "ended_at": start + 2,
                "values": {"a": 90, "b": 90}}

    return {
        "devices": DEVICES, "baselines": sessions,
        "controls": {
            "serial": {"A": control(1), "B": control(3)},
            "parallel": {"A": control(5), "B": control(6)},
        },
        "limits": {k: {"bias": 1, "interference": 1} for k in ("a", "b")},
    }


@pytest.fixture
def pair(tmp_path, capsys, monkeypatch, request):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    first = _make_service_campaign(tmp_path, capsys, "A", multistage=True)
    mode = getattr(request, "param", None)
    asymmetric = mode in ("policy_exact", "policy_up_to")
    if asymmetric:
        first["start"].extend(["--round-mode", mode.removeprefix("policy_")])
        mode = "policy"
    if mode == "policy":
        repo = first["repo"]
        (repo / "scheduler").mkdir()
        shutil.copyfile(repo / "models/layer.py", repo / "scheduler/policy.py")
        (repo / "engine.py").write_text("from scheduler.policy import CONFIG\n")
        subprocess.run(["git", "add", "engine.py", "scheduler"], cwd=repo, check=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "commit.gpgsign=false",
                        "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Add policy"],
                       cwd=repo, check=True)
        first["start"].extend(["--include", "scheduler"])
        script = repo.parent / "protocol/protocol.py"
        script.write_text(script.read_text().replace(
            "def write(path, data):",
            "def write(path, data):\n"
            "    if phase == 'quality': data['screening_checks'] = {'L0_offline_sim': True}",
        ))
    config = json.loads(first["config"].read_bytes())
    config["conditions"]["model"] = "qwen2"
    first["config"].write_text(json.dumps(config))
    manifest = _make_manifest(tmp_path)
    manifest.with_name("inputs.json").write_text(json.dumps({
        "model": "qwen2", "schema_version": 1, "graph_required": False,
        "entries": {"L1_B": "models/layer.py"},
    }))
    first["start"].extend(["--l1-probe-manifest", str(manifest)])
    # Both campaigns start from exactly the same Git commit.
    shutil.copytree(tmp_path / "A", tmp_path / "B")

    def other(path):
        return str(path).replace(str(tmp_path / "A"), str(tmp_path / "B"))

    second = {**first, "root": tmp_path / "B/campaign", "repo": tmp_path / "B/repo",
              "config": tmp_path / "B/evaluation.json", "start": list(map(other, first["start"]))}
    if asymmetric:
        for campaign, limit in ((first, "1"), (second, "3")):
            start = campaign["start"]
            start[start.index("--rounds") + 1] = limit
    if mode in ("parallel", "policy"):
        monkeypatch.setenv("INFERRSI_TEST_PAIR", str(tmp_path))
    if mode == "cold":
        monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(tmp_path / "leases"))
        for slot, campaign in zip(DEVICES, (first, second), strict=True):
            path = campaign["config"]
            config = json.loads(path.read_text())
            config.update(cold_device_lease=DEVICES[slot], box_zygote={"enabled": False},
                          box_resident={"enabled": False})
            path.write_text(json.dumps(config))
    if mode == "scorer":
        script = tmp_path / "B/protocol/protocol.py"
        script.write_text(script.read_text().replace(
            'quality=config.get("quality", 1)', 'quality=config.get("score", 1)',
        ))
    if mode == "exact":
        for campaign in (first, second):
            campaign["start"].extend(["--round-mode", "exact"])
    if mode in ("service", "ready", "measure"):
        config = json.loads(second["config"].read_text())
        config["commands"][mode].append("--backend=other")
        second["config"].write_text(json.dumps(config))
        for campaign in (first, second):
            script = campaign["repo"].parent / "protocol/protocol.py"
            script.write_text(script.read_text().replace("sys.argv[1:]", "sys.argv[1:5]"))
    if mode in ("biased", "retry"):
        script = tmp_path / "A/protocol/protocol.py"
        change = (
            'if config["version"] == "trial1" and "B" in attempt.parts:\n'
            '    config.update(a=70, b=70)\n'
            if mode == "biased" else
            'if config["version"] == "trial1" and attempt.parent.name == "round-01":\n'
            '    config["missing_metric"] = len(list(attempt.parent.glob("attempt-*"))) == 1\n'
        )
        script.write_text(script.read_text().replace("def write(", change + "def write("))
        shutil.copyfile(script, tmp_path / "B/protocol/protocol.py")
    if mode == "noise":
        for campaign in (first, second):
            script = campaign["repo"].parent / "protocol/protocol.py"
            script.write_text(script.read_text().replace(
                "def write(path, data):",
                'if config["version"] == "baseline":\n'
                '    config.update(a=101 if attempt.name == "a2" else 99,\n'
                '                  b=101 if attempt.name == "a2" else 99)\n'
                'def write(path, data):',
            ))
    begin(first)
    begin(second)
    if mode != "policy":
        _install_device_probe_dispatch(monkeypatch, {
            "stage": "S2", "status": "completed", "device_executed": True, "host": "passed",
            "executed_probes": ["L1_B"], "probe_results": {"L1_B": {"status": "passed"}},
        })
    pool = tmp_path / "pool"
    pool.mkdir()
    return pool, {"A": first["root"], "B": second["root"]}


def request_for(search, slot, number, latency, *, meet=False, quality=1):
    repo = search.sessions[slot].parent / "repo"
    config = {"version": f"trial{number}", "a": latency, "b": latency, "quality": quality}
    if meet:
        config["meet"] = True
    (repo / "models/layer.py").write_text(f"CONFIG = {config!r}\n")
    return {"operation_id": f"{slot}-{number}", "candidate": repo,
            "hypothesis": f"Trial {number} in {slot}"}


def submit(search, slot, number, latency, *, quality=1):
    return search.submit(slot, **request_for(search, slot, number, latency, quality=quality))


def native(request):
    return manager.run_session(request, ranking_policy_for=managed_ranking_policy,
                               assess_packaged=None)


def test_session_aliases_stay_bound_to_the_original_directories(pair, monkeypatch):
    pool, sessions = pair
    alias = pool.parent / "slot-a"
    alias.symlink_to(sessions["A"], target_is_directory=True)
    monkeypatch.chdir(pool.parent)
    paths = {"A": alias.relative_to(pool.parent), "B": sessions["B"].relative_to(pool.parent)}
    search = PairedSearch(pool, paths, run=native)
    plan = search.start(devices=DEVICES, calibration=calibration(paths))["plan"]
    assert plan["status"] == "comparable"
    monkeypatch.chdir(pool)
    job = submit(search, "A", 1, 70)
    search.settle(end_search=True)
    assert search.finalize("A")["source_attempt_id"] == job["attempt_id"]


def test_reopen_checks_lease_before_changing_comparison(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    leases = pool.parent / "leases"
    search.start(devices=DEVICES, calibration=calibration(sessions), lease_dir=leases)
    journal = pool / "control/operation.json"
    lock = journal.with_suffix(".lock")
    lock.unlink()
    before = journal.read_bytes()
    with pytest.raises(Conflict, match="bound lease directory"):
        search.start(devices={**DEVICES, "A": "other"}, lease_dir=pool.parent / "other")
    assert not lock.exists()
    assert journal.read_bytes() == before
    resumed = search.start(devices=DEVICES, lease_dir=pool / "../leases")
    assert resumed["lease_dir"] == str(leases.resolve())


@pytest.mark.parametrize("interrupt", [False, True])
def test_abandon_unused_search_releases_only_its_own_sessions(pair, monkeypatch, interrupt):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    if interrupt:
        write = _service_controller.durable_write_json

        def stop_after_first_session(path, state):
            if path.parent == sessions["B"]:
                raise OSError("interrupted bind")
            write(path, state)

        with monkeypatch.context() as patch, pytest.raises(OSError, match="interrupted bind"):
            patch.setattr(_service_controller, "durable_write_json", stop_after_first_session)
            search.start(devices=DEVICES)
    else:
        search.start(devices=DEVICES)
    reopened = PairedSearch(pool, sessions, run=native)
    reopened.abandon()
    with pytest.raises(Conflict, match="search_abandoned"):
        reopened.start(devices=DEVICES)
    assert all("service_controller" not in manager.observe_service_records(s)[1]
               for s in sessions.values())
    other = pool.with_name("other")
    other.mkdir()
    replacement = PairedSearch(other, sessions, run=native)
    current = replacement.start(devices=DEVICES)
    with pytest.raises(ValueError, match="controller_active"):
        manager.unbind_service_sessions(sessions.values(), current["search_id"],
                                        other / "control/operation.json")
    reopened.abandon()
    submit(replacement, "A", 1, 70)
    with pytest.raises(Conflict, match="search_already_started"):
        replacement.abandon()
    with pytest.raises(ValueError, match="controller"):
        native(manager.FinalizeSession(session=sessions["A"], reason="Outside the search"))


def test_unused_sessions_can_be_released_after_losing_the_journal(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    current = search.start(devices=DEVICES)
    journal = pool / "control/operation.json"
    journal.unlink()
    manager.unbind_service_sessions(sessions.values(), current["search_id"], journal)
    assert all("service_controller" not in manager.observe_service_records(s)[1]
               for s in sessions.values())
    replacement = search.start(devices=DEVICES)
    submit(search, "A", 1, 70)
    journal.unlink()
    with pytest.raises(ValueError, match="search_already_started"):
        manager.unbind_service_sessions(sessions.values(), replacement["search_id"], journal)


def test_missing_local_best_blocks_selection_and_final_without_consuming_it(pair, monkeypatch):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "A", 1, 70)
    collect = paired.collect_settlement
    with monkeypatch.context() as patch:
        patch.setattr(paired, "collect_settlement", lambda root: {**collect(root), "best": None})
        with pytest.raises(Conflict, match="target_changed"):
            search.settle()
    search.settle(end_search=True)
    status = search._status
    with monkeypatch.context() as patch:
        patch.setattr(search, "_status", lambda slot: {**status(slot), "best": None})
        with pytest.raises(Conflict, match="final_blocked"):
            search.finalize("A")
    assert search.settle()["final"] is None
    assert search.finalize("A")["verdict"] == "PASS"


def test_only_original_winner_can_finalize_after_all_rounds(pair):
    pool, sessions = pair
    calls = []

    def run(request):
        calls.append(request)
        result = native(request)
        if isinstance(request, manager.FinalizeSession):
            raise TimeoutError("lost final reply")
        return result

    search = PairedSearch(pool, sessions, run=run)
    start = search.start(devices=DEVICES, calibration=calibration(sessions))
    assert start["plan"]["status"] == "comparable", start["plan"]
    other = pool.with_name("other")
    other.mkdir()
    alternate = PairedSearch(other, dict(reversed(sessions.items())), run=run)
    with pytest.raises(ValueError, match="search_already_started"):
        alternate.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "B", 1, 90)
    a = submit(search, "A", 1, 80)
    assert submit(search, "A", 1, 80) == a
    assert search.settle()["best"]["slot_id"] == "A"
    with pytest.raises(ValueError, match="search_not_drained"):
        search.finalize("A")
    submit(search, "A", 2, 75)
    winner = submit(search, "B", 2, 60)
    assert search.settle()["best"]["attempt_id"] == winner["attempt_id"]
    submit(search, "A", 3, 65)
    submit(search, "B", 3, 70)
    closed = search.settle(end_search=True)
    assert closed["best"]["attempt_id"] == winner["attempt_id"]
    assert closed["best"]["gains"] == {"a": 40, "b": 40}
    assert {job["search_id"] for job in closed["operations"].values()} == {start["search_id"]}
    assert closed["final"] is None
    assert not any(isinstance(call, manager.FinalizeSession) for call in calls)
    with pytest.raises(ValueError, match="controller"):
        native(manager.FinalizeSession(session=sessions["A"], reason="Bypass the search"))
    with pytest.raises(ValueError, match="controller"):
        native(manager.FinalizeSession(session=sessions["A"], reason="Reuse a round ID",
                                       dispatch_id=a["dispatch_id"]))
    with pytest.raises(ValueError, match="not_search_winner"):
        search.finalize("A")
    with pytest.raises(TimeoutError):
        search.finalize("B")
    reopened = PairedSearch(pool, sessions, run=run)
    with pytest.raises(ValueError, match="not_search_winner"):
        reopened.finalize("A")
    final = reopened.finalize("B")
    with pytest.raises(ValueError, match="controller"):
        native(manager.FinalizeSession(session=sessions["A"], reason="Retry outside the search"))
    assert final["verdict"] == "PASS"
    assert final["source_attempt_id"] == winner["attempt_id"]
    assert final["revision"] == winner["revision"]
    assert [c.session for c in calls if isinstance(c, manager.FinalizeSession)] == [sessions["B"]]
    assert sum(isinstance(c, manager.EvaluateSessionRound) for c in calls) == 6


def test_drain_includes_last_attempt_and_recovers_missing_round_reply(pair):
    pool, sessions = pair
    calls = []

    delayed = True

    def run(request):
        nonlocal delayed
        calls.append(request)
        if (delayed and isinstance(request, manager.WaitSession)
                and request.session == sessions["B"]):
            delayed = False
            return {"timed_out": True}
        result = native(request)
        if isinstance(request, manager.EvaluateSessionRound) and request.session == sessions["B"]:
            raise TimeoutError("lost round reply")
        return result

    search = PairedSearch(pool, sessions, run=run)
    plan = search.start(devices=DEVICES, calibration=calibration(sessions))["plan"]
    assert search.start(devices=DEVICES)["plan"] == plan
    submit(search, "A", 1, 80)
    assert search.settle()["best"]["slot_id"] == "A"
    with pytest.raises(TimeoutError):
        submit(search, "B", 1, 65)
    with pytest.raises(ValueError, match="round_pending"):
        search.settle(end_search=True)
    with pytest.raises(ValueError, match="search_closed"):
        submit(search, "A", 2, 60)
    with pytest.raises(ValueError, match="search_not_drained"):
        search.finalize("A")
    closed = search.settle()
    assert closed["best"]["slot_id"] == "B"
    assert search.finalize("B")["revision"] == closed["best"]["revision"]
    assert sum(isinstance(c, manager.EvaluateSessionRound) for c in calls) == 2


def test_inconclusive_calibration_uses_one_slot_and_no_candidate_skips_final(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    start = search.start(devices=DEVICES)
    assert start["plan"]["status"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="single_slot_fallback"):
        submit(search, "B", 1, 60)
    with pytest.raises(ValueError, match="hypothesis missing"):
        search.submit("A", "invalid", candidate=sessions["A"].parent / "repo", hypothesis="")
    submit(search, "A", 1, 75, quality=0)
    (sessions["B"] / "campaign.json").rename(sessions["B"] / "unavailable")
    assert search.settle(end_search=True)["best"] is None
    assert search.finalize("A") == {"status": "skipped", "reason": "no_candidate"}
    assert not native(manager.SessionStatus(session=sessions["A"]))["final_attempts"]


def test_invalid_screening_evidence_only_removes_that_candidate(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "B", 1, 70)
    submit(search, "A", 1, 75)
    assert search.settle()["best"]["slot_id"] == "B"
    record = native(manager.SessionStatus(session=sessions["B"]))["latest_observation"]
    receipt = sessions["B"] / record["path"] / "execution/quality/result.json"
    receipt.unlink()
    assert search.settle(end_search=True)["best"]["slot_id"] == "A"
    other = native(manager.SessionStatus(session=sessions["A"]))["latest_observation"]
    (sessions["A"] / other["path"] / "execution/quality/result.json").unlink()
    with pytest.raises(ValueError, match="target_changed"):
        search.finalize("A")
    assert search.settle()["final"] is None


@pytest.mark.parametrize(("pair", "first", "settle_early"), [
    ("biased", "A", True), (None, "A", True), ("biased", "B", False),
], indirect=["pair"])
def test_first_valid_snapshot_owns_score_across_restart(pair, first, settle_early):
    pool, sessions = pair
    second = "B" if first == "A" else "A"
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    x = submit(search, first, 1, 80)
    y = submit(search, "A", 2, 75)
    if settle_early:
        assert search.settle()["best"]["attempt_id"] == y["attempt_id"]
    reopened = PairedSearch(pool, dict(reversed(sessions.items())), run=native)
    repo = sessions[first].parent / "repo"
    assert reopened.submit(first, f"{first}-1", candidate=repo,
                           hypothesis=x["hypothesis"])["attempt_id"] == x["attempt_id"]
    with pytest.raises(Conflict, match="conflicting_operation"):
        reopened.submit(second, f"{first}-1", candidate=repo, hypothesis=x["hypothesis"])
    with pytest.raises(ValueError, match="snapshot_already_measured"):
        submit(reopened, second, 1, 80)
    with pytest.raises(ValueError, match="snapshot_already_measured"):
        reopened.submit(second, "another", candidate=sessions[second].parent / "repo",
                        hypothesis="Same bytes under another name")
    closed = reopened.settle(end_search=True)
    jobs = closed["operations"]
    assert [job["verdict"] for job in jobs.values()] == ["PASS"] * 2
    expected = y if first == "A" else x
    assert closed["best"]["attempt_id"] == expected["attempt_id"]
    assert closed["best"]["values"]["a"] == (75 if first == "A" else 70)
    assert jobs[f"{first}-1"]["snapshot_id"] != jobs["A-2"]["snapshot_id"]
    assert len(list(sessions[second].glob("rounds/*/attempt-*"))) == (0 if first == "A" else 1)
    assert reopened.finalize(expected["slot_id"])["source_attempt_id"] == expected["attempt_id"]


@pytest.mark.parametrize("pair", [None, "biased"], indirect=True)
def test_measured_failure_cannot_be_rescored_after_settlement(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "A", 1, 105)
    winner = submit(search, "A", 2, 75)
    settled = search.settle()
    assert settled["operations"]["A-1"]["verdict"] == "FAIL"
    row = manager.observe_service_records(sessions["A"])[1]["attempts"][1]
    assert row["assessment"]["reason"] == "performance_gate_not_met"
    assert settled["operations"]["A-1"]["snapshot_id"] == row["snapshot_id"]
    assert settled["best"]["attempt_id"] == winner["attempt_id"]
    search = PairedSearch(pool, sessions, run=native)
    with pytest.raises(ValueError, match="snapshot_already_measured"):
        submit(search, "B", 1, 105)
    closed = search.settle(end_search=True)
    assert "B-1" not in closed["operations"] and not list(sessions["B"].glob("rounds/*/attempt-*"))
    assert closed["best"]["attempt_id"] == winner["attempt_id"]
    assert search.finalize("A")["source_attempt_id"] == winner["attempt_id"]


@pytest.mark.parametrize("pair", ["biased"], indirect=True)
def test_lost_first_reply_and_missing_evidence_do_not_unlock_a_rescore(pair):
    pool, sessions = pair

    def lose_reply(request):
        result = native(request)
        if isinstance(request, manager.EvaluateSessionRound):
            raise TimeoutError("lost submission")
        return result

    search = PairedSearch(pool, sessions, run=lose_reply)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    with pytest.raises(TimeoutError, match="lost submission"):
        submit(search, "A", 1, 80)
    search = PairedSearch(pool, sessions, run=native)
    with pytest.raises(Conflict, match="unresolved_submission"):
        submit(search, "B", 1, 80)
    assert search.settle()["best"]["slot_id"] == "A"
    row = native(manager.SessionStatus(session=sessions["A"]))["latest_observation"]
    (sessions["A"] / row["path"] / "execution/quality/result.json").unlink()
    with pytest.raises(ValueError, match="snapshot_already_measured"):
        submit(search, "B", 1, 80)
    closed = search.settle(end_search=True)
    assert "B-1" not in closed["operations"]
    assert closed["best"] is None and closed["final"]["reason"] == "no_candidate"


@pytest.mark.parametrize("latency", [70, 105])
def test_samples_without_aggregates_preserve_snapshot_but_cannot_win(pair, latency):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    job = submit(search, "A", 1, latency)
    state = _state(sessions["A"])
    del state["attempts"][-1]["execution"]["measurements"]["values"]
    _store(sessions["A"], state)
    closed = search.settle(end_search=True)
    row = closed["operations"]["A-1"]
    assert row["snapshot_id"] == job["snapshot_id"] and "values" not in row
    assert closed["best"] is None and closed["final"]["reason"] == "no_candidate"


@pytest.mark.parametrize("latency,later,blocked", [
    (70, None, True), (70, ("A", 3, 60), True),
    (70, ("B", 1, 78), False), (105, ("A", 3, 60), False),
])
def test_missing_aggregates_only_delay_a_dependent_winner(pair, latency, later, blocked):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "A", 1, 86)
    search.settle()
    best = submit(search, "A", 2, latency)
    if later:
        best = submit(search, *later)
    state = _state(sessions["A"])
    measurements = state["attempts"][2]["execution"]["measurements"]
    values = measurements.pop("values")
    _store(sessions["A"], state, index=2)

    if blocked:
        with pytest.raises(Conflict, match="final_blocked"):
            search.settle(end_search=True)
        search = PairedSearch(pool, sessions, run=native)
        assert search.start(devices=DEVICES)["phase"] == "draining"
        measurements["values"] = values
        _store(sessions["A"], state, index=2)
        closed = search.settle()
        assert closed["operations"]["A-2"]["values"] == values
    else:
        closed = search.settle(end_search=True)
    assert closed["best"]["attempt_id"] == best["attempt_id"]
    assert search.finalize(best["slot_id"])["source_attempt_id"] == best["attempt_id"]


def test_snapshot_binding_checks_retained_input_and_replay(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    x = submit(search, "A", 1, 80)
    row = native(manager.SessionStatus(session=sessions["A"]))["latest_observation"]
    retained = sessions["A"] / row["path"]
    receipt = json.loads((retained / "l1-accepted.json").read_text())
    assert x["snapshot_id"] == receipt["snapshot_id"]

    def replace_input(request):
        if isinstance(request, manager.EvaluateSessionRound):
            shutil.copyfile(retained / "candidate/models/layer.py",
                            request.candidate / "models/layer.py")
        return native(request)

    search.run = replace_input
    with pytest.raises(ValueError, match="snapshot_already_measured"):
        submit(search, "B", 2, 75)
    search.run = native
    y = submit(search, "B", 2, 75)
    assert search.settle()["best"]["attempt_id"] == y["attempt_id"]
    journal = pool / "control/operation.json"
    record = json.loads(journal.read_text())
    record["operations"]["B-2"]["snapshot_id"] = x["snapshot_id"]
    journal.write_text(json.dumps(record))
    with pytest.raises(Conflict, match="changed_snapshot"):
        search.settle(end_search=True)


@pytest.mark.parametrize("pair", ["retry"], indirect=True)
def test_inconclusive_attempt_does_not_lock_snapshot_before_native_retry(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    first = submit(search, "A", 1, 80)
    settled = search.settle()
    assert settled["best"] is None and settled["operations"]["A-1"]["verdict"] == "INCONCLUSIVE"
    retry = search.submit("A", "retry", candidate=sessions["A"].parent / "repo",
                          hypothesis=first["hypothesis"], retry_of=first["attempt_id"],
                          repair_reason="Recovered missing metric")
    assert search.settle(end_search=True)["best"]["attempt_id"] == retry["attempt_id"]
    assert search.finalize("A")["source_attempt_id"] == retry["attempt_id"]


@pytest.mark.parametrize("pair", ["retry"], indirect=True)
@pytest.mark.parametrize("both", [False, True])
def test_repaired_protocol_cannot_use_the_old_calibration(pair, both):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    start = search.start(devices=DEVICES, calibration=calibration(sessions))
    assert start["plan"]["status"] == "comparable"
    first = {"A": submit(search, "A", 1 if both else 2, 80), "B": submit(search, "B", 1, 70)}
    assert search.settle()["operations"]["B-1"]["verdict"] == "INCONCLUSIVE"
    for slot in (("A", "B") if both else ("B",)):
        repair = sessions[slot].parent / "protocol"
        (repair / "extra").touch()
        search.submit(slot, f"retry-{slot}", candidate=sessions[slot].parent / "repo",
                      hypothesis=first[slot]["hypothesis"], retry_of=first[slot]["attempt_id"],
                      repair_protocol=repair, repair_reason="Repair measurement inputs")
    closed = search.settle(end_search=True)
    assert closed["operations"]["retry-B"]["verdict"] == "PASS"
    assert closed["comparison"] == {
        "status": "INCONCLUSIVE", "reason": "protocol_changed", "fallback": "A",
    }
    winner = closed["operations"]["retry-A"] if both else first["A"]
    assert closed["best"]["attempt_id"] == winner["attempt_id"] and "gains" not in closed["best"]
    assert search.finalize("A")["source_attempt_id"] == winner["attempt_id"]


@pytest.mark.parametrize(("pair", "expected"), [
    (None, "comparable"), ("scorer", "INCONCLUSIVE"),
], indirect=["pair"])
def test_retained_scorer_controls_comparison_and_final(pair, expected):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    plan = search.start(devices=DEVICES, calibration=calibration(sessions))["plan"]
    assert plan["status"] == expected
    winner = submit(search, "A", 1, 80)
    if expected == "comparable":
        submit(search, "B", 1, 70, quality=0)
        assessment = manager.observe_service_records(sessions["B"])[1]["attempts"][-1]["assessment"]
        assert assessment["reason"] == "quality_gate_not_met"
    else:
        assert plan["reason"] == "incompatible_sessions" and plan["fallback"] == "A"
        with pytest.raises(Conflict, match="single_slot_fallback"):
            submit(search, "B", 1, 70, quality=0)
    best = search.settle(end_search=True)["best"]
    assert best["slot_id"] == "A" and best["attempt_id"] == winner["attempt_id"]
    assert ("gains" in best) == (expected == "comparable")
    assert search.finalize("A")["verdict"] == "PASS"


@pytest.mark.parametrize("fault", ["missing", "symbolic"])
def test_unverifiable_live_protocol_keeps_only_the_usable_slot(pair, fault):
    pool, sessions = pair
    script = sessions["A"] / "frozen/protocol/protocol.py"
    script.unlink()
    if fault == "symbolic":
        script.symlink_to(sessions["B"] / "frozen/protocol/protocol.py")
    search = PairedSearch(pool, sessions, run=native)
    plan = search.start(devices=DEVICES, calibration=calibration(sessions))["plan"]
    assert plan["status"] == "INCONCLUSIVE"
    submit(search, "B", 1, 80)
    closed = search.settle(end_search=True)
    assert closed["comparison"]["fallback"] == "B" and "gains" not in closed["best"]


def fresh_sessions(tmp_path, original):
    fresh = {s: tmp_path / f"fresh-{s}" for s in DEVICES}
    for path in fresh.values():
        shutil.copytree(original / "frozen/protocol", path / "frozen/protocol")
        (path / "state.json").write_text(json.dumps({"protocol_path": "frozen/protocol"}))
    return fresh


def test_reuse_requires_matching_calibration_domain_and_validity(pair, tmp_path):
    _, sessions = pair
    inputs = calibration(sessions)
    domains = {s: comparison.domain(manager.observe_service_records(path)[0])
               for s, path in sessions.items()}
    fresh = fresh_sessions(tmp_path, sessions["A"])

    def freeze():
        return comparison.freeze(fresh, domains, DEVICES, inputs)

    assert freeze()["reason"] == "expired_calibration"
    inputs["valid_until"] = time.time() + 60
    assert freeze()["status"] == "comparable"
    domains["A"]["conditions"]["workload"] = "changed"
    assert freeze()["reason"] == "incompatible_sessions"
    domains["B"]["conditions"]["workload"] = "changed"
    assert freeze()["reason"] == "incompatible_baseline"


@pytest.mark.parametrize("pair", ["service", "ready", "measure", "scorer"], indirect=True)
def test_protocol_mismatch_prevents_live_and_reused_comparison(pair, tmp_path):
    pool, sessions = pair
    inputs = {**calibration(sessions), "valid_until": time.time() + 60}
    fresh = fresh_sessions(tmp_path, sessions["A"])
    search = PairedSearch(pool, sessions, run=native)
    plan = search.start(devices=DEVICES, calibration=inputs)["plan"]
    assert plan["status"] == "INCONCLUSIVE" and plan["reason"] == "incompatible_sessions"
    with pytest.raises(Conflict, match="single_slot_fallback"):
        submit(search, "B", 1, 70)
    local = submit(search, "A", 1, 80)
    best = search.settle(end_search=True)["best"]
    assert best["attempt_id"] == local["attempt_id"] and "gains" not in best

    domain = comparison.domain(manager.observe_service_records(sessions["A"])[0])
    reused = comparison.freeze(fresh, dict.fromkeys(fresh, domain), DEVICES, inputs)
    assert reused["status"] == "INCONCLUSIVE" and reused["reason"] == "incompatible_baseline"
    assert reused["fallback"] == "A"


def test_reused_baselines_must_match_live_inputs_even_when_they_match_each_other(pair, tmp_path):
    _, sessions = pair
    fresh = fresh_sessions(tmp_path, sessions["A"])
    inputs = {**calibration(sessions), "valid_until": time.time() + 60}
    domain = comparison.domain(manager.observe_service_records(sessions["A"])[0])

    def freeze():
        return comparison.freeze(fresh, dict.fromkeys(fresh, domain), DEVICES, inputs)

    assert freeze()["status"] == "comparable"
    script = sessions["A"] / "frozen/protocol/protocol.py"
    moved = script.rename(tmp_path / "removed")
    assert freeze()["status"] == "INCONCLUSIVE"
    moved.rename(script)
    for path in fresh.values():
        (path / "frozen/protocol/data").mkdir()
        (path / "frozen/protocol/data/labels.bin").write_bytes(b"\x00\xff")
    assert freeze()["reason"] == "incompatible_baseline"


@pytest.fixture
def observed(tmp_path, monkeypatch):
    sessions = {s: tmp_path / s for s in DEVICES}
    for session in sessions.values():
        protocol = session / "frozen/protocol/data"
        protocol.mkdir(parents=True)
        (protocol / "labels.bin").write_bytes(b"\x00\xff")
        (session / "state.json").write_text(json.dumps({"protocol_path": "frozen/protocol"}))
    domain = settings()
    domain["objectives"][0]["direction"] = "maximize"

    def sample(slot, start, mean):
        return {"session_id": root_id(sessions[slot]), "attempt_id": f"baseline-{slot}",
                "started_at": start, "ended_at": start + 1,
                "measurements": {"values": {"a": mean, "b": 100},
                                 "samples": {"a": [mean - 1, mean + 1], "b": [100, 100]}}}

    samples = {"A": sample("A", -2, 99.5), "B": sample("B", -1, 100.5)}
    monkeypatch.setattr(comparison, "_baseline", lambda path, scope, protocol: samples[path.name])
    inputs = calibration(sessions)

    def freeze(devices=DEVICES):
        return comparison.freeze(sessions, dict.fromkeys(sessions, domain), devices, inputs)

    return freeze, inputs, samples


@pytest.mark.parametrize("change", ["bytes", "rename", "extra", "missing", "both_missing", "fifo"])
def test_complete_retained_protocol_required_for_ranking(observed, tmp_path, change):
    freeze, _, _ = observed
    assert freeze()["status"] == "comparable"
    labels = tmp_path / "B/frozen/protocol/data/labels.bin"
    if change == "bytes":
        labels.write_bytes(b"\x00\xfe")
    elif change == "rename":
        labels.rename(labels.with_name("other.bin"))
    elif change == "extra":
        labels.with_name("extra").touch()
    elif change in ("missing", "both_missing"):
        labels.unlink()
        if change == "both_missing":
            (tmp_path / "A/frozen/protocol/data/labels.bin").unlink()
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("Requires named pipes")
        os.mkfifo(labels.with_name("pipe"))
    plan = freeze()
    assert plan["status"] == "INCONCLUSIVE" and plan["fallback"] == "A"
    assert "reference" not in plan


def test_common_gain_incumbent_and_frozen_slot_order(observed):
    freeze, _, _ = observed
    plan = freeze()
    assert plan["reference"] == {"a": 100, "b": 100}
    assert plan["metrics"]["a"] == {
        "noise": {"A": 2, "B": 2}, "bias": 1, "interference": {"A": 0, "B": 0}, "tie": 2,
        "tie_native": "2",
    }

    def pick(a, b, incumbent=None, latency=100):
        # B arrives first. Local improvements from 110 and 100 would favor B at 120 vs 115.
        return comparison.choose(plan, {
            "B": [{"slot_id": "B", "attempt_id": str(b), "values": {"a": b, "b": 100}}],
            "A": [{"slot_id": "A", "attempt_id": str(a), "values": {"a": a, "b": latency}}],
        }, incumbent)

    assert pick(120, 115)["gains"]["a"] == 20
    incumbent = pick(110, 115)
    assert pick(117, 115, incumbent) == incumbent
    assert pick(117, 115)["slot_id"] == "A"
    assert pick(118, 115, incumbent)["slot_id"] == "A"
    assert pick(115, 115, latency=110)["slot_id"] == "B"
    assert pick(115, 115, latency=90)["gains"]["b"] == 10


@pytest.mark.parametrize(("means", "incumbent", "edge"), [
    ((100.5, 101.5), 117, 119),
    ((81, 81), 88, 90),
])
def test_noise_boundary_keeps_incumbent_on_common_scale(observed, means, incumbent, edge):
    freeze, _, samples = observed
    for sample, mean in zip(samples.values(), means, strict=True):
        measurements = sample["measurements"]
        measurements["values"]["a"] = mean
        measurements["samples"]["a"] = [mean - 1, mean + 1]
    plan = json.loads(json.dumps(freeze()))
    assert plan["status"] == "comparable"

    def pick(value, current=None):
        return comparison.choose(plan, {
            s: [{"slot_id": s, "attempt_id": str(a), "values": {"a": a, "b": 100}}]
            for s, a in (("A", value), ("B", incumbent))
        }, current)

    current = pick(incumbent - 7)
    assert current["slot_id"] == "B"
    assert [pick(a, current)["slot_id"] for a in (edge - 1, edge, edge + 1)] == ["B", "B", "A"]
    assert pick(math.nextafter(edge, math.inf), current)["slot_id"] == "A"


def test_decimal_latency_tie_preserves_priority_and_minimization(observed):
    freeze, _, samples = observed
    for sample in samples.values():
        sample["measurements"]["values"]["b"] = 90
        sample["measurements"]["samples"]["b"] = [89.9, 90.1]
    plan = json.loads(json.dumps(freeze()))
    incumbent = {"slot_id": "B", "attempt_id": "x", "values": {"a": 115, "b": 75.3}}

    def pick(latency, rate=117):
        other = {"slot_id": "A", "attempt_id": "y", "values": {"a": rate, "b": latency}}
        return comparison.choose(plan, {"A": [other], "B": [incumbent]}, incumbent)["slot_id"]

    assert pick(75.1) == "B"
    assert pick(math.nextafter(75.1, 0)) == "A"
    assert pick(70, 112) == "B"


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize(("lower", "upper", "reference"), [
    ((89.55, 89.55), (90.45, 90.45), 90),
    ((6.161, 6.177), (6.223, 6.239), 6.2),
    ((6161, 6177), (6223, 6239), 6200),
])
def test_bias_boundary_uses_cold_samples(observed, lower, upper, reference, swap):
    freeze, _, samples = observed
    low, high = ("B", "A") if swap else ("A", "B")

    def assign(slot, values):
        row = samples[slot]["measurements"]
        row["samples"]["a"] = values
        row["values"]["a"] = statistics.mean(values)

    assign(low, lower)
    assign(high, upper)
    plan = freeze()
    assert plan["status"] == "comparable"
    assert plan["reference"]["a"] == reference
    assert plan["metrics"]["a"]["bias"] == 1
    assign(high, (upper[0], math.nextafter(upper[1], math.inf)))
    assert freeze()["reason"] == "slot_bias"


def test_zero_relative_reference_stays_undefined(observed):
    freeze, _, samples = observed
    for sample in samples.values():
        row = sample["measurements"]
        row["values"]["a"] = 0
        row["samples"]["a"] = [0, 0]
    assert freeze()["reason"] == "undefined_relative_gain"


def test_s4_rate_keeps_the_merged_bucket_reference(observed):
    _, inputs, samples = observed
    domain = settings()
    domain["objectives"][0]["key"] = "geomean_e2e_rate"
    for sample, latencies in zip(samples.values(), ((5, 20), (20, 5)), strict=True):
        row = sample["measurements"]
        row.update(s4_e2e_ms=dict(zip(("short", "long"), latencies, strict=True)))
        row["values"]["a"] = 100
        row["samples"]["a"] = [100, 100]
    plan = comparison.freeze(inputs["baselines"], dict.fromkeys(samples, domain), DEVICES, inputs)
    assert plan["status"] == "comparable"
    assert plan["reference"]["a"] == pytest.approx(80)


@pytest.mark.parametrize(("value", "expected"), [
    (90.89, "comparable"), (90.90, "comparable"), (90.91, "INCONCLUSIVE"),
    (math.nextafter(90.90, math.inf), "INCONCLUSIVE"),
    (89.10, "comparable"), (math.nextafter(89.10, -math.inf), "INCONCLUSIVE"),
])
def test_interference_boundary_uses_serial_control(observed, value, expected):
    freeze, inputs, _ = observed
    inputs["controls"]["parallel"]["B"]["values"]["a"] = value
    plan = freeze()
    assert plan["status"] == expected
    if expected == "INCONCLUSIVE":
        assert plan["reason"] == "interference" and plan["fallback"] == "A"
    elif value in (90.90, 89.10):
        assert plan["metrics"]["a"]["interference"]["B"] == 1


@pytest.mark.parametrize("fault", [
    "serial_baseline", "overlap", "serial", "parallel", "different_revision", "no_overlap",
    "devices", "same_device", "overlapping_devices", "csv_group", "mixed_windows",
    "duplicate_control",
    "expired", "bias", "interference", "limits",
])
def test_no_cross_slot_rank_without_valid_controls(observed, fault):
    freeze, inputs, samples = observed
    parallel = inputs["controls"]["parallel"]["B"]
    if fault == "serial_baseline":
        del inputs["baselines"]
    elif fault == "overlap":
        samples["A"]["ended_at"] = -0.5
    elif fault == "mixed_windows":
        samples["B"]["ended_at"] = 2
    elif fault == "same_device":
        inputs["devices"] = dict.fromkeys(DEVICES, "one-device")
    elif fault == "overlapping_devices":
        inputs["devices"] = {"A": [0, 1], "B": [1, 2]}
    elif fault == "csv_group":
        inputs["devices"] = {"A": "0,1", "B": "1"}
    elif fault == "duplicate_control":
        inputs["controls"]["parallel"]["B"] = inputs["controls"]["parallel"]["A"]
    elif fault in ("serial", "parallel"):
        del inputs["controls"][fault]
    elif fault == "different_revision":
        parallel["revision"] = "unrelated"
    elif fault == "no_overlap":
        parallel.update(started_at=9, ended_at=10)
    elif fault == "devices":
        inputs["devices"] = {**DEVICES, "B": "different"}
    elif fault == "expired":
        inputs["valid_until"] = 1
    elif fault == "bias":
        inputs["limits"]["a"]["bias"] = 0.5
    elif fault == "interference":
        parallel["values"]["a"] = 75
    else:
        del inputs["limits"]
    plan = freeze(DEVICES if fault == "devices" else inputs["devices"])
    assert plan["status"] == "INCONCLUSIVE"
    if fault in ("bias", "interference"):
        assert plan["reason"] == {"bias": "slot_bias", "interference": "interference"}[fault]
    local = {"A": [{"values": {"a": 105}}, {"values": {"a": 101}}],
             "B": [{"values": {"a": 135}}]}
    assert comparison.choose(plan, local, local["B"][0]) == local["A"][0]
    assert "gains" not in local["A"][0]


def test_rejected_s0_and_s2_attempts_cannot_displace_incumbent(pair, monkeypatch):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    incumbent = submit(search, "A", 1, 75)
    search.settle()
    repo = sessions["B"].parent / "repo"
    (repo / "models/layer.py").write_text("def broken(:\n")
    search.submit("B", "s0", candidate=repo, hypothesis="Broken syntax")
    assert search.settle()["operations"]["s0"]["verdict"] == "FAIL"
    _install_device_probe_dispatch(monkeypatch, {
        "stage": "S2", "status": "failed", "device_executed": True, "precision_ok": False,
        "host": "passed",
    })
    submit(search, "B", 2, 50)
    closed = search.settle(end_search=True)
    assert closed["operations"]["B-2"]["verdict"] == "FAIL"
    assert all("snapshot_id" not in closed["operations"][key] for key in ("s0", "B-2"))
    assert closed["best"]["attempt_id"] == incumbent["attempt_id"]


@pytest.mark.parametrize("pair", ["noise"], indirect=True)
def test_native_replacement_does_not_erase_search_incumbent(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    plan = search.start(devices=DEVICES, calibration=calibration(sessions))["plan"]
    assert plan["metrics"]["a"]["tie"] == 2
    first = submit(search, "A", 1, 20)
    search.settle()
    later = submit(search, "A", 2, 19)
    closed = search.settle(end_search=True)
    assert closed["best"]["attempt_id"] == first["attempt_id"]
    assert native(manager.SessionStatus(session=sessions["A"]))["best"]["attempt_id"] == (
        later["attempt_id"]
    )
    final = search.finalize("A")
    assert final["revision"] == first["revision"]
    assert final["verdict"] == "PASS"
    _, state, summary, _ = manager.observe_service_records(sessions["A"])
    assert summary["selected_candidate"]["attempt_id"] == first["attempt_id"]
    assert state["best"]["attempt_id"] == later["attempt_id"]
    assert state["final"]["source_attempt_id"] == first["attempt_id"]
    assert state["final"]["execution"]["measurements"]["values"] == {"a": 20, "b": 20}


@pytest.mark.parametrize("calibrated", [True, False])
def test_eligible_candidate_can_win_without_replacing_local_baseline(pair, calibrated):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions) if calibrated else None)
    repo = sessions["A"].parent / "repo"
    (repo / "models/layer.py").write_text(
        "CONFIG = {'version': 'second', 'a': 102, 'b': 90, 'quality': 1}\n"
    )
    job = search.submit("A", "second", candidate=repo, hypothesis="Improve second objective")
    assert native(manager.SessionStatus(session=sessions["A"]))["best"]["kind"] == "baseline"
    assert search.settle(end_search=True)["best"]["attempt_id"] == job["attempt_id"]
    assert search.finalize("A")["verdict"] == "PASS"


@pytest.mark.parametrize("pair", ["exact"], indirect=True)
def test_early_close_preserves_exact_round_policy(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "A", 1, 70)
    submit(search, "B", 1, 80)
    with pytest.raises(ValueError, match="incomplete_round_policy"):
        search.settle(end_search=True)
    assert search.settle()["phase"] == "open"
    for number in range(2, 5):
        submit(search, "A", number, 80 - 10 * number)
        submit(search, "B", number, 90 - 10 * number)
    assert search.settle(end_search=True)["best"]["round_number"] == 4
    assert search.finalize("A")["verdict"] == "PASS"


def test_reopen_does_not_reuse_changed_devices(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    reopened = PairedSearch(pool, sessions, run=native)
    changed = reopened.start(devices={**DEVICES, "B": "changed"})
    assert changed["comparison"]["status"] == "INCONCLUSIVE"
    assert changed["comparison"]["reason"] == "device_group_changed"
    with pytest.raises(ValueError, match="single_slot_fallback"):
        submit(reopened, "B", 1, 60)
    submit(reopened, "A", 1, 75)
    assert "gains" not in reopened.settle(end_search=True)["best"]


def test_fallback_ignores_unavailable_first_slot(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES)
    (sessions["A"] / "campaign.json").rename(sessions["A"] / "unavailable")
    submit(search, "B", 1, 70)
    (sessions["A"] / "unavailable").rename(sessions["A"] / "campaign.json")
    with pytest.raises(ValueError, match="single_slot_fallback"):
        submit(search, "A", 1, 60)
    closed = search.settle(end_search=True)
    assert closed["best"]["slot_id"] == "B"
    assert "gains" not in closed["best"]
    assert search.finalize("B")["verdict"] == "PASS"


def test_orphaned_round_cannot_adopt_an_earlier_reply(pair):
    pool, sessions = pair
    search = PairedSearch(pool, sessions, run=native)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "A", 1, 70)

    def interrupted(request):
        if isinstance(request, manager.EvaluateSessionRound):
            raise TimeoutError("no delivery")
        return native(request)

    search.run = interrupted
    with pytest.raises(TimeoutError):
        search.submit("A", "new", candidate=sessions["A"].parent / "repo",
                      hypothesis="Trial 1 in A")
    with pytest.raises(ValueError, match="unbound_round"):
        search.settle()
    with pytest.raises(ValueError, match="controller"):
        native(manager.EvaluateSessionRound(session=sessions["A"],
                                            candidate=sessions["A"].parent / "repo",
                                            hypothesis="Trial 1 in A"))


def test_final_readback_must_belong_to_the_reserved_request(pair):
    pool, sessions = pair
    calls = []

    def run(request):
        if isinstance(request, manager.FinalizeSession):
            calls.append(request)
            raise TimeoutError("dispatch interrupted")
        status = native(request)
        if calls and isinstance(request, manager.SessionStatus):
            best = status["best"]
            status["final_attempts"] = [{"attempt_id": "other", "revision": best["revision"],
                                         "candidate_id": best["candidate_id"], "verdict": "PASS"}]
            status["final"] = {**status["final_attempts"][0], "hypothesis": calls[0].reason,
                               "dispatch_id": "other", "source_attempt_id": best["attempt_id"]}
        return status

    search = PairedSearch(pool, sessions, run=run)
    search.start(devices=DEVICES, calibration=calibration(sessions))
    submit(search, "B", 1, 75)
    search.settle(end_search=True)
    with pytest.raises(TimeoutError):
        search.finalize("B")
    with pytest.raises(ValueError, match="unbound_final_attempt"):
        search.finalize("B")
    assert len(calls) == 1


def test_comparison_domain_tracks_scoring_commands_and_ignores_condition_label():
    def domain(config):
        return comparison.domain({"evaluation_settings": config})

    initial = domain(settings())
    alternate = settings()
    alternate["conditions"]["id"] = "slot-b"
    assert domain(alternate) == initial
    for phase in ("service", "ready", "measure", "quality"):
        alternate = settings()
        alternate["commands"][phase][1] = "{protocol}/other.py"
        assert domain(alternate) != initial
    for key, value in (("python", "other-python"), ("evaluation_prefix", ["wrapper"])):
        assert comparison.domain({"evaluation_settings": settings(), key: value}) != initial


@pytest.mark.parametrize(("a", "b", "winner"), [
    ((11, 12), (9, 10), "A"),   # B measures during A's downtime.
    ((11, 12), (9, 12), "A"),   # Overlap starts after B stopped.
    ((11, 12), (11, 12), "A"),
    ((9, 10), (9, 10), "B"),
])
def test_parallel_measurements_must_overlap_within_service_lifetimes(observed, a, b, winner):
    freeze, inputs, _ = observed
    parallel = inputs["controls"]["parallel"]
    parallel["A"].update(started_at=5, ended_at=12, windows=[
        {"started_at": 5, "ended_at": 6}, {"started_at": a[0], "ended_at": a[1]},
    ])
    parallel["B"].update(started_at=7, ended_at=10, windows=[
        {"started_at": 7, "ended_at": 8}, {"started_at": b[0], "ended_at": b[1]},
    ])
    plan = freeze()
    candidates = {s: [{"slot_id": s, "values": {"a": value, "b": 100}}]
                  for s, value in (("A", 105), ("B", 135))}
    best = comparison.choose(plan, candidates, None)
    assert best["slot_id"] == winner
    if winner == "A":
        assert plan["status"] == "INCONCLUSIVE" and plan["reason"] == "invalid_interference_control"
        assert "gains" not in best
    else:
        assert plan["status"] == "comparable" and best["gains"]["a"] == 35


@pytest.mark.parametrize(("mode", "slot", "start", "end"), [
    ("parallel", "A", 4, 6),
    ("parallel", "B", 7, 9),
    ("parallel", "B", 7, 7),
    ("parallel", "B", 8, 7),
    ("parallel", "B", 7, "8"),
    ("serial", "A", True, 2),
    ("serial", "B", 3, math.inf),
    ("serial", "B", 4, 6),
])
def test_valid_overlap_does_not_hide_an_invalid_control_window(observed, mode, slot, start, end):
    freeze, inputs, _ = observed
    controls = inputs["controls"]
    for row in controls["parallel"].values():
        row["windows"] = [{"started_at": 6, "ended_at": 7}]
    controls[mode][slot].setdefault("windows", []).append({"started_at": start, "ended_at": end})
    plan = freeze()
    assert plan["status"] == "INCONCLUSIVE" and plan["fallback"] == "A"
