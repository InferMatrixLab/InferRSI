"""CPU-only paired service searches with synthetic S2 and interference observations."""

import json
import shutil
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
    first = _make_service_campaign(tmp_path, capsys, "A", multistage=True)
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
    mode = getattr(request, "param", None)
    if mode == "exact":
        for campaign in (first, second):
            campaign["start"].extend(["--round-mode", "exact"])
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
    _install_device_probe_dispatch(monkeypatch, {
        "stage": "S2", "status": "completed", "device_executed": True,
        "executed_probes": ["L1_B"], "probe_results": {"L1_B": {"status": "passed"}},
    })
    pool = tmp_path / "pool"
    pool.mkdir()
    return pool, {"A": first["root"], "B": second["root"]}


def submit(search, slot, number, latency, *, quality=1):
    repo = search.sessions[slot].parent / "repo"
    config = {"version": f"trial{number}", "a": latency, "b": latency, "quality": quality}
    (repo / "models/layer.py").write_text(f"CONFIG = {config!r}\n")
    return search.submit(slot, f"{slot}-{number}", candidate=repo,
                         hypothesis=f"Trial {number} in {slot}")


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


def test_reuse_requires_matching_calibration_domain_and_validity(pair, tmp_path):
    _, sessions = pair
    inputs = calibration(sessions)
    domains = {s: comparison.domain(manager.observe_service_records(path)[0])
               for s, path in sessions.items()}
    fresh = {s: tmp_path / f"fresh-{s}" for s in sessions}
    for path in fresh.values():
        path.mkdir()

    def freeze():
        return comparison.freeze(fresh, domains, DEVICES, inputs)

    assert freeze()["reason"] == "expired_calibration"
    inputs["valid_until"] = time.time() + 60
    assert freeze()["status"] == "comparable"
    domains["A"]["conditions"]["workload"] = "changed"
    assert freeze()["reason"] == "incompatible_sessions"
    domains["B"]["conditions"]["workload"] = "changed"
    assert freeze()["reason"] == "incompatible_baseline"


@pytest.fixture
def observed(tmp_path, monkeypatch):
    sessions = {s: tmp_path / s for s in DEVICES}
    for session in sessions.values():
        session.mkdir()
    domain = settings()
    domain["objectives"][0]["direction"] = "maximize"

    def sample(slot, start, mean):
        return {"session_id": root_id(sessions[slot]), "attempt_id": f"baseline-{slot}",
                "started_at": start, "ended_at": start + 1,
                "measurements": {"values": {"a": mean, "b": 100},
                                 "samples": {"a": [mean - 1, mean + 1], "b": [100, 100]}}}

    samples = {"A": sample("A", -2, 99.5), "B": sample("B", -1, 100.5)}
    monkeypatch.setattr(comparison, "_baseline", lambda path, scope: samples[path.name])
    inputs = calibration(sessions)

    def freeze(devices=DEVICES):
        return comparison.freeze(sessions, dict.fromkeys(sessions, domain), devices, inputs)

    return freeze, inputs, samples


def test_common_gain_incumbent_and_frozen_slot_order(observed):
    freeze, _, _ = observed
    plan = freeze()
    assert plan["reference"] == {"a": 100, "b": 100}
    assert plan["metrics"]["a"] == {
        "noise": {"A": 2, "B": 2}, "bias": 1, "interference": {"A": 0, "B": 0}, "tie": 2,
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


@pytest.mark.parametrize("fault", [
    "serial_baseline", "overlap", "serial", "parallel", "different_revision", "no_overlap",
    "devices", "same_device", "overlapping_devices", "mixed_windows", "duplicate_control",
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
    })
    submit(search, "B", 2, 50)
    closed = search.settle(end_search=True)
    assert closed["operations"]["B-2"]["verdict"] == "FAIL"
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
    for phase in ("measure", "quality"):
        alternate = settings()
        alternate["commands"][phase][1] = "{protocol}/other.py"
        assert domain(alternate) != initial
